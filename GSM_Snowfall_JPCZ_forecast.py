import os
import sys
import re
import time
import glob
import gzip
import tarfile
import argparse
import subprocess
import gc
import datetime
import shutil
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Windows環境でconda activate未実行時でもCartopy/PROJ/GEOSのDLLを安全に読み込む処理
if sys.platform == 'win32':
    conda_lib_bin = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(conda_lib_bin):
        os.environ['PATH'] = conda_lib_bin + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            try:
                os.add_dll_directory(conda_lib_bin)
            except OSError:
                pass

try:
    import warnings
    import xarray as xr
    import numpy as np
    from scipy.ndimage import gaussian_filter
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm
    import matplotlib.ticker as mticker
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import metpy.constants as mpconst
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity
    from metpy.units import units
    from jma_common_utils import JMAUtils
    # 日本語フォントの設定（Windows: MS Gothic / Linux・Colab: Noto Sans CJK JP・IPAGothic 等へ自動対応）
    JMAUtils.setup_japanese_font()
    try:
        from jma_grib2 import Ggis1km
    except ImportError:
        Ggis1km = None
except (ImportError, KeyboardInterrupt) as e:
    if isinstance(e, KeyboardInterrupt):
        print("\nインポート中に中断されました。")
    else:
        print(f"Error: Missing dependency '{e.name}'.")
        print("\nPlease install required libraries by running:")
        print("pip install xarray cfgrib metpy matplotlib cartopy scipy requests beautifulsoup4 opencv-python jma_grib2")
    sys.exit(1)

warnings.filterwarnings('ignore', message='Some vectors at source domain corners may not have been transformed correctly')

# 1. データダウンロード・描画設定（GSM Rjp 0.1° 全国版: 日本列島・JPCZ 最適化範囲）
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
RADAR_BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/jma-radar/synthetic/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rjp_Gll0p1deg_L-pall_FD(\d{4})-(\d{4})_grib2\.bin$"
SURF_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rjp_Gll0p1deg_Lsurf_FD(\d{4})-(\d{4})_grib2\.bin$"
TARGET_LEVEL = 925
MAP_EXTENT = [126.0, 147.0, 30.0, 46.5]
SLICE_LAT = slice(29.0, 47.5)
SLICE_LON = slice(125.0, 148.0)
SMOOTH_SIGMA = 1.4
RIGHT_SIGMA = 1.2

# 参照地点（16都市）: (地点名, 緯度, 経度, ラベルXオフセットpt, ラベルYオフセットpt)
REFERENCE_CITIES: list[tuple[str, float, float, int, int]] = [
    ("札幌", 43.06, 141.35, -22, -4),
    ("旭川", 43.77, 142.37, 5, 4),
    ("函館", 41.77, 140.73, -22, 2),
    ("青森", 40.82, 140.74, 5, -4),
    ("秋田", 39.72, 140.10, -22, 0),
    ("仙台", 38.27, 140.87, 5, -2),
    ("新潟", 37.91, 139.02, -22, 4),
    ("金沢", 36.56, 136.66, -22, 4),
    ("長野", 36.66, 138.19, 5, -2),
    ("東京", 35.69, 139.69, 5, -5),
    ("名古屋", 35.17, 136.92, 5, -8),
    ("京都", 35.01, 135.73, -22, -8),
    ("松江", 35.47, 133.05, -22, 4),
    ("広島", 34.40, 132.46, -22, -8),
    ("福岡", 33.59, 130.40, -22, 4),
    ("鹿児島", 31.56, 130.56, 5, -4),
]


def parse_fd_hours(token: str) -> int:
    """DDHH 形式トークン（例: '0512'）を時間（例: 132）へ変換する。"""
    return int(token[:2]) * 24 + int(token[2:4])


def parse_fd_range(fname: str) -> tuple[int, int]:
    """GSM Rjp ファイル名から (開始h, 終了h) を抽出する。"""
    m = re.search(r"FD(\d{4})-(\d{4})", fname)
    if not m:
        return (9999, 9999)
    return (parse_fd_hours(m.group(1)), parse_fd_hours(m.group(2)))


def parse_fd_end_token(fname: str) -> str | None:
    """GSM Rjp ファイル名から終了トークン（例: '0100', '0512', '0700'）を抽出する。"""
    m = re.search(r"FD\d{4}-(\d{4})_grib2\.bin$", fname)
    return m.group(1) if m else None


def calculate_horizontal_convergence(u, v, lat, lon):
    """
    球面座標系のフラックス形式に基づき水平収束 C = -∇·V (1/s) を計算する。
    収束が正 (C > 0)、発散が負 (C < 0)。
    """
    phi = np.deg2rad(lat.values if hasattr(lat, 'values') else lat).astype(np.float64)
    lam = np.deg2rad(lon.values if hasattr(lon, 'values') else lon).astype(np.float64)
    u_arr = np.nan_to_num(u.to('m/s').magnitude.astype(np.float64))
    v_arr = np.nan_to_num(v.to('m/s').magnitude.astype(np.float64))
    R = float(mpconst.earth_avg_radius.magnitude)

    cos_phi = np.cos(phi)
    vcos = v_arr * cos_phi[:, np.newaxis]

    dphi = phi[1] - phi[0]
    dlam = lam[1] - lam[0]

    du_dlam = np.gradient(u_arr, axis=1) / dlam
    dvcos_dphi = np.gradient(vcos, axis=0) / dphi

    conv_val = -(du_dlam + dvcos_dphi) / (R * np.maximum(cos_phi[:, np.newaxis], 1e-6))
    return (np.nan_to_num(conv_val) * (1 / units.s)).astype(np.float32)


def calculate_wet_bulb_stull(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """
    Stull (2011) の経験式に基づき、気温 (°C) と相対湿度 (%) から湿球温度 Tw (°C) を高速算出する。
    """
    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    tw = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return tw.astype(np.float32)


def build_vorticity_cmap_norm():
    """925 hPa 相対渦度用: 断面図統一 bwr パレット（-30..+30, 2 刻み）。"""
    boundaries: list[int] = list(range(-30, 31, 2))
    cmap = matplotlib.colormaps['bwr']
    norm = mcolors.BoundaryNorm(boundaries, cmap.N, extend='both')
    return boundaries, cmap, norm


def build_snow_precip_cmap_norm():
    """冬期降雪特化 降水強度 (mm/h) 用: 非線形 8 階級 + ≥20mm/h マゼンタ (JMA CUD 準拠)。"""
    levels: list[float] = [0.2, 0.5, 1, 2, 3, 5, 8, 12, 20]
    colors = [
        '#eaf4ff',  # 0.2 - 0.5
        '#bde0ff',  # 0.5 - 1
        '#6db8ff',  # 1 - 2
        '#1e7eff',  # 2 - 3
        '#0041ff',  # 3 - 5
        '#faf500',  # 5 - 8
        '#ff9900',  # 8 - 12
        '#ff2800',  # 12 - 20
    ]
    cmap = mcolors.ListedColormap(colors)
    cmap.set_under((0.0, 0.0, 0.0, 0.0))
    cmap.set_bad((0.0, 0.0, 0.0, 0.0))
    cmap.set_over('#b40068')
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    return levels, cmap, norm


def fetch_fh00_radar_precip(
    base_time_str: str, temp_dir: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    FH00 用に気象庁 1km レーダー解析雨量 (Ggis1km) を取得・クロップ・2x2 最大値プーリングして返す。
    失敗時は None。
    """
    if Ggis1km is None:
        print("  Warning: jma_grib2.Ggis1km が利用できないため、FH00 は 700hPa 湿潤域にフォールバックします。")
        return None

    base_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    radar_rel_path = base_dt.strftime("%Y/%m/%d")
    temp_files: list[str] = []
    decode_path: str | None = None

    try:
        # 1. 直接 1km .bin を試行
        bin_name = f"Z__C_RJTD_{base_time_str}_RDR_JMAGPV_Ggis1km_Prr05lv_ANAL_grib2.bin"
        bin_url = f"{RADAR_BASE_URL}{radar_rel_path}/{bin_name}"
        bin_save = os.path.join(temp_dir, bin_name)
        try:
            saved = JMAUtils.download_file(
                bin_url, bin_save, min_size=2000, check_cfgrib=False,
                verify_ssl=False, max_retries=2, retry_delay=1
            )
            if saved and os.path.exists(str(saved)):
                temp_files.append(str(saved))
                decode_path = str(saved)
        except Exception as e_bin:
            print(f"  Info: レーダー 1km .bin 直接取得不可 ({e_bin})。.tar を試行します。")

        # 2. .tar アーカイブから Ggis1km をフォールバック抽出
        if decode_path is None:
            tar_name = f"Z__C_RJTD_{base_time_str}_RDR_JMAGPV__grib2.tar"
            tar_url = f"{RADAR_BASE_URL}{radar_rel_path}/{tar_name}"
            tar_save = os.path.join(temp_dir, tar_name)
            try:
                saved_tar = JMAUtils.download_file(
                    tar_url, tar_save, min_size=2000, check_cfgrib=False,
                    verify_ssl=False, max_retries=2, retry_delay=1
                )
                if saved_tar and os.path.exists(str(saved_tar)):
                    temp_files.append(str(saved_tar))
                    with tarfile.open(str(saved_tar), 'r') as tar:
                        candidates = [
                            m for m in tar.getmembers()
                            if 'Ggis1km' in m.name and (
                                m.name.endswith('.bin')
                                or m.name.endswith('.bin.gz')
                                or m.name.endswith('.grib2')
                            )
                        ]
                        exact = [m for m in candidates if base_time_str in m.name]
                        chosen = exact[0] if exact else (candidates[0] if candidates else None)
                        if chosen is not None:
                            try:
                                tar.extract(chosen, path=temp_dir, filter='data')
                            except TypeError:
                                tar.extract(chosen, path=temp_dir)
                            extracted_path = os.path.join(temp_dir, chosen.name)
                            temp_files.append(extracted_path)
                            decode_path = extracted_path
            except Exception as e_tar:
                print(f"  Warning: レーダー .tar 取得にも失敗しました ({e_tar})。")

        if decode_path is None or not os.path.exists(decode_path):
            return None

        open_func = gzip.open if decode_path.endswith('.gz') else open
        with open_func(decode_path, "rb") as f:
            grib_radar = Ggis1km(f)
            raw_precip = np.nan_to_num(grib_radar.data, nan=0.0).astype(np.float32)

        ny_r, nx_r = raw_precip.shape
        lat_full = np.linspace(48.0, 20.0, ny_r)
        lon_full = np.linspace(118.0, 150.0, nx_r)

        lat_idx = np.where((lat_full >= SLICE_LAT.start) & (lat_full <= SLICE_LAT.stop))[0]
        lon_idx = np.where((lon_full >= SLICE_LON.start) & (lon_full <= SLICE_LON.stop))[0]
        if lat_idx.size == 0 or lon_idx.size == 0:
            return None

        lat_crop = lat_full[lat_idx.min():lat_idx.max() + 1]
        lon_crop = lon_full[lon_idx.min():lon_idx.max() + 1]
        precip_crop = raw_precip[lat_idx.min():lat_idx.max() + 1, lon_idx.min():lon_idx.max() + 1]

        # 緯度を昇順へ統一
        if lat_crop.size > 1 and lat_crop[0] > lat_crop[-1]:
            lat_crop = lat_crop[::-1]
            precip_crop = precip_crop[::-1, :]

        # 全国版の高速描画化のため 2x2 最大値プーリング（強エコーのピークを保持しつつ画素数 1/4）
        ny2 = precip_crop.shape[0] // 2
        nx2 = precip_crop.shape[1] // 2
        if ny2 > 0 and nx2 > 0:
            precip_crop = precip_crop[:ny2 * 2, :nx2 * 2].reshape(ny2, 2, nx2, 2).max(axis=(1, 3))
            lat_crop = lat_crop[:ny2 * 2].reshape(ny2, 2).mean(axis=1)
            lon_crop = lon_crop[:nx2 * 2].reshape(nx2, 2).mean(axis=1)

        print(
            f"  FH000 レーダー解析雨量読み込み成功 (2x2 max-pool): "
            f"shape={precip_crop.shape}, max={float(np.nanmax(precip_crop)):.1f} mm/h",
            flush=True
        )
        return lon_crop, lat_crop, precip_crop
    except Exception as e:
        print(f"  Warning: FH000 レーダー解析雨量の読み込みに失敗しました ({e})。")
        return None
    finally:
        for p_tmp in set(temp_files):
            try:
                if os.path.exists(p_tmp):
                    os.remove(p_tmp)
            except Exception:
                pass
            JMAUtils.cleanup_idx(p_tmp)


def _set_hatch_style(cf_obj, edgecolor: str, linewidth: float = 0.0):
    """Matplotlib バージョン差を吸収して contourf ハッチ線色を設定する。"""
    if hasattr(cf_obj, 'set_edgecolor'):
        cf_obj.set_edgecolor(edgecolor)
        cf_obj.set_linewidth(linewidth)
    if hasattr(cf_obj, 'collections'):
        for coll in getattr(cf_obj, 'collections'):
            coll.set_edgecolor(edgecolor)
            coll.set_linewidth(linewidth)


def draw_map_base(ax, land_color: str, coast_color: str, coast_lw: float):
    """背景地図（陸・海・海岸線・国境・控えめな都道府県境界）を描画する。"""
    ax.set_facecolor('#ffffff')
    ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor=land_color, edgecolor='none', zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=coast_lw, edgecolor=coast_color, zorder=7)
    ax.add_feature(cfeature.BORDERS.with_scale('10m'), linestyle=':', linewidth=0.45, edgecolor=coast_color, zorder=7)
    prefectures = cfeature.NaturalEarthFeature(
        category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none'
    )
    ax.add_feature(prefectures, linewidth=0.22, edgecolor='#aaaaaa', alpha=0.65, zorder=7)


def draw_reference_cities(ax):
    """主要気象官署・降雪要所のマーカーと白縁取りラベルを描画する。"""
    data_transform = ccrs.PlateCarree()._as_mpl_transform(ax)
    for name, lat_c, lon_c, dx_pt, dy_pt in REFERENCE_CITIES:
        ax.scatter(
            [lon_c], [lat_c], s=13,
            facecolor='#111111', edgecolor='white', linewidth=0.65,
            transform=ccrs.PlateCarree(), zorder=11
        )
        ax.annotate(
            name, xy=(lon_c, lat_c), xycoords=data_transform,
            xytext=(dx_pt, dy_pt), textcoords='offset points',
            fontsize=7.4, color='#1a1a1a',
            path_effects=[pe.withStroke(linewidth=1.9, foreground='white', alpha=0.88)],
            clip_on=True, zorder=12
        )


def _select_step(da: xr.DataArray | None, target_step_td) -> xr.DataArray | None:
    """DataArray から指定した予報ステップ (timedelta64) と一致するスライスを取得する。"""
    if da is None:
        return None
    target_min = int(round(target_step_td / np.timedelta64(1, 'm')))
    if 'step' in da.dims:
        step_vals = da.step.values
        for idx, s in enumerate(step_vals):
            if int(round(s / np.timedelta64(1, 'm'))) == target_min:
                return da.isel(step=idx)
        return None
    if 'step' in da.coords:
        s_val = da.coords['step'].values
        if int(round(s_val / np.timedelta64(1, 'm'))) == target_min:
            return da
        return None
    return da


def _open_and_slice_pall(fname: str, keys: dict[str, str | int], var_name: str, start_step: int, num_steps: int) -> xr.DataArray | None:
    """L-pall ファイルから指定変数・ステップ範囲をクロップ読み込みする。"""
    with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
        'filter_by_keys': keys,
        'indexpath': ''
    }) as ds_v:
        if var_name not in ds_v:
            return None
        if 'step' in ds_v.dims:
            end_step = min(start_step + max(1, num_steps), len(ds_v.step))
            da = ds_v[var_name].isel(step=slice(start_step, end_step))
        else:
            da = ds_v[var_name]
        sub_da = da.sortby("latitude").sel(latitude=SLICE_LAT, longitude=SLICE_LON).load()
        del da
        return sub_da


def _open_and_slice_surf(
    surf_fname: str,
    keys: dict[str, str | int],
    preferred_vars: list[str] | None = None,
    target_step_mins: set[int] | None = None,
) -> dict[str, xr.DataArray]:
    """Lsurf ファイルから L-pall と一致するステップのみを事前抽出してクロップ読み込みする。"""
    out: dict[str, xr.DataArray] = {}
    with xr.open_dataset(surf_fname, engine="cfgrib", backend_kwargs={
        'filter_by_keys': keys,
        'indexpath': ''
    }) as ds_s:
        if target_step_mins and 'step' in ds_s.dims:
            matched_idx = [
                idx for idx, s in enumerate(ds_s.step.values)
                if int(round(s / np.timedelta64(1, 'm'))) in target_step_mins
            ]
            if not matched_idx:
                return out
            ds_sel = ds_s.isel(step=matched_idx)
        else:
            ds_sel = ds_s

        if preferred_vars is None:
            for vn in list(ds_sel.data_vars):
                out[str(vn)] = ds_sel[vn].sortby("latitude").sel(latitude=SLICE_LAT, longitude=SLICE_LON).load()
        else:
            for vn in preferred_vars:
                if vn in ds_sel.data_vars:
                    out[vn] = ds_sel[vn].sortby("latitude").sel(latitude=SLICE_LAT, longitude=SLICE_LON).load()
    return out


def _open_and_slice_surf_precip(
    surf_fname: str,
    target_step_mins: set[int],
) -> tuple[dict[int, tuple[np.ndarray, float]], np.ndarray | None, np.ndarray | None]:
    """
    GSM Rjp_Gll0p1deg_Lsurf の通算累積降水量から、案 P1（ハイブリッド）で降水強度 (mm/h) を算出する。
      - FH03..132: 直前 1 時間差分 (t - 60min) -> dt_h = 1.0
      - FH138..264: 直前 3 時間平均 (t - 180min) / 3 -> dt_h = 3.0
    戻り値: ({t_min: (intensity_2d, dt_h)}, lat_s, lon_s)
    """
    result: dict[int, tuple[np.ndarray, float]] = {}
    with xr.open_dataset(surf_fname, engine="cfgrib", backend_kwargs={
        'filter_by_keys': {'typeOfLevel': 'surface', 'stepType': 'accum'},
        'indexpath': ''
    }) as ds_p:
        picked_var = None
        for cand in ('tp', 'apcp', 'unknown'):
            if cand in ds_p.data_vars:
                picked_var = cand
                break
        if picked_var is None and len(ds_p.data_vars) > 0:
            picked_var = next(iter(ds_p.data_vars))
        if picked_var is None:
            return result, None, None

        da_all = ds_p[picked_var]
        if 'step' in da_all.dims:
            avail_mins_list = [int(round(s / np.timedelta64(1, 'm'))) for s in da_all.step.values]
            min_to_idx = {m: i for i, m in enumerate(avail_mins_list)}
        else:
            s_val = da_all.coords['step'].values if 'step' in da_all.coords else np.timedelta64(0, 'm')
            m0 = int(round(s_val / np.timedelta64(1, 'm')))
            avail_mins_list = [m0]
            min_to_idx = {m0: -1}

        avail_set = set(avail_mins_list)
        needed_pairs: dict[int, tuple[int | None, float]] = {}
        needed_mins: set[int] = set()

        for t_min in sorted(target_step_mins):
            if t_min <= 0 or t_min not in avail_set:
                continue
            if (t_min - 60) in avail_set:
                prev_min = t_min - 60
                needed_pairs[t_min] = (prev_min, 1.0)
                needed_mins.add(t_min)
                needed_mins.add(prev_min)
            else:
                earlier = [m for m in avail_mins_list if m < t_min and 0 < (t_min - m) <= 360]
                if earlier:
                    prev_min = max(earlier)
                    dt_h = (t_min - prev_min) / 60.0
                    needed_pairs[t_min] = (prev_min, dt_h)
                    needed_mins.add(t_min)
                    needed_mins.add(prev_min)
                elif t_min == 60:
                    needed_pairs[t_min] = (None, 1.0)
                    needed_mins.add(t_min)

        if not needed_mins:
            return result, None, None

        # 必要ステップのみクロップ読み込み
        loaded_2d: dict[int, np.ndarray] = {}
        lat_s: np.ndarray | None = None
        lon_s: np.ndarray | None = None
        if 'step' in da_all.dims:
            sel_indices = sorted({min_to_idx[m] for m in needed_mins})
            sub_da = da_all.isel(step=sel_indices).sortby("latitude").sel(latitude=SLICE_LAT, longitude=SLICE_LON).load()
            lat_s = sub_da['latitude'].values
            lon_s = sub_da['longitude'].values
            for j, s in enumerate(sub_da.step.values):
                m_val = int(round(s / np.timedelta64(1, 'm')))
                loaded_2d[m_val] = np.nan_to_num(sub_da.isel(step=j).values.astype(np.float32), nan=0.0)
        else:
            sub_da = da_all.sortby("latitude").sel(latitude=SLICE_LAT, longitude=SLICE_LON).load()
            lat_s = sub_da['latitude'].values
            lon_s = sub_da['longitude'].values
            loaded_2d[avail_mins_list[0]] = np.nan_to_num(sub_da.values.astype(np.float32), nan=0.0)

        for t_min, (prev_min, dt_h) in needed_pairs.items():
            curr = loaded_2d[t_min]
            if prev_min is None:
                intensity = np.clip(curr / dt_h, 0.0, None)
            else:
                intensity = np.clip((curr - loaded_2d[prev_min]) / dt_h, 0.0, None)
            result[t_min] = (intensity.astype(np.float32), dt_h)

        return result, lat_s, lon_s


def run_worker(
    fname: str,
    surf_fname: str | None,
    start_step: int,
    num_steps: int,
    temp_dir: str,
    global_idx: int,
    base_time_str: str,
    max_hours: int | None = None,
):
    """
    指定ファイルペア (GSM Rjp 0.1° L-pall + Lsurf) の複数ステップについて、
    左右 2 パネル統合降雪・JPCZ 解析図を一括生成するワーカー（全国版）。
    """
    pall_vars: dict[str, xr.DataArray] = {}
    surf_vars: dict[str, xr.DataArray] = {}
    precip_by_min: dict[int, tuple[np.ndarray, float]] = {}
    precip_lat_s: np.ndarray | None = None
    precip_lon_s: np.ndarray | None = None

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    vort_bounds, cmap_vort, norm_vort = build_vorticity_cmap_norm()
    precip_levels, cmap_precip, norm_precip = build_snow_precip_cmap_norm()

    try:
        # 1. L-pall 読み込み: 925hPa (t, r, u, v), 850hPa (t), 500hPa (t), 700hPa (r)
        pall_specs: list[tuple[str, dict[str, str | int], str]] = [
            ('t', {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': 't'}, 't'),
            ('r', {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': 'r'}, 'r'),
            ('u', {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': 'u'}, 'u'),
            ('v', {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': 'v'}, 'v'),
            ('t850', {'typeOfLevel': 'isobaricInhPa', 'level': 850, 'shortName': 't'}, 't'),
            ('t500', {'typeOfLevel': 'isobaricInhPa', 'level': 500, 'shortName': 't'}, 't'),
            ('r700', {'typeOfLevel': 'isobaricInhPa', 'level': 700, 'shortName': 'r'}, 'r'),
        ]
        for dst_key, keys_v, src_var in pall_specs:
            da_loaded = _open_and_slice_pall(fname, keys_v, src_var, start_step, num_steps)
            if da_loaded is not None:
                pall_vars[dst_key] = da_loaded

        for req in ('t', 'r', 'u', 'v'):
            if req not in pall_vars:
                print(f"エラー: 必須 L-pall 変数 '{req}' の読み込みに失敗しました ({fname})")
                sys.exit(1)

        # L-pall に含まれる予報ステップ（分単位）を抽出し、Lsurf の不要ステップ読み込みを回避
        target_step_mins: set[int] = set()
        if 'step' in pall_vars['t'].dims:
            for s in pall_vars['t'].step.values:
                m_val = int(round(s / np.timedelta64(1, 'm')))
                if max_hours is None or m_val <= max_hours * 60:
                    target_step_mins.add(m_val)
        elif 'step' in pall_vars['t'].coords:
            m_val = int(round(pall_vars['t'].coords['step'].values / np.timedelta64(1, 'm')))
            if max_hours is None or m_val <= max_hours * 60:
                target_step_mins.add(m_val)

        # 2. ペアの Lsurf 読み込み (地上2m気温・湿度、地上気圧、10m風、MSLP、累積降水量->案P1)
        if surf_fname and os.path.exists(surf_fname):
            try:
                loaded_2m = _open_and_slice_surf(
                    surf_fname, {'typeOfLevel': 'heightAboveGround', 'level': 2},
                    preferred_vars=None, target_step_mins=target_step_mins
                )
                for cand in ('t2m', 't'):
                    if cand in loaded_2m:
                        surf_vars['t_sfc'] = loaded_2m[cand]
                        break
                for cand in ('r2', 'r'):
                    if cand in loaded_2m:
                        surf_vars['r_sfc'] = loaded_2m[cand]
                        break
            except Exception as e_2m:
                print(f"  Warning: Lsurf 2m 気温・湿度読み込み失敗: {e_2m}")

            surf_groups: list[tuple[dict[str, str | int], list[str]]] = [
                ({'typeOfLevel': 'surface', 'shortName': 'sp'}, ['sp']),
                ({'typeOfLevel': 'heightAboveGround', 'level': 10}, ['u10', 'v10']),
                ({'typeOfLevel': 'meanSea'}, ['prmsl']),
            ]
            for s_keys, pref_vars in surf_groups:
                try:
                    loaded = _open_and_slice_surf(surf_fname, s_keys, pref_vars, target_step_mins)
                    for k_name, da_s in loaded.items():
                        surf_vars[k_name] = da_s
                except Exception as e_s:
                    print(f"  Warning: Lsurf グループ読み込み失敗 {s_keys}: {e_s}")

            try:
                precip_by_min, precip_lat_s, precip_lon_s = _open_and_slice_surf_precip(surf_fname, target_step_mins)
            except Exception as e_p:
                print(f"  Info: Lsurf 降水量グループはスキップ ({os.path.basename(surf_fname)}): {e_p}")
        else:
            print("  Warning: Lsurf ファイルが見つかりません。L-pall のみで描画します。")

        n_local = len(pall_vars['t'].step) if 'step' in pall_vars['t'].dims else 1
        written_count = 0

        for offset in range(n_local):
            t_da = pall_vars['t'].isel(step=offset) if 'step' in pall_vars['t'].dims else pall_vars['t']
            step_val = t_da.step.values if 'step' in t_da.coords else np.timedelta64(0, 'h')
            step_min = int(round(step_val / np.timedelta64(1, 'm')))
            forecast_hour = int(round(step_val / np.timedelta64(1, 'h')))
            if max_hours is not None and forecast_hour > max_hours:
                continue

            cur_global_idx = global_idx + written_count
            r_da = pall_vars['r'].isel(step=offset) if 'step' in pall_vars['r'].dims else pall_vars['r']
            u_da = pall_vars['u'].isel(step=offset) if 'step' in pall_vars['u'].dims else pall_vars['u']
            v_da = pall_vars['v'].isel(step=offset) if 'step' in pall_vars['v'].dims else pall_vars['v']
            t850_da = (
                pall_vars['t850'].isel(step=offset)
                if ('t850' in pall_vars and 'step' in pall_vars['t850'].dims)
                else pall_vars.get('t850')
            )
            t500_da = (
                pall_vars['t500'].isel(step=offset)
                if ('t500' in pall_vars and 'step' in pall_vars['t500'].dims)
                else pall_vars.get('t500')
            )
            r700_da = (
                pall_vars['r700'].isel(step=offset)
                if ('r700' in pall_vars and 'step' in pall_vars['r700'].dims)
                else pall_vars.get('r700')
            )

            valid_time_str = JMAUtils.format_valid_time_jst(t_da.valid_time)
            lat_da = t_da['latitude']
            lon_da = t_da['longitude']
            lat_p = lat_da.values
            lon_p = lon_da.values

            # 1. 左パネル物理量 (L-pall 925 hPa)
            u_q = u_da.metpy.unit_array.astype(np.float64).to('m/s')
            v_q = v_da.metpy.unit_array.astype(np.float64).to('m/s')

            vort_q = JMAUtils.calculate_relative_vorticity(u_q, v_q, lat_da, lon_da)
            vort_raw = np.nan_to_num(vort_q.to('1/s').magnitude.astype(np.float64)) * 1e5
            vort_scaled = np.clip(gaussian_filter(vort_raw, sigma=SMOOTH_SIGMA), -60.0, 60.0)

            conv_q = calculate_horizontal_convergence(u_q, v_q, lat_da, lon_da)
            conv_raw = np.nan_to_num(conv_q.to('1/s').magnitude.astype(np.float64)) * 1e5
            conv_scaled = np.clip(gaussian_filter(conv_raw, sigma=SMOOTH_SIGMA), -60.0, 60.0)

            temp_k = t_da.values * units.K
            rh_pct = np.clip(r_da.fillna(0.1).values, 0.1, 100.0) * units.percent
            dew_k = dewpoint_from_relative_humidity(temp_k, rh_pct)
            theta_e = equivalent_potential_temperature(TARGET_LEVEL * units.hPa, temp_k, dew_k).to('K').magnitude

            u_kt = (u_da.values * units('m/s')).to('knots').magnitude
            v_kt = (v_da.values * units('m/s')).to('knots').magnitude

            # 2. 対応ステップの Lsurf 取得
            sp_step = _select_step(surf_vars.get('sp'), step_val)
            t_sfc_step = _select_step(surf_vars.get('t_sfc'), step_val)
            r_sfc_step = _select_step(surf_vars.get('r_sfc'), step_val)
            u10_step = _select_step(surf_vars.get('u10'), step_val)
            v10_step = _select_step(surf_vars.get('v10'), step_val)
            prmsl_step = _select_step(surf_vars.get('prmsl'), step_val)

            # 925 hPa 山岳域マスク (sp < 925 hPa, 同格子なら補間不要)
            sp_hpa_2d = None
            lat_s = None
            lon_s = None
            if sp_step is not None:
                sp_hpa_da = sp_step / 100.0
                sp_hpa_2d = sp_hpa_da.values
                lat_s = sp_step['latitude'].values
                lon_s = sp_step['longitude'].values
                if sp_hpa_2d.shape == vort_scaled.shape:
                    sp_on_pall = sp_hpa_2d
                else:
                    sp_on_pall = sp_hpa_da.interp(latitude=lat_da, longitude=lon_da, method='linear').values
                underground_pall = np.isfinite(sp_on_pall) & (sp_on_pall < float(TARGET_LEVEL))
                vort_plot = np.where(underground_pall, np.nan, vort_scaled)
                conv_plot = np.where(underground_pall, np.nan, conv_scaled)
                theta_plot = np.where(underground_pall, np.nan, theta_e)
                u_kt_plot = np.where(underground_pall, np.nan, u_kt)
                v_kt_plot = np.where(underground_pall, np.nan, v_kt)
            else:
                vort_plot = vort_scaled
                conv_plot = conv_scaled
                theta_plot = theta_e
                u_kt_plot = u_kt
                v_kt_plot = v_kt

            # 3. 右パネル物理量（全国スケール平滑化）
            t850_c = gaussian_filter(t850_da.values - 273.15, sigma=RIGHT_SIGMA) if t850_da is not None else None
            t500_c = gaussian_filter(t500_da.values - 273.15, sigma=RIGHT_SIGMA) if t500_da is not None else None
            r700_pct = r700_da.values if r700_da is not None else None

            prmsl_hpa = None
            if prmsl_step is not None:
                prmsl_hpa = gaussian_filter(prmsl_step.values / 100.0, sigma=RIGHT_SIGMA)
                if lat_s is None or lon_s is None:
                    lat_s = prmsl_step['latitude'].values
                    lon_s = prmsl_step['longitude'].values

            tw_sfc_c = None
            if t_sfc_step is not None and r_sfc_step is not None:
                t_sfc_c = t_sfc_step.values - 273.15
                r_sfc_pct = r_sfc_step.values
                tw_sfc_c = gaussian_filter(calculate_wet_bulb_stull(t_sfc_c, r_sfc_pct), sigma=RIGHT_SIGMA)
                if lat_s is None or lon_s is None:
                    lat_s = t_sfc_step['latitude'].values
                    lon_s = t_sfc_step['longitude'].values

            u10_kt = None
            v10_kt = None
            if u10_step is not None and v10_step is not None:
                u10_kt = (u10_step.values * units('m/s')).to('knots').magnitude
                v10_kt = (v10_step.values * units('m/s')).to('knots').magnitude
                if lat_s is None or lon_s is None:
                    lat_s = u10_step['latitude'].values
                    lon_s = u10_step['longitude'].values

            precip_val: np.ndarray | None = None
            precip_dt_h: float = 1.0
            p_lat_use = precip_lat_s if precip_lat_s is not None else lat_s
            p_lon_use = precip_lon_s if precip_lon_s is not None else lon_s
            if forecast_hour > 0 and step_min in precip_by_min:
                precip_val, precip_dt_h = precip_by_min[step_min]

            # =========================================================
            #  図の作成 (左右 2 パネル統合レイアウト・全国案A アスペクト 1.273:1)
            # =========================================================
            fig = plt.figure(figsize=(19.5, 9.8), facecolor='white')
            ax_l = fig.add_axes((0.040, 0.168, 0.434, 0.679), projection=ccrs.PlateCarree())
            ax_r = fig.add_axes((0.526, 0.168, 0.434, 0.679), projection=ccrs.PlateCarree())
            ax_l.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
            ax_r.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

            fig.suptitle(
                f"JMA GSM Snowfall & JPCZ Analysis [Japan]  |  Base: {formatted_base_time}\n"
                f"Valid: {valid_time_str} (FH{forecast_hour:03d})",
                y=0.976, fontsize=14.5, fontweight='bold', color='#111111'
            )

            # ---------------------------------------------------------
            #  左パネル (a): 925 hPa 力学構造
            # ---------------------------------------------------------
            draw_map_base(ax_l, land_color='#f7f7f5', coast_color='#333333', coast_lw=0.65)

            # Layer 1: 相対渦度 (断面図統一 bwr, -30..+30, 2 刻み)
            ax_l.contourf(
                lon_p, lat_p, vort_plot,
                levels=vort_bounds, cmap=cmap_vort, norm=norm_vort,
                extend='both', alpha=0.80,
                transform=ccrs.PlateCarree(), zorder=1
            )

            # Layer 2: 強収束域ハッチング (≥ +10 × 10^-5 /s)
            if np.any(np.isfinite(conv_plot)) and np.nanmax(conv_plot) >= 10.0:
                cf_hatch = ax_l.contourf(
                    lon_p, lat_p, conv_plot, levels=[10.0, 1e6],
                    colors='none', hatches=['////'],
                    transform=ccrs.PlateCarree(), zorder=2
                )
                _set_hatch_style(cf_hatch, '#005a1e', 0.0)

            # Layer 3: 925 hPa 相当温位 θe (チャコール破線 6 K 刻み, 12 K 白縁取りラベル)
            if np.any(np.isfinite(theta_plot)):
                theta_levels = np.arange(210, 400, 6)
                theta_label_levels = np.arange(210, 400, 12)
                cs_theta = ax_l.contour(
                    lon_p, lat_p, theta_plot, levels=theta_levels,
                    colors='#222222', linewidths=0.65, linestyles='dashed', alpha=0.82,
                    transform=ccrs.PlateCarree(), zorder=3
                )
                JMAUtils.label_contours_with_halo(
                    ax_l, cs_theta, halo_width=1.7,
                    levels=theta_label_levels, inline=True, fontsize=7.0, fmt='%d', colors='#222222'
                )

            # Layer 4: 水平収束 (+10, +20, +30 ... × 10^-5 /s, 濃緑実線)
            if np.any(np.isfinite(conv_plot)) and np.nanmax(conv_plot) >= 10.0:
                conv_levels = np.arange(10, 61, 10)
                cs_conv = ax_l.contour(
                    lon_p, lat_p, conv_plot, levels=conv_levels,
                    colors='#006400', linewidths=1.15, linestyles='solid', alpha=0.92,
                    transform=ccrs.PlateCarree(), zorder=4
                )
                JMAUtils.label_contours_with_halo(
                    ax_l, cs_conv, halo_width=1.8,
                    levels=conv_levels, inline=True, fontsize=7.0, fmt='+%d', colors='#004d00'
                )

            # Layer 5: 925 hPa 風矢羽根（全国間引き）
            skip_p = 9
            ax_l.barbs(
                lon_p[::skip_p], lat_p[::skip_p],
                u_kt_plot[::skip_p, ::skip_p], v_kt_plot[::skip_p, ::skip_p],
                transform=ccrs.PlateCarree(), length=4.1, linewidth=0.40,
                color='#1a1a1a', alpha=0.70, zorder=5
            )

            # Layer 6: 10km 山岳域マスク (sp < 925 hPa)
            if sp_hpa_2d is not None and lat_s is not None and lon_s is not None:
                if np.nanmin(sp_hpa_2d) < float(TARGET_LEVEL):
                    cf_ug = ax_l.contourf(
                        lon_s, lat_s, sp_hpa_2d,
                        levels=[0.0, float(TARGET_LEVEL)],
                        colors=['#d4d4d0'], alpha=0.84, hatches=['...'],
                        transform=ccrs.PlateCarree(), zorder=6
                    )
                    _set_hatch_style(cf_ug, '#666666', 0.0)
                    ax_l.contour(
                        lon_s, lat_s, sp_hpa_2d,
                        levels=[float(TARGET_LEVEL)],
                        colors='#777777', linewidths=0.5,
                        transform=ccrs.PlateCarree(), zorder=6
                    )

            draw_reference_cities(ax_l)

            # 左パネル上部 外部 1 列凡例バー
            handles_l = [
                Line2D([], [], color='#006400', lw=1.25, ls='-', label='収束 (+10,+20...)'),
                Patch(facecolor='none', edgecolor='#005a1e', hatch='////', label='強収束 (≥+10)'),
                Line2D([], [], color='#222222', lw=0.85, ls='--', label='θe (6K)'),
                Patch(facecolor='#d4d4d0', edgecolor='#777777', hatch='...', label='山岳域 (sp<925hPa)'),
            ]
            ax_l.legend(
                handles=handles_l, loc='lower center', bbox_to_anchor=(0.5, 1.012),
                ncol=4, fontsize=7.9, facecolor='#fafafa', edgecolor='#cccccc',
                handlelength=1.8, columnspacing=0.95, borderpad=0.35, framealpha=0.98
            )
            ax_l.set_title(
                "(a) 925 hPa 力学構造（相対渦度・水平収束・相当温位・風）",
                fontsize=11.3, fontweight='bold', pad=28, color='#111111'
            )

            # ---------------------------------------------------------
            #  右パネル (b): 降雪強度・雨雪判別・寒気構造
            # ---------------------------------------------------------
            draw_map_base(ax_r, land_color='#f5f5f2', coast_color='#333333', coast_lw=0.65)

            # Layer 2: 降水強度 (案P1: FH03-132 1h差分 / FH138-264 3h平均換算) または FH000 1km レーダー解析雨量
            if forecast_hour > 0 and precip_val is not None and p_lat_use is not None and p_lon_use is not None:
                if np.nanmax(precip_val) >= 0.2:
                    ax_r.contourf(
                        p_lon_use, p_lat_use, precip_val,
                        levels=precip_levels, cmap=cmap_precip, norm=norm_precip,
                        extend='max', alpha=0.84,
                        transform=ccrs.PlateCarree(), zorder=2
                    )
                if precip_dt_h > 1.5:
                    ax_r.text(
                        0.015, 0.982,
                        "3h平均 降水強度換算 (mm/h)",
                        transform=ax_r.transAxes, ha='left', va='top',
                        fontsize=8.0, color='#1a4a8a',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#286090', alpha=0.92),
                        zorder=13
                    )
            elif forecast_hour == 0:
                radar_res = fetch_fh00_radar_precip(base_time_str, temp_dir)
                if radar_res is not None:
                    r_lon, r_lat, r_precip = radar_res
                    if np.nanmax(r_precip) >= 0.2:
                        ax_r.pcolormesh(
                            r_lon, r_lat, np.ma.masked_less(r_precip, 0.2),
                            cmap=cmap_precip, norm=norm_precip,
                            shading='nearest', alpha=0.84, rasterized=True,
                            transform=ccrs.PlateCarree(), zorder=2
                        )
                    ax_r.text(
                        0.015, 0.982,
                        "FH000: 気象庁 1km レーダー解析雨量 (実測)",
                        transform=ax_r.transAxes, ha='left', va='top',
                        fontsize=8.0, color='#1a4a8a',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#286090', alpha=0.92),
                        zorder=13
                    )
                else:
                    if r700_pct is not None and np.nanmax(r700_pct) >= 80.0:
                        ax_r.contourf(
                            lon_p, lat_p, r700_pct,
                            levels=[80.0, 105.0],
                            colors=['#cfe8ff'], alpha=0.32,
                            transform=ccrs.PlateCarree(), zorder=2
                        )
                        cf_rh = ax_r.contourf(
                            lon_p, lat_p, r700_pct,
                            levels=[80.0, 105.0],
                            colors='none', hatches=['..'],
                            transform=ccrs.PlateCarree(), zorder=2.1
                        )
                        _set_hatch_style(cf_rh, '#7fb2e6', 0.0)
                    ax_r.text(
                        0.015, 0.982,
                        "FH000: レーダー欠損（参考: 700hPa 湿潤域 RH≥80%）",
                        transform=ax_r.transAxes, ha='left', va='top',
                        fontsize=8.0, color='#1a4a8a',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#4a90d9', alpha=0.90),
                        zorder=13
                    )

            # Layer 3: 海面更正気圧 MSLP (4 hPa 間隔, 20 hPa 毎太線)
            if prmsl_hpa is not None and lat_s is not None and lon_s is not None:
                mslp_levels = np.arange(940, 1064, 4)
                mslp_lws = [0.95 if lv % 20 == 0 else 0.60 for lv in mslp_levels]
                cs_mslp = ax_r.contour(
                    lon_s, lat_s, prmsl_hpa, levels=mslp_levels,
                    colors='#404040', linewidths=mslp_lws, linestyles='solid', alpha=0.80,
                    transform=ccrs.PlateCarree(), zorder=3
                )
                JMAUtils.label_contours_with_halo(
                    ax_r, cs_mslp, halo_width=1.7,
                    levels=np.arange(940, 1064, 8), inline=True, fontsize=7.0, fmt='%d', colors='#333333'
                )

            # Layer 4: 850 hPa 寒気 (-6, -9, -12°C 濃紺階層)
            if t850_c is not None:
                for lv850, ls850, lw850 in [(-6.0, 'dashdot', 1.1), (-9.0, 'solid', 1.4), (-12.0, 'solid', 1.85)]:
                    if np.nanmin(t850_c) <= lv850 <= np.nanmax(t850_c):
                        cs_850 = ax_r.contour(
                            lon_p, lat_p, t850_c, levels=[lv850],
                            colors='#001f7a', linewidths=lw850, linestyles=ls850,
                            transform=ccrs.PlateCarree(), zorder=4
                        )
                        JMAUtils.label_contours_with_halo(
                            ax_r, cs_850, halo_width=1.9,
                            inline=True, fontsize=7.2, fmt={lv850: f"{int(lv850)}℃"}, colors='#001f7a'
                        )

            # Layer 5: 500 hPa 上層寒気核 (-30, -36°C 深紅破線)
            if t500_c is not None:
                for lv500, lw500 in [(-30.0, 1.25), (-36.0, 1.85)]:
                    if np.nanmin(t500_c) <= lv500 <= np.nanmax(t500_c):
                        cs_500 = ax_r.contour(
                            lon_p, lat_p, t500_c, levels=[lv500],
                            colors='#c81e00', linewidths=lw500, linestyles='dashed',
                            transform=ccrs.PlateCarree(), zorder=5
                        )
                        JMAUtils.label_contours_with_halo(
                            ax_r, cs_500, halo_width=2.0,
                            inline=True, fontsize=7.4, fmt={lv500: f"{int(lv500)}℃"}, colors='#b01800'
                        )

            # Layer 6: 地上湿球温度 Tw (雨雪判別: 0℃ 白縁シアン実線, +1℃ 紫マゼンタ破線)
            if tw_sfc_c is not None and lat_s is not None and lon_s is not None:
                if np.nanmin(tw_sfc_c) <= 0.0 <= np.nanmax(tw_sfc_c):
                    cs_tw0 = ax_r.contour(
                        lon_s, lat_s, tw_sfc_c, levels=[0.0],
                        colors='#00a0e9', linewidths=2.0, linestyles='solid',
                        transform=ccrs.PlateCarree(), zorder=6
                    )
                    if hasattr(cs_tw0, 'set_path_effects'):
                        cs_tw0.set_path_effects([pe.withStroke(linewidth=3.2, foreground='white', alpha=0.78), pe.Normal()])
                    JMAUtils.label_contours_with_halo(
                        ax_r, cs_tw0, halo_width=2.2,
                        inline=True, fontsize=7.4, fmt={0.0: 'Tw0℃'}, colors='#006fa6'
                    )
                if np.nanmin(tw_sfc_c) <= 1.0 <= np.nanmax(tw_sfc_c):
                    cs_tw1 = ax_r.contour(
                        lon_s, lat_s, tw_sfc_c, levels=[1.0],
                        colors='#9b00a8', linewidths=1.35, linestyles='dashed',
                        transform=ccrs.PlateCarree(), zorder=6
                    )
                    JMAUtils.label_contours_with_halo(
                        ax_r, cs_tw1, halo_width=2.0,
                        inline=True, fontsize=7.3, fmt={1.0: 'Tw+1℃'}, colors='#7d0088'
                    )

            # Layer 8: 地上 10m 風矢羽根（GSM Rjp 10km 格子向け間引き）
            if u10_kt is not None and v10_kt is not None and lat_s is not None and lon_s is not None:
                skip_s = 9
                ax_r.barbs(
                    lon_s[::skip_s], lat_s[::skip_s],
                    u10_kt[::skip_s, ::skip_s], v10_kt[::skip_s, ::skip_s],
                    transform=ccrs.PlateCarree(), length=3.9, linewidth=0.38,
                    color='#2b2b2b', alpha=0.66, zorder=8
                )

            draw_reference_cities(ax_r)

            # 右パネル上部 外部 1 列凡例バー
            handles_r = [
                Line2D([], [], color='#00a0e9', lw=2.0, ls='-', label='Tw 0℃(雪)'),
                Line2D([], [], color='#9b00a8', lw=1.4, ls='--', label='Tw +1℃(みぞれ)'),
                Line2D([], [], color='#001f7a', lw=1.5, ls='-', label='850T(-6/-9/-12℃)'),
                Line2D([], [], color='#c81e00', lw=1.4, ls='--', label='500T(-30/-36℃)'),
                Line2D([], [], color='#404040', lw=0.9, ls='-', label='MSLP(4hPa)'),
            ]
            ax_r.legend(
                handles=handles_r, loc='lower center', bbox_to_anchor=(0.5, 1.012),
                ncol=5, fontsize=7.6, facecolor='#fafafa', edgecolor='#cccccc',
                handlelength=1.6, columnspacing=0.80, borderpad=0.35, framealpha=0.98
            )
            precip_title_lbl = "3h平均降水強度" if (forecast_hour > 0 and precip_dt_h > 1.5) else "1h降水"
            ax_r.set_title(
                f"(b) 降雪強度・雨雪判別・寒気構造（{precip_title_lbl}・地上Tw・850/500hPa気温）",
                fontsize=11.3, fontweight='bold', pad=28, color='#111111'
            )

            # =========================================================
            #  両パネル下部 横長カラーバー (地図枠厳密整列・MP4揺れゼロ)
            # =========================================================
            ax_l.apply_aspect()
            pos_l = ax_l.get_position()
            cax_l = fig.add_axes((pos_l.x0, pos_l.y0 - 0.050, pos_l.width, 0.022))
            sm_vort = cm.ScalarMappable(norm=norm_vort, cmap=cmap_vort)
            sm_vort.set_array([])
            vort_ticks: list[int] = list(range(-30, 31, 10))
            cbar_l = fig.colorbar(
                sm_vort, cax=cax_l, orientation='horizontal',
                boundaries=vort_bounds, ticks=vort_ticks,
                spacing='uniform', extend='both', drawedges=False
            )
            cbar_l.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _p: f"+{int(x)}" if x > 0 else f"{int(x)}"))
            cbar_l.ax.tick_params(labelsize=8.2, pad=2)
            cax_l.text(
                0.0, -1.95, "◀ 高気圧性 (負渦度)",
                transform=cax_l.transAxes, ha='left', va='top',
                fontsize=8.5, color='#1a4a8a', fontweight='bold'
            )
            cax_l.text(
                0.5, -1.95, "925 hPa 相対渦度 (10⁻⁵ s⁻¹)",
                transform=cax_l.transAxes, ha='center', va='top',
                fontsize=9.0, color='#222222'
            )
            cax_l.text(
                1.0, -1.95, "低気圧性 (正渦度・JPCZ) ▶",
                transform=cax_l.transAxes, ha='right', va='top',
                fontsize=8.5, color='#8b1a1a', fontweight='bold'
            )

            ax_r.apply_aspect()
            pos_r = ax_r.get_position()
            cax_r = fig.add_axes((pos_r.x0, pos_r.y0 - 0.050, pos_r.width, 0.022))
            sm_precip = cm.ScalarMappable(norm=norm_precip, cmap=cmap_precip)
            sm_precip.set_array([])
            cbar_r = fig.colorbar(
                sm_precip, cax=cax_r, orientation='horizontal',
                boundaries=precip_levels, ticks=precip_levels,
                spacing='uniform', extend='max', drawedges=True, format='%g'
            )
            if cbar_r.dividers is not None:
                cbar_r.dividers.set_color('#666666')
                cbar_r.dividers.set_linewidth(0.4)
            cbar_r.ax.tick_params(labelsize=8.2, pad=2)
            cbar_prefix = "3h平均 降水強度 (mm/h)" if (forecast_hour > 0 and precip_dt_h > 1.5) else "1h 降水量 (mm/h)"
            cax_r.text(
                0.5, -1.95, f"{cbar_prefix}  [雪換算目安 ≈ cm/h：1–2 並雪 / 3–5 強雪 / 5–8 警報級 / ≥8 顕著な大雪]",
                transform=cax_r.transAxes, ha='center', va='top',
                fontsize=8.5, color='#222222'
            )

            # 下部クレジット
            fig.text(
                0.5, 0.012,
                '※ 気象庁 GSM GPV (Rjp 0.1° L-pall + Lsurf) ・ FH00 1km レーダー解析雨量 (京都大学生存圏データベース) | 参照点: 主要気象官署・降雪要所',
                ha='center', va='bottom', fontsize=9.0, color='#666666'
            )

            frame_path = os.path.join(temp_dir, f"frame_{cur_global_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', pad_inches=0.14, dpi=250)
            plt.close(fig)
            plt.close('all')
            mode_tag = "Radar" if forecast_hour == 0 else (f"{precip_dt_h:g}h-avg" if precip_dt_h > 1.5 else "1h-diff")
            print(f"  Generated: frame_{cur_global_idx:03d}.png (FH{forecast_hour:03d}, {mode_tag}, {valid_time_str})", flush=True)
            written_count += 1
    finally:
        pall_vars.clear()
        surf_vars.clear()
        precip_by_min.clear()
        gc.collect()


def run_manager(args):
    if args.init is not None:
        user_input = args.init.strip()
    else:
        print("GSM GPV (Rjp 0.1°) 降雪・JPCZ 2パネル解析図 (925hPa力学 + 降水/Tw/寒気) [全国] 生成ツール")
        print("GSM GPV 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新のデータを自動取得")
        print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2026122800)")
        while True:
            try:
                user_input = input(">> ").strip()
                if not user_input or (user_input.isdigit() and len(user_input) in [10, 12]):
                    break
                print("エラー: 初期時刻は 'YYYYMMDDHH' 形式（数字10桁）で入力してください。")
            except (EOFError, KeyboardInterrupt):
                print("\n操作がキャンセルされました。")
                sys.exit(0)

    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
            user_input, model_type="GSM", pattern=FILENAME_PATTERN, verify_ssl=False
        )
    except Exception as e:
        print(f"Error getting GSM Rjp L-pall URL: {e}")
        sys.exit(1)

    target_files = sorted(target_files, key=lambda f: (parse_fd_range(f)[0], f))

    # 同一初期時刻の Lsurf 一覧を取得し、終了トークンで 1 対 1 ペアリング
    surf_map: dict[str, str] = {}
    try:
        surf_rel, _surf_base, surf_files = JMAUtils.get_remote_url_info(
            base_time_str[:10], model_type="GSM", pattern=SURF_PATTERN, verify_ssl=False
        )
        if surf_rel == rel_path:
            for sf in surf_files:
                tok = parse_fd_end_token(sf)
                if tok:
                    surf_map[tok] = sf
    except Exception as e_surf_list:
        print(f"Warning: Lsurf 一覧の取得に失敗しました ({e_surf_list})。L-pall のみで続行します。")

    max_hours = args.max_hours
    if max_hours is not None and max_hours >= 0:
        target_files = [f for f in target_files if parse_fd_range(f)[0] <= max_hours]
    if args.max_files is not None and args.max_files > 0:
        target_files = target_files[:args.max_files]

    if not target_files:
        print("処理対象の GSM Rjp ファイルが見つかりませんでした。")
        sys.exit(0)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_name = os.path.splitext(os.path.basename(__file__))[0]
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", script_name)
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", script_name)
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    downloaded_files: set[str] = set()

    try:
        paired_targets: list[tuple[str, str | None]] = []
        print(f"\nGSM GPV (Rjp 0.1° L-pall + Lsurf ペア) データをダウンロード中... ({len(target_files)} 組)")
        for fname in target_files:
            pall_url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
            pall_path = JMAUtils.download_file(
                pall_url, fname, check_cfgrib=False, min_size=50000, verify_ssl=False
            )
            if not pall_path:
                continue
            pall_path_str = str(pall_path)
            downloaded_files.add(pall_path_str)

            end_tok = parse_fd_end_token(fname)
            surf_fname = surf_map.get(end_tok) if end_tok else None
            surf_path_str: str | None = None
            if surf_fname:
                surf_url = f"{BASE_ARCHIVE_URL}{rel_path}/{surf_fname}"
                try:
                    surf_path = JMAUtils.download_file(
                        surf_url, surf_fname, check_cfgrib=False, min_size=50000, verify_ssl=False
                    )
                    if surf_path:
                        surf_path_str = str(surf_path)
                        downloaded_files.add(surf_path_str)
                except Exception as e_dl:
                    print(f"Warning: {surf_fname} のダウンロードに失敗しました ({e_dl})。L-pall のみで続行します。")
            else:
                print(f"Warning: {fname} に対応する Lsurf ファイル (終了時刻 {end_tok}) が見つかりません。")

            paired_targets.append((pall_path_str, surf_path_str))

        if not paired_targets:
            print("エラー: データのダウンロードに失敗しました。")
            sys.exit(1)

        # 各 L-pall ファイルの対象ステップ数を確認（配列データは読み込まない）
        file_steps: dict[str, int] = {}
        keys_chk: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': 't'}
        for pall_path_str, _surf_path_str in paired_targets:
            try:
                with xr.open_dataset(pall_path_str, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': keys_chk,
                    'indexpath': ''
                }) as ds_chk:
                    if 'step' in ds_chk.dims:
                        if max_hours is not None and max_hours >= 0:
                            cnt = sum(
                                1 for s in ds_chk.step.values
                                if int(round(s / np.timedelta64(1, 'h'))) <= max_hours
                            )
                        else:
                            cnt = len(ds_chk.step)
                    else:
                        cnt = 1
                    file_steps[pall_path_str] = cnt
            except Exception as e:
                print(f"エラー: ステップ数の確認に失敗しました ({os.path.basename(pall_path_str)}): {e}")
                sys.exit(1)
            finally:
                gc.collect()

        global_step_idx = 0
        total_steps = sum(file_steps.values())
        if args.max_steps is not None and args.max_steps > 0:
            total_steps = min(total_steps, args.max_steps)
        print(f"\n子プロセスで画像を生成中 (全 {total_steps} ステップ)...", flush=True)

        for pall_path_str, surf_path_str in paired_targets:
            if args.max_steps is not None and args.max_steps > 0 and global_step_idx >= args.max_steps:
                break
            num_file_steps = file_steps.get(pall_path_str, 1)
            steps_to_run = num_file_steps
            if args.max_steps is not None and args.max_steps > 0:
                steps_to_run = min(steps_to_run, args.max_steps - global_step_idx)
            if steps_to_run <= 0:
                break
            try:
                surf_disp = os.path.basename(surf_path_str) if surf_path_str else "なし"
                print(
                    f"  [{global_step_idx + 1}..{global_step_idx + steps_to_run}/{total_steps}] "
                    f"{steps_to_run}/{num_file_steps} ステップ一括処理中 "
                    f"({os.path.basename(pall_path_str)} + {surf_disp})...",
                    flush=True
                )
                worker_cmd = [
                    sys.executable, __file__,
                    "--worker",
                    "--fname", pall_path_str,
                    "--start_step", "0",
                    "--num_steps", str(steps_to_run),
                    "--temp_dir", temp_dir,
                    "--global_idx", str(global_step_idx),
                    "--base_time_str", base_time_str
                ]
                if surf_path_str:
                    worker_cmd.extend(["--surf_fname", surf_path_str])
                if max_hours is not None and max_hours >= 0:
                    worker_cmd.extend(["--max_hours", str(max_hours)])
                subprocess.run(worker_cmd, check=True)
                global_step_idx += steps_to_run
            finally:
                for p_del in (pall_path_str, surf_path_str):
                    if p_del:
                        if os.path.exists(p_del):
                            try:
                                os.remove(p_del)
                            except Exception:
                                pass
                        JMAUtils.cleanup_idx(p_del)

        # 動画の作成
        png_list = sorted(glob.glob(os.path.join(temp_dir, "frame_*.png")))
        if png_list:
            output_video = os.path.join(video_dir, f"{base_time_str}_GSM_Snowfall_JPCZ.mp4")
            print(f"\n動画を生成中: {output_video}")
            JMAUtils.make_video(png_list, output_video, fps=args.fps, max_width=2560)

        if glob.glob(os.path.join(temp_dir, "*.png")):
            if args.keep_images:
                delete_confirm = 'n'
            elif args.delete_images:
                delete_confirm = 'y'
            else:
                try:
                    delete_confirm = input(f"\nステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    delete_confirm = 'n'

            if delete_confirm == 'y':
                time.sleep(1)
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("ステップ画像を削除しました。")
            else:
                print(f"ステップ画像は保持されました: {temp_dir}")

        print("完了しました。")

    finally:
        gc.collect()
        time.sleep(0.5)
        for fpath in downloaded_files:
            if fpath and os.path.exists(fpath):
                try:
                    os.remove(fpath)
                    JMAUtils.cleanup_idx(fpath)
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser(description="GSM (Rjp 0.1°) Snowfall & JPCZ 2-Panel Analysis [全国] forecast tool")
    parser.add_argument("--worker", action="store_true", help="Run file-batch rendering worker")
    parser.add_argument("--fname", type=str, help="Target L-pall GRIB2 file path")
    parser.add_argument("--surf_fname", type=str, default=None, help="Paired Lsurf GRIB2 file path")
    parser.add_argument("--start_step", type=int, default=0, help="Start step index within file")
    parser.add_argument("--num_steps", type=int, default=1, help="Number of steps to render in batch")
    parser.add_argument("--temp_dir", type=str, help="Directory to save frame images")
    parser.add_argument("--global_idx", type=int, default=0, help="Global frame index")
    parser.add_argument("--base_time_str", type=str, help="Base time string YYYYMMDDHHMMSS")
    parser.add_argument("--init", type=str, default=None, help="初期時刻 (UTC, YYYYMMDDHH / 空文字で最新取得)")
    parser.add_argument("--max-files", type=int, default=None, help="処理する最大ファイル数 (テスト用)")
    parser.add_argument("--max-steps", type=int, default=None, help="処理する最大ステップ数 (テスト用)")
    parser.add_argument("--max-hours", "--max_hours", dest="max_hours", type=int, default=None, help="最大予報時間 (例: 132)")
    parser.add_argument("--fps", type=int, default=3, help="MP4動画のフレームレート (デフォルト: 3)")
    img_group = parser.add_mutually_exclusive_group()
    img_group.add_argument("--keep-images", action="store_true", help="完了後にステップ画像を保持する")
    img_group.add_argument("--delete-images", action="store_true", help="完了後にステップ画像を削除する")

    args = parser.parse_args()

    if args.worker:
        if not args.fname or not args.temp_dir or not args.base_time_str:
            print("Error: --fname, --temp_dir, and --base_time_str are required for --worker")
            sys.exit(1)
        run_worker(
            fname=args.fname,
            surf_fname=args.surf_fname,
            start_step=args.start_step,
            num_steps=args.num_steps,
            temp_dir=args.temp_dir,
            global_idx=args.global_idx,
            base_time_str=args.base_time_str,
            max_hours=args.max_hours,
        )
    else:
        run_manager(args)


if __name__ == '__main__':
    main()
