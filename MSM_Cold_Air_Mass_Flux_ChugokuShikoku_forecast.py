import os
import sys
import time
import glob
import gc
import argparse
import subprocess

# Windows環境でconda activate未実行時でもOpenCV/Cartopy/PROJ/GEOSのDLLを安全に読み込む処理
if sys.platform == 'win32':
    conda_lib_bin = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(conda_lib_bin):
        os.environ['PATH'] = conda_lib_bin + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            try:
                os.add_dll_directory(conda_lib_bin)
            except OSError:
                pass

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    import re
    import datetime
    import shutil
    import traceback
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'
    matplotlib.rc('font', family='MS Gothic')

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("pip install xarray cfgrib matplotlib cartopy requests beautifulsoup4 opencv-python")
    sys.exit(1)

# 1. データダウンロード・描画設定（中国・四国領域）
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"
MAP_EXTENT = [129.5, 136.5, 31.8, 37.2]
SLICE_MARGIN = 1.0
QUIVER_SKIP_LAT = 4
QUIVER_SKIP_LON = 3
QUIVER_SCALE = 30000
OUTPUT_DPI = 200


def parse_fh_start(fname: str) -> int:
    """MSM ファイル名から開始予報時間 (FH) を抽出する。"""
    m = re.search(r"FH(\d{2})-(\d{2})", fname)
    return int(m.group(1)) if m else 999


def _filter_surf_steps(ds_surf: xr.Dataset, target_step_mins: set[int]) -> xr.Dataset:
    """Lsurf データセットから L-pall と一致する予報ステップのみを事前抽出する。"""
    if target_step_mins and 'step' in ds_surf.dims:
        matched_idx = [
            idx for idx, s in enumerate(ds_surf.step.values)
            if int(round(s / np.timedelta64(1, 'm'))) in target_step_mins
        ]
        if matched_idx:
            return ds_surf.isel(step=matched_idx)
    return ds_surf


def _select_surf_step(ds_surf: xr.Dataset, target_step_td) -> xr.Dataset:
    """Lsurf データセットから指定ステップ（timedelta64）と一致する時刻を選択する。"""
    if 'step' not in ds_surf.dims:
        return ds_surf
    target_min = int(round(target_step_td / np.timedelta64(1, 'm')))
    for idx, s in enumerate(ds_surf.step.values):
        if int(round(s / np.timedelta64(1, 'm'))) == target_min:
            return ds_surf.isel(step=idx)
    return ds_surf.sel(step=target_step_td)


def compute_cold_air_mass_flux(p_levels, t_3d, u_3d, v_3d, sp_2d, theta_threshold=280.0):
    """
    東北大学 寒気解析ツール (isen_cam) の定式化に基づく寒気質量 (DP) および寒気質量フラックス (MF) の計算
    """
    K, NY, NX = t_3d.shape
    p_3d = p_levels[:, None, None]
    # 温位 θ = T * (1000 / p) ** (Rd / cp)
    theta_3d = t_3d * (1000.0 / p_3d) ** 0.2857

    dp_total = np.zeros((NY, NX), dtype=np.float64)
    mf_u_total = np.zeros((NY, NX), dtype=np.float64)
    mf_v_total = np.zeros((NY, NX), dtype=np.float64)
    is_active = np.ones((NY, NX), dtype=bool)

    # 地上側から上空に向かって層ごとに積算
    for k in range(K - 1):
        p_k0 = p_levels[k]
        p_k1 = p_levels[k + 1]

        p_low = np.minimum(p_k0, sp_2d)
        p_high = p_k1

        valid_layer = (p_low > p_high) & is_active
        if not np.any(valid_layer):
            continue

        frac_low = (p_k0 - p_low) / (p_k0 - p_k1)
        theta_low = theta_3d[k] + frac_low * (theta_3d[k + 1] - theta_3d[k])
        u_low = u_3d[k] + frac_low * (u_3d[k + 1] - u_3d[k])
        v_low = v_3d[k] + frac_low * (v_3d[k + 1] - v_3d[k])

        theta_high = theta_3d[k + 1]
        u_high = u_3d[k + 1]
        v_high = v_3d[k + 1]

        case_warm = (theta_low >= theta_threshold) & valid_layer
        is_active[case_warm] = False

        case_cold = (theta_high < theta_threshold) & valid_layer & (~case_warm)
        case_cross = valid_layer & (~case_warm) & (~case_cold)

        dp_c = (p_low - p_high) * case_cold
        mf_u_c = 0.5 * (u_low + u_high) * dp_c
        mf_v_c = 0.5 * (v_low + v_high) * dp_c

        dtheta = np.maximum(theta_high - theta_low, 1e-6)
        w_cross = np.clip((theta_threshold - theta_low) / dtheta, 0.0, 1.0)
        p_cross = p_low + w_cross * (p_high - p_low)
        u_cross = u_low + w_cross * (u_high - u_low)
        v_cross = v_low + w_cross * (v_high - v_low)

        dp_cross = (p_low - p_cross) * case_cross
        mf_u_cross = 0.5 * (u_low + u_cross) * dp_cross
        mf_v_cross = 0.5 * (v_low + v_cross) * dp_cross

        dp_total += (dp_c + dp_cross)
        mf_u_total += (mf_u_c + mf_u_cross)
        mf_v_total += (mf_v_c + mf_v_cross)

        is_active[case_cross] = False

    return dp_total, mf_u_total, mf_v_total


def run_worker(fname, fname_surf, temp_dir, base_time_str, start_step, num_steps, global_idx, theta_threshold=280.0):
    """子プロセスとして実行される処理：1ファイル分のステップをまとめて計算・描画"""
    os.makedirs(temp_dir, exist_ok=True)
    target_levels = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100]
    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    lat_slice = slice(MAP_EXTENT[2] - SLICE_MARGIN, MAP_EXTENT[3] + SLICE_MARGIN)
    lon_slice = slice(MAP_EXTENT[0] - SLICE_MARGIN, MAP_EXTENT[1] + SLICE_MARGIN)

    t_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}
    u_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 'u'}
    v_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 'v'}
    msl_keys: dict[str, str | int] = {'typeOfLevel': 'meanSea'}
    sp_keys: dict[str, str | int] = {'typeOfLevel': 'surface', 'shortName': 'sp'}

    ds_t_all = None
    ds_u_all = None
    ds_v_all = None
    ds_msl_all = None
    ds_sp_all = None

    try:
        # 1. IsobaricInhPa のデータをファイル単位で一括読み込み (領域周辺のみスライス)
        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': t_keys, 'indexpath': ''}) as ds_t_raw:
            total_steps = len(ds_t_raw.step) if 'step' in ds_t_raw.dims else 1
            end_step = min(start_step + max(1, num_steps), total_steps)
            s_slice = slice(start_step, end_step)
            da_t = ds_t_raw['t'].isel(step=s_slice) if 'step' in ds_t_raw.dims else ds_t_raw['t']
            ds_t_all = da_t.sel(isobaricInhPa=target_levels).sortby("latitude").sel(
                latitude=lat_slice, longitude=lon_slice
            ).sortby("isobaricInhPa", ascending=False).load()

        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': u_keys, 'indexpath': ''}) as ds_u_raw:
            da_u = ds_u_raw['u'].isel(step=s_slice) if 'step' in ds_u_raw.dims else ds_u_raw['u']
            ds_u_all = da_u.sel(isobaricInhPa=target_levels).sortby("latitude").sel(
                latitude=lat_slice, longitude=lon_slice
            ).sortby("isobaricInhPa", ascending=False).load()

        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': v_keys, 'indexpath': ''}) as ds_v_raw:
            da_v = ds_v_raw['v'].isel(step=s_slice) if 'step' in ds_v_raw.dims else ds_v_raw['v']
            ds_v_all = da_v.sel(isobaricInhPa=target_levels).sortby("latitude").sel(
                latitude=lat_slice, longitude=lon_slice
            ).sortby("isobaricInhPa", ascending=False).load()

        # L-pall の予報ステップ（分単位）を抽出し、Lsurf の不要ステップ読み込みを回避
        target_step_mins: set[int] = set()
        if 'step' in ds_t_all.dims:
            for s in ds_t_all.step.values:
                target_step_mins.add(int(round(s / np.timedelta64(1, 'm'))))
        elif 'step' in ds_t_all.coords:
            target_step_mins.add(int(round(ds_t_all.coords['step'].values / np.timedelta64(1, 'm'))))

        # 2. Lsurf から海面気圧 (prmsl) と 地上気圧 (sp) を読み込み (必要ステップ・領域周辺のみ)
        with xr.open_dataset(fname_surf, engine="cfgrib", backend_kwargs={'filter_by_keys': msl_keys, 'indexpath': ''}) as ds_msl_raw:
            ds_msl_sel = _filter_surf_steps(ds_msl_raw, target_step_mins)
            ds_msl_all = ds_msl_sel.sortby("latitude").sel(latitude=lat_slice, longitude=lon_slice).load()

        with xr.open_dataset(fname_surf, engine="cfgrib", backend_kwargs={'filter_by_keys': sp_keys, 'indexpath': ''}) as ds_sp_raw:
            ds_sp_sel = _filter_surf_steps(ds_sp_raw, target_step_mins)
            ds_sp_all = ds_sp_sel.sortby("latitude").sel(latitude=lat_slice, longitude=lon_slice).load()

        n_local = len(ds_t_all.step) if 'step' in ds_t_all.dims else 1
        p_levels_arr = np.array(target_levels, dtype=np.float64)

        for offset in range(n_local):
            cur_global_idx = global_idx + offset
            data_step_t = ds_t_all.isel(step=offset) if 'step' in ds_t_all.dims else ds_t_all
            data_step_u = ds_u_all.isel(step=offset) if 'step' in ds_u_all.dims else ds_u_all
            data_step_v = ds_v_all.isel(step=offset) if 'step' in ds_v_all.dims else ds_v_all
            data_step_pall = xr.Dataset({'t': data_step_t, 'u': data_step_u, 'v': data_step_v})

            step_val = data_step_t.step.values if 'step' in data_step_t.coords else np.timedelta64(0, 'h')
            forecast_hour = int(round(step_val / np.timedelta64(1, 'h'))) if 'step' in data_step_t.coords else 0

            data_step_msl = _select_surf_step(ds_msl_all, step_val)
            data_step_sp = _select_surf_step(ds_sp_all, step_val)

            lat_pall = data_step_pall['latitude']
            lon_pall = data_step_pall['longitude']
            lat_surf = data_step_msl['latitude']
            lon_surf = data_step_msl['longitude']

            # 地上気圧 sp を pall 格子へ内挿 (Pa -> hPa)
            sp_on_pall = data_step_sp['sp'].interp(latitude=lat_pall, longitude=lon_pall).values / 100.0

            t_vals = data_step_pall['t'].values
            u_vals = data_step_pall['u'].values
            v_vals = data_step_pall['v'].values

            # 寒気質量 DP および 寒気質量フラックス MF の計算
            dp_val, mf_u_val, mf_v_val = compute_cold_air_mass_flux(
                p_levels_arr, t_vals, u_vals, v_vals, sp_on_pall, theta_threshold=theta_threshold
            )
            mf_mag_val = np.sqrt(mf_u_val ** 2 + mf_v_val ** 2)

            # 海面更正気圧 (Pa -> hPa)
            prmsl_val = data_step_msl['prmsl'].values / 100.0

            # 描画処理 (中国・四国領域・案A シンプル表示)
            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

            # 地理情報の追加 (都道府県境界と一致するよう 10m 解像度で描画、グリッド線なし)
            ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor='whitesmoke')
            ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.6, edgecolor='black')
            ax.add_feature(cfeature.BORDERS.with_scale('10m'), linestyle=':', edgecolor='black')
            prefectures = cfeature.NaturalEarthFeature(
                category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none'
            )
            ax.add_feature(prefectures, linewidth=0.4, edgecolor='gray')

            # 1. 寒気質量フラックスの大きさ (陰影: turbo カラーマップ)
            mf_levels = np.arange(500, 5001, 250)
            cf = ax.contourf(
                lon_pall, lat_pall, mf_mag_val, levels=mf_levels,
                cmap='turbo', extend='max', alpha=0.85, transform=ccrs.PlateCarree()
            )
            cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
            cbar_ticks: list[int] = list(range(500, 5001, 500))
            cbar.set_ticks(cbar_ticks)
            cbar.set_label(f'Cold Air Mass Flux Magnitude (hPa·m/s, θ ≤ {theta_threshold:g}K)', fontsize=11)

            # 2. 寒気質量 DP (等値線: 青系破線, 50hPa間隔)
            dp_levels = np.arange(50, 1001, 50)
            cs_dp = ax.contour(
                lon_pall, lat_pall, dp_val, levels=dp_levels,
                colors='#003366', linewidths=0.9, linestyles='--', alpha=0.8, transform=ccrs.PlateCarree()
            )
            JMAUtils.label_contours_with_halo(
                ax, cs_dp, halo_width=1.8, halo_color='white',
                inline=True, fontsize=8, fmt='%d', colors='#003366'
            )

            # 3. 海面気圧 MSLP (等値線: 黒実線, 2hPa間隔, 4hPaごとに太線)
            mslp_levs = np.arange(940, 1053, 2)
            mslp_lws = [1.5 if lev % 4 == 0 else 0.7 for lev in mslp_levs]
            cs_msl = ax.contour(
                lon_surf, lat_surf, prmsl_val, levels=mslp_levs,
                colors='black', linewidths=mslp_lws, alpha=0.6, transform=ccrs.PlateCarree()
            )
            JMAUtils.label_contours_with_halo(
                ax, cs_msl, halo_width=1.8, halo_color='white',
                inline=True, fontsize=8, fmt='%d'
            )

            # 4. 寒気質量フラックス ベクトル (Quiver: ズーム版用間引き＋白縁取り＋微小ベクトル除外)
            valid_q = (dp_val > 10.0) & (mf_mag_val >= 200.0)
            mf_u_plot = np.where(valid_q, mf_u_val, np.nan)
            mf_v_plot = np.where(valid_q, mf_v_val, np.nan)
            qvr = ax.quiver(
                lon_pall.values[::QUIVER_SKIP_LON], lat_pall.values[::QUIVER_SKIP_LAT],
                mf_u_plot[::QUIVER_SKIP_LAT, ::QUIVER_SKIP_LON], mf_v_plot[::QUIVER_SKIP_LAT, ::QUIVER_SKIP_LON],
                transform=ccrs.PlateCarree(), color='black', alpha=0.92,
                scale=QUIVER_SCALE, width=0.0025, headwidth=3.5, headlength=4.5,
                zorder=6
            )
            qvr.set_path_effects([pe.Stroke(linewidth=1.5, foreground='white'), pe.Normal()])
            qk = ax.quiverkey(
                qvr, 0.85, 0.03, 2000, '2000 hPa·m/s', labelpos='E', coordinates='axes',
                fontproperties={'size': 10, 'weight': 'bold'}
            )
            qk.set_zorder(7)

            # タイトルと注記
            valid_time_str = JMAUtils.format_valid_time_jst(data_step_pall.valid_time)
            plt.title(
                f"MSM Cold Air Mass Flux (Chugoku-Shikoku: θ ≤ {theta_threshold:g}K), DP & MSLP\n"
                f"Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})",
                fontsize=14
            )
            ax.text(
                0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray'
            )

            # フレームを保存
            frame_path = os.path.join(temp_dir, f"frame_{cur_global_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=OUTPUT_DPI)
            plt.close(fig)
            plt.close('all')
            print(f"Processed: Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d}) -> frame_{cur_global_idx:03d}.png")

    except Exception as e:
        traceback.print_exc()
        print(f"\nError processing steps {start_step}..{start_step + num_steps - 1}: {e}")
        sys.exit(1)
    finally:
        del ds_t_all, ds_u_all, ds_v_all, ds_msl_all, ds_sp_all
        gc.collect()


def run_manager(init_arg=None, theta_arg=None, max_files=None, max_steps=None, keep_images=False, delete_images=False):
    print("=== MSM 寒気質量フラックス (中国・四国領域) 予測図生成ツール ===")

    if init_arg is not None:
        user_input = init_arg.strip()
        if user_input and not (user_input.isdigit() and len(user_input) in [10, 12]):
            print(f"エラー: 初期時刻 '{user_input}' の形式が正しくありません (YYYYMMDDHH または YYYYMMDDHHMM)。")
            sys.exit(1)
    else:
        print("MSM GPV 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新のデータを自動取得")
        print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
        try:
            user_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = ""
        print(f"入力内容: '{user_input}' を受け付けました。")

    if theta_arg is not None:
        theta_threshold = float(theta_arg)
    elif init_arg is not None:
        theta_threshold = 280.0
    else:
        print("\n寒気判定の閾値温位 θ_T [K] (デフォルト: 280 K)")
        print("  Enterのみ: 280 K を使用")
        try:
            theta_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            theta_input = ""

        theta_threshold = 280.0
        if theta_input:
            try:
                theta_threshold = float(theta_input)
            except ValueError:
                print("無効な数値入力のため、デフォルトの 280.0 K を使用します。")
                theta_threshold = 280.0
    print(f"閾値温位: {theta_threshold} K で処理を開始します...")

    downloaded_files: set[str] = set()

    try:
        # 指定された(または最新の)初期時刻に紐づく全てのURLを取得
        try:
            rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
                user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
            )
        except Exception as e:
            print(f"Error getting GRIB URL: {e}")
            sys.exit(1)

        target_files = sorted(target_files, key=JMAUtils.parse_fh_start)
        if max_files is not None and max_files > 0:
            target_files = target_files[:max_files]

        if not target_files:
            print("対象となる MSM GRIB2 ファイルが見つかりませんでした。")
            sys.exit(1)

        # 3. 出力フォルダ準備
        script_dir = os.path.dirname(os.path.abspath(__file__))
        script_name = os.path.splitext(os.path.basename(__file__))[0]
        temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", script_name)
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
        os.makedirs(temp_dir, exist_ok=True)

        frame_idx = 0
        chk_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}

        # 逐次ダウンロード・ファイル単位バッチ処理・逐次削除
        for fname in target_files:
            if max_steps is not None and max_steps > 0 and frame_idx >= max_steps:
                break

            local_pall = None
            local_surf = None
            try:
                url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
                local_pall = str(JMAUtils.download_file(url, fname, verify_ssl=False))
                downloaded_files.add(local_pall)

                fname_surf = JMAUtils.get_msm_surf_filename(fname)
                url_surf = f"{BASE_ARCHIVE_URL}{rel_path}/{fname_surf}"
                local_surf = str(JMAUtils.download_file(url_surf, fname_surf, check_cfgrib=False, verify_ssl=False))
                downloaded_files.add(local_surf)

                try:
                    with xr.open_dataset(local_pall, engine="cfgrib",
                                         backend_kwargs={'filter_by_keys': chk_keys, 'indexpath': ''}) as ds_chk:
                        num_file_steps = len(ds_chk.step) if 'step' in ds_chk.dims else 1
                except Exception:
                    num_file_steps = 1

                steps_to_run = num_file_steps
                if max_steps is not None and max_steps > 0:
                    steps_to_run = min(steps_to_run, max_steps - frame_idx)
                if steps_to_run <= 0:
                    break

                print(f"\n--- ファイル処理開始: {os.path.basename(local_pall)} ({steps_to_run}/{num_file_steps} ステップ一括処理) ---")
                worker_cmd = [
                    sys.executable, __file__,
                    "--worker",
                    "--fname", local_pall,
                    "--surf_fname", local_surf,
                    "--temp_dir", temp_dir,
                    "--base_time_str", base_time_str,
                    "--start_step", "0",
                    "--num_steps", str(steps_to_run),
                    "--global_idx", str(frame_idx),
                    "--theta_threshold", str(theta_threshold)
                ]

                proc = subprocess.run(worker_cmd)
                if proc.returncode != 0:
                    print(f"[警告] {os.path.basename(local_pall)} の処理でエラーが発生しました。")

                frame_idx += steps_to_run
            finally:
                gc.collect()
                for fpath in (local_pall, local_surf):
                    if fpath:
                        if os.path.exists(fpath):
                            for _ in range(3):
                                try:
                                    os.remove(fpath)
                                    break
                                except Exception:
                                    gc.collect()
                                    time.sleep(0.3)
                        JMAUtils.cleanup_idx(fpath)
                        downloaded_files.discard(fpath)

        # 4. 動画の作成 (OpenCV / JMAUtils.make_video)
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", script_name)
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_MSM_Cold_Air_Mass_Flux_ChugokuShikoku.mp4")

        png_list = sorted(glob.glob(os.path.join(temp_dir, "frame_*.png")))
        if png_list:
            print(f"\n動画を生成中: {output_video}")
            JMAUtils.make_video(png_list, output_video, fps=2)
            print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
        else:
            print("\nエラー: フレーム画像が生成されませんでした。")

        # 動画生成完了後、ステップ画像の削除要否を確認
        if png_list:
            if delete_images:
                time.sleep(1)
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("ステップ画像を削除しました。")
            elif keep_images:
                print(f"ステップ画像は保持されました: {temp_dir}")
            else:
                try:
                    delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    delete_confirm = 'n'

                if delete_confirm == 'y':
                    time.sleep(1)
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    print("ステップ画像を削除しました。")
                else:
                    print(f"ステップ画像は保持されました: {temp_dir}")

        print(f"完了しました。ファイルを確認してください: {os.path.abspath(output_video)}")

    finally:
        gc.collect()
        time.sleep(0.5)
        for fpath in downloaded_files:
            if fpath and os.path.exists(fpath):
                for _ in range(3):
                    try:
                        os.remove(fpath)
                        JMAUtils.cleanup_idx(fpath)
                        break
                    except Exception:
                        gc.collect()
                        time.sleep(0.5)
            else:
                JMAUtils.cleanup_idx(fpath)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--surf_fname", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--base_time_str", type=str)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--num_steps", type=int, default=1)
    parser.add_argument("--global_idx", type=int)
    parser.add_argument("--theta_threshold", type=float, default=280.0)
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--theta", type=float, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--keep-images", action="store_true")
    parser.add_argument("--delete-images", action="store_true")
    args = parser.parse_args()

    if args.worker:
        run_worker(
            args.fname, args.surf_fname, args.temp_dir,
            args.base_time_str, args.start_step, args.num_steps, args.global_idx,
            theta_threshold=args.theta_threshold
        )
    else:
        run_manager(
            init_arg=args.init,
            theta_arg=args.theta,
            max_files=args.max_files,
            max_steps=args.max_steps,
            keep_images=args.keep_images,
            delete_images=args.delete_images
        )


if __name__ == "__main__":
    main()
