import os
import sys
import time
import glob
import gc
import argparse
import datetime
import shutil
import subprocess
import warnings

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
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    from matplotlib.patches import FancyBboxPatch
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    sys.exit(1)

warnings.filterwarnings('ignore', message='Some vectors at source domain corners may not have been transformed correctly')

# 1. データダウンロード・描画設定 (FXFE5782 投影・領域準拠)
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
DEFAULT_THETA_THRESHOLD = 280.0
TARGET_LEVELS = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100]
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)
QUIVER_REGRID_SHAPE = (32, 24)
QUIVER_SCALE = 100000
QUIVER_KEY_VALUE = 5000
DEFAULT_VIDEO_FPS = 4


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
        p_k0 = p_levels[k]      # 層の下限気圧 (e.g. 1000 hPa)
        p_k1 = p_levels[k + 1]  # 層の上限気圧 (e.g. 925 hPa)

        # 地表面より上の部分のみを対象
        p_low = np.minimum(p_k0, sp_2d)
        p_high = p_k1

        valid_layer = (p_low > p_high) & is_active
        if not np.any(valid_layer):
            continue

        # p_low における変数の線形補間
        frac_low = (p_k0 - p_low) / (p_k0 - p_k1)
        theta_low = theta_3d[k] + frac_low * (theta_3d[k + 1] - theta_3d[k])
        u_low = u_3d[k] + frac_low * (u_3d[k + 1] - u_3d[k])
        v_low = v_3d[k] + frac_low * (v_3d[k + 1] - v_3d[k])

        theta_high = theta_3d[k + 1]
        u_high = u_3d[k + 1]
        v_high = v_3d[k + 1]

        # 1. 層全体が閾値温位以上の場合（寒気終了）
        case_warm = (theta_low >= theta_threshold) & valid_layer
        is_active[case_warm] = False

        # 2. 層全体が閾値温位未満の場合（全層寒気）
        case_cold = (theta_high < theta_threshold) & valid_layer & (~case_warm)

        # 3. 層内で閾値温位面と交差する場合
        case_cross = valid_layer & (~case_warm) & (~case_cold)

        # case_cold の積算
        dp_c = (p_low - p_high) * case_cold
        mf_u_c = 0.5 * (u_low + u_high) * dp_c
        mf_v_c = 0.5 * (v_low + v_high) * dp_c

        # case_cross の積算 (θ == θ_threshold となる気圧面 p_cross を補間)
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

        # 交差したグリッドは寒気層の上限に達したため非アクティブ化
        is_active[case_cross] = False

    return dp_total, mf_u_total, mf_v_total


def run_worker(fname: str, formatted_base_time: str, temp_dir: str, global_idx: int, theta_threshold: float = 280.0) -> bool:
    """子プロセス: 1ファイルの計算と描画を担当 (FXFE5782 投影・領域)"""
    os.makedirs(temp_dir, exist_ok=True)
    JMAUtils.cleanup_idx(fname)

    try:
        # 1. 等圧面データ (t, u, v) の読み込み
        target_levels = TARGET_LEVELS
        n_points_candidates = [259920, 65160, 260281, 10512]
        var_datasets = []
        for vn in ['t', 'u', 'v']:
            ds_loaded = None
            for n_pts in n_points_candidates + [None]:
                try:
                    keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': vn}
                    if n_pts is not None:
                        keys['numberOfPoints'] = n_pts
                    with xr.open_dataset(
                        fname, engine="cfgrib",
                        backend_kwargs={'filter_by_keys': keys, 'indexpath': ''}
                    ) as ds_v:
                        if len(ds_v.data_vars) > 0:
                            p_coord = "isobaricInhPa" if "isobaricInhPa" in ds_v.coords else "level" if "level" in ds_v.coords else None
                            if p_coord:
                                avail_levels = [lv for lv in target_levels if lv in ds_v[p_coord].values]
                                if avail_levels:
                                    ds_v_sel = ds_v[vn].sel({p_coord: avail_levels}).load()
                                    if p_coord != "isobaricInhPa":
                                        ds_v_sel = ds_v_sel.rename({p_coord: "isobaricInhPa"})
                                    ds_loaded = ds_v_sel
                                    break
                except Exception:
                    continue

            if ds_loaded is not None:
                var_datasets.append(ds_loaded)

        if len(var_datasets) < 3:
            print(f"  Warning: Required isobaric variables (t, u, v) not found in {fname}")
            return False

        ds_isobaric = xr.merge(
            [da.to_dataset(name=vn) for vn, da in zip(['t', 'u', 'v'], var_datasets)],
            compat='override',
            join='inner'
        )

        # 2. 地上気圧 (sp) および 海面更正気圧 (prmsl) の読み込み
        sp_keys: dict[str, str | int] = {'typeOfLevel': 'surface', 'shortName': 'sp'}
        msl_keys: dict[str, str | int] = {'typeOfLevel': 'meanSea'}
        try:
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': sp_keys, 'indexpath': ''}) as ds_sp_raw:
                da_sp = ds_sp_raw['sp'].load()
        except Exception:
            print(f"  Warning: Surface pressure (sp) not found in {fname}")
            return False

        try:
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': msl_keys, 'indexpath': ''}) as ds_msl_raw:
                da_msl = ds_msl_raw['prmsl'].load()
        except Exception:
            print(f"  Warning: Mean sea level pressure (prmsl) not found in {fname}")
            return False

        # 3. データの整理と領域クロップ (FXFE5782 四隅を完全に覆うよう余裕を持たせる)
        num_file_steps = len(ds_isobaric.step) if 'step' in ds_isobaric.dims else 1
        for s in range(num_file_steps):
            data_step_iso = ds_isobaric.isel(step=s) if 'step' in ds_isobaric.dims else ds_isobaric
            data_step_sp = da_sp.isel(step=s) if 'step' in da_sp.dims else da_sp
            data_step_msl = da_msl.isel(step=s) if 'step' in da_msl.dims else da_msl

            data_step_iso = data_step_iso.sortby("latitude").sortby("longitude").sortby("isobaricInhPa", ascending=False)
            data_step_sp = data_step_sp.sortby("latitude").sortby("longitude")
            data_step_msl = data_step_msl.sortby("latitude").sortby("longitude")

            for da_name in ['iso', 'sp', 'msl']:
                obj = data_step_iso if da_name == 'iso' else (data_step_sp if da_name == 'sp' else data_step_msl)
                norm_lons = np.mod(obj['longitude'].values, 360.0)
                if not np.allclose(norm_lons, obj['longitude'].values):
                    obj = obj.assign_coords(longitude=norm_lons).sortby("longitude")
                if da_name == 'iso':
                    data_step_iso = obj
                elif da_name == 'sp':
                    data_step_sp = obj
                else:
                    data_step_msl = obj

            data_step_iso = data_step_iso.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
            data_step_sp = data_step_sp.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
            data_step_msl = data_step_msl.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()

            if 'step' in data_step_iso.coords:
                forecast_hour = int(data_step_iso.step.values / np.timedelta64(1, 'h'))
            else:
                forecast_hour = 0

            lat = data_step_iso.latitude
            lon = data_step_iso.longitude
            if data_step_sp.shape != data_step_iso['t'].isel(isobaricInhPa=0).shape:
                data_step_sp = data_step_sp.interp(latitude=lat, longitude=lon, method='linear')

            lat_vals, lon_vals = lat.values, lon.values
            lon_msl, lat_msl = data_step_msl.longitude.values, data_step_msl.latitude.values

            p_levels_arr = data_step_iso['isobaricInhPa'].values.astype(np.float64)
            t_vals = data_step_iso['t'].values
            u_vals = data_step_iso['u'].values
            v_vals = data_step_iso['v'].values
            sp_vals_hpa = data_step_sp.values / 100.0
            prmsl_hpa = data_step_msl.values / 100.0

            # 寒気質量 DP および 寒気質量フラックス MF の計算
            dp_val, mf_u_val, mf_v_val = compute_cold_air_mass_flux(
                p_levels_arr, t_vals, u_vals, v_vals, sp_vals_hpa, theta_threshold=theta_threshold
            )
            mf_mag_val = np.hypot(mf_u_val, mf_v_val)

            # 微小・寒気極小域のベクトルをマスク
            valid_q = (dp_val > 10.0) & (mf_mag_val >= 200.0)
            mf_u_plot = np.where(valid_q, mf_u_val, np.nan)
            mf_v_plot = np.where(valid_q, mf_v_val, np.nan)

            # 4. 描画処理 (FXFE5782 ポーラーステレオ投影, 案 A・案 1)
            fig = plt.figure(figsize=(13.5, 10))
            proj = ccrs.Stereographic(central_latitude=90, central_longitude=140, true_scale_latitude=60)
            ax = plt.axes(projection=proj)
            ax.set_extent(FXFE_EXTENT_M, crs=proj)

            ax.add_feature(cfeature.LAND, facecolor='whitesmoke', zorder=0)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.85, edgecolor='#222222', zorder=3)
            ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.55, edgecolor='#444444', alpha=0.7, zorder=3)

            # 案 A: FXFE5782 準拠 10°間隔経緯線＋外周ラベル
            gl = ax.gridlines(
                crs=ccrs.PlateCarree(),
                draw_labels=True,
                x_inline=False,
                y_inline=False,
                linewidth=0.5,
                color='gray',
                alpha=0.45,
                linestyle=':',
                zorder=2,
            )
            gl.top_labels = False
            gl.right_labels = False
            gl.xlocator = mticker.FixedLocator(list(range(80, 181, 10)))
            gl.ylocator = mticker.FixedLocator([20, 30, 40, 50])
            gl.rotate_labels = False
            gl.xlabel_style = {'size': 8.5, 'color': '#333333'}
            gl.ylabel_style = {'size': 8.5, 'color': '#333333'}

            # 1. 寒気質量フラックスの大きさ (陰影: turbo カラーマップ)
            mf_levels = np.arange(500, 5001, 250)
            cf = ax.contourf(
                lon_vals, lat_vals, mf_mag_val, levels=mf_levels,
                cmap='turbo', extend='max', alpha=0.85, transform=ccrs.PlateCarree(), zorder=1
            )
            cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.82)
            cbar.set_ticks(list(range(500, 5001, 500)))
            cbar.set_label(f'Cold Air Mass Flux Magnitude (hPa·m/s, θ ≤ {theta_threshold:g}K)', fontsize=11)

            # 2. 寒気質量 DP (等値線: 青系破線, 100hPa間隔)
            dp_levels = np.arange(100, 1001, 100)
            cs_dp = ax.contour(
                lon_vals, lat_vals, dp_val, levels=dp_levels,
                colors='#003366', linewidths=0.9, linestyles='--', alpha=0.85, transform=ccrs.PlateCarree(), zorder=4
            )
            JMAUtils.label_contours_with_halo(
                ax, cs_dp, halo_width=1.8, halo_color='white',
                inline=True, fontsize=8.0, fmt='%d', colors='#003366'
            )

            # 3. 海面更正気圧 MSLP (ASAS 準拠 4hPa間隔, 20hPa太線, 案 1: 8hPaごとラベル)
            mslp_levs = np.arange(940, 1065, 4)
            mslp_lws = [1.4 if (int(p) - 1000) % 20 == 0 else 0.7 for p in mslp_levs]
            cs_mslp = ax.contour(
                lon_msl, lat_msl, prmsl_hpa, levels=mslp_levs,
                colors='black', linewidths=mslp_lws, alpha=0.6, transform=ccrs.PlateCarree(), zorder=4
            )
            mslp_label_levs = [int(p) for p in mslp_levs if (int(p) - 1000) % 8 == 0]
            JMAUtils.label_contours_with_halo(
                ax, cs_mslp, halo_width=1.8, halo_color='white',
                levels=mslp_label_levs, inline=True, fontsize=8.0, fmt='%d', colors='black'
            )

            # 4. 寒気質量フラックス ベクトル (Quiver: 白縁取り＋右下凡例ボックス)
            qvr = ax.quiver(
                lon_vals, lat_vals, mf_u_plot, mf_v_plot,
                regrid_shape=QUIVER_REGRID_SHAPE, transform=ccrs.PlateCarree(),
                color='black', alpha=0.92,
                scale=QUIVER_SCALE, width=0.0020, headwidth=3.5, headlength=4.3, headaxislength=3.8,
                zorder=6
            )
            qvr.set_path_effects([pe.Stroke(linewidth=1.1, foreground='white'), pe.Normal()])
            qk_box = FancyBboxPatch(
                (0.79, 0.018), 0.195, 0.048,
                boxstyle='round,pad=0.004,rounding_size=0.008',
                facecolor='white', alpha=0.88, edgecolor='gray', linewidth=0.6,
                transform=ax.transAxes, zorder=7
            )
            ax.add_patch(qk_box)
            qk = ax.quiverkey(
                qvr, 0.835, 0.042, QUIVER_KEY_VALUE, f'{QUIVER_KEY_VALUE} hPa·m/s', labelpos='E',
                coordinates='axes', fontproperties={'size': 9.5, 'weight': 'bold'}
            )
            qk.set_zorder(8)

            # タイトルと注記
            valid_time = JMAUtils.format_valid_time_jst(data_step_iso.valid_time)
            plt.title(
                f"GSM Cold Air Mass Flux (θ ≤ {theta_threshold:g}K), DP & MSLP\n"
                f"Base: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:03d})",
                fontsize=14, pad=12
            )
            ax.text(
                0.5, -0.055,
                '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray'
            )

            frame_idx = global_idx + s
            frame_path = os.path.join(temp_dir, f"frame_{frame_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=300)
            plt.close('all')
            print(f"    -> 描画完了: FH{forecast_hour:03d} (Valid: {valid_time}) -> frame_{frame_idx:03d}.png")

            del data_step_iso, data_step_sp, data_step_msl
            gc.collect()

        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nWorker Error for {fname}: {e}")
        return False
    finally:
        JMAUtils.cleanup_idx(fname)


def parse_args():
    parser = argparse.ArgumentParser(description="GSM Cold Air Mass Flux (FXFE5782) forecast tool")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--base_time", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--g_idx", type=int, default=0)
    parser.add_argument("--theta_threshold", type=float, default=DEFAULT_THETA_THRESHOLD)
    parser.add_argument("--init", type=str, default=None, help="初期時刻 (UTC, YYYYMMDDHH / 空文字で最新取得)")
    parser.add_argument("--theta", type=float, default=None, help="寒気判定の閾値温位 θ_T [K] (デフォルト: 280)")
    parser.add_argument("--max-files", type=int, default=None, help="処理する最大ファイル数 (テスト用)")
    parser.add_argument("--fps", type=int, default=DEFAULT_VIDEO_FPS, help="MP4動画のフレームレート (デフォルト: 4)")
    parser.add_argument("--skip-completeness-prompt", action="store_true", help="GSM配信完全性チェックの続行確認をスキップ")
    img_group = parser.add_mutually_exclusive_group()
    img_group.add_argument("--keep-images", action="store_true", help="完了後にステップ画像を保持する")
    img_group.add_argument("--delete-images", action="store_true", help="完了後にステップ画像を削除する")
    return parser.parse_args()


def run_manager(args):
    print("=== GSM 寒気質量フラックス (FXFE5782 領域版) 予測図生成ツール ===")
    if args.init is not None:
        user_input = args.init.strip()
        if user_input and not (user_input.isdigit() and len(user_input) in [10, 12]):
            print(f"エラー: 初期時刻 '{user_input}' の形式が正しくありません (YYYYMMDDHH または YYYYMMDDHHMM)。")
            sys.exit(1)
    else:
        print("GSM GPV 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新データ / YYYYMMDDHH: 指定時刻")
        try:
            user_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = ""

    if args.theta is not None:
        theta_threshold = float(args.theta)
    elif args.init is not None:
        theta_threshold = DEFAULT_THETA_THRESHOLD
    else:
        print("\n寒気を定義する閾値温位 θ_T [K] を入力してください (例: 275, 280, 285)")
        print("  Enterのみ: 280 K を使用")
        try:
            theta_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            theta_input = ""

        theta_threshold = DEFAULT_THETA_THRESHOLD
        if theta_input:
            try:
                theta_threshold = float(theta_input)
            except ValueError:
                print("無効な数値入力のため、デフォルトの 280.0 K を使用します。")
                theta_threshold = DEFAULT_THETA_THRESHOLD
    print(f"閾値温位: {theta_threshold} K で処理を開始します...")

    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
            user_input, model_type="GSM", pattern=FILENAME_PATTERN, verify_ssl=False
        )
        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    interactive_completeness = (not args.skip_completeness_prompt) and (args.init is None)
    target_files = JMAUtils.check_gsm_completeness(target_files, base_time_str, interactive=interactive_completeness)
    if args.max_files is not None and args.max_files > 0:
        target_files = target_files[:args.max_files]

    if not target_files:
        print("処理対象のファイルが見つかりませんでした。")
        sys.exit(0)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_Cold_Air_Mass_Flux_forecast")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    total_files = len(target_files)
    print(f"初期時刻: {formatted_base_time}")
    print(f"\nデータをダウンロードし、子プロセスで画像を生成中 (全 {total_files} ファイル)...")
    for i, fname in enumerate(target_files, 1):
        print(f"[{i:02d}/{total_files:02d}] 処理中: {fname}")
        save_path = None
        try:
            url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
            save_path = str(JMAUtils.download_file(url, fname, is_gsm=True, verify_ssl=False))

            worker_cmd = [
                sys.executable, __file__,
                "--worker",
                "--fname", save_path,
                "--base_time", formatted_base_time,
                "--temp_dir", temp_dir,
                "--g_idx", str(i - 1),
                "--theta_threshold", str(theta_threshold),
            ]
            subprocess.run(worker_cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[エラー] {fname} の処理に失敗しました (終了コード: {e.returncode})")
        except Exception as e:
            print(f"[エラー] {fname} のダウンロードまたは処理中にエラーが発生しました: {e}")
        finally:
            if save_path:
                if os.path.exists(save_path):
                    for _ in range(3):
                        try:
                            os.remove(save_path)
                            break
                        except Exception:
                            gc.collect()
                            time.sleep(0.3)
                JMAUtils.cleanup_idx(save_path)

    # 動画の作成
    png_list = sorted(glob.glob(os.path.join(temp_dir, "frame_*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_Cold_Air_Mass_Flux_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM_Cold_Air_Mass_Flux_forecast.mp4")
        print(f"\n動画を生成中: {output_video}")
        JMAUtils.make_video(png_list, output_video, fps=args.fps)
        print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")

        if args.keep_images:
            delete_confirm = 'n'
        elif args.delete_images:
            delete_confirm = 'y'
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
    else:
        print("画像が生成されなかったため、動画は作成されませんでした。")


def main():
    args = parse_args()
    if args.worker:
        success = run_worker(args.fname, args.base_time, args.temp_dir, args.g_idx, args.theta_threshold)
        sys.exit(0 if success else 1)
    run_manager(args)


if __name__ == "__main__":
    main()
