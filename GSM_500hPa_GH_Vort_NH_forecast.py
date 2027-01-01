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
    import cmocean
    import xarray as xr
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.path as mpath
    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import metpy.constants as mpconst
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python scipy cmocean")
    sys.exit(1)

warnings.filterwarnings('ignore', message='Some vectors at source domain corners may not have been transformed correctly')

# 1. データダウンロード・描画設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"

TARGET_LEVEL = 500
CENTRAL_LONGITUDE = 140.0
POLAR_GRID_SIZE = 361
BARB_GRID_SIZE = 28
MS_TO_KT = 1.9438444924406
DEFAULT_VIDEO_FPS = 4


def rotate_vectors_to_polar_plane(lons_deg, u_arr, v_arr, central_longitude=CENTRAL_LONGITUDE):
    """緯度経度座標の風成分 (u, v) を北極ポーラーステレオ平面の (x, y) 成分へ回転変換する。"""
    d_lon = np.deg2rad(lons_deg - central_longitude)
    ux = u_arr * np.cos(d_lon) - v_arr * np.sin(d_lon)
    uy = u_arr * np.sin(d_lon) + v_arr * np.cos(d_lon)
    return ux, uy


def compute_nh_vorticity_with_polar_cap(u_qty, v_qty, lat_da, lon_da) -> np.ndarray:
    """
    全球周期境界対応で相対渦度 (10^-5 /s) を計算し、
    88°N 以北をストークスの定理に基づく極帽平均値へ滑らかに補完する（案 1）。
    """
    vort_q = JMAUtils.calculate_relative_vorticity(u_qty, v_qty, lat_da, lon_da)
    vort_scaled = np.nan_to_num(vort_q.to('1/s').magnitude.astype(np.float64)) * 1e5

    lat_vals = np.asarray(lat_da.values, dtype=np.float64)
    le_88_indices = np.where(lat_vals <= 88.0)[0]
    if le_88_indices.size > 0:
        idx_ref = int(le_88_indices[-1])
        phi_0 = float(np.deg2rad(lat_vals[idx_ref]))
        u_ms = np.nan_to_num(u_qty.to('m/s').magnitude.astype(np.float64))
        u_bar = float(np.nanmean(u_ms[idx_ref, :]))
        earth_r = float(mpconst.earth_avg_radius.magnitude)
        denom = earth_r * max(1.0 - np.sin(phi_0), 1e-12)
        zeta_pole_scaled = (u_bar * np.cos(phi_0) / denom) * 1e5

        lat_ref = float(lat_vals[idx_ref])
        span = max(90.0 - lat_ref, 1e-6)
        for i in range(vort_scaled.shape[0]):
            if lat_vals[i] > lat_ref:
                w = float(np.clip((lat_vals[i] - lat_ref) / span, 0.0, 1.0))
                vort_scaled[i, :] = (1.0 - w) * vort_scaled[idx_ref, :] + w * zeta_pole_scaled

    return np.clip(vort_scaled, -50.0, 50.0)


def add_cyclic_column(arr_2d: np.ndarray, lon_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """経度 0°/360° の継ぎ目を解消するため先頭列を末尾 (+360°) へ複製する。"""
    arr_cyc = np.concatenate([arr_2d, arr_2d[:, :1]], axis=1)
    lon_cyc = np.concatenate([lon_vals, np.array([lon_vals[0] + 360.0], dtype=np.float64)])
    return arr_cyc, lon_cyc


def interpolate_reg_to_polar(
    lat_vals: np.ndarray,
    lon_cyc: np.ndarray,
    arr_2d_cyc: np.ndarray,
    query_pts: np.ndarray,
    out_shape: tuple[int, int],
) -> np.ndarray:
    """規則緯経度格子上の2次元配列を北極ポーラーステレオ正方格子へ線形補間する。"""
    interp = RegularGridInterpolator(
        (lat_vals, lon_cyc),
        arr_2d_cyc,
        method='linear',
        bounds_error=False,
        fill_value=np.nan,
    )
    return interp(query_pts).reshape(out_shape)


def plot_gsm_500hpa_vort_nh(
    proj, r_20, grid_xy, z_2d, vort_2d,
    b_xy, u_x_b, u_y_b,
    formatted_base_time, valid_time_str, forecast_hour, frame_path
):
    """北極中心の円形ポーラーステレオ投影 (x, y) 平面上で 500hPa 高度・相対渦度・風を直接描画する（案 A: ハッチングなし）。"""
    b_x_2d, b_y_2d = np.meshgrid(b_xy, b_xy)
    in_circle = np.hypot(b_x_2d, b_y_2d) <= (r_20 * 0.98)
    u_x_plot = np.where(in_circle, u_x_b, np.nan)
    u_y_plot = np.where(in_circle, u_y_b, np.nan)

    # 描画処理 (北極中心の円形ポーラーステレオ投影, 東経140度を真下)
    fig = plt.figure(figsize=(12, 11))
    ax = plt.axes(projection=proj)
    ax.set_extent([-r_20, r_20, -r_20, r_20], crs=proj)

    theta_circle = np.linspace(0, 2 * np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta_circle), np.cos(theta_circle)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    ax.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor='#222222', zorder=3)
    ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5, edgecolor='#444444', alpha=0.7, zorder=3)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        x_inline=False,
        y_inline=False,
        linewidth=0.5,
        color='gray',
        alpha=0.5,
        linestyle=':',
        zorder=2,
    )
    gl.xlocator = mticker.FixedLocator(list(range(-180, 181, 30)))
    gl.ylocator = mticker.FixedLocator([20, 40, 60, 80])
    gl.rotate_labels = False
    gl.xlabel_style = {'size': 8.5, 'color': '#333333'}
    gl.ylabel_style = {'size': 8.0, 'color': '#444444'}

    # 1. 500hPa 相対渦度 (陰影: 投影平面座標で直接 contourf し極周回ポリゴン反転を防止)
    vort_levs = np.arange(-20, 21, 2)
    cf = ax.contourf(
        grid_xy, grid_xy, vort_2d, levels=vort_levs,
        cmap=cmocean.cm.balance, extend='both', zorder=1
    )
    cbar = plt.colorbar(cf, orientation='vertical', pad=0.06, aspect=40, shrink=0.78)
    cbar.set_ticks(list(range(-20, 21, 4)))
    cbar.set_label('500hPa Relative Vorticity ($10^{-5}$ /s)', fontsize=11)

    # 2. 500hPa 高度 (等値線: 60m間隔, 5100/5400/5700/5880m を太線)
    z_levs = np.arange(4620, 6001, 60)
    bold_levels = {5100, 5400, 5700, 5880}
    z_lws = [1.4 if int(z) in bold_levels else 0.7 for z in z_levs]
    cs = ax.contour(
        grid_xy, grid_xy, z_2d, levels=z_levs,
        colors='black', linewidths=z_lws, zorder=4
    )
    JMAUtils.label_contours_with_halo(
        ax, cs, halo_width=1.8, halo_color='white', halo_alpha=0.85,
        inline=True, inline_spacing=3, fontsize=8.0, fmt='%d'
    )

    # 3. 500hPa 風 (矢羽根: knots, 濃色渦度核でも視認できるよう細い白縁取り付与)
    barbs = ax.barbs(
        b_xy, b_xy, u_x_plot, u_y_plot,
        length=4.5, linewidth=0.45, color='black', zorder=6
    )
    barbs.set_path_effects([pe.Stroke(linewidth=0.85, foreground='white', alpha=0.85), pe.Normal()])

    # タイトルと注記
    plt.title(
        f"GSM 500hPa Height (m), Vorticity ($10^{{-5}}$/s) & Wind (NH 20°N-90°N)\n"
        f"Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:03d})",
        fontsize=14, pad=18
    )
    ax.text(
        0.5, -0.045,
        '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray'
    )

    plt.savefig(frame_path, bbox_inches='tight', dpi=300)
    plt.close('all')


def run_worker(fname: str, formatted_base_time: str, temp_dir: str, global_step_idx: int) -> bool:
    """子プロセス: 1ファイルの全ステップを計算・描画する。"""
    JMAUtils.cleanup_idx(fname)

    # 北極中心ポーラーステレオ投影平面の正方格子と逆投影クエリ座標を事前計算
    proj = ccrs.NorthPolarStereo(central_longitude=CENTRAL_LONGITUDE)
    r_20 = abs(proj.transform_point(CENTRAL_LONGITUDE, 20.0, ccrs.PlateCarree())[1])
    grid_xy = np.linspace(-r_20, r_20, POLAR_GRID_SIZE)
    grid_x_2d, grid_y_2d = np.meshgrid(grid_xy, grid_xy)
    b_xy = np.linspace(-r_20, r_20, BARB_GRID_SIZE)
    b_x_2d, b_y_2d = np.meshgrid(b_xy, b_xy)

    grid_ll = ccrs.PlateCarree().transform_points(proj, grid_x_2d, grid_y_2d)
    grid_lons = np.mod(grid_ll[:, :, 0], 360.0)
    grid_lats = grid_ll[:, :, 1]
    grid_query_pts = np.column_stack((grid_lats.ravel(), grid_lons.ravel()))

    barb_ll = ccrs.PlateCarree().transform_points(proj, b_x_2d, b_y_2d)
    barb_lons = np.mod(barb_ll[:, :, 0], 360.0)
    barb_lats = barb_ll[:, :, 1]
    barb_query_pts = np.column_stack((barb_lats.ravel(), barb_lons.ravel()))

    ds_file = None
    try:
        var_datasets = []
        for vn in ['gh', 'u', 'v']:
            keys_v: dict[str, str | int] = {
                'typeOfLevel': 'isobaricInhPa',
                'level': TARGET_LEVEL,
                'shortName': vn,
            }
            try:
                with xr.open_dataset(
                    fname, engine="cfgrib",
                    backend_kwargs={'filter_by_keys': keys_v, 'indexpath': ''}
                ) as ds_v:
                    if len(ds_v.data_vars) > 0:
                        var_datasets.append(ds_v.load())
            except Exception:
                continue

        if len(var_datasets) < 3:
            print(f"  Warning: Required variables (gh, u, v) not found in {fname}")
            return False

        ds_file = xr.merge(var_datasets, compat='override')
        num_file_steps = len(ds_file.step) if 'step' in ds_file.dims else 1

        for s in range(num_file_steps):
            data_step = ds_file.isel(step=s) if 'step' in ds_file.dims else ds_file
            data_step = data_step.sortby("latitude").sortby("longitude")
            # 経度を [0, 360) へ正規化（万一 -180..180 形式でも安全に周期接続できるようにする）
            norm_lons = np.mod(data_step['longitude'].values, 360.0)
            if not np.allclose(norm_lons, data_step['longitude'].values):
                data_step = data_step.assign_coords(longitude=norm_lons).sortby("longitude")

            data_step = data_step.sel(latitude=slice(10.0, 90.0)).load()

            if 'step' in data_step.coords:
                forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
            else:
                forecast_hour = 0

            lat = data_step['latitude']
            lon = data_step['longitude']
            lat_vals = np.asarray(lat.values, dtype=np.float64)
            lon_vals = np.asarray(lon.values, dtype=np.float64)

            z_vals = np.asarray(data_step['gh'].values, dtype=np.float64)
            u_qty = data_step['u'].metpy.unit_array.astype(np.float64).to('m/s')
            v_qty = data_step['v'].metpy.unit_array.astype(np.float64).to('m/s')

            # 1. 相対渦度 (10^-5 /s) + 極帽補完 (案 1)
            vort_scaled = compute_nh_vorticity_with_polar_cap(u_qty, v_qty, lat, lon)

            # 2. 風速 (m/s -> knots) を投影平面 (x, y) へ回転してから補間
            u_kt = u_qty.magnitude * MS_TO_KT
            v_kt = v_qty.magnitude * MS_TO_KT
            u_x_2d, u_y_2d = rotate_vectors_to_polar_plane(lon_vals[np.newaxis, :], u_kt, v_kt)

            # 3. 経度 0°/360° 周期列を付加し、RegularGridInterpolator で投影平面正方格子へ直接補間
            z_cyc, lon_cyc = add_cyclic_column(z_vals, lon_vals)
            vort_cyc, _ = add_cyclic_column(vort_scaled, lon_vals)
            ux_cyc, _ = add_cyclic_column(u_x_2d, lon_vals)
            uy_cyc, _ = add_cyclic_column(u_y_2d, lon_vals)

            z_polar = interpolate_reg_to_polar(lat_vals, lon_cyc, z_cyc, grid_query_pts, (POLAR_GRID_SIZE, POLAR_GRID_SIZE))
            vort_polar = interpolate_reg_to_polar(lat_vals, lon_cyc, vort_cyc, grid_query_pts, (POLAR_GRID_SIZE, POLAR_GRID_SIZE))
            ux_barb = interpolate_reg_to_polar(lat_vals, lon_cyc, ux_cyc, barb_query_pts, (BARB_GRID_SIZE, BARB_GRID_SIZE))
            uy_barb = interpolate_reg_to_polar(lat_vals, lon_cyc, uy_cyc, barb_query_pts, (BARB_GRID_SIZE, BARB_GRID_SIZE))

            valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
            frame_idx = global_step_idx + s
            frame_path = os.path.join(temp_dir, f"frame_{frame_idx:03d}.png")
            plot_gsm_500hpa_vort_nh(
                proj, r_20, grid_xy, z_polar, vort_polar,
                b_xy, ux_barb, uy_barb,
                formatted_base_time, valid_time_str, forecast_hour, frame_path
            )
            print(f"    -> 描画完了: FH{forecast_hour:03d} (Valid: {valid_time_str}) -> frame_{frame_idx:03d}.png")
            del data_step, z_vals, u_qty, v_qty, vort_scaled, u_kt, v_kt, u_x_2d, u_y_2d
            del z_cyc, vort_cyc, ux_cyc, uy_cyc, z_polar, vort_polar, ux_barb, uy_barb
            gc.collect()

        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Worker Error for {fname}: {e}")
        return False
    finally:
        if ds_file is not None:
            ds_file.close()
        JMAUtils.cleanup_idx(fname)
        gc.collect()


def parse_args():
    parser = argparse.ArgumentParser(description="GSM 500hPa Height, Relative Vorticity & Wind (NH 20N-90N) forecast tool")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--base_time", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--g_idx", type=int, default=0)
    parser.add_argument("--init", type=str, default=None, help="初期時刻 (UTC, YYYYMMDDHH / 空文字で最新取得)")
    parser.add_argument("--max-files", type=int, default=None, help="処理する最大ファイル数 (テスト用)")
    parser.add_argument("--fps", type=int, default=DEFAULT_VIDEO_FPS, help="MP4動画のフレームレート (デフォルト: 4)")
    parser.add_argument("--skip-completeness-prompt", action="store_true", help="GSM配信完全性チェックの続行確認をスキップ")
    img_group = parser.add_mutually_exclusive_group()
    img_group.add_argument("--keep-images", action="store_true", help="完了後にステップ画像を保持する")
    img_group.add_argument("--delete-images", action="store_true", help="完了後にステップ画像を削除する")
    return parser.parse_args()


def run_manager(args):
    if args.init is not None:
        user_input = args.init.strip()
        if user_input and not (user_input.isdigit() and len(user_input) in [10, 12]):
            print(f"エラー: 初期時刻 '{user_input}' の形式が正しくありません (YYYYMMDDHH または YYYYMMDDHHMM)。")
            sys.exit(1)
    else:
        print("GSM 500hPa 高度・相対渦度・風 (北半球 20°N-90°N) 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新データ / YYYYMMDDHH: 指定時刻")
        try:
            user_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n処理が中断されました。")
            sys.exit(0)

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
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_500hPa_GH_Vort_NH_forecast")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    total_files = len(target_files)
    print(f"初期時刻: {formatted_base_time}")
    print(f"データをダウンロードし、子プロセスで画像を生成中 (全 {total_files} ファイル)...")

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
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_500hPa_GH_Vort_NH_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM500hPa_GH_Vort_NH_forecast.mp4")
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
        success = run_worker(args.fname, args.base_time, args.temp_dir, args.g_idx)
        sys.exit(0 if success else 1)
    run_manager(args)


if __name__ == "__main__":
    main()
