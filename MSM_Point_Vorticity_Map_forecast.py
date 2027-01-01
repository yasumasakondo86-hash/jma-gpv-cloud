import os
import sys
import time
import glob
import argparse
import subprocess
import gc
import re
import datetime
import shutil
import traceback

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
    import matplotlib.colors as mcolors
    import xarray as xr
    import numpy as np
    import scipy.ndimage as ndimage
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'
    matplotlib.rc('font', family='MS Gothic')

    import matplotlib.ticker as mticker
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import metpy.calc as mpcalc
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("pip install xarray cfgrib metpy matplotlib requests beautifulsoup4 opencv-python scipy cartopy")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

def run_manager(args=None):
    print("=== MSM 局地相対渦度・高度・風 2Dマップ生成ツール ===")
    init_arg = args.init if args is not None else None
    lat_arg = args.lat if args is not None else None
    lon_arg = args.lon if args is not None else None
    level_arg = args.level if args is not None else None
    max_files = args.max_files if args is not None else None
    max_steps = args.max_steps if args is not None else None
    keep_images = args.keep_images if args is not None else False
    delete_images = args.delete_images if args is not None else False

    # 1. 時刻の指定
    if init_arg is not None:
        user_input = init_arg.strip()
        if user_input and not (user_input.isdigit() and len(user_input) in [10, 12]):
            print(f"エラー: 初期時刻 '{user_input}' の形式が正しくありません。")
            sys.exit(1)
    else:
        print("MSM GPV 初期時刻の指定 (UTC) [Enter:最新 / YYYYMMDDHH]")
        while True:
            try:
                user_input = input(">> ").strip()
                if not user_input or (user_input.isdigit() and len(user_input) in [10, 12]):
                    break
                print("エラー: 形式が正しくありません。")
            except KeyboardInterrupt:
                print("\n操作がキャンセルされました。")
                sys.exit(0)

    # 2. 緯度・経度の指定
    if init_arg is not None:
        target_lat = float(lat_arg) if lat_arg is not None else 35.68
        target_lon = float(lon_arg) if lon_arg is not None else 139.77
    else:
        print("\n解析中心の緯度・経度を指定してください (表示範囲は中心から±1.5度の範囲になります)")
        try:
            lat_input = input("Latitude (20-50) [Default: 35.0] >> ").strip()
            target_lat = float(lat_input) if lat_input else 35.0
            lon_input = input("Longitude (120-150) [Default: 135.0] >> ").strip()
            target_lon = float(lon_input) if lon_input else 135.0
        except (ValueError, KeyboardInterrupt) as e:
            if isinstance(e, KeyboardInterrupt):
                print("\n操作がキャンセルされました。")
                sys.exit(0)
            target_lat, target_lon = 35.0, 135.0
            print("入力エラーのためデフォルト値を使用します。")

    downloaded_files: set[str] = set()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_name = os.path.splitext(os.path.basename(__file__))[0]
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", script_name)
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)
    try:
        try:
            rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
                user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
            )
        except Exception as e:
            print(f"Error getting URL info: {e}")
            sys.exit(1)

        target_files = sorted(target_files, key=JMAUtils.parse_fh_start)
        if max_files is not None and max_files > 0:
            target_files = target_files[:max_files]
        if not target_files:
            print("対象となる MSM GRIB2 ファイルが見つかりませんでした。")
            sys.exit(1)

        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        print(f"解析対象の初期時刻: {base_time_dt.strftime('%Y-%m-%d %H:%M UTC')}")

        # 3. 気圧面の動的取得と選択
        print("\n気圧面情報の抽出のため、最初のデータファイルをダウンロードしています...")
        first_file = target_files[0]
        first_url = f"{BASE_ARCHIVE_URL}{rel_path}/{first_file}"
        first_save_path = str(JMAUtils.download_file(first_url, first_file, verify_ssl=False))
        downloaded_files.add(first_save_path)

        available_levels = []
        t_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}
        try:
            with xr.open_dataset(first_save_path, engine="cfgrib", backend_kwargs={'filter_by_keys': t_keys, 'indexpath': ''}) as ds_temp:
                available_levels = sorted(ds_temp.isobaricInhPa.values.tolist(), reverse=True)
        except Exception as e_temp:
            print(f"警告: 気圧面の自動取得に失敗しました。デフォルト設定を使用します。 {e_temp}")
            available_levels = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100]

        if init_arg is not None:
            req_lvl = float(level_arg) if level_arg is not None else 500.0
            target_level = req_lvl if req_lvl in available_levels else min(available_levels, key=lambda x: abs(x - req_lvl))
        else:
            print("\n利用可能な気圧面一覧:")
            for idx, lvl in enumerate(available_levels, 1):
                print(f"  [{idx:2d}] {lvl:4.0f} hPa")

            while True:
                try:
                    lvl_idx_input = input(f"表示したい気圧面の番号を選択してください (1-{len(available_levels)}) [デフォルト: 500hPa] >> ").strip()
                    if not lvl_idx_input:
                        target_level = 500 if 500 in available_levels else min(available_levels, key=lambda x: abs(x - 500))
                        break
                    lvl_idx = int(lvl_idx_input)
                    if 1 <= lvl_idx <= len(available_levels):
                        target_level = available_levels[lvl_idx - 1]
                        break
                    print("エラー: 範囲外の番号です。")
                except (ValueError, KeyboardInterrupt) as e:
                    if isinstance(e, KeyboardInterrupt):
                        print("\n操作がキャンセルされました。")
                        sys.exit(0)
                    print("エラー: 正しい整数を入力してください。")

        # 3.5 初期時刻の等高度線間隔の自動調整 (1/8分割)
        print("\n初期時刻(FH00)の高度データから等高度線間隔を自動計算中...")
        gh_interval = 20.0  # デフォルト（代替）
        gh_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'level': int(target_level), 'shortName': 'gh'}
        try:
            with xr.open_dataset(first_save_path, engine="cfgrib", backend_kwargs={
                'filter_by_keys': gh_keys,
                'indexpath': ''
            }) as ds_gh:
                ds_step_gh = ds_gh.isel(step=0) if 'step' in ds_gh.dims else ds_gh
                ds_step_gh = ds_step_gh.sortby("latitude").sortby("longitude")
                lat_range_p = slice(target_lat - 1.5, target_lat + 1.5)
                lon_range_p = slice(target_lon - 1.5, target_lon + 1.5)
                gh_slice = ds_step_gh['gh'].sel(latitude=lat_range_p, longitude=lon_range_p).load()
                gh_max = float(gh_slice.max())
                gh_min = float(gh_slice.min())
                diff = gh_max - gh_min
                if diff > 0:
                    gh_interval = float(max(1, round(diff / 8.0)))
                    print(f"  初期等高度線間隔を決定しました: {int(gh_interval)} gpm (最高高度: {gh_max:.1f} gpm, 最低高度: {gh_min:.1f} gpm / 1/8分割四捨五入)")
                else:
                    print("  警告: 高度に差がないため、デフォルトの間隔 (20.0 gpm) を使用します。")
        except Exception as e_gh:
            print(f"  警告: 等高度線間隔の自動計算に失敗しました。デフォルト値 (20.0 gpm) を使用します。({e_gh})")

        # 4. 確認プロンプト
        print("\n以下の設定で処理を開始します。")
        print(f"  初期時刻: {base_time_dt.strftime('%Y-%m-%d %H:%M UTC')}")
        print(f"  解析中心: 緯度 {target_lat}°N, 経度 {target_lon}°E (範囲: {target_lat-1.5:.1f}N~{target_lat+1.5:.1f}N, {target_lon-1.5:.1f}E~{target_lon+1.5:.1f}E)")
        print(f"  解析面  : {target_level:g} hPa")

        if init_arg is None:
            try:
                confirm = input("続行するには Enter を押してください。中止する場合は 'n' を入力してください >> ").strip().lower()
                if confirm == 'n':
                    print("処理が中止されました。")
                    sys.exit(0)
            except KeyboardInterrupt:
                print("\n操作がキャンセルされました。")
                sys.exit(0)

        global_step_idx = 0
        print("\n解析および描画処理を開始します...")

        for idx_f, fname in enumerate(target_files):
            if max_steps is not None and max_steps > 0 and global_step_idx >= max_steps:
                break

            save_path = first_save_path if idx_f == 0 else None
            try:
                if save_path is None:
                    url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
                    save_path = str(JMAUtils.download_file(url, fname, verify_ssl=False))
                    downloaded_files.add(save_path)

                try:
                    with xr.open_dataset(save_path, engine="cfgrib", backend_kwargs={'filter_by_keys': t_keys, 'indexpath': ''}) as ds:
                        num_file_steps = len(ds.step) if 'step' in ds.dims else 1
                except Exception:
                    num_file_steps = 1

                steps_to_run = num_file_steps
                if max_steps is not None and max_steps > 0:
                    steps_to_run = min(steps_to_run, max_steps - global_step_idx)
                if steps_to_run <= 0:
                    break

                print(f"\n--- ファイル処理開始: {os.path.basename(save_path)} ({steps_to_run}/{num_file_steps} ステップ一括処理) ---")
                worker_cmd = [
                    sys.executable, __file__, "--worker",
                    "--fname", save_path,
                    "--start_step", "0",
                    "--num_steps", str(steps_to_run),
                    "--temp_dir", temp_dir,
                    "--global_idx", str(global_step_idx),
                    "--base_time_str", base_time_str,
                    "--lat", str(target_lat), "--lon", str(target_lon),
                    "--level", str(target_level),
                    "--gh_interval", f"{gh_interval:.6f}"
                ]
                subprocess.run(worker_cmd, check=True)
                global_step_idx += steps_to_run
            finally:
                gc.collect()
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
                    downloaded_files.discard(save_path)

        # 動画の作成
        video_root = os.path.join(os.path.dirname(script_dir), "03_MP4", script_name)
        os.makedirs(video_root, exist_ok=True)

        png_list = sorted(glob.glob(os.path.join(temp_dir, "plot_*.png")))
        if png_list:
            out_v = os.path.join(video_root, f"{base_time_str}_vort_{target_level:g}hPa_{target_lat}N_{target_lon}E.mp4")
            print(f"\n動画を生成中: {out_v}")
            JMAUtils.make_video(png_list, out_v, fps=3)

        # 一時画像の削除確認
        if glob.glob(os.path.join(temp_dir, "*.png")):
            if delete_images:
                time.sleep(1)
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("ステップ画像を削除しました。")
            elif keep_images:
                print(f"ステップ画像は保持されました: {temp_dir}")
            else:
                delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
                if delete_confirm == 'y':
                    time.sleep(1)
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    print("ステップ画像を削除しました。")
        print("すべての処理が正常に完了しました。")

    finally:
        gc.collect()
        for fpath in downloaded_files:
            if fpath and os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except Exception as e:
                    print(f"Warning: Could not delete file {fpath}: {e}")
            JMAUtils.cleanup_idx(fpath)


def run_worker(fname, start_step, num_steps, temp_dir, global_idx, base_time_str, t_lat, t_lon, target_level, gh_interval):
    JMAUtils.cleanup_idx(fname)
    os.makedirs(temp_dir, exist_ok=True)

    lat_range_vort = slice(t_lat - 2.0, t_lat + 2.0)
    lon_range_vort = slice(t_lon - 2.0, t_lon + 2.0)
    lat_range_plot = slice(t_lat - 1.5, t_lat + 1.5)
    lon_range_plot = slice(t_lon - 1.5, t_lon + 1.5)

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    ds_merged = None
    try:
        sub_vars: dict[str, xr.DataArray] = {}
        end_step = None
        for vn in ['gh', 'u', 'v']:
            keys_v: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'level': int(target_level), 'shortName': vn}
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': keys_v,
                'indexpath': ''
            }) as ds_v:
                if vn in ds_v:
                    if 'step' in ds_v.dims:
                        if end_step is None:
                            end_step = min(start_step + max(1, num_steps), len(ds_v.step))
                        da = ds_v[vn].isel(step=slice(start_step, end_step))
                    else:
                        da = ds_v[vn]
                    sub_vars[vn] = da.sortby("latitude").sortby("longitude").sel(
                        latitude=lat_range_vort, longitude=lon_range_vort
                    ).load()

        if len(sub_vars) < 3:
            print(f"Error: Missing required variables in {fname} for level {target_level}")
            return False

        ref_coords = sub_vars['gh'].coords
        for vn in ['u', 'v']:
            for c in ['latitude', 'longitude', 'time', 'step', 'valid_time']:
                if c in sub_vars[vn].coords and c in ref_coords:
                    sub_vars[vn] = sub_vars[vn].assign_coords({c: ref_coords[c]})

        ds_merged = xr.Dataset(sub_vars)
        n_local = len(ds_merged.step) if 'step' in ds_merged.dims else 1

        for offset in range(n_local):
            cur_global_idx = global_idx + offset
            data_sliced = ds_merged.isel(step=offset) if 'step' in ds_merged.dims else ds_merged

            # 相対渦度の計算
            lat_qty = data_sliced.latitude
            lon_qty = data_sliced.longitude
            u_qty = data_sliced['u'].metpy.unit_array
            v_qty = data_sliced['v'].metpy.unit_array

            vort_2d = JMAUtils.calculate_relative_vorticity(u_qty, v_qty, lat_qty, lon_qty)
            vort_scaled = np.nan_to_num(vort_2d.to('1/s').magnitude) * 1e5

            data_sliced = data_sliced.assign(
                vort=xr.DataArray(
                    vort_scaled,
                    coords=data_sliced['u'].coords,
                    dims=data_sliced['u'].dims
                )
            )

            plot_data = data_sliced.sel(latitude=lat_range_plot, longitude=lon_range_plot)

            fig = plt.figure(figsize=(10, 8), facecolor='white')
            ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
            ax.set_extent([t_lon - 1.5, t_lon + 1.5, t_lat - 1.5, t_lat + 1.5], crs=ccrs.PlateCarree())

            # 地図要素
            ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor='#555555', zorder=2)
            ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5, edgecolor='#555555', zorder=2)

            # 1. 渦度の陰影 (coolwarm カラーマップ, -24 ~ 24)
            vort_levels = np.arange(-24, 25, 2)
            vort_cmap = plt.get_cmap('coolwarm')
            cf = ax.contourf(plot_data.longitude, plot_data.latitude, plot_data['vort'],
                             levels=vort_levels, cmap=vort_cmap, extend='both', transform=ccrs.PlateCarree())

            # 2. 等高度線 (黒実線 + 白縁取りラベル)
            gh_min, gh_max = float(plot_data['gh'].min()), float(plot_data['gh'].max())
            start_level = (int(gh_min) // gh_interval) * gh_interval - gh_interval
            end_level = (int(gh_max) // gh_interval) * gh_interval + 2 * gh_interval
            gh_levels = np.arange(start_level, end_level, gh_interval)
            cs_gh = ax.contour(plot_data.longitude, plot_data.latitude, plot_data['gh'],
                               levels=gh_levels, colors='black', linewidths=1.2, transform=ccrs.PlateCarree(), zorder=3)
            JMAUtils.label_contours_with_halo(
                ax, cs_gh, halo_width=1.8, halo_color='white',
                inline=True, fontsize=9, fmt='%d', colors='black'
            )

            # 3. 風の矢羽根
            u_kt = (plot_data['u'].values * units('m/s')).to('knots').magnitude
            v_kt = (plot_data['v'].values * units('m/s')).to('knots').magnitude
            skip = 2
            ax.barbs(plot_data.longitude[::skip], plot_data.latitude[::skip],
                     u_kt[::skip, ::skip], v_kt[::skip, ::skip],
                     length=5, linewidth=0.6, color='darkgreen', transform=ccrs.PlateCarree(), zorder=3)

            # 4. 解析中心点
            ax.plot(t_lon, t_lat, marker='*', color='yellow', markeredgecolor='black', markersize=12, transform=ccrs.PlateCarree(), zorder=4, label='Center Location')

            # 緯度経度ラベル
            gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            gl.xlabel_style = {'size': 9}
            gl.ylabel_style = {'size': 9}

            # カラーバー
            cbar = fig.colorbar(cf, orientation='vertical', pad=0.03, aspect=30, shrink=0.85)
            cbar.set_label('Relative Vorticity ($10^{-5}$/s)', fontsize=10)
            cbar.set_ticks(list(range(-24, 25, 4)))

            # タイトル設定 (UTC + JST 併記)
            valid_time_str = JMAUtils.format_valid_time_jst(plot_data.valid_time)
            forecast_hour = int(plot_data.step.values / np.timedelta64(1, 'h')) if 'step' in plot_data.coords else 0

            ax.set_title(f"MSM {int(target_level)}hPa Geopotential Height, Wind & Relative Vorticity\nValid: {valid_time_str} (FH{forecast_hour:02d})", loc='left', fontsize=10.5)
            ax.set_title(f"Base: {formatted_base_time}", loc='right', fontsize=9, color='dimgray')

            out_path = os.path.join(temp_dir, f"plot_{cur_global_idx:03d}.png")
            plt.savefig(out_path, bbox_inches='tight', dpi=150)
            plt.close(fig)
            plt.close('all')
            print(f"  ステップ画像を生成しました: {out_path}")
        return True

    except Exception as e:
        print(f"Error in worker steps {start_step}..{start_step + num_steps - 1}: {e}")
        traceback.print_exc()
        return False
    finally:
        del ds_merged
        gc.collect()
        JMAUtils.cleanup_idx(fname)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--num_steps", type=int, default=1)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--global_idx", type=int)
    parser.add_argument("--base_time_str", type=str)
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--level", type=float, default=None)
    parser.add_argument("--gh_interval", type=float, default=20.0)
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--keep-images", action="store_true")
    parser.add_argument("--delete-images", action="store_true")
    args = parser.parse_args()

    if args.worker:
        success = run_worker(
            args.fname, args.start_step, args.num_steps, args.temp_dir, args.global_idx,
            args.base_time_str, args.lat, args.lon, args.level, args.gh_interval
        )
        sys.exit(0 if success else 1)
    else:
        run_manager(args)

if __name__ == '__main__':
    main()

