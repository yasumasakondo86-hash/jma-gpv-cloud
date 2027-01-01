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
    import requests
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.calc import specific_humidity_from_dewpoint, dewpoint_from_relative_humidity
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

# ユーザーによる初期時刻の指定
def run_manager(init_arg=None, max_files=None, max_steps=None, keep_images=False, delete_images=False):
    if init_arg is not None:
        user_input = init_arg.strip()
        if user_input and not (user_input.isdigit() and len(user_input) in [10, 12]):
            print(f"エラー: 初期時刻 '{user_input}' の形式が正しくありません (YYYYMMDDHH または YYYYMMDDHHMM)。")
            sys.exit(1)
    else:
        print("MSM GPV (中部・関東) 可降水量・風 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新のデータを自動取得")
        print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
        try:
            user_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = ""
        print(f"入力内容: '{user_input}' を受け付けました。処理を開始します...")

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

    # 3. 動画作成の準備
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_Surface_PWAT_Wind_ChubuKanto_forecast")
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

            fname_surf = JMAUtils.get_msm_surf_filename(fname)
            url_surf = f"{BASE_ARCHIVE_URL}{rel_path}/{fname_surf}"
            local_surf = str(JMAUtils.download_file(url_surf, fname_surf, verify_ssl=False))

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
                "--global_idx", str(frame_idx)
            ]
            res = subprocess.run(worker_cmd)
            if res.returncode != 0:
                print(f"Error processing {os.path.basename(local_pall)}. Aborting.")
                sys.exit(1)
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

    # 4. 動画の作成 (JMAUtils.make_video)
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Surface_PWAT_Wind_ChubuKanto_forecast")
    os.makedirs(video_dir, exist_ok=True)
    output_video = os.path.join(video_dir, f"{base_time_str}_MSM_Surface_PWAT_Wind_ChubuKanto.mp4")

    frame_files = sorted(glob.glob(os.path.join(temp_dir, "frame_*.png")))
    if not frame_files:
        print("エラー: フレーム画像が生成されていません。")
        sys.exit(1)

    print(f"\n動画を生成中: {output_video}")
    JMAUtils.make_video(frame_files, output_video, fps=2)
    print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")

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
            delete_confirm = "n"
        if delete_confirm == 'y':
            time.sleep(1)
            shutil.rmtree(temp_dir, ignore_errors=True)
            print("ステップ画像を削除しました。")
        else:
            print(f"ステップ画像は保持されました: {temp_dir}")

    print(f"完了しました。ファイルを確認してください: {os.path.abspath(output_video)}")


def run_worker(fname, fname_surf, temp_dir, base_time_str, start_step, num_steps, global_idx):
    os.makedirs(temp_dir, exist_ok=True)
    target_levels = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300]
    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    g_acc = 9.80665

    lat_slice = slice(32.0, 39.0)
    lon_slice = slice(134.0, 143.0)

    t_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}
    r_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 'r'}
    msl_keys: dict[str, str | int] = {'typeOfLevel': 'meanSea'}
    wind_keys: dict[str, str | int] = {'typeOfLevel': 'heightAboveGround', 'level': 10}

    ds_t_all = None
    ds_r_all = None
    ds_msl_all = None
    ds_wind_all = None

    try:
        # 1. IsobaricInhPa のデータをファイル単位で一括読み込み (中部・関東周辺のみスライス)
        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': t_keys, 'indexpath': ''}) as ds_t_raw:
            total_steps = len(ds_t_raw.step) if 'step' in ds_t_raw.dims else 1
            end_step = min(start_step + max(1, num_steps), total_steps)
            s_slice = slice(start_step, end_step)
            da_t = ds_t_raw['t'].isel(step=s_slice) if 'step' in ds_t_raw.dims else ds_t_raw['t']
            ds_t_all = da_t.sel(isobaricInhPa=target_levels).sortby("latitude").sel(
                latitude=lat_slice, longitude=lon_slice
            ).load()

        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': r_keys, 'indexpath': ''}) as ds_r_raw:
            da_r = ds_r_raw['r'].isel(step=s_slice) if 'step' in ds_r_raw.dims else ds_r_raw['r']
            ds_r_all = da_r.sel(isobaricInhPa=target_levels).sortby("latitude").sel(
                latitude=lat_slice, longitude=lon_slice
            ).load()

        # 2. Lsurf (meanSea & 10m wind) を一括読み込み
        with xr.open_dataset(fname_surf, engine="cfgrib", backend_kwargs={'filter_by_keys': msl_keys, 'indexpath': ''}) as ds_msl_raw:
            ds_msl_all = ds_msl_raw.sortby("latitude").sel(latitude=lat_slice, longitude=lon_slice).load()

        with xr.open_dataset(fname_surf, engine="cfgrib", backend_kwargs={'filter_by_keys': wind_keys, 'indexpath': ''}) as ds_wind_raw:
            ds_wind_all = ds_wind_raw.sortby("latitude").sel(latitude=lat_slice, longitude=lon_slice).load()

        n_local = len(ds_t_all.step) if 'step' in ds_t_all.dims else 1
        p_levels = np.array(target_levels) * units.hPa

        for offset in range(n_local):
            cur_global_idx = global_idx + offset
            data_step_t = ds_t_all.isel(step=offset) if 'step' in ds_t_all.dims else ds_t_all
            data_step_r = ds_r_all.isel(step=offset) if 'step' in ds_r_all.dims else ds_r_all
            data_step_pall = xr.Dataset({'t': data_step_t, 'r': data_step_r})

            step_val = data_step_t.step.values if 'step' in data_step_t.coords else np.timedelta64(0, 'h')
            forecast_hour = int(step_val / np.timedelta64(1, 'h')) if 'step' in data_step_t.coords else 0

            data_step_msl = ds_msl_all.sel(step=step_val) if 'step' in ds_msl_all.dims else ds_msl_all
            data_step_wind = ds_wind_all.sel(step=step_val) if 'step' in ds_wind_all.dims else ds_wind_all

            lat_pall = data_step_pall['latitude']
            lon_pall = data_step_pall['longitude']
            lat_surf = data_step_msl['latitude']
            lon_surf = data_step_msl['longitude']

            # 12層の気温、相対湿度
            temp_unit = data_step_pall['t'].metpy.unit_array
            rh_unit = data_step_pall['r'].metpy.unit_array

            # 露点温度の計算
            dewpoint = dewpoint_from_relative_humidity(temp_unit, rh_unit)

            # 比湿 (q) の計算
            q = specific_humidity_from_dewpoint(p_levels[:, None, None], dewpoint)
            q_kg_kg = q.to('kg/kg').magnitude

            # 全柱水蒸気量 (可降水量, PWAT) の台形積分計算
            pwat_val = np.zeros_like(q_kg_kg[0])
            for j in range(len(target_levels) - 1):
                p_diff_pa = (target_levels[j] - target_levels[j + 1]) * 100.0
                q_avg = (q_kg_kg[j] + q_kg_kg[j + 1]) / 2.0
                pwat_val += q_avg * p_diff_pa / g_acc

            # Lsurf変数の取得
            prmsl_val = data_step_msl['prmsl'].values / 100.0
            u10_val = data_step_wind['u10'].values
            v10_val = data_step_wind['v10'].values

            # 描画開始
            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_extent([135.0, 142.0, 33.0, 38.0], crs=ccrs.PlateCarree())

            ax.add_feature(cfeature.LAND, facecolor='whitesmoke')
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='black')
            ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='black')
            prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
            ax.add_feature(prefectures, linewidth=0.3, edgecolor='gray')

            # 1. 可降水量（全柱水蒸気量）の陰影
            pwat_levels = np.arange(10, 71, 2)
            cf = ax.contourf(lon_pall, lat_pall, pwat_val, levels=pwat_levels, cmap='YlGnBu', extend='both', alpha=0.8, transform=ccrs.PlateCarree())
            cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
            cbar.set_ticks(list(range(10, 71, 10)))
            cbar.set_label('Precipitable Water (kg/m²)')

            # 2. 海面気圧 (等値線：黒実線、20hPaごとに太線)
            mslp_levs = np.arange(940, 1053, 4)
            mslp_lws = [1.4 if lev % 20 == 0 else 0.7 for lev in mslp_levs]
            cs = ax.contour(lon_surf, lat_surf, prmsl_val, levels=mslp_levs, colors='black', linewidths=mslp_lws, alpha=0.6, transform=ccrs.PlateCarree())
            JMAUtils.label_contours_with_halo(
                ax, cs, halo_width=1.8, halo_color='white',
                inline=True, fontsize=8, fmt='%d'
            )

            # 3. 地上風 矢羽根 (単位: knots)
            u_kt = (u10_val * units('m/s')).to('knots').magnitude
            v_kt = (v10_val * units('m/s')).to('knots').magnitude

            skip_lat = 5
            skip_lon = 4
            ax.barbs(lon_surf.values[::skip_lon], lat_surf.values[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                     transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black', alpha=0.7)

            # タイトルと注記
            valid_time_str = JMAUtils.format_valid_time_jst(data_step_pall.valid_time)
            plt.title(f"MSM Surface (Chubu-Kanto): MSLP, Wind & Precipitable Water\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14)

            ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                    ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')

            # フレームを保存
            frame_path = os.path.join(temp_dir, f"frame_{cur_global_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=200)
            plt.close(fig)
            plt.close('all')
            print(f"Processed: Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d}) -> frame_{cur_global_idx:03d}.png")

    except Exception as e:
        traceback.print_exc()
        print(f"\nError processing steps {start_step}..{start_step + num_steps - 1}: {e}")
        sys.exit(1)
    finally:
        del ds_t_all, ds_r_all, ds_msl_all, ds_wind_all
        gc.collect()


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
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--keep-images", action="store_true")
    parser.add_argument("--delete-images", action="store_true")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.fname, args.surf_fname, args.temp_dir, args.base_time_str, args.start_step, args.num_steps, args.global_idx)
    else:
        run_manager(
            init_arg=args.init,
            max_files=args.max_files,
            max_steps=args.max_steps,
            keep_images=args.keep_images,
            delete_images=args.delete_images
        )

if __name__ == "__main__":
    main()
