import os
import sys
import time
import glob

try:
    import argparse
    import re
    import gc
    import datetime
    import shutil
    import cv2
    import subprocess
    from bs4 import BeautifulSoup
    import requests
    import cmocean
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')  # GUIを使わずメモリ消費を抑える
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import metpy.calc as mpcalc
    import metpy.constants as mpconst
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python cmocean")
    sys.exit(1)

BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
# GSM GPV (Regular Lat-Lon) のファイルパターン
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)

def run_worker(fname, formatted_base_time, temp_dir, global_step_idx):
    """子プロセス: 1ファイルの計算と描画を担当"""
    target_level = 500
    JMAUtils.cleanup_idx(fname)
    
    try:
        # 解析値(FH00)と予報値でメタデータが異なることによる読み込み失敗を避けるため、変数を個別にロードしてマージします
        var_datasets = []
        for vn in ['gh', 'u', 'v']:
            try:
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_level, 'shortName': vn}
                })
                if len(ds_v.data_vars) > 0:
                    var_datasets.append(ds_v.load())
                    ds_v.close()
            except Exception:
                continue

        if not var_datasets:
            print(f"  Warning: Required variables not found in {fname}")
            return False

        ds_file = xr.merge(var_datasets, compat='override')

        try:
            num_file_steps = len(ds_file.step) if 'step' in ds_file.dims else 1
            for s in range(num_file_steps):
                data_step = ds_file.isel(step=s) if 'step' in ds_file.dims else ds_file
                # 座標の昇順を要求するため、緯度と経度を並び替える
                data_step = data_step.sortby("latitude").sortby("longitude")
                # 描画範囲に合わせてデータをクロップし、計算・メモリ負荷を軽減（境界の計算誤差を防ぐため余裕を持たせる）
                data_step = data_step.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
                
                # 解析値(FH00)などで step 座標が欠落またはスカラーである場合への対応
                if 'step' in data_step.coords:
                    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
                else:
                    forecast_hour = 0
                
                z_500 = data_step['gh']
                lat, lon = data_step.latitude, data_step.longitude
                lat_vals, lon_vals = lat.values, lon.values

                # 計算精度向上のため、この段階で明示的に float64 の unit_array を取得
                u = data_step['u'].metpy.unit_array.astype(np.float64).to('m/s')
                v = data_step['v'].metpy.unit_array.astype(np.float64).to('m/s')

                # 1. 渦度の計算
                vort = JMAUtils.calculate_relative_vorticity(u, v, lat, lon)
                # 数値安定化のため NaN を処理し、気象学的に妥当な範囲に制限
                vort_mag = np.nan_to_num(vort.to('1/s').magnitude) * 1e5
                vort_scaled = np.clip(vort_mag, -50, 50)

                fig = plt.figure(figsize=(13.5, 10))
                proj = ccrs.Stereographic(central_latitude=90, central_longitude=140, true_scale_latitude=60)
                ax = plt.axes(projection=proj)
                ax.set_extent(FXFE_EXTENT_M, crs=proj)
                
                ax.add_feature(cfeature.LAND, facecolor='whitesmoke', zorder=0)
                ax.add_feature(cfeature.COASTLINE, linewidth=1.0, zorder=3)
                ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.7, zorder=3)

                gl = ax.gridlines(
                    crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    x_inline=False,
                    y_inline=False,
                    linewidth=0.5,
                    color='gray',
                    alpha=0.45,
                    linestyle=':',
                    zorder=1.5,
                )
                gl.top_labels = False
                gl.right_labels = False
                gl.xlocator = mticker.FixedLocator(list(range(80, 181, 10)))
                gl.ylocator = mticker.FixedLocator([20, 30, 40, 50])
                gl.rotate_labels = False
                gl.xlabel_style = {'size': 8.5, 'color': '#333333'}
                gl.ylabel_style = {'size': 8.5, 'color': '#333333'}

                vort_levs = np.arange(-20, 21, 2)
                cf = ax.contourf(lon, lat, vort_scaled, levels=vort_levs, cmap=cmocean.cm.balance, extend='both', transform=ccrs.PlateCarree())
                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.8)
                cbar.set_label('Relative Vorticity (10^-5 /s)')

                z_levs = np.arange(4800, 6000, 60)
                z_lws = [1.4 if z in [5400, 5700, 5880] else 0.7 for z in z_levs]
                cs = ax.contour(lon, lat, z_500, levels=z_levs, colors='black', linewidths=z_lws, transform=ccrs.PlateCarree())
                JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='white', inline=True, fontsize=9, fmt='%d')

                # 単位変換
                u_kt = u.to('knots').magnitude
                v_kt = v.to('knots').magnitude
                ax.barbs(lon_vals, lat_vals, u_kt, v_kt,
                         transform=ccrs.PlateCarree(), regrid_shape=(32, 24), length=4.5, linewidth=0.4, color='black')

                valid_time = JMAUtils.format_valid_time_jst(data_step.valid_time)
                plt.title(f"GSM 500hPa Height (m) & Vorticity (10^-5/s)\nBase: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:03d})", fontsize=16, pad=12)
                ax.text(0.5, -0.055, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
                
                frame_path = os.path.join(temp_dir, f"frame_{global_step_idx:03d}.png")
                plt.savefig(frame_path, bbox_inches='tight', dpi=300)
                plt.close(fig)
                print(f"    -> 描画完了: FH{forecast_hour:03d} (Valid: {valid_time})")
                del data_step; gc.collect()
        finally:
            ds_file.close()

        return True
    except Exception as e:
        print(f"Worker Error for {fname}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--base_time", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--g_idx", type=int)
    args = parser.parse_args()

    if args.worker:
        success = run_worker(args.fname, args.base_time, args.temp_dir, args.g_idx)
        sys.exit(0 if success else 1)

    # 実行処理 (Manager)
    print("GSM 500hPa 高度・渦度 初期時刻の指定 (UTC)")
    print("  Enterのみ: 最新データ / YYYYMMDDHH: 指定時刻")
    user_input = input(">> ").strip()
    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="GSM", pattern=FILENAME_PATTERN, verify_ssl=False)
        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    except Exception as e:
        print(f"Error: {e}"); sys.exit(1)

    # GSMの配信完全性チェック（配信途中の場合は警告と続行確認を表示）
    target_files = JMAUtils.check_gsm_completeness(target_files, base_time_str, interactive=True)
    if not target_files:
        print("処理対象のファイルが見つかりませんでした。")
        sys.exit(0)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_500hPa_GH_Vort_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    total_files = len(target_files)
    print(f"データをダウンロードし、子プロセスで画像を生成中 (全 {total_files} ファイル)...")
    for i, fname in enumerate(target_files, 1):
        print(f"[{i:02d}/{total_files:02d}] 処理中: {fname}")
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        save_path = JMAUtils.download_file(url, fname, is_gsm=True, verify_ssl=False)

        # サブプロセスを起動してメモリを隔離
        worker_cmd = [
            sys.executable, __file__,
            "--worker",
            "--fname", str(save_path),
            "--base_time", formatted_base_time,
            "--temp_dir", temp_dir,
            "--g_idx", str(i - 1)
        ]
        try:
            subprocess.run(worker_cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[エラー] {fname} の処理に失敗しました (終了コード: {e.returncode})")

        # ダウンロードしたファイルを削除
        if os.path.exists(save_path):
            os.remove(save_path)
            JMAUtils.cleanup_idx(save_path)

    # 4. 動画の作成
    png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_500hPa_GH_Vort_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM500hPa_GH_Vort_forecast.mp4")
        print(f"\n動画を生成中: {output_video}")
        JMAUtils.make_video(png_list, output_video, fps=4)

        print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
        delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
        if delete_confirm == 'y':
            time.sleep(1)
            shutil.rmtree(temp_dir, ignore_errors=True)
            print("ステップ画像を削除しました。")

if __name__ == "__main__":
    main()