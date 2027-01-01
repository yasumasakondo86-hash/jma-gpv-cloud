import os
import sys
import time
import glob
import gc
import argparse
import subprocess

try:
    import re
    import datetime
    import shutil
    import cv2
    import requests
    import cmocean
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.units import units
    from metpy.calc import mixing_ratio_from_relative_humidity
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python cmocean")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_Lsurf_FH(\d{2})-(\d{2})_grib2\.bin$"

def run_worker(fname, temp_dir, base_time_str, frame_idx_start):
    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    frame_idx = frame_idx_start
    steps_processed = 0

    print(f"\n--- 読み込み・解析処理開始: {fname} ---")
    
    # インデックスのクリア
    JMAUtils.cleanup_idx(fname)
    
    try:
        print("  GRIB2ファイルの読み込み準備中...")
        
        # 気温 (t) - メモリ内インデックスを使用
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'shortName': 't'}, 'indexpath': ''}) as ds_t:
            ds_t_load = ds_t.load().drop_vars('heightAboveGround', errors='ignore')
            
        # 相対湿度 (r) - メモリ内インデックスを使用
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'shortName': 'r'}, 'indexpath': ''}) as ds_r:
            ds_r_load = ds_r.load().drop_vars('heightAboveGround', errors='ignore')

        # 地表面気圧 (sp) - メモリ内インデックスを使用
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={'filter_by_keys': {'typeOfLevel': 'surface', 'shortName': 'sp'}, 'indexpath': ''}) as ds_sp:
            ds_sp_load = ds_sp.load().drop_vars('surface', errors='ignore')

        # 10m風 (u10, v10) - メモリ内インデックスを使用
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'level': 10}, 'indexpath': ''}) as ds_w:
            ds_w_load = ds_w.load().drop_vars('heightAboveGround', errors='ignore')
            
        # 読み込んだデータをマージ
        ds_file = xr.merge([ds_t_load, ds_r_load, ds_sp_load, ds_w_load], compat='override')

        # ソートしてステップ数を取得
        steps = sorted(ds_file.step.values)
        print(f"  {len(steps)} ステップの画像を生成中...")

        for step_val in steps:
            # 各時間ステップを選択
            data_step = ds_file.sel(step=step_val).sortby("latitude")
            forecast_hour = int(step_val / np.timedelta64(1, 'h'))
            
            # 変数の取得
            temp_k = data_step['t'].values * units.K
            rh_pct = data_step['r'].values * units.percent
            sp_hpa = (data_step['sp'].values * units.Pa).to('hPa')
            
            u10 = data_step['u10']
            v10 = data_step['v10']
            
            lat, lon = data_step.latitude, data_step.longitude

            # 物理量の計算: 水蒸気混合比 (Water Vapor Mixing Ratio)
            mix_ratio = mixing_ratio_from_relative_humidity(sp_hpa, temp_k, rh_pct)
            mix_ratio_gkg = mix_ratio.to('g/kg').magnitude

            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_facecolor('white')  # 海（背景）の色
            ax.set_extent([135.0, 142.0, 33.0, 38.0], crs=ccrs.PlateCarree())

            # 陸地・海岸線・境界線をライトモード配色に変更
            ax.add_feature(cfeature.LAND, facecolor='whitesmoke')
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='black')
            ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='black')
            
            # 都道府県境界を追加
            prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
            ax.add_feature(prefectures, linewidth=0.3, edgecolor='gray')

            # 1. 水蒸気混合比 を塗りつぶしで表示
            mix_ratio_levels = np.arange(0, 25, 2)
            cf_mr = ax.contourf(lon, lat, mix_ratio_gkg, levels=mix_ratio_levels, cmap='turbo', extend='max', alpha=0.8)

            # 等値線の実線を表示 (2g/kg間隔)
            cs_mr = ax.contour(lon, lat, mix_ratio_gkg, levels=mix_ratio_levels, colors='black', linewidths=0.4, alpha=0.6)
            JMAUtils.label_contours_with_halo(ax, cs_mr, halo_width=1.8, halo_color='white', inline=True, fontsize=8, fmt='%g')

            cbar = plt.colorbar(cf_mr, orientation='vertical', pad=0.02, aspect=40)
            cbar.set_label('Surface Water Vapor Mixing Ratio (g/kg)')

            # 2. 地上風 (10m) を矢羽根で表示
            u_kt = (u10.values * units('m/s')).to('knots').magnitude
            v_kt = (v10.values * units('m/s')).to('knots').magnitude
            skip_lat = 5
            skip_lon = 4
            ax.barbs(lon.values[::skip_lon], lat.values[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                     transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black', alpha=0.7)

            valid_time = JMAUtils.format_valid_time_jst(data_step.valid_time)
            plt.title(f"MSM Surface (Chubu-Kanto): Water Vapor Mixing Ratio (g/kg), 10m Wind\nBase: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:02d})", fontsize=14)
            ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                    ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
            
            frame_path = os.path.join(temp_dir, f"frame_{frame_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=600)
            plt.close(fig)
            print(f"Processed: Base: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:02d})")
            frame_idx += 1
            steps_processed += 1

        # クローズと解放
        ds_file.close()
        del ds_file
        xr.backends.file_manager.FILE_CACHE.clear()
        gc.collect()

        with open(os.path.join(temp_dir, "step_count.txt"), "w") as f_step:
            f_step.write(str(steps_processed))

        print(f"--- 読み込み・解析・描画完了: {fname} ---")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nError processing file: {e}")
        sys.exit(1)
def run_manager():
    print("MSM GPV 水蒸気混合比・風 (中部・関東) 初期時刻の指定 (UTC)")
    print("  Enterのみ: 最新のデータを自動取得")
    print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
    try:
        user_input = input(">> ").strip()
    except (EOFError, KeyboardInterrupt):
        user_input = ""
    print(f"入力内容: '{user_input}' を受け付けました。処理を開始します...")

    # 指定された(または最新の)初期時刻に紐づく全てのURLを取得し、ダウンロード
    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
    except Exception as e:
        print(f"Error getting GRIB URL: {e}")
        sys.exit(1)

    target_filenames = []
    for fname in target_files:
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        # Lsurfファイルをダウンロード (GRIB & 7777マーカーのバイナリ整合性を自動検証)
        save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
        target_filenames.append(str(save_path))

    print("ダウンロード完了。データの解析中...")

    # 3. 動画作成の準備
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_Surface_MixRatio_Wind_ChubuKanto_forecast")
    if os.path.exists(temp_dir): 
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    frame_idx = 0
    # サブプロセスを起動して各ファイルを処理
    for fname in target_filenames:
        worker_cmd = [
            sys.executable, __file__,
            "--worker",
            "--fname", fname,
            "--temp_dir", temp_dir,
            "--base_time_str", base_time_str,
            "--frame_idx_start", str(frame_idx)
        ]
        res = subprocess.run(worker_cmd)
        if res.returncode != 0:
            print(f"Error processing {fname}. Aborting.")
            sys.exit(1)
        
        # ワーカーから返される処理済みステップ数をカウントするために一時ファイルを読み取る
        try:
            with open(os.path.join(temp_dir, "step_count.txt"), "r") as f:
                steps_processed = int(f.read().strip())
            frame_idx += steps_processed
        except Exception:
            pass

    # 4. 動画の作成 (OpenCV)
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Surface_MixRatio_Wind_ChubuKanto_forecast")
    os.makedirs(video_dir, exist_ok=True)
    output_video = os.path.join(video_dir, f"{base_time_str}_MSM_Surface_MixRatio_Wind_ChubuKanto.mp4")
    
    frame_files = sorted(glob.glob(os.path.join(temp_dir, "frame_*.png")))
    if not frame_files:
        print("エラー: フレーム画像が生成されていません。")
        sys.exit(1)

    print(f"\n動画を生成中: {output_video}")
    JMAUtils.make_video(frame_files, output_video, fps=3)

    print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
    try:
        delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        delete_confirm = "n"
    if delete_confirm == 'y':
        time.sleep(1)
        shutil.rmtree(temp_dir, ignore_errors=True)
        print("ステップ画像を削除しました。")
    else:
        # cleanup temporary step count
        step_count_file = os.path.join(temp_dir, "step_count.txt")
        if os.path.exists(step_count_file):
            os.remove(step_count_file)
        print(f"ステップ画像は保持されました: {temp_dir}")

    # ダウンロードしたGRIB2ファイルおよびインデックスファイルのクリーンアップ
    for f in target_filenames:
        if os.path.exists(f):
            os.remove(f)
        for idx_file in glob.glob(f + "*.idx"):
            os.remove(idx_file)

    print(f"完了しました。ファイルを確認してください: {os.path.abspath(output_video)}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--base_time_str", type=str)
    parser.add_argument("--frame_idx_start", type=int)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.fname, args.temp_dir, args.base_time_str, args.frame_idx_start)
    else:
        run_manager()

if __name__ == "__main__":
    main()

