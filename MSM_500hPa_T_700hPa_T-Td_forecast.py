import os
import sys
import time
import glob

try:
    import re
    import gc
    import datetime
    import shutil
    import cv2
    from bs4 import BeautifulSoup
    import requests
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')  # GUIを使わずメモリ消費を抑える
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity
    from metpy.units import units
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    print("For Anaconda users, also run:")
    print("conda install -c conda-forge eccodes cfgrib beautifulsoup4 opencv")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

def get_grib_urls(target_time_str=None):
    """
    RISH Kyoto Universityのアーカイブから、特定の、あるいは最新の初期時刻を持つ全てのMSM GPVファイルのURLを取得する。
    target_time_str: 'YYYYMMDDHH' 形式の文字列。Noneの場合は最新を取得。
    """
    target_ts_str = ""
    if target_time_str:
        # 指定された時刻からパスを生成
        dt = datetime.datetime.strptime(target_time_str, "%Y%m%d%H")
        latest_year = dt.strftime("%Y")
        latest_month = dt.strftime("%m")
        latest_day = dt.strftime("%d")
        target_ts_str = dt.strftime("%Y%m%d%H0000")
        print(f"指定された日時 {target_time_str} のファイルを検索中...")
    else:
        print("最新のMSM GPVファイルURLを検索中...")
        
        # Step 1: 最新の年を取得
        year_url = BASE_ARCHIVE_URL
        response = requests.get(year_url, verify=False)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        years = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(r'^\d{4}/$', a.text)])
        if not years:
            raise ValueError("No years found in the archive.")
        latest_year = years[-1]
        print(f"最新の年: {latest_year}")

        # Step 2: 最新の月を取得
        month_url = f"{BASE_ARCHIVE_URL}{latest_year}/"
        response = requests.get(month_url, verify=False)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        months = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(r'^\d{2}/$', a.text)])
        if not months:
            raise ValueError(f"No months found for year {latest_year}.")
        latest_month = months[-1]
        print(f"最新の月: {latest_month}")

        # Step 3: 最新の日を取得
        day_url = f"{BASE_ARCHIVE_URL}{latest_year}/{latest_month}/"
        response = requests.get(day_url, verify=False)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        days = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(r'^\d{2}/$', a.text)])
        if not days:
            raise ValueError(f"No days found for {latest_year}/{latest_month}.")
        latest_day = days[-1]
        print(f"最新の日: {latest_day}")

    # Step 4: 最新のファイルを取得
    file_list_url = f"{BASE_ARCHIVE_URL}{latest_year}/{latest_month}/{latest_day}/"
    response = requests.get(file_list_url, verify=False)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, 'html.parser')
    
    if not target_time_str:
        latest_file_timestamp = None
        for a in soup.find_all('a'):
            match = re.match(FILENAME_PATTERN, a.text)
            if match:
                timestamp_str = match.group(1)
                file_datetime = datetime.datetime.strptime(timestamp_str, "%Y%m%d%H%M%S")
                if latest_file_timestamp is None or file_datetime > latest_file_timestamp:
                    latest_file_timestamp = file_datetime
        
        if latest_file_timestamp is None:
            raise ValueError(f"No matching GRIB2 files found for {latest_year}/{latest_month}/{latest_day}.")
        target_ts_str = latest_file_timestamp.strftime("%Y%m%d%H%M%S")

    urls = []
    for a in soup.find_all('a'):
        match = re.match(FILENAME_PATTERN, a.text)
        if match and match.group(1) == target_ts_str:
            # 初期時刻が厳密に一致するMSMファイルのみを追加
            urls.append(f"{file_list_url}{a.text}")
    
    print(f"初期時刻 {target_ts_str} のファイルを {len(urls)} 個検出しました。")
    return sorted(urls), target_ts_str

def download_file(url, save_path):
    def is_grib(path):
        if not os.path.exists(path) or os.path.getsize(path) < 100000:
            return False
        with open(path, "rb") as f:
            return f.read(4) == b"GRIB"

    # 既存のファイルが不正な場合は削除
    if os.path.exists(save_path) and not is_grib(save_path):
        print(f"Existing file '{save_path}' is invalid or too small. Removing...")
        os.remove(save_path)
        for idx in glob.glob(save_path + "*.idx"): os.remove(idx)

    if not os.path.exists(save_path):
        print(f"Downloading {url}...")
        response = requests.get(url, stream=True, verify=False)
        response.raise_for_status()
        with open(save_path, "wb") as f: 
            for chunk in response.iter_content(chunk_size=8192): 
                f.write(chunk) 
        # ダウンロード後の検証
        if not is_grib(save_path):
            os.remove(save_path)
            raise ValueError(f"Downloaded file is too small or invalid: {url}")
        print("Download complete.")
    else:
        print(f"File '{save_path}' already exists. Skipping download.")

# ユーザーによる初期時刻の指定
print("MSM GPV 初期時刻の指定 (UTC)")
print("  Enterのみ: 最新のデータを自動取得")
print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
user_input = input(">> ").strip()
input_time = user_input if user_input else None

# 指定された(または最新の)初期時刻に紐づく全てのURLを取得し、ダウンロード
try:
    latest_urls, base_time_str = get_grib_urls(input_time)
except Exception as e:
    print(f"Error getting GRIB URL: {e}")
    sys.exit(1)

target_filenames = []
for url in latest_urls:
    fname = os.path.basename(url)
    download_file(url, fname)
    target_filenames.append(fname)

# ターゲットにする気圧面 (hPa)
target_levels = [500, 700]

base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

# 3. 動画作成の準備
# ステップ画像の生成場所を指定のディレクトリに変更
script_dir = os.path.dirname(os.path.abspath(__file__))
temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_500hPa_T_700hPa_T-Td_forecast")
if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
os.makedirs(temp_dir, exist_ok=True)

frame_files = []

print(f"画像を生成中...")
global_step_idx = 0

# 2. データの読み込みと描画を逐次実行 (メモリ節約のため)
for fname in target_filenames:
    # 既存のインデックスファイルを削除して破損を防止
    for idx_file in glob.glob(fname + "*.idx"): os.remove(idx_file)
    
    try:
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={
                                   'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_levels},
                                   'indexpath': f"{fname}.idx"
                               }) as ds_file:
            
            num_file_steps = len(ds_file.step) if 'step' in ds_file.dims else 1
            for s in range(num_file_steps):
                data_step = ds_file.isel(step=s) if 'step' in ds_file.dims else ds_file
                data_step = data_step.sortby("latitude").load() # このステップだけをメモリにロード
                
                forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
                
                # 変数の取得
                t_500 = (data_step['t'].sel(isobaricInhPa=500).values * units.K).to('degC').magnitude
                u_500 = data_step['u'].sel(isobaricInhPa=500)
                v_500 = data_step['v'].sel(isobaricInhPa=500)
                t_700 = data_step['t'].sel(isobaricInhPa=700)
                rh_700 = data_step['r'].sel(isobaricInhPa=700)
                lat, lon = data_step['latitude'], data_step['longitude']

                # 湿数 (T-TD) at 700hPa の計算
                td_700 = dewpoint_from_relative_humidity(t_700.values * units.K, rh_700.values * units.percent)
                t_td_700 = (t_700.values * units.K - td_700).magnitude

                # 描画
                fig = plt.figure(figsize=(12, 10))
                ax = plt.axes(projection=ccrs.PlateCarree())
                ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
                ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
                ax.add_feature(cfeature.BORDERS, linestyle=':')

                # 気温 (500hPa) 陰影
                t_levs = np.arange(-48, 7, 3)
                cf = ax.contourf(lon, lat, t_500, levels=t_levs, cmap='turbo', extend='both', transform=ccrs.PlateCarree())
                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
                cbar.set_label('500hPa Temperature (℃)')

                # 湿数 (700hPa) 3℃境界の破線
                ax.contour(lon, lat, t_td_700, levels=[3], colors='#00CED1', linewidths=1.2, linestyles='--', transform=ccrs.PlateCarree())

                # 湿数 (700hPa) 6℃以上の実線 (6℃刻み)
                td_levs_solid = np.arange(6, 31, 6)
                cs_solid = ax.contour(lon, lat, t_td_700, levels=td_levs_solid, colors='#00CED1', linewidths=1.0, linestyles='solid', transform=ccrs.PlateCarree())
                JMAUtils.label_contours_with_halo(ax, cs_solid, halo_width=1.8, halo_color='black', inline=True, fontsize=8, fmt='%d', colors='#00CED1')

                # 湿数3℃以下の網掛け
                if np.nanmin(t_td_700) <= 3:
                    h_cf = ax.contourf(lon, lat, t_td_700, levels=[0, 3], hatches=['|||'], colors='none', transform=ccrs.PlateCarree())
                    h_cf.set_edgecolor('#00CED1')
                    h_cf.set_linewidth(0.8)

                # 風
                u_kt = (u_500.values * units('m/s')).to('knots').magnitude
                v_kt = (v_500.values * units('m/s')).to('knots').magnitude
                skip_lat = 10
                skip_lon = 8
                ax.barbs(lon.values[::skip_lon], lat.values[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                         transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black')

                valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
                plt.title(f"MSM 500hPa TEMP (℃) & 700hPa T-TD (℃)\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14)
                ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
                
                # フレームを一時保存
                frame_path = os.path.join(temp_dir, f"frame_{global_step_idx:03d}.png")
                plt.savefig(frame_path, bbox_inches='tight', dpi=200)
                frame_files.append(frame_path)
                plt.close(fig)
                
                print(f"  Processed FH{forecast_hour:02d}")
                global_step_idx += 1
                
                # メモリ解放
                del data_step
                gc.collect()

    except Exception as e:
        print(f"\nError processing {fname}: {e}")
        continue
    finally:
        # ダウンロードしたGRIB2ファイルと付随するインデックスファイルを削除
        if os.path.exists(fname): os.remove(fname)
        for idx_file in glob.glob(fname + "*.idx"): os.remove(idx_file)

# 4. 動画の作成 (OpenCV)
# 動画の保存場所を指定のディレクトリに変更
video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_500hPa_T_700hPa_T-Td_forecast")
os.makedirs(video_dir, exist_ok=True)
output_video = os.path.join(video_dir, f"{base_time_str}_MSM500hPa_T_700hPa_T-Td_forecast.mp4")
fps = 2  # 1秒間に2コマ

print(f"\n動画を生成中: {output_video}")
if frame_files:
    sample_img = cv2.imread(frame_files[0])
    height, width, _ = sample_img.shape
    video = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    for f in frame_files:
        img = cv2.imread(f)
        if img is not None:
            video.write(cv2.resize(img, (width, height)))
    video.release()

# 動画生成完了後、ステップ画像の削除要否を確認
print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
if delete_confirm == 'y':
    time.sleep(1)
    shutil.rmtree(temp_dir, ignore_errors=True)
    print("ステップ画像を削除しました。")
else:
    print(f"ステップ画像は保持されました: {temp_dir}")

# ダウンロードしたGRIB2ファイルと付随するインデックスファイルを削除
for f in target_filenames:
    if os.path.exists(f):
        os.remove(f)
    for idx_file in glob.glob(f + "*.idx"):
        os.remove(idx_file)

print(f"完了しました。ファイルを確認してください: {os.path.abspath(output_video)}")
