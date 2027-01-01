import os
import sys
import time
import glob

try:
    import re
    import datetime
    import shutil
    import cv2
    from bs4 import BeautifulSoup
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
    from metpy.calc import potential_temperature
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python cmocean")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_Lsurf_FH(\d{2})-(\d{2})_grib2\.bin$"

def get_grib_urls(target_time_str=None):
    """
    RISH Kyoto Universityのアーカイブから、特定の、あるいは最新の初期時刻を持つ全てのMSM GPVファイル（Lsurf）のURLを取得する。
    target_time_str: 'YYYYMMDDHH' 形式の文字列。Noneの場合は最新を取得。
    """
    target_ts_str = ""
    if target_time_str:
        dt = datetime.datetime.strptime(target_time_str, "%Y%m%d%H")
        latest_year = dt.strftime("%Y")
        latest_month = dt.strftime("%m")
        latest_day = dt.strftime("%d")
        target_ts_str = dt.strftime("%Y%m%d%H0000")
        print(f"指定された日時 {target_time_str} のファイルを検索中...")
    else:
        print("最新のMSM LsurfファイルURLを検索中...")
        session = requests.Session()
        session.verify = False # SSL検証をオフに設定
        
        # Step 1: 最新の年を取得
        response = session.get(BASE_ARCHIVE_URL, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        years = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(r'^\d{4}/$', a.text)])
        if not years: raise ValueError("No years found in the archive.")
        latest_year = years[-1]

        # Step 2: 最新の月を取得
        response = session.get(f"{BASE_ARCHIVE_URL}{latest_year}/", timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        months = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(r'^\d{2}/$', a.text)])
        if not months: raise ValueError(f"No months found for year {latest_year}.")
        latest_month = months[-1]
        
        # Step 3: 最新の日を取得
        response = session.get(f"{BASE_ARCHIVE_URL}{latest_year}/{latest_month}/", timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        days = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(r'^\d{2}/$', a.text)])
        if not days: raise ValueError(f"No days found for {latest_year}/{latest_month}.")
        latest_day = days[-1]

    file_list_url = f"{BASE_ARCHIVE_URL}{latest_year}/{latest_month}/{latest_day}/"
    response = requests.get(file_list_url, timeout=10, verify=False)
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

    urls = [f"{file_list_url}{a.text}" for a in soup.find_all('a') if re.match(FILENAME_PATTERN, a.text) and a.text.startswith(f"Z__C_RJTD_{target_ts_str}")]
    return sorted(urls), target_ts_str

# ユーザーによる初期時刻の指定
print("MSM GPV (中部・関東) 温位・風 初期時刻の指定 (UTC)")
print("  Enterのみ: 最新のデータを自動取得")
print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
user_input = input(">> ").strip()
try:
    latest_urls, base_time_str = get_grib_urls(user_input if user_input else None)
except Exception as e:
    print(f"Error: {e}"); sys.exit(1)

base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

target_filenames = []
for url in latest_urls:
    fname = os.path.basename(url)
    JMAUtils.download_file(url, fname, verify_ssl=False)
    target_filenames.append(fname)

# 2. データの読み込み
print("データを読み込み中...")
try:
    datasets = []
    for fname in target_filenames:
        JMAUtils.cleanup_idx(fname)
            
        # 気温 (t)
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'shortName': 't'}}) as ds_t:
            ds_t_load = ds_t.load().drop_vars('heightAboveGround', errors='ignore')
            
        # 地表面気圧 (sp)
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={'filter_by_keys': {'typeOfLevel': 'surface', 'shortName': 'sp'}}) as ds_sp:
            ds_sp_load = ds_sp.load().drop_vars('surface', errors='ignore')

        # 10m風 (u10, v10)
        with xr.open_dataset(fname, engine="cfgrib", 
                               backend_kwargs={'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'level': 10}}) as ds_w:
            ds_w_load = ds_w.load().drop_vars('heightAboveGround', errors='ignore')
            
        # 読み込んだデータをマージ
        datasets.append(xr.merge([ds_t_load, ds_sp_load, ds_w_load], compat='override'))
    
    ds = xr.concat(datasets, dim="step").sortby("step")
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Read Error: {e}"); sys.exit(1)

# 3. 動画作成の準備
script_dir = os.path.dirname(os.path.abspath(__file__))
temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_Surface_Theta_Wind_ChubuKanto_forecast")
if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
os.makedirs(temp_dir, exist_ok=True)

frame_files = []
num_steps = len(ds.step)
print(f"全 {num_steps} ステップの画像を生成中...")

for i in range(num_steps):
    data_step = ds.isel(step=i)
    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
    
    # 変数の取得
    temp_k = data_step['t'].values * units.K
    sp_hpa = (data_step['sp'].values * units.Pa).to('hPa')
    
    u10 = data_step['u10']
    v10 = data_step['v10']
    
    lat, lon = data_step.latitude, data_step.longitude

    # 物理量の計算: 温位 (Theta)
    theta = potential_temperature(sp_hpa, temp_k).magnitude

    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())
    # 背景色を白に設定
    ax.set_facecolor('white')  # 海（背景）の色
    # 描画範囲を中部・関東に変更
    ax.set_extent([135.0, 142.0, 33.0, 38.0], crs=ccrs.PlateCarree())

    # 陸地・海岸線・境界線をライトモード配色に変更
    ax.add_feature(cfeature.LAND, facecolor='whitesmoke')
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='black')
    ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='black')
    # 都道府県境界を追加
    prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
    ax.add_feature(prefectures, linewidth=0.3, edgecolor='gray')

    # 1. 温位 を塗りつぶしで表示
    theta_levels = np.arange(260, 331, 2)
    cf_theta = ax.contourf(lon, lat, theta, levels=theta_levels, cmap='turbo', extend='both', alpha=0.8)

    # 等温位線の実線を表示 (2K間隔)
    cs_theta = ax.contour(lon, lat, theta, levels=theta_levels, colors='black', linewidths=0.4, alpha=0.6)
    JMAUtils.label_contours_with_halo(ax, cs_theta, halo_width=1.8, halo_color='white', levels=np.arange(260, 331, 4), inline=True, fontsize=8, fmt='%g')

    cbar = plt.colorbar(cf_theta, orientation='vertical', pad=0.02, aspect=40)
    cbar.set_label('Surface Potential Temperature (K)')

    # 2. 地上風 (10m) を矢羽根で表示
    u_kt = (u10.values * units('m/s')).to('knots').magnitude
    v_kt = (v10.values * units('m/s')).to('knots').magnitude
    skip_lat = 5
    skip_lon = 4
    ax.barbs(lon.values[::skip_lon], lat.values[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
             transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black', alpha=0.7)

    valid_time = JMAUtils.format_valid_time_jst(data_step.valid_time)
    plt.title(f"MSM Surface (Chubu-Kanto): Theta (K), 10m Wind\nBase: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:02d})", fontsize=14)
    ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
            ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
    
    frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
    plt.savefig(frame_path, bbox_inches='tight', dpi=600)
    frame_files.append(frame_path)
    plt.close(fig)
    print(f"Processed: Base: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:02d})", end='\r')

# 4. 動画の作成
video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Surface_Theta_Wind_ChubuKanto_forecast")
os.makedirs(video_dir, exist_ok=True)
output_video = os.path.join(video_dir, f"{base_time_str}_MSM_Surface_Theta_Wind_ChubuKanto.mp4")
print(f"\n動画を生成中: {output_video}")

JMAUtils.make_video(frame_files, output_video, fps=3)
ds.close()

# 動画生成完了後、ステップ画像の削除要否を確認
print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
if delete_confirm == 'y':
    time.sleep(1)
    shutil.rmtree(temp_dir, ignore_errors=True)
    print("ステップ画像を削除しました。")
else:
    print(f"ステップ画像は保持されました: {temp_dir}")

for f in target_filenames:
    if os.path.exists(f): os.remove(f)
    JMAUtils.cleanup_idx(f)
print(f"完了しました。")