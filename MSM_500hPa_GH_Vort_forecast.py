import os
import sys
import time
import glob
from typing import Any

try:
    import warnings
    import re
    import gc
    import datetime
    import shutil
    import cv2
    from bs4 import BeautifulSoup
    import requests
    import cmocean
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')  # GUIを使わずメモリ消費を抑える
    import matplotlib.pyplot as plt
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
    print("For Anaconda users, also run:")
    print("conda install -c conda-forge eccodes cfgrib beautifulsoup4 opencv cmocean")
    sys.exit(1)

# Cartopyのベクトル座標変換に関する表示上の警告を抑制
warnings.filterwarnings('ignore', message='Some vectors at source domain corners may not have been transformed correctly')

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
target_levels = [500]

# 2. データの読み込み
try:
    datasets = []
    for fname in target_filenames:
        # 既存のインデックスファイルを削除して破損を防止
        for idx_file in glob.glob(fname + "*.idx"):
            os.remove(idx_file)
        
        with xr.open_dataset(fname, engine="cfgrib", 
                                 backend_kwargs={
                                     'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_levels}
                                 }) as ds_p:
            datasets.append(ds_p.load())
    
    # 複数のファイルを時間軸(step)で結合し、ソートする
    ds = xr.concat(datasets, dim="step").sortby("step")
except Exception as e:
    print(f"\nError opening file: {e}")
    print("-" * 60)
    print("The 'cfgrib' engine requires the ecCodes binary library.")
    print("Since you are using Anaconda, please run the following command in your terminal:")
    print("conda install -c conda-forge eccodes cfgrib")
    print("-" * 60)
    sys.exit(1)

base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

# 3. 動画作成の準備
# ステップ画像の生成場所を指定のディレクトリに変更
script_dir = os.path.dirname(os.path.abspath(__file__))
temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_500hPa_GH_Vort_forecast")
if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
os.makedirs(temp_dir, exist_ok=True)

frame_files = []
num_steps = len(ds.step)
print(f"全 {num_steps} ステップの画像を生成中...")

for i in range(num_steps):
    # 特定のステップ（時刻）を選択
    # streamplotは座標の昇順を要求するため、緯度を並び替える
    data_step = ds.isel(step=i).sortby("latitude")
    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
    
    # 変数の取得
    z_500 = data_step['gh']
    lat, lon = data_step.latitude, data_step.longitude
    lat_vals, lon_vals = lat.values, lon.values

    u = data_step['u'].metpy.unit_array.astype(np.float64).to('m/s')
    v = data_step['v'].metpy.unit_array.astype(np.float64).to('m/s')

    # 1. 渦度の計算
    vort = JMAUtils.calculate_relative_vorticity(u, v, lat, lon)
    # 数値安定化のため NaN を処理し、範囲を制限
    vort_mag = np.nan_to_num(vort.to('1/s').magnitude) * 1e5
    vort_scaled = np.clip(vort_mag, -50, 50)

    # 描画
    fig = plt.figure(figsize=(12, 10))
    ax: Any = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=':')

    # 渦度 (500hPa) を陰影で表示 (正:暖色系が低気圧性)
    vort_levs = np.arange(-20, 21, 2)
    cf = ax.contourf(lon, lat, vort_scaled, levels=vort_levs, cmap=cmocean.cm.balance, extend='both', transform=ccrs.PlateCarree())
    cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
    cbar.set_label('Relative Vorticity at 500hPa (10^-5 /s)')

    # 高度 (500hPa) を等値線で表示 (60m間隔)
    z_levs = np.arange(4800, 6000, 60)
    z_lws = [1.4 if z in [5400, 5700, 5880] else 0.7 for z in z_levs]
    cs = ax.contour(lon, lat, z_500, levels=z_levs, colors='black', linewidths=z_lws)
    JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='white', inline=True, fontsize=10, fmt='%d')

    # 単位変換
    u_kt = u.to('knots').magnitude
    v_kt = v.to('knots').magnitude

    # MSMの高解像度格子に合わせて間引き (skip) を行い、見やすくします
    skip_lat = 10
    skip_lon = 8
    ax.barbs(lon_vals[::skip_lon], lat_vals[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
             transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black')

    valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
    plt.title(f"MSM 500hPa Height (m) & Vorticity (10^-5/s)\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14)
    ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
            ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
    
    # フレームを一時保存
    frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
    plt.savefig(frame_path, bbox_inches='tight', dpi=200) # DPIを上げて画質を向上
    frame_files.append(frame_path)
    fig.clf()   # フィギュアの内容をクリア
    plt.close(fig)
    gc.collect() # 明示的にゴミ捨てを行いメモリを解放
    print(f"Processed: Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})")

# 4. 動画の作成 (OpenCV)
# 動画の保存場所を指定のディレクトリに変更
video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_500hPa_GH_Vort_forecast")
os.makedirs(video_dir, exist_ok=True)
output_video = os.path.join(video_dir, f"{base_time_str}_MSM500hPa_GH_Vort_forecast.mp4")
fps = 2  # 1秒間に2コマ

print(f"\n動画を生成中: {output_video}")
sample_img = cv2.imread(frame_files[0])
if sample_img is None:
    print("エラー: フレーム画像を読み込めませんでした。")
    sys.exit(1)

height, width, _ = sample_img.shape
video = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

for f in frame_files:
    img = cv2.imread(f)
    if img is not None:
        # 各フレームのサイズを統一して確実に書き込む
        video.write(cv2.resize(img, (width, height)))

video.release()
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

# ダウンロードしたGRIB2ファイルと付随するインデックスファイルを削除
for f in target_filenames:
    if os.path.exists(f):
        os.remove(f)
    for idx_file in glob.glob(f + "*.idx"):
        os.remove(idx_file)

print(f"完了しました。ファイルを確認してください: {os.path.abspath(output_video)}")
