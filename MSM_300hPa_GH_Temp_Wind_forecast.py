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
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    from matplotlib.patches import Patch
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

# ユーザーによる初期時刻の指定
print("MSM 300hPa 高度・気温・風 解析 初期時刻 (UTC)")
print("  Enterのみ: 最新のデータを自動取得")
print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
user_input = input(">> ").strip()

# 指定された(または最新の)初期時刻に紐づく全てのURLを取得し、ダウンロード
try:
    rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
except Exception as e:
    print(f"Error getting GRIB URL: {e}")
    sys.exit(1)

target_filenames = []
for fname in target_files:
    url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
    save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
    target_filenames.append(str(save_path))

# ターゲットにする気圧面 (hPa)
target_level = 300

print(f"ダウンロード完了。{target_level}hPaのデータを解析中...")

# 2. データの読み込み
try:
    datasets = []
    for fname in target_filenames:
        JMAUtils.cleanup_idx(fname)
        with xr.open_dataset(fname, engine="cfgrib", 
                                 backend_kwargs={
                                     'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_level}
                                 }) as ds_p:
            datasets.append(ds_p.load())
    
    ds = xr.concat(datasets, dim="step").sortby("step")
except Exception as e:
    print(f"\nError opening file: {e}")
    sys.exit(1)

base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

# 3. 動画作成の準備
script_dir = os.path.dirname(os.path.abspath(__file__))
temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_300hPa_GH_Temp_Wind_forecast")
if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
os.makedirs(temp_dir, exist_ok=True)

frame_files = []
num_steps = len(ds.step)
print(f"全 {num_steps} ステップの画像を生成中...")

for i in range(num_steps):
    data_step = ds.isel(step=i).sortby("latitude")
    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
    
    # 変数の取得
    gh = data_step['gh']
    temp_c = (data_step['t'].values * units.K).to('degC').magnitude
    u = data_step['u']
    v = data_step['v']
    lat = data_step['latitude']
    lon = data_step['longitude']

    # 描画
    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=':')

    # 1. 気温 (300hPa) 陰影 - 400hPaより低温な範囲に設定
    t_levs = np.arange(-72, -23, 3)
    cf = ax.contourf(lon, lat, temp_c, levels=t_levs, cmap='turbo', extend='both')
    cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
    cbar.set_label('300hPa Temperature (℃)')

    # 2. 高度 (300hPa) 等値線 (120m間隔)
    z_levs = np.arange(8400, 10201, 120)
    z_lws = [1.4 if z in [8880, 9120, 9360, 9600] else 0.7 for z in z_levs]
    cs = ax.contour(lon, lat, gh, levels=z_levs, colors='black', linewidths=z_lws)
    JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='white', inline=True, fontsize=10, fmt='%d')

    # 3. 風 (矢羽根)
    u_kt = (u.values * units('m/s')).to('knots').magnitude
    v_kt = (v.values * units('m/s')).to('knots').magnitude

    # 等風速線 (20kt間隔, 破線, 白)
    wspd_kt = np.sqrt(u_kt**2 + v_kt**2)
    w_levs = np.arange(40, 241, 20)
    cs_w = ax.contour(lon, lat, wspd_kt, levels=w_levs, colors='white', linestyles='--', linewidths=1.0, alpha=0.85)
    clbls_w = ax.clabel(cs_w, inline=True, fontsize=8, fmt='%d', colors='white')
    if clbls_w:
        plt.setp(
            clbls_w,
            clip_on=True,
            path_effects=[pe.Stroke(linewidth=1.4, foreground='#111111', alpha=0.65), pe.Normal()],
        )

    # 4. 強風域のハッチング (100kt以上, 白網掛け) - 300hPaはジェットが強いため基準を調整
    if np.nanmax(wspd_kt) >= 100:
        hatch_levels = [100, 140, 1000]
        hatches = ['////', 'xxxx']
        cf_hatch = ax.contourf(lon, lat, wspd_kt, levels=hatch_levels, hatches=hatches, 
                               colors='none', transform=ccrs.PlateCarree())
        cf_hatch.set_edgecolor('white')
        cf_hatch.set_linewidth(0.6)

    # 強風域の凡例を追加
    jet_100 = Patch(facecolor='dimgray', edgecolor='white', hatch='////', label='Wind (100-140kt)')
    jet_140 = Patch(facecolor='dimgray', edgecolor='white', hatch='xxxx', label='Wind (≥140kt)')
    ax.legend(handles=[jet_100, jet_140], loc='lower right', fontsize=9, frameon=True, facecolor='white', framealpha=0.8)

    skip_lat = 10
    skip_lon = 8
    ax.barbs(lon.values[::skip_lon], lat.values[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
             transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black')

    valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
    plt.title(f"MSM {target_level}hPa Height (m), TEMP (℃) & Wind\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14)
    ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
            ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
    
    frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
    plt.savefig(frame_path, bbox_inches='tight', dpi=200)
    frame_files.append(frame_path)
    plt.close(fig)
    print(f"Processed: FH{forecast_hour:02d}")

# 4. 動画の作成
video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_300hPa_GH_Temp_Wind_forecast")
os.makedirs(video_dir, exist_ok=True)
output_video = os.path.join(video_dir, f"{base_time_str}_MSM300hPa_Height_Temp_Wind_forecast.mp4")

print(f"\n動画を生成中: {output_video}")
JMAUtils.make_video(frame_files, output_video, fps=2)
ds.close()

# 後処理
print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
if delete_confirm == 'y':
    time.sleep(1)
    shutil.rmtree(temp_dir, ignore_errors=True)
    print("ステップ画像を削除しました。")
else:
    print(f"ステップ画像は保持されました: {temp_dir}")

for f in target_filenames:
    if os.path.exists(f):
        os.remove(f)
    JMAUtils.cleanup_idx(f)

print(f"完了しました。")

if __name__ == "__main__":
    pass