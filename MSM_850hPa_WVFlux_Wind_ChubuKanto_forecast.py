import os
import sys
import time
import glob
import gc
import datetime
import shutil

try:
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
    import metpy.calc as mpcalc
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    print("\nIf you are using Anaconda (Conda), run:")
    print("conda install -c conda-forge xarray cfgrib metpy cartopy eccodes")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

# ユーザーによる初期時刻の指定
print("MSM 850hPa 水蒸気フラックス (中部・関東) 解析 初期時刻 (UTC)")
print("  Enterのみ: 最新のデータを自動取得")
print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
try:
    user_input = input(">> ").strip()
except (KeyboardInterrupt, EOFError):
    print("\n処理を中断しました。")
    sys.exit(0)

try:
    # JMAUtilsを使用してダウンロード情報を取得
    rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
except Exception as e:
    print(f"Error getting metadata: {e}")
    sys.exit(1)

target_filenames = []
for fname in target_files:
    url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
    save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
    target_filenames.append(str(save_path))

# ターゲットにする気圧面 (hPa)
target_level = 850

# 2. データの読み込み
print(f"ダウンロード完了。{target_level}hPaのデータを読み込み中...")
try:
    datasets = []
    for fname in target_filenames:
        # メモリ内インデックス (indexpath='') を使用して安全に読み込み
        with xr.open_dataset(fname, engine="cfgrib", 
                             backend_kwargs={
                                 'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_level},
                                 'indexpath': ''
                             }) as ds_p:
            datasets.append(ds_p.load())
    
    # 複数のファイルを時間軸(step)で結合し、ソートする
    ds = xr.concat(datasets, dim="step").sortby("step")
    for d in datasets:
        d.close()
except Exception as e:
    print(f"\nError opening file: {e}")
    sys.exit(1)

base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

# 3. 画像生成の準備
script_dir = os.path.dirname(os.path.abspath(__file__))
temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_850hPa_WVFlux_Wind_ChubuKanto_forecast")
if os.path.exists(temp_dir): 
    shutil.rmtree(temp_dir, ignore_errors=True)
os.makedirs(temp_dir, exist_ok=True)

frame_files = []
num_steps = len(ds.step)
print(f"全 {num_steps} ステップの画像を生成中...")

# ジオポテンシャル高度(gh)がデータに含まれるか確認
has_gh = 'gh' in ds.data_vars


for i in range(num_steps):
    # 緯度を昇順に並び替え
    data_step = ds.isel(step=i).sortby("latitude")
    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
    
    # 変数の取得
    temp_k = data_step['t'].values * units.K
    rh_val = np.clip(data_step['r'].values, 0.0, 100.0) * units.percent
    u_val = data_step['u'].values
    v_val = data_step['v'].values
    lat = data_step['latitude']
    lon = data_step['longitude']

    # 1. 露点温度 (Dewpoint)
    dewpoint = mpcalc.dewpoint_from_relative_humidity(temp_k, rh_val)
    # 2. 比湿 (Specific Humidity) q [kg/kg]
    q = mpcalc.specific_humidity_from_dewpoint(target_level * units.hPa, dewpoint)
    # 3. 水蒸気フラックスの成分 (q * u, q * v) [g/kg * m/s]
    q_gkg = q.to('g/kg').magnitude
    wv_flux_u = q_gkg * u_val
    wv_flux_v = q_gkg * v_val
    # 4. 水蒸気フラックスの大きさ
    wv_flux_mag = np.sqrt(wv_flux_u**2 + wv_flux_v**2)

    # 描画
    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([135.0, 142.0, 33.0, 38.0], crs=ccrs.PlateCarree())
    
    # 地理的特徴の描画
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black')
    ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='black')
    prefectures = cfeature.NaturalEarthFeature(
        category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none'
    )
    ax.add_feature(prefectures, linewidth=0.4, edgecolor='gray')

    # 1. 水蒸気フラックスの大きさを陰影で表示 (0〜150 g/kg*m/s, 10間隔)
    levels = np.arange(0, 151, 10)
    cf = ax.contourf(lon, lat, wv_flux_mag, levels=levels, cmap='turbo', extend='both', transform=ccrs.PlateCarree())
    cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
    cbar.set_ticks(np.arange(0, 151, 20).tolist())
    cbar.set_label('850hPa Water Vapor Flux Magnitude (g/kg * m/s)')

    # 水蒸気フラックスの主要等値線 (50, 100, 150) を薄い実線で表示
    cs_wv = ax.contour(lon, lat, wv_flux_mag, levels=[50, 100, 150], colors='darkslategray', linewidths=0.6, alpha=0.7, transform=ccrs.PlateCarree())
    JMAUtils.label_contours_with_halo(ax, cs_wv, halo_width=1.8, halo_color='white', inline=True, fontsize=8, fmt='%d')

    # 2. 850hPa ジオポテンシャル高度 (等高度線: ズーム版は10m間隔で詳細表示)
    if has_gh:
        gh_val = data_step['gh'].values
        gh_min = int(np.floor(np.nanmin(gh_val) / 10.0) * 10)
        gh_max = int(np.ceil(np.nanmax(gh_val) / 10.0) * 10)
        gh_levels = np.arange(gh_min, gh_max + 11, 10)
        cs_gh = ax.contour(lon, lat, gh_val, levels=gh_levels, colors='black', linewidths=0.8, transform=ccrs.PlateCarree())
        JMAUtils.label_contours_with_halo(ax, cs_gh, halo_width=1.8, halo_color='white', inline=True, fontsize=8, fmt='%d', colors='black')

    # 3. 水蒸気フラックスのベクトルを表示 (ズーム版に合わせた間引き skip_vec=3)
    skip_vec = 3
    qvr = ax.quiver(lon.values[::skip_vec], lat.values[::skip_vec], 
                    wv_flux_u[::skip_vec, ::skip_vec], wv_flux_v[::skip_vec, ::skip_vec],
                    transform=ccrs.PlateCarree(), color='black', alpha=0.85,
                    scale=4500, width=0.0028, headwidth=3.5, headlength=4.5)
    
    # 水蒸気フラックスの凡例キー (右下に配置)
    ax.quiverkey(qvr, 0.85, 0.03, 100, '100 g/kg*m/s', labelpos='E', coordinates='axes', 
                 fontproperties={'size': 10, 'weight': 'bold'})

    valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
    plt.title(f"MSM {target_level}hPa Water Vapor Flux (Vector & Shading) & Geopotential Height (Chubu-Kanto)\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=13, pad=10)
    ax.text(0.5, -0.02, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
            ha='center', va='top', transform=ax.transAxes, fontsize=9.5, color='dimgray')
    
    # フレームを一時保存 (Full HDに最適なDPI=150)
    frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
    plt.savefig(frame_path, bbox_inches='tight', dpi=150)
    frame_files.append(frame_path)
    plt.close(fig)
    gc.collect()
    print(f"Processed: FH{forecast_hour:02d} ({i+1}/{num_steps})", end='\r')

# 4. 動画の作成
video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_850hPa_WVFlux_Wind_ChubuKanto_forecast")
os.makedirs(video_dir, exist_ok=True)
output_video = os.path.join(video_dir, f"{base_time_str}_MSM850hPa_WVFlux_ChubuKanto_forecast.mp4")

print(f"\n動画を生成中: {output_video}")
JMAUtils.make_video(frame_files, output_video, fps=3)
ds.close()

# 動画生成完了後、ステップ画像の削除要否を確認
print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
try:
    delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
except (KeyboardInterrupt, EOFError):
    delete_confirm = "n"

if delete_confirm == 'y':
    time.sleep(1)
    shutil.rmtree(temp_dir, ignore_errors=True)
    print("ステップ画像を削除しました。")
else:
    print(f"ステップ画像は保持されました: {temp_dir}")

# ダウンロードしたファイルの削除
for f in target_filenames:
    if os.path.exists(f):
        try: os.remove(f)
        except: pass
    JMAUtils.cleanup_idx(f)

print("完了しました。")

