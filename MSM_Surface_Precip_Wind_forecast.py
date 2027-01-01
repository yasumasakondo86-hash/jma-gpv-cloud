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
    from jma_grib2 import Ggis1km
    import requests
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import scipy.ndimage as ndimage
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.units import units
    from jma_common_utils import JMAUtils
except (ImportError, KeyboardInterrupt) as e:
    if isinstance(e, KeyboardInterrupt):
        print("\nインポート中に中断されました。")
    else:
        print(f"Error: Missing dependency '{e.name}'.")
        print("\nPlease install required libraries by running:")
        print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python scipy")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_Lsurf_FH(\d{2})-(\d{2})_grib2\.bin$"
RADAR_BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/jma-radar/synthetic/original/"

def get_grib_urls(target_time_str=None):
    target_ts_str = ""
    if target_time_str:
        dt = datetime.datetime.strptime(target_time_str, "%Y%m%d%H")
        latest_year, latest_month, latest_day = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")
        target_ts_str = dt.strftime("%Y%m%d%H0000")
    else:
        print("最新のMSM LsurfファイルURLを検索中...")
        res = requests.get(BASE_ARCHIVE_URL, verify=False)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, 'html.parser')
        years = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(r'^\d{4}/$', a.text)])
        latest_year = years[-1]
        
        # 月の取得
        res_m = requests.get(f"{BASE_ARCHIVE_URL}{latest_year}/", verify=False)
        latest_month = sorted([a.text.strip('/') for a in BeautifulSoup(res_m.text, 'html.parser').find_all('a') if re.match(r'^\d{2}/$', a.text)])[-1]
        
        # 日の取得
        res_d = requests.get(f"{BASE_ARCHIVE_URL}{latest_year}/{latest_month}/", verify=False)
        latest_day = sorted([a.text.strip('/') for a in BeautifulSoup(res_d.text, 'html.parser').find_all('a') if re.match(r'^\d{2}/$', a.text)])[-1]

    file_list_url = f"{BASE_ARCHIVE_URL}{latest_year}/{latest_month}/{latest_day}/"
    response = requests.get(file_list_url, verify=False)
    soup = BeautifulSoup(response.text, 'html.parser')
    
    if not target_time_str:
        latest_ts = None
        for a in soup.find_all('a'):
            match = re.match(FILENAME_PATTERN, a.text)
            if match:
                ts = datetime.datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
                if latest_ts is None or ts > latest_ts: latest_ts = ts
        target_ts_str = latest_ts.strftime("%Y%m%d%H%M%S")

    urls = [f"{file_list_url}{a.text}" for a in soup.find_all('a') if re.match(FILENAME_PATTERN, a.text) and a.text.startswith(f"Z__C_RJTD_{target_ts_str}")]
    return sorted(urls), target_ts_str

def main():
    # ユーザーによる初期時刻の指定
    print("MSM GPV 初期時刻の指定 (UTC)")
    print("  Enterのみ: 最新のデータを自動取得")
    print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
    try:
        user_input = input(">> ").strip()
    except KeyboardInterrupt:
        print("\n操作がキャンセルされました。")
        sys.exit(0)

    try:
        latest_urls, base_time_str = get_grib_urls(user_input if user_input else None) # get_grib_urls内は修正済み
    except Exception as e:
        print(f"Error: {e}"); sys.exit(1)

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    target_filenames = []
    for url in latest_urls:
        fname = os.path.basename(url)
        JMAUtils.download_file(url, fname, check_cfgrib=False, verify_ssl=False)
        target_filenames.append(fname)

    # 2. データの読み込み
    print("データを読み込み中...")
    try:
        datasets = []
        for fname in target_filenames:
            for idx_file in glob.glob(fname + "*.idx"):
                os.remove(idx_file)
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': {'typeOfLevel': 'meanSea'}}) as ds_p:
                ds_p_load = ds_p.load()
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'level': 10}}) as ds_w:
                ds_w_load = ds_w.load()
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={'filter_by_keys': {'typeOfLevel': 'surface', 'stepType': 'accum'}}) as ds_r:
                ds_r_load = ds_r.load()
            datasets.append(xr.merge([ds_p_load, ds_w_load, ds_r_load], compat='override'))
        ds = xr.concat(datasets, dim="step").sortby("step")
    except Exception as e:
        print(f"Read Error: {e}"); sys.exit(1)

    # 3. 動画作成の準備
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_Surface_Precip_Wind_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    frame_files = []
    output_video = ""
    num_steps = len(ds.step)
    print(f"全 {num_steps} ステップの画像を生成中...")

    try:
        for i in range(num_steps):
            data_step = ds.isel(step=i)
            forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
            prmsl = data_step['prmsl'] / 100.0
            u10 = data_step['u10']
            v10 = data_step['v10']
            if 'tp' in data_step: precip = data_step['tp']
            elif 'apcp' in data_step: precip = data_step['apcp']
            elif 'unknown' in data_step: precip = data_step['unknown']
            else: precip = xr.zeros_like(prmsl)
            
            lat, lon = data_step.latitude, data_step.longitude
            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_facecolor('#111111')
            ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor='#252525')
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='#888888')
            ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='#888888')
            prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
            ax.add_feature(prefectures, linewidth=0.3, edgecolor='#555555')

            precip_levels = [0.5, 1, 5, 10, 20, 30, 50, 80, 100]
            precip_colors = ['#f2f2ff', '#a0d3ff', '#0041ff', '#faf500', '#ff9900', '#ff2800', '#b40068', '#5000af']
            current_title_precip = "1h Precip"
            p_status = "No Data"
            
            if forecast_hour == 0:
                radar_rel_path = base_time_dt.strftime("%Y/%m/%d")
                radar_fname = f"Z__C_RJTD_{base_time_str}_RDR_JMAGPV_Ggis1km_Prr05lv_ANAL_grib2.bin"
                radar_url = f"{RADAR_BASE_URL}{radar_rel_path}/{radar_fname}"
                try:
                    save_path = JMAUtils.download_file(radar_url, radar_fname, check_cfgrib=False, verify_ssl=False)
                    if save_path:
                        with open(save_path, "rb") as f:
                            grib_radar = Ggis1km(f)
                            precip_radar = np.nan_to_num(grib_radar.data, nan=0.0)
                            ny_r, nx_r = precip_radar.shape
                            lat_r = np.linspace(48.0, 20.0, ny_r)
                            lon_r = np.linspace(118.0, 150.0, nx_r)
                            if np.nanmax(precip_radar) > 0.1:
                                cf = ax.contourf(lon_r, lat_r, precip_radar, levels=precip_levels, colors=precip_colors, extend='max', alpha=0.8, transform=ccrs.PlateCarree())
                                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
                                cbar.set_label('Radar Analysis Intensity (mm/h)')
                                p_status = f"Radar Max: {np.nanmax(precip_radar):.1f}mm/h"
                                current_title_precip = "Radar Analysis"
                            else: p_status = "0mm (Radar)"
                        if os.path.exists(save_path): os.remove(save_path)
                    else:
                        p_status = "No Radar Data"
                except Exception as e:
                    p_status = "No Radar Data"
                    ax.text(0.5, 0.05, f'Radar Analysis Not Available: {e}', transform=ax.transAxes, ha='center', color='blue', fontsize=8, bbox=dict(facecolor='white', alpha=0.7))
            elif not np.isnan(precip).all() and precip.max() > 0.5:
                cf = ax.contourf(lon, lat, precip, levels=precip_levels, colors=precip_colors, extend='max', alpha=0.8)
                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
                cbar.set_label('1-hour Precipitation (mm/h)')
                p_status = f"Max: {precip.max().values:.1f}mm/h"
            else: p_status = "0mm or No Data"

            mslp_levels = np.arange(940, 1053, 4)
            mslp_lws = [1.4 if l % 20 == 0 else 0.7 for l in mslp_levels]
            cs = ax.contour(lon, lat, prmsl, levels=mslp_levels, colors='white', linewidths=mslp_lws, alpha=0.6)
            JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='black', inline=True, fontsize=8, fmt='%d', colors='white')
            u_kt = (u10.values * units('m/s')).to('knots').magnitude
            v_kt = (v10.values * units('m/s')).to('knots').magnitude
            skip_lat = 15   
            skip_lon = 12
            ax.barbs(lon.values[::skip_lon], lat.values[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                     transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='white', alpha=0.7)
            valid_time = JMAUtils.format_valid_time_jst(data_step.valid_time)
            plt.title(f"MSM Surface: MSLP, Wind & {current_title_precip}\nBase: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:02d})", fontsize=14)
            ack_text = '※気象庁全国合成レーダーGPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。' if forecast_hour == 0 else \
                       '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。'
            ax.text(0.5, -0.01, ack_text, ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
            frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=200)
            frame_files.append(frame_path)
            plt.close(fig)
            print(f"Processed: Base: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:02d}) (Precip: {p_status})", end='\r')

        # 4. 動画の作成
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Surface_Precip_Wind_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_MSM_Surface_Forecast.mp4")
        print(f"\n動画を生成中: {output_video}")
        JMAUtils.make_video(frame_files, output_video, fps=3)

    except KeyboardInterrupt:
        print("\n画像生成中に中断されました。")

    ds.close()
    # 後処理
    try:
        print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
        delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
        if delete_confirm == 'y':
            time.sleep(1)
            shutil.rmtree(temp_dir, ignore_errors=True)
            print("ステップ画像を削除しました。")
    except KeyboardInterrupt:
        pass

    for f in target_filenames:
        if os.path.exists(f): os.remove(f)
        for idx_file in glob.glob(f + "*.idx"):
            os.remove(idx_file)
    print("完了しました。")

if __name__ == "__main__":
    main()