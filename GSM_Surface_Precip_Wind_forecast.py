import os
import sys
import time
import glob

import warnings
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
    from jma_grib2 import Ggis1km
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    sys.exit(1)

# Cartopyのベクトル座標変換に関する表示上の警告を抑制
warnings.filterwarnings('ignore', message='Some vectors at source domain corners may not have been transformed correctly')

BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)
RADAR_BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/jma-radar/synthetic/original/"

def run_worker(fname, formatted_base_time, temp_dir, global_step_idx, base_time_str):
    """子プロセス: 1ファイルの計算と描画を担当"""
    JMAUtils.cleanup_idx(fname)
    
    try:
        var_datasets = []
        # 1. 海面気圧
        try:
            ds_p = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'meanSea'},
                'indexpath': ''
            })
            if len(ds_p.data_vars) > 0: var_datasets.append(ds_p.load()); ds_p.close()
        except Exception: pass

        # 2. 地上風 (10m)
        try:
            ds_w = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'level': 10},
                'indexpath': ''
            })
            if len(ds_w.data_vars) > 0: var_datasets.append(ds_w.load()); ds_w.close()
        except Exception: pass

        # 3. 降水量
        # GSMの降水量は通常 surface かつ stepType='accum' のメッセージ
        # cfgribでは shortName が 'unknown', 'tp', 'apcp' などとして認識されるため、
        # 直接 stepType='accum' で取得し、変数名を 'precip_accum' に統一します。
        precip_ds = None
        try:
            ds_r = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'surface', 'stepType': 'accum'},
                'indexpath': ''
            })
            if len(ds_r.data_vars) > 0:
                raw_v = list(ds_r.data_vars)[0]
                ds_r = ds_r.rename({raw_v: 'precip_accum'})
                precip_ds = ds_r.load()
                ds_r.close()
        except Exception: pass

        if precip_ds is not None:
            var_datasets.append(precip_ds)

        if not var_datasets:
            print(f"  Warning: Required variables not found in {fname}")
            return False

        ds_file = xr.merge(var_datasets, compat='override')

        try:
            num_file_steps = len(ds_file.step) if 'step' in ds_file.dims else 1
            for s in range(num_file_steps):
                data_step = ds_file.isel(step=s) if 'step' in ds_file.dims else ds_file
                data_step = data_step.sortby("latitude").sortby("longitude")
                data_step = data_step.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
                
                forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h')) if 'step' in data_step.coords else 0
                prmsl = data_step['prmsl'] / 100.0 if 'prmsl' in data_step else data_step.get('msl', xr.zeros_like(data_step.latitude)) / 100.0
                u10 = data_step.get('u10', data_step.get('u', xr.zeros_like(prmsl)))
                v10 = data_step.get('v10', data_step.get('v', xr.zeros_like(prmsl)))

                # 降水強度 (mm/h) の計算
                # GSMの降水量は予報開始(FH00)からの累積総降水量のため、前時刻との差分を時間間隔(dt)で割って算出します。
                precip_accum = data_step.get('precip_accum', xr.zeros_like(prmsl))
                
                if forecast_hour == 0:
                    # 初期時刻: 積算量0mmとしてキャッシュを保存
                    precip_intensity = xr.zeros_like(prmsl)
                    np.save(os.path.join(temp_dir, f"accum_fh{forecast_hour:03d}.npy"), np.zeros_like(prmsl.values))
                else:
                    # 前ステップのキャッシュを検索（通常は forecast_hour - 6）
                    target_prev_fh = forecast_hour - 6
                    prev_cache_path = os.path.join(temp_dir, f"accum_fh{target_prev_fh:03d}.npy")
                    prev_fh_found = None
                    if os.path.exists(prev_cache_path):
                        prev_fh_found = target_prev_fh
                    else:
                        # 6時間前が見つからない場合、存在する最も近い過去ステップを検索
                        cache_files = glob.glob(os.path.join(temp_dir, "accum_fh*.npy"))
                        candidate_fhs = []
                        for cf in cache_files:
                            m = re.search(r"accum_fh(\d+)\.npy$", cf)
                            if m:
                                cfh = int(m.group(1))
                                if cfh < forecast_hour:
                                    candidate_fhs.append(cfh)
                        if candidate_fhs:
                            prev_fh_found = max(candidate_fhs)
                            prev_cache_path = os.path.join(temp_dir, f"accum_fh{prev_fh_found:03d}.npy")

                    if prev_fh_found is not None:
                        dt = forecast_hour - prev_fh_found
                        if 0 < dt <= 12:
                            try:
                                prev_tp = np.load(prev_cache_path)
                                diff = (precip_accum.values - prev_tp) / float(dt)
                                diff = np.clip(diff, 0, None)
                                precip_intensity = xr.DataArray(diff, coords=precip_accum.coords, dims=precip_accum.dims)
                            except Exception as e:
                                print(f"  Warning: Failed to load previous cache for FH{forecast_hour:03d}: {e}")
                                precip_intensity = xr.zeros_like(prmsl)
                        else:
                            print(f"  Warning: Time interval too large (dt={dt}h). Setting intensity to 0 to prevent false flooding.")
                            precip_intensity = xr.zeros_like(prmsl)
                    elif forecast_hour == 6:
                        # FH06でFH00のキャッシュがない場合、FH00=0mmとして計算
                        diff = np.clip(precip_accum.values / 6.0, 0, None)
                        precip_intensity = xr.DataArray(diff, coords=precip_accum.coords, dims=precip_accum.dims)
                    else:
                        # キャッシュがない場合、多日数の累積降水量を forecast_hour で割ると全域が灰色に誤着色されるため、0に設定
                        print(f"  Warning: Previous step cache not found for FH{forecast_hour:03d}. Setting intensity to 0 to prevent false flooding.")
                        precip_intensity = xr.zeros_like(prmsl)

                    # 現在のステップの積算量をステップ別キャッシュとして保存
                    try:
                        np.save(os.path.join(temp_dir, f"accum_fh{forecast_hour:03d}.npy"), precip_accum.values)
                    except Exception as e:
                        print(f"  Warning: Failed to save accum cache for FH{forecast_hour:03d}: {e}")

                lat, lon = data_step.latitude, data_step.longitude

                fig = plt.figure(figsize=(13.5, 10))
                proj = ccrs.Stereographic(central_latitude=90, central_longitude=140, true_scale_latitude=60)
                ax = plt.axes(projection=proj)
                ax.set_extent(FXFE_EXTENT_M, crs=proj)
                ax.set_facecolor('#111111')
                ax.add_feature(cfeature.LAND, facecolor='#252525', zorder=0)
                ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='#888888', zorder=3)
                ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='#888888', zorder=3)

                gl = ax.gridlines(
                    crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    x_inline=False,
                    y_inline=False,
                    linewidth=0.5,
                    color='#aaaaaa',
                    alpha=0.35,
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

                precip_levels = [0.5, 1, 5, 10, 20, 30, 50, 80, 100]
                precip_colors = ['#f2f2ff', '#a0d3ff', '#0041ff', '#faf500', '#ff9900', '#ff2800', '#b40068', '#5000af']
                # タイトルを「強度」に変更
                current_title_precip = "Precip Intensity"; p_status = ""

                if forecast_hour == 0:
                    # 初期時刻は従来どおりレーダー解析雨量を取得・表示
                    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
                    radar_fname = f"Z__C_RJTD_{base_time_str}_RDR_JMAGPV_Ggis1km_Prr05lv_ANAL_grib2.bin"
                    radar_url = f"{RADAR_BASE_URL}{base_time_dt.strftime('%Y/%m/%d')}/{radar_fname}"
                    try:
                        save_path_r = JMAUtils.download_file(radar_url, radar_fname, check_cfgrib=False, verify_ssl=False)
                        if save_path_r:
                            with open(save_path_r, "rb") as f:
                                grib_radar = Ggis1km(f)
                                precip_radar = np.nan_to_num(grib_radar.data, nan=0.0)
                                ny_r, nx_r = precip_radar.shape
                                lat_r, lon_r = np.linspace(48.0, 20.0, ny_r), np.linspace(118.0, 150.0, nx_r)
                                if np.nanmax(precip_radar) > 0.1:
                                    cf = ax.contourf(lon_r, lat_r, precip_radar, levels=precip_levels, colors=precip_colors, extend='max', alpha=0.8, transform=ccrs.PlateCarree())
                                    cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.8)
                                    cbar.set_label('Radar Analysis Intensity (mm/h)')
                                    p_status, current_title_precip = f"Radar Max: {np.nanmax(precip_radar):.1f}mm/h", "Radar Analysis"
                                else: p_status = "0mm (Radar)"
                            if os.path.exists(save_path_r): os.remove(save_path_r)
                    except Exception: p_status = "No Radar Data"
                # 積算量(precip)の直接描画を削除し、算出された「強度」のみを表示
                # しきい値を 0.1 mm/h に下げ、スカラー値として判定
                elif precip_intensity.size > 0 and not np.isnan(precip_intensity).all() and float(precip_intensity.max()) > 0.1:
                    cf = ax.contourf(lon, lat, precip_intensity, levels=precip_levels, colors=precip_colors, extend='max', alpha=0.8, transform=ccrs.PlateCarree())
                    cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.8)
                    cbar.set_label('Precipitation Intensity (mm/h)'); p_status = f"Max: {float(precip_intensity.max()):.1f}mm/h"
                else: p_status = "0mm or No Data"

                mslp_levels = np.arange(940, 1053, 4)
                mslp_lws = [1.4 if l % 20 == 0 else 0.7 for l in mslp_levels]
                cs = ax.contour(lon, lat, prmsl, levels=mslp_levels, colors='white', linewidths=mslp_lws, alpha=0.6, transform=ccrs.PlateCarree())
                JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='black', inline=True, fontsize=8, fmt='%d', colors='white')

                u_kt, v_kt = (u10.values * units('m/s')).to('knots').magnitude, (v10.values * units('m/s')).to('knots').magnitude
                ax.barbs(lon.values, lat.values, u_kt, v_kt, regrid_shape=(32, 24), transform=ccrs.PlateCarree(), length=4.5, linewidth=0.3, color='white', alpha=0.7)

                valid_time = JMAUtils.format_valid_time_jst(data_step.valid_time)
                plt.title(f"GSM Surface: MSLP, Wind & {current_title_precip}\nBase: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:03d})", fontsize=14, pad=12)
                ax.text(0.5, -0.055, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
                frame_path = os.path.join(temp_dir, f"frame_{global_step_idx:03d}.png") # frame_path は変更しない
                plt.savefig(frame_path, bbox_inches='tight', dpi=300); plt.close(fig) # dpi を 300 に変更
                print(f"  Processed: FH{forecast_hour:03d} ({p_status})")
                del data_step; gc.collect()
        finally: ds_file.close()
        return True
    except Exception as e: print(f"Worker Error for {fname}: {e}"); return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true"); parser.add_argument("--fname", type=str)
    parser.add_argument("--base_time", type=str); parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--g_idx", type=int); parser.add_argument("--ts_str", type=str)
    args = parser.parse_args()

    if args.worker:
        success = run_worker(args.fname, args.base_time, args.temp_dir, args.g_idx, args.ts_str)
        sys.exit(0 if success else 1)

    print("GSM Surface 気圧・風・降水量 初期時刻の指定 (UTC)\n  Enterのみ: 最新データ / YYYYMMDDHH: 指定時刻")
    user_input = input(">> ").strip()
    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="GSM", pattern=FILENAME_PATTERN, verify_ssl=False)
        if not base_time_str:
            raise ValueError("初期時刻を取得できませんでした。")
        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    except Exception as e: print(f"Error: {e}"); sys.exit(1)

    # GSMの配信完全性チェック（配信途中の場合は警告と続行確認を表示）
    target_files = JMAUtils.check_gsm_completeness(target_files, base_time_str, interactive=True)
    if not target_files:
        print("処理対象のファイルが見つかりませんでした。")
        sys.exit(0)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_Surface_Precip_Wind_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    global_step_idx = 0
    print("データをダウンロードし、子プロセスで画像を生成中...")
    for fname in target_files:
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        save_path = JMAUtils.download_file(url, fname, is_gsm=True, verify_ssl=False)
        if save_path:
            worker_cmd = [sys.executable, __file__, "--worker", "--fname", str(save_path), "--base_time", formatted_base_time, "--temp_dir", temp_dir, "--g_idx", str(global_step_idx), "--ts_str", base_time_str]
            subprocess.run(worker_cmd, check=True); global_step_idx += 1
            if os.path.exists(save_path): os.remove(save_path); JMAUtils.cleanup_idx(save_path)

    # 降水強度の差分計算に使用した一時キャッシュファイルを削除
    for cache_f in glob.glob(os.path.join(temp_dir, "accum_fh*.npy")):
        try: os.remove(cache_f)
        except Exception: pass

    png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_Surface_Precip_Wind_forecast"); os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM_Surface_Precip_Wind_forecast.mp4")
        print(f"\n動画を生成中: {output_video}"); JMAUtils.make_video(png_list, output_video, fps=4)
        print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
        if input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower() == 'y': shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__": main()