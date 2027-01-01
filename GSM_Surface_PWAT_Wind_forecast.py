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
    from metpy.calc import specific_humidity_from_dewpoint, dewpoint_from_relative_humidity
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    sys.exit(1)

BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
# GSM GPV (Regular Lat-Lon) のファイルパターン
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)

def run_worker(fname, formatted_base_time, temp_dir, global_step_idx):
    """子プロセス: 1ファイルの計算と描画を担当"""
    target_levels = [1000, 925, 850, 700, 600, 500, 400, 300]
    g_acc = 9.80665
    JMAUtils.cleanup_idx(fname)
    
    try:
        # 解析値(FH00)と予報値でメタデータが異なることによる読み込み失敗を避けるため、変数を個別にロードしてマージします
        var_datasets = []
        
        # 1. 気圧面データ (気温 't' & 相対湿度 'r')
        for vn in ['t', 'r']:
            try:
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_levels, 'shortName': vn}
                })
                if len(ds_v.data_vars) > 0:
                    if 'level' in ds_v.coords and 'isobaricInhPa' not in ds_v.coords:
                        ds_v = ds_v.rename({'level': 'isobaricInhPa'})
                    var_datasets.append(ds_v.load())
                    ds_v.close()
            except Exception:
                continue

        # 2. 海面更正気圧 (prmsl)
        try:
            ds_p = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'meanSea'}
            })
            if len(ds_p.data_vars) > 0:
                var_datasets.append(ds_p.load())
                ds_p.close()
        except Exception:
            pass

        # 3. 地上風 (10m風速)
        try:
            ds_w = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'level': 10}
            })
            if len(ds_w.data_vars) > 0:
                var_datasets.append(ds_w.load())
                ds_w.close()
        except Exception:
            pass

        if not var_datasets:
            print(f"  Warning: Required variables not found in {fname}")
            return False

        ds_file = xr.merge(var_datasets, compat='override')

        if 't' not in ds_file or 'r' not in ds_file:
            print(f"  Warning: Required variables (t or r) not found in {fname}")
            return False

        try:
            num_file_steps = len(ds_file.step) if 'step' in ds_file.dims else 1
            for s in range(num_file_steps):
                data_step = ds_file.isel(step=s) if 'step' in ds_file.dims else ds_file
                # 座標の昇順を要求するため、緯度と経度を並び替える
                data_step = data_step.sortby("latitude").sortby("longitude")
                # 描画範囲に合わせてデータをクロップし、計算・メモリ負荷を軽減
                data_step = data_step.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
                
                # 解析値(FH00)などで step 座標が欠落またはスカラーである場合への対応
                if 'step' in data_step.coords:
                    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
                else:
                    forecast_hour = 0
                
                # 気圧面変数の取得
                temp = data_step['t']
                rh = data_step['r']
                lat, lon = data_step.latitude, data_step.longitude
                lat_vals, lon_vals = lat.values, lon.values

                # 相当温位、露点温度、比湿の計算
                # 露点温度の計算
                dewpoint = dewpoint_from_relative_humidity(temp.values * units.K, rh.values * units.percent)
                
                # 比湿 (q) の計算
                p_levels = np.array(target_levels) * units.hPa
                q = specific_humidity_from_dewpoint(p_levels[:, None, None], dewpoint)
                q_kg_kg = q.to('kg/kg').magnitude  # (8, lat, lon) の比湿 [kg/kg]
                
                # 全柱水蒸気量 (可降水量, PWAT) の台形積分計算
                pwat_val = np.zeros_like(q_kg_kg[0])
                for j in range(len(target_levels) - 1):
                    p_diff_pa = (target_levels[j] - target_levels[j+1]) * 100.0  # hPa to Pa
                    q_avg = (q_kg_kg[j] + q_kg_kg[j+1]) / 2.0
                    pwat_val += q_avg * p_diff_pa / g_acc
                
                # Lsurf変数の取得（マージに伴う singleton dimension を防ぐため squeeze を実施）
                prmsl_val = (data_step['prmsl'].values / 100.0 if 'prmsl' in data_step 
                             else data_step.get('msl', xr.zeros_like(data_step.latitude)).values / 100.0)
                prmsl_val = np.squeeze(prmsl_val)

                u10 = data_step.get('u10', data_step.get('u', xr.zeros_like(data_step.latitude)))
                v10 = data_step.get('v10', data_step.get('v', xr.zeros_like(data_step.latitude)))
                u_kt = np.squeeze((u10.values * units('m/s')).to('knots').magnitude)
                v_kt = np.squeeze((v10.values * units('m/s')).to('knots').magnitude)

                # 描画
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

                # 1. 可降水量（全柱水蒸気量）の陰影
                pwat_levels = np.arange(10, 71, 2)  # 10mmから70mmまで2mm刻み
                cf = ax.contourf(lon, lat, pwat_val, levels=pwat_levels, cmap='YlGnBu', extend='both', alpha=0.8, transform=ccrs.PlateCarree())
                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.8)
                cbar.set_ticks(np.arange(10, 71, 10).tolist())
                cbar.set_label('Precipitable Water (kg/m²)')

                # 2. 海面更正気圧 (等値線：黒実線、20hPaごとに太線)
                mslp_levs = np.arange(940, 1053, 4)
                mslp_lws = [1.4 if l % 20 == 0 else 0.7 for l in mslp_levs]
                cs = ax.contour(lon, lat, prmsl_val, levels=mslp_levs, colors='black', linewidths=mslp_lws, alpha=0.6, transform=ccrs.PlateCarree())
                JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='white', inline=True, fontsize=8, fmt='%d')

                # 3. 地上風 矢羽根 (単位: knots)
                # GSMの高解像度格子に合わせて regrid_shape を行い、見やすくします
                ax.barbs(lon_vals, lat_vals, u_kt, v_kt,
                         transform=ccrs.PlateCarree(), regrid_shape=(32, 24), length=4.5, linewidth=0.4, color='black', alpha=0.7)

                valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
                plt.title(f"GSM Surface: MSLP, Wind & Precipitable Water\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:03d})", fontsize=16, pad=12)
                ax.text(0.5, -0.055, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
                
                # フレームを一時保存
                frame_path = os.path.join(temp_dir, f"frame_{global_step_idx:03d}.png")
                plt.savefig(frame_path, bbox_inches='tight', dpi=300)
                plt.close(fig)
                print(f"  Processed: FH{forecast_hour:03d}")
                del data_step; gc.collect()
        finally:
            ds_file.close()

        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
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
    print("GSM 可降水量・気圧・地上風 初期時刻の指定 (UTC)")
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
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_Surface_PWAT_Wind_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    global_step_idx = 0
    print("データをダウンロードし、子プロセスで画像を生成中...")
    for fname in target_files:
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        save_path = JMAUtils.download_file(url, fname, is_gsm=True, verify_ssl=False)

        # サブプロセスを起動してメモリを隔離
        worker_cmd = [
            sys.executable, __file__,
            "--worker",
            "--fname", str(save_path),
            "--base_time", formatted_base_time,
            "--temp_dir", temp_dir,
            "--g_idx", str(global_step_idx)
        ]
        try:
            subprocess.run(worker_cmd, check=True)
            global_step_idx += 1
        except subprocess.CalledProcessError:
            print(f"Warning: Worker failed for {fname}. Skipping this step.")

        # ダウンロードしたファイルを削除
        if os.path.exists(save_path):
            os.remove(save_path)
            JMAUtils.cleanup_idx(save_path)

    # 4. 動画の作成
    png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_Surface_PWAT_Wind_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM_Surface_PWAT_Wind_forecast.mp4")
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
