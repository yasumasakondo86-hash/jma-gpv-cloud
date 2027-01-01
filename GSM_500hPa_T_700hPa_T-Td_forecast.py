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
    from metpy.calc import dewpoint_from_relative_humidity
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    print("For Anaconda users, also run:")
    print("conda install -c conda-forge eccodes cfgrib beautifulsoup4 opencv")
    sys.exit(1)

BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
# GSM GPV (Regular Lat-Lon) のファイルパターン
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)

def run_worker(fname, formatted_base_time, temp_dir, global_step_idx):
    """子プロセス: 1ファイルの計算と描画を担当"""
    target_levels = [500, 700]
    JMAUtils.cleanup_idx(fname)
    
    try:
        # 解析値(FH00)と予報値でメタデータが異なることによる読み込み失敗を避けるため、変数を個別にロードしてマージします
        var_datasets = []
        for vn in ['t', 'u', 'v', 'gh', 'r']: # 'gh'はタイトル用、'r'は湿数計算用
            try:
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_levels, 'shortName': vn}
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
                data_step = data_step.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
                
                # 解析値(FH00)などで step 座標が欠落またはスカラーである場合への対応
                if 'step' in data_step.coords:
                    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
                else:
                    forecast_hour = 0
                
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

                # 気温 (500hPa) 陰影
                t_levs = np.arange(-48, 7, 3)
                cf = ax.contourf(lon, lat, t_500, levels=t_levs, cmap='turbo', extend='both', transform=ccrs.PlateCarree())
                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.8)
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

                # 風 (500hPa)
                u_kt = (u_500.values * units('m/s')).to('knots').magnitude
                v_kt = (v_500.values * units('m/s')).to('knots').magnitude
                skip = 6 # GSMの典型的な間引き間隔
                ax.barbs(lon.values, lat.values, u_kt, v_kt, regrid_shape=(32, 24),
                         transform=ccrs.PlateCarree(), length=4, linewidth=0.4, color='black')

                valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
                plt.title(f"GSM 500hPa TEMP (℃) & 700hPa T-TD (℃)\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:03d})", fontsize=16, pad=12)
                ax.text(0.5, -0.055, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
                
                frame_path = os.path.join(temp_dir, f"frame_{global_step_idx:03d}.png")
                plt.savefig(frame_path, bbox_inches='tight', dpi=300)
                plt.close(fig)
                print(f"  Processed: FH{forecast_hour:03d}")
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
    print("GSM 500hPa 気温・700hPa 湿数 初期時刻の指定 (UTC)")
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
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_500hPa_T_700hPa_T-Td_forecast")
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
        subprocess.run(worker_cmd, check=True)
        global_step_idx += 1

        # ダウンロードしたファイルを削除
        if os.path.exists(save_path):
            os.remove(save_path)
            JMAUtils.cleanup_idx(save_path)

    # 4. 動画の作成
    png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_500hPa_T_700hPa_T-Td_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM500hPa_T_700hPa_T-Td_forecast.mp4")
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