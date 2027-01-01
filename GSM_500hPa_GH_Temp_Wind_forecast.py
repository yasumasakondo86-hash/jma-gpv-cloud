import os
import sys
import time
import glob
import argparse
import subprocess
import gc
import datetime
import shutil

try:
    import cv2
    from bs4 import BeautifulSoup
    import requests
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.patches import Patch
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import matplotlib.patheffects as pe
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    sys.exit(1)

BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)

def run_worker(fname, formatted_base_time, temp_dir, global_step_idx):
    """子プロセス: 1ファイルの計算と描画を担当"""
    target_level = 500
    JMAUtils.cleanup_idx(fname)
    
    try:
        # 解析値と予報値の不一致を回避するため、変数を個別にロード
        var_datasets = []
        for vn in ['gh', 't', 'u', 'v']:
            try:
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_level, 'shortName': vn}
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
                data_step = data_step.sortby("latitude").sortby("longitude")
                data_step = data_step.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
                
                if 'step' in data_step.coords:
                    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
                else:
                    forecast_hour = 0
                
                # 変数の取得
                gh = data_step['gh']
                temp_c = (data_step['t'].values * units.K).to('degC').magnitude
                u = data_step['u']
                v = data_step['v']
                lat, lon = data_step.latitude, data_step.longitude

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

                # 1. 気温 (500hPa) 陰影
                t_levs = np.arange(-48, 7, 3)
                cf = ax.contourf(lon, lat, temp_c, levels=t_levs, cmap='turbo', extend='both', transform=ccrs.PlateCarree())
                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.8)
                cbar.ax.invert_yaxis()
                cbar.set_label('500hPa Temperature (℃)')

                # 2. 高度 (500hPa) 等値線 (60m間隔)
                z_levs = np.arange(4800, 6000, 60)
                z_lws = [1.4 if z in [5400, 5700, 5880] else 0.7 for z in z_levs]
                cs = ax.contour(lon, lat, gh, levels=z_levs, colors='black', linewidths=z_lws, transform=ccrs.PlateCarree())
                JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='white', inline=True, fontsize=9, fmt='%d')

                # 3. 風 (矢羽根)
                u_kt = (u.values * units('m/s')).to('knots').magnitude
                v_kt = (v.values * units('m/s')).to('knots').magnitude
                
                # 等風速線 (20kt間隔, 破線, 白)
                wspd_kt = np.sqrt(u_kt**2 + v_kt**2)
                w_levs = np.arange(20, 201, 20)
                cs_w = ax.contour(lon, lat, wspd_kt, levels=w_levs, colors='white', linestyles='--', linewidths=1.0, alpha=0.85, transform=ccrs.PlateCarree())
                clbls_w = ax.clabel(cs_w, inline=True, fontsize=8, fmt='%d', colors='white')
                if clbls_w:
                    plt.setp(
                        clbls_w,
                        clip_on=True,
                        path_effects=[pe.Stroke(linewidth=1.4, foreground='#111111', alpha=0.65), pe.Normal()],
                    )

                # 4. 強風域のハッチング (80kt以上, 白網掛け)
                if np.nanmax(wspd_kt) >= 80:
                    hatch_levels = [80, 120, 1000]
                    hatches = ['////', 'xxxx']
                    cf_hatch = ax.contourf(lon, lat, wspd_kt, levels=hatch_levels, hatches=hatches, 
                                           colors='none', transform=ccrs.PlateCarree())
                    cf_hatch.set_edgecolor('white')
                    cf_hatch.set_linewidth(0.6)

                jet_80 = Patch(facecolor='dimgray', edgecolor='white', hatch='////', label='Wind (80-120kt)')
                jet_120 = Patch(facecolor='dimgray', edgecolor='white', hatch='xxxx', label='Wind (≥120kt)')
                ax.legend(handles=[jet_80, jet_120], loc='lower right', fontsize=9, frameon=True, facecolor='white', framealpha=0.8)

                ax.barbs(lon.values, lat.values, u_kt, v_kt, regrid_shape=(32, 24),
                         transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black')

                valid_time = JMAUtils.format_valid_time_jst(data_step.valid_time)
                plt.title(f"GSM 500hPa Height, TEMP & Wind\nBase: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:03d})", fontsize=16, pad=12)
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

    print("GSM 500hPa 高度・気温・風 初期時刻の指定 (UTC)")
    print("  Enterのみ: 最新データ / YYYYMMDDHH: 指定時刻")
    user_input = input(">> ").strip()
    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="GSM", 
                                                                           pattern=FILENAME_PATTERN, verify_ssl=False)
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
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_500hPa_GH_Temp_Wind_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    global_step_idx = 0
    print("データをダウンロードし、子プロセスで画像を生成中...")
    for fname in target_files:
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        save_path = JMAUtils.download_file(url, fname, is_gsm=True, verify_ssl=False)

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

        if os.path.exists(save_path):
            os.remove(save_path)
            JMAUtils.cleanup_idx(save_path)

    png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_500hPa_GH_Temp_Wind_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM500hPa_Height_Temp_Wind_forecast.mp4")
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