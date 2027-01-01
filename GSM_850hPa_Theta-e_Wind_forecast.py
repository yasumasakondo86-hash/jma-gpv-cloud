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
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity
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
    """子プロセス: 1ファイルの計算と抽出データを一時保存"""
    target_level = 850
    JMAUtils.cleanup_idx(fname)
    
    try:
        var_datasets = []
        for vn in ['t', 'u', 'v', 'r']:
            try:
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_level, 'shortName': vn}
                })
                if len(ds_v.data_vars) > 0:
                    if 'level' in ds_v.coords and 'isobaricInhPa' not in ds_v.coords:
                        ds_v = ds_v.rename({'level': 'isobaricInhPa'})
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
                
                def get_da_at_level(da, level):
                    if 'isobaricInhPa' in da.dims:
                        return da.sel(isobaricInhPa=level)
                    return da

                t_850_da = get_da_at_level(data_step['t'], target_level)
                rh_850_da = get_da_at_level(data_step['r'], target_level)
                u_850_da = get_da_at_level(data_step['u'], target_level)
                v_850_da = get_da_at_level(data_step['v'], target_level)
                
                lat, lon = data_step.latitude, data_step.longitude
                lat_vals, lon_vals = lat.values, lon.values

                dewpoint = dewpoint_from_relative_humidity(t_850_da.values * units.K, rh_850_da.values * units.percent)
                theta_e = equivalent_potential_temperature(target_level * units.hPa, t_850_da.values * units.K, dewpoint)
                theta_e_vals = theta_e.magnitude

                u_kt = (u_850_da.values * units('m/s')).to('knots').magnitude
                v_kt = (v_850_da.values * units('m/s')).to('knots').magnitude
                valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)

                # 描画用データを一時npzに保存
                step_npz_path = os.path.join(temp_dir, f"step_data_{global_step_idx:03d}.npz")
                np.savez_compressed(
                    step_npz_path,
                    theta_e=theta_e_vals,
                    u_kt=u_kt,
                    v_kt=v_kt,
                    lon=lon_vals,
                    lat=lat_vals,
                    valid_time_str=valid_time_str,
                    forecast_hour=forecast_hour
                )
                print(f"  Extracted: FH{forecast_hour:03d}")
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
    print("GSM 850hPa 相当温位・風 初期時刻の指定 (UTC)")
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
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_850hPa_Theta-e_Wind_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    global_step_idx = 0
    print("データをダウンロードし、子プロセスでデータを抽出中...")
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

    # 全ステップの npz ファイルから表示領域（経度 99〜181, 緯度 -1〜75）内の min / max を集計
    npz_files = sorted(glob.glob(os.path.join(temp_dir, "step_data_*.npz")))
    if not npz_files:
        print("処理可能なステップデータがありませんでした。")
        sys.exit(0)

    all_t_min = []
    all_t_max = []
    for npz_f in npz_files:
        with np.load(npz_f) as data:
            th = data['theta_e']
            lons = data['lon']
            lats = data['lat']
            lat_m = (lats >= -1.0) & (lats <= 75.0)
            lon_m = (lons >= 99.0) & (lons <= 181.0)
            th_region = th[lat_m, :][:, lon_m]
            all_t_min.append(float(np.nanmin(th_region)))
            all_t_max.append(float(np.nanmax(th_region)))

    t_min = float(min(all_t_min))
    t_max = float(max(all_t_max))
    delta = t_max - t_min

    # 気圧面相当温位の等値線間隔（通常は2K、温度差が非常に小さい場合は1K）
    c_step = 1 if delta <= 12 else 2
    vmin = np.floor(t_min / c_step) * c_step
    vmax = np.ceil(t_max / c_step) * c_step
    if vmin == vmax:
        vmin -= c_step
        vmax += c_step
    theta_e_levels = np.arange(vmin, vmax + c_step, c_step)

    # 等値線ラベルの間隔
    label_step = 2 if c_step == 1 else (4 if delta <= 40 else 8)
    label_levels = np.arange(np.ceil(vmin / label_step) * label_step, vmax + 0.1, label_step)

    # カラーバーの目盛り
    if delta <= 10:
        tick_step = 1
    elif delta <= 20:
        tick_step = 2
    elif delta <= 40:
        tick_step = 5
    else:
        tick_step = 10
    tick_start = np.ceil(vmin / tick_step) * tick_step
    cbar_ticks = np.arange(tick_start, vmax + 0.1, tick_step)

    print(f"\n表示領域内の相当温位範囲 (全ステップ): {t_min:.1f} K ～ {t_max:.1f} K (スケール: {vmin:.0f} ～ {vmax:.0f} K, 刻み: {c_step} K)")
    print(f"全 {len(npz_files)} ステップの画像を共通スケールで生成中...")

    target_level = 850
    for idx, npz_f in enumerate(npz_files):
        with np.load(npz_f) as data:
            theta_e_vals = data['theta_e']
            u_kt = data['u_kt']
            v_kt = data['v_kt']
            lon_vals = data['lon']
            lat_vals = data['lat']
            valid_time_str = str(data['valid_time_str'])
            forecast_hour = int(data['forecast_hour'])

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

        # 相当温位のプロット（全ステップ共通スケール）
        cf = ax.contourf(lon_vals, lat_vals, theta_e_vals, levels=theta_e_levels, cmap='turbo', extend='both', transform=ccrs.PlateCarree())
        cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.8, ticks=cbar_ticks, format='%g')
        cbar.set_label('Equivalent Potential Temperature (K)')

        # 等相当温位線の実線を表示
        cs = ax.contour(lon_vals, lat_vals, theta_e_vals, levels=theta_e_levels, colors='black', linewidths=0.5, transform=ccrs.PlateCarree())
        JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='white', levels=label_levels, inline=True, fontsize=8, fmt='%g')

        # 風を国際式の矢羽根 (Barbs) で表示
        ax.barbs(lon_vals, lat_vals, u_kt, v_kt,
                 transform=ccrs.PlateCarree(), regrid_shape=(32, 24), length=4.5, linewidth=0.4, color='black')

        plt.title(f"GSM {target_level}hPa Theta-e & Wind\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:03d})", fontsize=16, pad=12)
        ax.text(0.5, -0.055, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
        
        frame_path = os.path.join(temp_dir, f"frame_{idx:03d}.png")
        plt.savefig(frame_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        gc.collect()

        # 一時npzを削除
        if os.path.exists(npz_f):
            try: os.remove(npz_f)
            except: pass

    # 4. 動画の作成
    png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_850hPa_Theta-e_Wind_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM850hPa_Theta-e_Wind_forecast.mp4")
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
