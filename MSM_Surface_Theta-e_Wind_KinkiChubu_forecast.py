import os
import sys
import time
import glob
import argparse
import subprocess
import uuid
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Windows環境でconda activate未実行時でもCartopy/PROJ/GEOSのDLLを安全に読み込む処理
if sys.platform == 'win32':
    conda_lib_bin = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(conda_lib_bin):
        os.environ['PATH'] = conda_lib_bin + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(conda_lib_bin)

try:
    import re
    import datetime
    import shutil
    import cv2
    from bs4 import BeautifulSoup
    import requests
    import cmocean
    import xarray as xr
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.units import units
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python cmocean")
    sys.exit(1)


# 近畿・中部地方の表示範囲
MAP_EXTENT = [133.5, 140.5, 32.8, 38.6]


# ==========================================
#  ファイル操作・安全削除ユーティリティ
# ==========================================
def safe_rmtree(path):
    """OneDrive同期やWindowsファイルロックに配慮した安全なディレクトリ削除"""
    if not os.path.exists(path):
        return
    try:
        shutil.rmtree(path, ignore_errors=False)
    except Exception:
        time.sleep(0.5)
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            if sys.platform == 'win32':
                subprocess.run(f'rmdir /S /Q "{os.path.abspath(path)}"', shell=True, check=False)


def safe_save_figure(fig, filepath, dpi=300, max_retries=3):
    """OneDrive同期や一時的ファイルロックに耐性を持つ安全な画像保存関数"""
    target_dir = os.path.dirname(os.path.abspath(filepath))
    for attempt in range(max_retries):
        try:
            os.makedirs(target_dir, exist_ok=True)
            fig.savefig(filepath, bbox_inches='tight', dpi=dpi)
            return
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(0.3)
                os.makedirs(target_dir, exist_ok=True)
            else:
                raise e


# ==========================================
#  メイン処理
# ==========================================
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_Lsurf_FH(\d{2})-(\d{2})_grib2\.bin$"


def parse_fh_start(fname: str) -> int:
    """MSM ファイル名から開始予報時間 (FH) を抽出する。"""
    m = re.search(r"FH(\d{2})-(\d{2})", fname)
    return int(m.group(1)) if m else 999


def parse_args():
    parser = argparse.ArgumentParser(description="MSM Surface (Kinki-Chubu) Theta-e & Wind Plotter")
    parser.add_argument("--init", type=str, default=None, help="初期時刻 (UTC, YYYYMMDDHH / 空文字で最新取得)")
    parser.add_argument("--max-files", type=int, default=None, help="処理する最大ファイル数 (テスト用)")
    parser.add_argument("--max-steps", type=int, default=None, help="処理する最大ステップ数 (テスト用)")
    img_group = parser.add_mutually_exclusive_group()
    img_group.add_argument("--keep-images", action="store_true", help="完了後にステップ画像を保持する")
    img_group.add_argument("--delete-images", action="store_true", help="完了後にステップ画像を削除する")
    return parser.parse_args()


def main():
    args = parse_args()

    # ユーザーによる初期時刻の指定
    if args.init is not None:
        user_input = args.init.strip()
    else:
        print("MSM GPV (近畿・中部) 相当温位・風 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新のデータを自動取得")
        print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
        try:
            user_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n操作がキャンセルされました。")
            sys.exit(0)

    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
            user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    target_files = sorted(target_files, key=parse_fh_start)
    if args.max_files is not None and args.max_files > 0:
        target_files = target_files[:args.max_files]

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    target_filenames = []
    for fname in target_files:
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        JMAUtils.download_file(url, fname, check_cfgrib=False, verify_ssl=False)
        target_filenames.append(fname)

    # 2. データの読み込み（独立サブプロセスでNetCDFに変換しメモリ枯渇を防止）
    print("データを読み込み中...")
    temp_nc_files = []
    datasets = []
    worker_id = uuid.uuid4().hex[:8]

    try:
        for idx, fname in enumerate(target_filenames):
            abs_fname = os.path.abspath(fname)
            temp_nc = os.path.abspath(f"temp_surf_kc_{worker_id}_{idx}.nc")
            temp_nc_files.append(temp_nc)

            # サブプロセスでGRIB2から安全に必要な変数を抽出しNetCDFに書き出す
            cmd = [
                sys.executable, "-c",
                f"""import xarray as xr, os, glob
fname = r'{abs_fname}'
temp_nc = r'{temp_nc}'
for f in glob.glob(fname + '*.idx*'):
    try: os.remove(f)
    except: pass
with xr.open_dataset(fname, engine='cfgrib', backend_kwargs={{'filter_by_keys': {{'typeOfLevel': 'heightAboveGround', 'level': 2}}, 'indexpath': ''}}) as ds_2m:
    ds_2m_l = ds_2m[['t', 'r']].load().drop_vars('heightAboveGround', errors='ignore')
with xr.open_dataset(fname, engine='cfgrib', backend_kwargs={{'filter_by_keys': {{'typeOfLevel': 'surface', 'shortName': 'sp'}}, 'indexpath': ''}}) as ds_sp:
    ds_sp_l = ds_sp[['sp']].load().drop_vars('surface', errors='ignore')
with xr.open_dataset(fname, engine='cfgrib', backend_kwargs={{'filter_by_keys': {{'typeOfLevel': 'heightAboveGround', 'level': 10}}, 'indexpath': ''}}) as ds_w:
    ds_w_l = ds_w[['u10', 'v10']].load().drop_vars('heightAboveGround', errors='ignore')
ds_m = xr.merge([ds_2m_l, ds_sp_l, ds_w_l], compat='override')
ds_m.to_netcdf(temp_nc)
"""
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"GRIB2抽出サブプロセスでエラーが発生しました ({fname}):\n{res.stderr}")

            # 変換後のNetCDFを親プロセスで安全に読み込む
            with xr.open_dataset(temp_nc) as ds_sub:
                ds_loaded = ds_sub.load()
            datasets.append(ds_loaded)

        ds = xr.concat(datasets, dim="step").sortby("step").sortby("latitude")
    except Exception as e:
        print(f"Read Error: {e}")
        sys.exit(1)
    finally:
        # 読み込み完了後に不要となった一時NetCDFファイルを即時削除
        for f in temp_nc_files:
            if os.path.exists(f):
                try: os.remove(f)
                except: pass

    # 相当温位 (Theta-e) の一括計算
    print("相当温位 (Theta-e) を計算中...")
    temp_k = ds['t'].values * units.K
    rh_pct = ds['r'].values * units.percent
    sp_hpa = (ds['sp'].values * units.Pa).to('hPa')
    dewpoint_all = dewpoint_from_relative_humidity(temp_k, rh_pct)
    theta_e_all = equivalent_potential_temperature(sp_hpa, temp_k, dewpoint_all).to('K').magnitude
    ds['theta_e'] = (('step', 'latitude', 'longitude'), theta_e_all)

    # 広域版 (MSM_Surface_Theta-e_Wind_forecast.py) と完全同一の色分けにするため、
    # 日本全域（経度 120〜150, 緯度 20〜50）の全ステップ最小・最大値から共通スケールを決定
    lat_vals = ds.latitude.values
    lon_vals = ds.longitude.values
    lat_mask = (lat_vals >= 20.0) & (lat_vals <= 50.0)
    lon_mask = (lon_vals >= 120.0) & (lon_vals <= 150.0)
    theta_e_region = theta_e_all[:, lat_mask, :][:, :, lon_mask]

    t_min = float(np.nanmin(theta_e_region))
    t_max = float(np.nanmax(theta_e_region))
    delta = t_max - t_min

    # 地上相当温位の等値線間隔（通常は2K、温度差が非常に小さい場合は1K）
    c_step = 1 if delta <= 12 else 2
    vmin = np.floor(t_min / c_step) * c_step
    vmax = np.ceil(t_max / c_step) * c_step
    if vmin == vmax:
        vmin -= c_step
        vmax += c_step
    theta_e_levels = np.arange(vmin, vmax + c_step, c_step)

    # 等値線ラベルの間隔（拡大図の見やすさのため 4K 間隔に固定）
    label_step = 4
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

    print(f"表示領域内の相当温位範囲 (広域版と同一基準 20-50N, 120-150E / 全ステップ): {t_min:.1f} K ～ {t_max:.1f} K (スケール: {vmin:.0f} ～ {vmax:.0f} K, 刻み: {c_step} K, ラベル刻み: {label_step} K)")

    # 3. 画像生成の準備（フォルダを破壊削除せず中身の画像のみ初期化してOneDrive競合を防止）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_Surface_Theta-e_Wind_KinkiChubu_forecast")
    os.makedirs(temp_dir, exist_ok=True)
    for old_png in glob.glob(os.path.join(temp_dir, "*.png")):
        try: os.remove(old_png)
        except: pass

    frame_files = []
    num_steps = len(ds.step)
    if args.max_steps is not None and args.max_steps > 0:
        num_steps = min(num_steps, args.max_steps)
    print(f"全 {num_steps} ステップの超高精細画像を生成中...")

    for i in range(num_steps):
        data_step = ds.isel(step=i)
        forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))

        # 変数の取得
        u10 = data_step['u10']
        v10 = data_step['v10']
        lat, lon = data_step.latitude, data_step.longitude
        theta_e = data_step['theta_e'].values

        fig = plt.figure(figsize=(12, 10))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_facecolor('white')
        # 描画範囲を近畿・中部に設定
        ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

        # 陸地・海岸線・境界線
        ax.add_feature(cfeature.LAND, facecolor='whitesmoke')
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor='black')
        ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5, edgecolor='black')

        # 都道府県境界（見やすいよう線幅を0.6に最適化）
        prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
        ax.add_feature(prefectures, linewidth=0.6, edgecolor='gray')

        # 緯度経度グリッド線・ラベルの追加
        gl = ax.gridlines(draw_labels=True, linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': 9, 'color': 'gray'}
        gl.ylabel_style = {'size': 9, 'color': 'gray'}

        # 1. 相当温位 を塗りつぶしで表示（全ステップ共通スケール）
        cf_theta = ax.contourf(lon, lat, theta_e, levels=theta_e_levels, cmap='turbo', extend='both', alpha=0.8)

        # 等相当温位線の実線を表示
        cs_theta = ax.contour(lon, lat, theta_e, levels=theta_e_levels, colors='black', linewidths=0.4, alpha=0.6)
        JMAUtils.label_contours_with_halo(ax, cs_theta, halo_width=1.8, halo_color='white', levels=label_levels, inline=True, fontsize=8, fmt='%g')

        cbar = plt.colorbar(cf_theta, orientation='vertical', pad=0.02, aspect=40, ticks=cbar_ticks, format='%g')
        cbar.set_label('Equivalent Potential Temperature (K)', fontsize=10)
        cbar.ax.tick_params(labelsize=9)

        # 2. 地上風 (10m) を矢羽根で表示
        u_kt = (u10.values * units('m/s')).to('knots').magnitude
        v_kt = (v10.values * units('m/s')).to('knots').magnitude
        skip_lat = 5
        skip_lon = 4
        ax.barbs(lon.values[::skip_lon], lat.values[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                 transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black', alpha=0.7)

        valid_time_pd = pd.to_datetime(data_step.valid_time.values)
        valid_time_str = valid_time_pd.strftime('%Y-%m-%d %H:%M UTC')
        valid_jst_str = (valid_time_pd + datetime.timedelta(hours=9)).strftime('%m/%d %H:%M JST')

        plt.title(f"MSM Surface (Kinki-Chubu): Theta-e (K), 10m Wind\nBase: {formatted_base_time} / Valid: {valid_time_str} ({valid_jst_str}) (FH{forecast_hour:02d})", fontsize=13, pad=10)
        ax.text(0.5, -0.04, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                ha='center', va='top', transform=ax.transAxes, fontsize=9, color='gray')

        frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
        safe_save_figure(fig, frame_path, dpi=300)
        frame_files.append(frame_path)
        plt.close(fig)
        print(f"Processed FH{forecast_hour:02d} ({i + 1}/{num_steps})", end='\r')

    print(f"\n画像生成完了: {len(frame_files)} 枚")

    # 4. 動画の作成（4K対応）
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Surface_Theta-e_Wind_KinkiChubu_forecast")
    os.makedirs(video_dir, exist_ok=True)
    output_video = os.path.join(video_dir, f"{base_time_str}_MSM_Surface_Theta-e_Wind_KinkiChubu.mp4")
    print(f"\n高画質動画を生成中: {output_video}")

    JMAUtils.make_video(frame_files, output_video, fps=3, max_width=3840)
    ds.close()

    # 動画生成完了後、ステップ画像の削除要否を確認
    print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
    try:
        if args.keep_images:
            delete_confirm = 'n'
        elif args.delete_images:
            delete_confirm = 'y'
        else:
            delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()

        if delete_confirm == 'y':
            safe_rmtree(temp_dir)
            print("ステップ画像を削除しました。")
        else:
            print(f"ステップ画像は保持されました: {temp_dir}")
    except (KeyboardInterrupt, EOFError):
        pass

    # 一時NetCDFファイルの削除
    for f in temp_nc_files:
        if os.path.exists(f):
            try: os.remove(f)
            except: pass

    # ダウンロードしたGRIB2ファイルの削除
    for f in target_filenames:
        if os.path.exists(f):
            try: os.remove(f)
            except: pass
        JMAUtils.cleanup_idx(f)
    print("完了しました。")


if __name__ == "__main__":
    main()
