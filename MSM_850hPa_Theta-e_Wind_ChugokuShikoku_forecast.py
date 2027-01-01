import os
import sys
import re
import time
import glob
import argparse
import subprocess
import gc
import json
import datetime
import shutil
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Windows環境でconda activate未実行時でもCartopy/PROJ/GEOSのDLLを安全に読み込む処理
if sys.platform == 'win32':
    conda_lib_bin = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(conda_lib_bin):
        os.environ['PATH'] = conda_lib_bin + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            try:
                os.add_dll_directory(conda_lib_bin)
            except OSError:
                pass

try:
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'
    matplotlib.rc('font', family='MS Gothic')

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity
    from metpy.units import units
    from jma_common_utils import JMAUtils
except (ImportError, KeyboardInterrupt) as e:
    if isinstance(e, KeyboardInterrupt):
        print("\nインポート中に中断されました。")
    else:
        print(f"Error: Missing dependency '{e.name}'.")
        print("\nPlease install required libraries by running:")
        print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    sys.exit(1)

# 1. データダウンロード・描画設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"
TARGET_LEVEL = 850
MAP_EXTENT = [129.5, 136.5, 31.8, 37.2]


def parse_fh_start(fname: str) -> int:
    """MSM ファイル名から開始予報時間 (FH) を抽出する。"""
    m = re.search(r"FH(\d{2})-(\d{2})", fname)
    return int(m.group(1)) if m else 999


def run_range_worker(fname: str):
    """
    指定ファイルにおける全ステップの日本周辺領域（緯度20-50N, 経度120-150E）の
    850hPa相当温位の最小・最大値を計算し、広域版と完全同一のカラースケールを算出してJSON出力する専用ワーカー。
    """
    t_min_all = float('inf')
    t_max_all = float('-inf')
    n_steps = 1

    keys_t: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': 't'}
    keys_r: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': 'r'}

    try:
        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': keys_t,
            'indexpath': ''
        }) as ds_t, xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': keys_r,
            'indexpath': ''
        }) as ds_r:
            n_steps = len(ds_t.step) if 'step' in ds_t.dims else 1

            for s in range(n_steps):
                da_t = ds_t['t'].isel(step=s) if 'step' in ds_t.dims else ds_t['t']
                da_r = ds_r['r'].isel(step=s) if 'step' in ds_r.dims else ds_r['r']

                # 広域版と完全同一の集計領域（緯度20-50, 経度120-150）で抽出
                sub_t = da_t.sortby("latitude").sel(latitude=slice(20.0, 50.0), longitude=slice(120.0, 150.0)).load()
                sub_r = da_r.sortby("latitude").sel(latitude=slice(20.0, 50.0), longitude=slice(120.0, 150.0)).load()

                temp_k = sub_t.values * units.K
                rh_pct = np.clip(sub_r.fillna(0.1).values, 0.1, 100.0) * units.percent
                dew_k = dewpoint_from_relative_humidity(temp_k, rh_pct)
                theta_e_arr = equivalent_potential_temperature(TARGET_LEVEL * units.hPa, temp_k, dew_k).to('K').magnitude

                t_min_all = min(t_min_all, float(np.nanmin(theta_e_arr)))
                t_max_all = max(t_max_all, float(np.nanmax(theta_e_arr)))

                del da_t, da_r, sub_t, sub_r, temp_k, rh_pct, dew_k, theta_e_arr
                gc.collect()
    finally:
        JMAUtils.cleanup_idx(fname)
        gc.collect()

    res = {
        't_min': t_min_all,
        't_max': t_max_all,
        'file_steps': {str(fname): n_steps}
    }
    print("RANGE_RESULT_JSON:" + json.dumps(res))


def run_worker(fname: str, start_step: int, num_steps: int, temp_dir: str, global_idx: int, base_time_str: str,
               vmin: float | None, vmax: float | None, c_step: float | None,
               label_step: float | None, tick_step: float | None):
    """
    指定ファイルの複数ステップの画像を一括生成するワーカー（中国・四国領域）。
    """
    if vmin is None or vmax is None or c_step is None or label_step is None or tick_step is None:
        raise ValueError("スケールパラメータ (vmin, vmax, c_step, label_step, tick_step) は必須です。")

    sub_vars: dict[str, xr.DataArray] = {}
    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    try:
        required_vars = ['t', 'r', 'u', 'v']
        end_step = None
        for vn in required_vars:
            keys_v: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'level': TARGET_LEVEL, 'shortName': vn}
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': keys_v,
                'indexpath': ''
            }) as ds_v:
                if vn in ds_v:
                    if 'step' in ds_v.dims:
                        if end_step is None:
                            end_step = min(start_step + max(1, num_steps), len(ds_v.step))
                        da = ds_v[vn].isel(step=slice(start_step, end_step))
                    else:
                        da = ds_v[vn]
                    sub_da = da.sortby("latitude").sel(latitude=slice(31.0, 38.0), longitude=slice(128.5, 137.5)).load()
                    sub_vars[vn] = sub_da
                    del da

        if len(sub_vars) < len(required_vars):
            print(f"エラー: 必須変数の読み込みに失敗しました ({fname}, steps={start_step}..{start_step + num_steps - 1})")
            sys.exit(1)

        theta_e_levels = np.arange(vmin, vmax + c_step, c_step)
        label_levels = np.arange(np.ceil(vmin / label_step) * label_step, vmax + 0.1, label_step)
        tick_start = np.ceil(vmin / tick_step) * tick_step
        cbar_ticks: list[float] = np.arange(tick_start, vmax + 0.1, tick_step).tolist()

        n_local = len(sub_vars['t'].step) if 'step' in sub_vars['t'].dims else 1

        for offset in range(n_local):
            cur_global_idx = global_idx + offset
            t_da = sub_vars['t'].isel(step=offset) if 'step' in sub_vars['t'].dims else sub_vars['t']
            r_da = sub_vars['r'].isel(step=offset) if 'step' in sub_vars['r'].dims else sub_vars['r']
            u_da = sub_vars['u'].isel(step=offset) if 'step' in sub_vars['u'].dims else sub_vars['u']
            v_da = sub_vars['v'].isel(step=offset) if 'step' in sub_vars['v'].dims else sub_vars['v']

            lat = t_da['latitude'].values
            lon = t_da['longitude'].values

            temp_k = t_da.values * units.K
            rh_pct = np.clip(r_da.fillna(0.1).values, 0.1, 100.0) * units.percent
            dew_k = dewpoint_from_relative_humidity(temp_k, rh_pct)
            theta_e = equivalent_potential_temperature(TARGET_LEVEL * units.hPa, temp_k, dew_k).to('K').magnitude

            u_kt = (u_da.values * units('m/s')).to('knots').magnitude
            v_kt = (v_da.values * units('m/s')).to('knots').magnitude

            forecast_hour = int(t_da.step.values / np.timedelta64(1, 'h')) if 'step' in t_da.coords else 0
            valid_time_str = JMAUtils.format_valid_time_jst(t_da.valid_time)

            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

            ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.5, edgecolor='black', zorder=3)
            ax.add_feature(cfeature.BORDERS.with_scale('10m'), linestyle=':', edgecolor='black', zorder=3)

            prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
            ax.add_feature(prefectures, linewidth=0.3, edgecolor='gray', zorder=3)

            cf_theta = ax.contourf(lon, lat, theta_e, levels=theta_e_levels, cmap='turbo', extend='both', zorder=1)

            cs_theta = ax.contour(lon, lat, theta_e, levels=theta_e_levels, colors='black', linewidths=0.5, zorder=4)
            JMAUtils.label_contours_with_halo(
                ax, cs_theta, halo_width=1.8, halo_color='white',
                levels=label_levels, inline=True, fontsize=8, fmt='%d'
            )

            cbar = plt.colorbar(cf_theta, orientation='vertical', pad=0.02, aspect=40, ticks=cbar_ticks, format='%g')
            cbar.set_label('Equivalent Potential Temperature (K)')

            skip_lat = 2
            skip_lon = 2
            ax.barbs(lon[::skip_lon], lat[::skip_lat], u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                     transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black', zorder=5)

            plt.title(f"MSM {TARGET_LEVEL}hPa (Chugoku-Shikoku): Theta-e & Wind\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14)
            ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                    ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')

            frame_path = os.path.join(temp_dir, f"frame_{cur_global_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=300)
            plt.close(fig)
            plt.close('all')
            print(f"  Generated: frame_{cur_global_idx:03d}.png (FH{forecast_hour:02d}, {valid_time_str})", flush=True)
    finally:
        sub_vars.clear()
        gc.collect()


def run_manager(args):
    if args.init is not None:
        user_input = args.init.strip()
    else:
        print(f"MSM GPV {TARGET_LEVEL}hPa 相当温位・風 (中国・四国) 予想図 生成ツール")
        print("MSM GPV 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新のデータを自動取得")
        print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
        while True:
            try:
                user_input = input(">> ").strip()
                if not user_input or (user_input.isdigit() and len(user_input) in [10, 12]):
                    break
                print("エラー: 初期時刻は 'YYYYMMDDHH' 形式（数字10桁）で入力してください。")
            except (EOFError, KeyboardInterrupt):
                print("\n操作がキャンセルされました。")
                sys.exit(0)

    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
    except Exception as e:
        print(f"Error getting GRIB URL: {e}")
        sys.exit(1)

    target_files = sorted(target_files, key=JMAUtils.parse_fh_start)
    if args.max_files is not None and args.max_files > 0:
        target_files = target_files[:args.max_files]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", f"MSM_{TARGET_LEVEL}hPa_Theta-e_Wind_ChugokuShikoku_forecast")
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", f"MSM_{TARGET_LEVEL}hPa_Theta-e_Wind_ChugokuShikoku_forecast")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    downloaded_files: set[str] = set()

    try:
        downloaded_target_paths: list[str] = []
        print(f"\nMSM GPV ({TARGET_LEVEL}hPa) データをダウンロード中...")
        for fname in target_files:
            url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
            save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
            if save_path:
                downloaded_files.add(str(save_path))
                downloaded_target_paths.append(str(save_path))

        if not downloaded_target_paths:
            print("エラー: データのダウンロードに失敗しました。")
            sys.exit(1)

        print("\n表示領域内 (広域版と同一基準: 20-50N, 120-150E) の相当温位範囲 (全ステップ) を解析中...")
        t_min_all = float('inf')
        t_max_all = float('-inf')
        file_steps: dict[str, int] = {}

        for p_idx, save_path in enumerate(downloaded_target_paths):
            print(f"  [{p_idx + 1}/{len(downloaded_target_paths)}] 相当温位範囲を解析中 ({os.path.basename(save_path)})...", flush=True)
            range_cmd = [
                sys.executable, __file__, "--range_worker",
                "--fname", str(save_path)
            ]
            range_proc = subprocess.run(range_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if range_proc.returncode != 0:
                print(f"エラー: 相当温位範囲の取得に失敗しました ({os.path.basename(save_path)}):\n{range_proc.stderr}")
                sys.exit(1)

            range_result = None
            for line in range_proc.stdout.splitlines():
                if line.startswith("RANGE_RESULT_JSON:"):
                    range_result = json.loads(line.replace("RANGE_RESULT_JSON:", ""))
                    break

            if not range_result:
                print(f"エラー: 相当温位範囲の取得結果をパースできませんでした ({os.path.basename(save_path)})。")
                sys.exit(1)

            t_min_all = min(t_min_all, range_result['t_min'])
            t_max_all = max(t_max_all, range_result['t_max'])
            file_steps.update(range_result['file_steps'])

        delta = t_max_all - t_min_all

        # 気圧面相当温位の等値線間隔（通常は2K、温度差が非常に小さい場合は1K）
        c_step = 1.0 if delta <= 12 else 2.0
        vmin = float(np.floor(t_min_all / c_step) * c_step)
        vmax = float(np.ceil(t_max_all / c_step) * c_step)
        if vmin == vmax:
            vmin -= c_step
            vmax += c_step

        # 等値線ラベルの間隔（拡大図の見やすさのため 4K 固定、c_step==1K のみ 2K）
        label_step = 2.0 if c_step == 1.0 else 4.0

        # カラーバーの目盛り
        if delta <= 10:
            tick_step = 1.0
        elif delta <= 20:
            tick_step = 2.0
        elif delta <= 40:
            tick_step = 5.0
        else:
            tick_step = 10.0

        print(f"相当温位共通スケール: {t_min_all:.1f} K ～ {t_max_all:.1f} K (スケール: {vmin:.0f} ～ {vmax:.0f} K, 刻み: {c_step:.0f} K, ラベル刻み: {label_step:.0f} K, 目盛り: {tick_step:.0f} K)")

        global_step_idx = 0
        total_steps = sum(file_steps.values())
        if args.max_steps is not None and args.max_steps > 0:
            total_steps = min(total_steps, args.max_steps)
        print(f"\n子プロセスで画像を生成中 (全 {total_steps} ステップ)...", flush=True)

        for save_path in downloaded_target_paths:
            if args.max_steps is not None and args.max_steps > 0 and global_step_idx >= args.max_steps:
                break
            num_file_steps = file_steps.get(save_path, 1)
            steps_to_run = num_file_steps
            if args.max_steps is not None and args.max_steps > 0:
                steps_to_run = min(steps_to_run, args.max_steps - global_step_idx)
            if steps_to_run <= 0:
                break
            try:
                print(f"  [{global_step_idx + 1}..{global_step_idx + steps_to_run}/{total_steps}] {steps_to_run}/{num_file_steps} ステップ一括処理中 ({os.path.basename(save_path)})...", flush=True)
                worker_cmd = [
                    sys.executable, __file__,
                    "--worker",
                    "--fname", str(save_path),
                    "--start_step", "0",
                    "--num_steps", str(steps_to_run),
                    "--temp_dir", temp_dir,
                    "--global_idx", str(global_step_idx),
                    "--base_time_str", base_time_str,
                    "--vmin", str(vmin),
                    "--vmax", str(vmax),
                    "--c_step", str(c_step),
                    "--label_step", str(label_step),
                    "--tick_step", str(tick_step)
                ]
                subprocess.run(worker_cmd, check=True)
                global_step_idx += steps_to_run
            finally:
                if os.path.exists(save_path):
                    os.remove(save_path)
                JMAUtils.cleanup_idx(save_path)

        # 動画の作成
        png_list = sorted(glob.glob(os.path.join(temp_dir, "frame_*.png")))
        if png_list:
            output_video = os.path.join(video_dir, f"{base_time_str}_MSM{TARGET_LEVEL}hPa_Theta-e_Wind_ChugokuShikoku.mp4")
            print(f"\n動画を生成中: {output_video}")
            JMAUtils.make_video(png_list, output_video, fps=3)

        if glob.glob(os.path.join(temp_dir, "*.png")):
            if args.keep_images:
                delete_confirm = 'n'
            elif args.delete_images:
                delete_confirm = 'y'
            else:
                try:
                    delete_confirm = input(f"\nステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    delete_confirm = 'n'

            if delete_confirm == 'y':
                time.sleep(1)
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("ステップ画像を削除しました。")
            else:
                print(f"ステップ画像は保持されました: {temp_dir}")

        print("完了しました。")

    finally:
        gc.collect()
        time.sleep(0.5)
        for fpath in downloaded_files:
            if fpath and os.path.exists(fpath):
                try:
                    os.remove(fpath)
                    JMAUtils.cleanup_idx(fpath)
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser(description=f"MSM {TARGET_LEVEL}hPa Theta-e & Wind (Chugoku-Shikoku) forecast tool")
    parser.add_argument("--range_worker", action="store_true", help="Run range extraction worker")
    parser.add_argument("--worker", action="store_true", help="Run file-batch rendering worker")
    parser.add_argument("--fname", type=str, help="Target GRIB2 file path")
    parser.add_argument("--start_step", type=int, default=0, help="Start step index within file")
    parser.add_argument("--num_steps", type=int, default=1, help="Number of steps to render in batch")
    parser.add_argument("--temp_dir", type=str, help="Directory to save frame images")
    parser.add_argument("--global_idx", type=int, default=0, help="Global frame index")
    parser.add_argument("--base_time_str", type=str, help="Base time string YYYYMMDDHHMMSS")
    parser.add_argument("--vmin", type=float, help="Scale minimum")
    parser.add_argument("--vmax", type=float, help="Scale maximum")
    parser.add_argument("--c_step", type=float, help="Contour step")
    parser.add_argument("--label_step", type=float, help="Contour label step")
    parser.add_argument("--tick_step", type=float, help="Colorbar tick step")
    parser.add_argument("--init", type=str, default=None, help="初期時刻 (UTC, YYYYMMDDHH / 空文字で最新取得)")
    parser.add_argument("--max-files", type=int, default=None, help="処理する最大ファイル数 (テスト用)")
    parser.add_argument("--max-steps", type=int, default=None, help="処理する最大ステップ数 (テスト用)")
    img_group = parser.add_mutually_exclusive_group()
    img_group.add_argument("--keep-images", action="store_true", help="完了後にステップ画像を保持する")
    img_group.add_argument("--delete-images", action="store_true", help="完了後にステップ画像を削除する")

    args = parser.parse_args()

    if args.range_worker:
        if not args.fname:
            print("Error: --fname is required for --range_worker")
            sys.exit(1)
        run_range_worker(args.fname)
    elif args.worker:
        if not args.fname or not args.temp_dir or not args.base_time_str:
            print("Error: --fname, --temp_dir, and --base_time_str are required for --worker")
            sys.exit(1)
        run_worker(
            fname=args.fname,
            start_step=args.start_step,
            num_steps=args.num_steps,
            temp_dir=args.temp_dir,
            global_idx=args.global_idx,
            base_time_str=args.base_time_str,
            vmin=args.vmin,
            vmax=args.vmax,
            c_step=args.c_step,
            label_step=args.label_step,
            tick_step=args.tick_step
        )
    else:
        run_manager(args)


if __name__ == '__main__':
    main()
