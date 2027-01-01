import os
import sys

if sys.platform == "win32":
    _conda_lib_bin = os.path.join(sys.prefix, "Library", "bin")
    if os.path.isdir(_conda_lib_bin):
        os.environ["PATH"] = _conda_lib_bin + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(_conda_lib_bin)
            except OSError:
                pass

import re
import time
import glob
import argparse
import subprocess
import gc
import datetime
import shutil
import traceback
import json
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    import matplotlib.colors as mcolors
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'
    matplotlib.rc('font', family='MS Gothic')

    import matplotlib.ticker as mticker
    import metpy.calc as mpcalc
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity, potential_temperature
    from metpy.plots import SkewT
    from metpy.units import units
    from jma_common_utils import JMAUtils
    try:
        import dask
        dask.config.set(scheduler='synchronous')
    except Exception:
        pass
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("pip install xarray cfgrib metpy matplotlib requests beautifulsoup4 opencv-python scipy")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"


def parse_fh_start(fname: str) -> int:
    """MSM ファイル名から開始予報時間 (FH) を抽出する。"""
    m = re.search(r"FH(\d{2})-(\d{2})", fname)
    return int(m.group(1)) if m else 999


def _label_contours_if_present(ax, cs, halo_width=None, **kwargs):
    """等値線が存在する場合のみラベルを付与し、枠外はみ出し防止と白縁取りを設定する。"""
    if cs is None or not hasattr(cs, "allsegs"):
        return
    if any(len(segs) > 0 for segs in cs.allsegs):
        try:
            clbls = ax.clabel(cs, **kwargs)
            if clbls:
                if halo_width is not None:
                    plt.setp(
                        clbls,
                        clip_on=True,
                        path_effects=[pe.withStroke(linewidth=halo_width, foreground='white')]
                    )
                else:
                    plt.setp(clbls, clip_on=True)
        except Exception:
            pass


def _compute_freezing_level_text(p_air_hpa: np.ndarray, t_air_c: np.ndarray) -> str:
    """実大気層プロファイル（低層→上層の順）から 0℃ 高度または暖気層（ウォームノーズ）を算出する。"""
    if p_air_hpa.size == 0 or t_air_c.size == 0:
        return "0°C Level: N/A"

    if np.all(t_air_c < 0.0):
        return "0°C Level: Surface (< 0°C)"

    if t_air_c[0] <= 0.0:
        k_max = int(np.argmax(t_air_c))
        return f"0°C Warm Nose: +{t_air_c[k_max]:.1f}°C ({p_air_hpa[k_max]:.0f} hPa)"

    for k in range(len(t_air_c) - 1):
        if t_air_c[k] >= 0.0 and t_air_c[k + 1] < 0.0:
            frac = float(t_air_c[k] / (t_air_c[k] - t_air_c[k + 1]))
            log_p_frz = float(np.log(p_air_hpa[k]) + frac * (np.log(p_air_hpa[k + 1]) - np.log(p_air_hpa[k])))
            p_frz = float(np.exp(log_p_frz))
            try:
                z_frz = float(mpcalc.pressure_to_height_std(p_frz * units.hPa).to('m').magnitude)
                return f"0°C Level: {p_frz:.0f} hPa (~{z_frz:.0f} m)"
            except Exception:
                return f"0°C Level: {p_frz:.0f} hPa"

    return "0°C Level: Above 100 hPa"


def _compute_theta_e_clean(p_hpa_arr, temp_k_arr, rh_raw_arr):
    """RH が有効な層のみ相当温位を計算し、上層欠損域 (300 hPa 以高) は乾燥温位 Theta へ収束させる。"""
    rh_float = np.asarray(rh_raw_arr, dtype=float)
    valid_mask = np.isfinite(rh_float)
    rh_safe = np.where(valid_mask, np.clip(rh_float, 0.1, 100.0), 50.0) * units.percent
    theta_all = potential_temperature(p_hpa_arr, temp_k_arr).magnitude
    theta_e_all = equivalent_potential_temperature(
        p_hpa_arr, temp_k_arr, dewpoint_from_relative_humidity(temp_k_arr, rh_safe)
    ).magnitude
    return np.where(valid_mask, theta_e_all, theta_all)


def run_manager(init_arg=None, lat_arg=None, lon_arg=None, max_files=None, max_steps=None, keep_images=False, delete_images=False):
    print("MSM 地点解析ツール: 東西・南北断面図 (上昇流ハッチ付) & エマグラム (+相当温位)")

    # 1. 時刻の指定
    if init_arg is not None:
        user_input = init_arg.strip()
        if user_input and not (user_input.isdigit() and len(user_input) in [10, 12]):
            print(f"エラー: 初期時刻 '{user_input}' の形式が正しくありません (YYYYMMDDHH または YYYYMMDDHHMM)。")
            sys.exit(1)
    else:
        print("MSM GPV 初期時刻の指定 (UTC) [Enter:最新 / YYYYMMDDHH]")
        while True:
            try:
                user_input = input(">> ").strip()
                if not user_input or (user_input.isdigit() and len(user_input) in [10, 12]):
                    break
                print("エラー: 形式が正しくありません。")
            except KeyboardInterrupt:
                print("\n操作がキャンセルされました。")
                sys.exit(0)

    # 2. 緯度・経度の指定
    if lat_arg is not None or lon_arg is not None or init_arg is not None:
        target_lat = float(lat_arg) if lat_arg is not None else 35.0
        target_lon = float(lon_arg) if lon_arg is not None else 135.0
    else:
        print("\n解析対象の緯度・経度を指定してください")
        try:
            lat_input = input("Latitude (20-50) [Default: 35.0] >> ").strip()
            target_lat = float(lat_input) if lat_input else 35.0
            lon_input = input("Longitude (120-150) [Default: 135.0] >> ").strip()
            target_lon = float(lon_input) if lon_input else 135.0
        except (ValueError, KeyboardInterrupt) as e:
            if isinstance(e, KeyboardInterrupt):
                print("\n操作がキャンセルされました。")
                sys.exit(0)
            target_lat, target_lon = 35.0, 135.0
            print("入力エラーのためデフォルト値を使用します。")

    # 確認プロンプト: 非対話指定(--init)がない場合のみ確認を求める
    print("\n以下の設定で処理を開始します。")
    print(f"  初期時刻: {'最新' if not user_input else user_input} UTC")
    print(f"  解析地点: 緯度 {target_lat}°N, 経度 {target_lon}°E")

    if init_arg is None:
        try:
            confirm = input("続行するには Enter を押してください。中止する場合は 'n' を入力してください >> ").strip().lower()
            if confirm == 'n':
                print("処理が中止されました。")
                sys.exit(0)
        except KeyboardInterrupt:
            print("\n操作がキャンセルされました。")
            sys.exit(0)

    downloaded_files: set[str] = set()

    try:
        try:
            rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
                user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
            )
        except Exception as e:
            print(f"Error getting URL info: {e}")
            sys.exit(1)

        # 予報時刻 (FH) 順に明示ソート
        target_files = sorted(target_files, key=parse_fh_start)
        if max_files is not None and max_files > 0:
            target_files = target_files[:max_files]

        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")

        # ひとつ前の初期時刻のデータを取得 (【案B】FH00の上昇流に FT=03 第一推定値を利用)
        prev_time_dt = base_time_dt - datetime.timedelta(hours=3)
        prev_fname_path = None
        print("ひとつ前の初期時刻のデータを取得中 (FH00上昇流: FT=03第一推定値用)...")
        try:
            prev_rel_path, _, prev_target_files = JMAUtils.get_remote_url_info(
                prev_time_dt.strftime("%Y%m%d%H%M"), model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
            )
            prev_file = next((f for f in prev_target_files if "_FH00-" in f), prev_target_files[0] if prev_target_files else None)
            if prev_file:
                prev_url = f"{BASE_ARCHIVE_URL}{prev_rel_path}/{prev_file}"
                prev_dl = JMAUtils.download_file(prev_url, prev_file, verify_ssl=False)
                if prev_dl:
                    prev_fname_path = str(prev_dl)
                    downloaded_files.add(prev_fname_path)
        except Exception as e:
            print(f"Warning: 前時刻データの取得に失敗しました (FH00上昇流は現ランFH03等で代替します): {e}")

        script_dir = os.path.dirname(os.path.abspath(__file__))
        script_name = os.path.splitext(os.path.basename(__file__))[0]
        temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", script_name)
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
        os.makedirs(temp_dir, exist_ok=True)

        print(f"解析を開始: {target_lat}N, {target_lon}E")

        # ターゲットファイルのダウンロード
        downloaded_target_paths: list[str] = []
        for fname in target_files:
            url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
            save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
            if save_path:
                save_path_str = str(save_path)
                downloaded_files.add(save_path_str)
                downloaded_target_paths.append(save_path_str)

        if not downloaded_target_paths:
            print("エラー: データのダウンロードに失敗しました。")
            sys.exit(1)

        # 地形プロファイル（地上気圧）の2Dキャッシュ処理（先頭 Lsurf から作成後に即削除）
        terrain_2d_cache_path = os.path.join(temp_dir, f"terrain_2d_{target_lat:.2f}N_{target_lon:.2f}E.npy")
        first_fname = target_files[0]
        surf_fname = JMAUtils.get_msm_surf_filename(first_fname)
        surf_url = f"{BASE_ARCHIVE_URL}{rel_path}/{surf_fname}"
        try:
            surf_save_path = JMAUtils.download_file(surf_url, surf_fname, check_cfgrib=False, verify_ssl=False)
            if surf_save_path:
                surf_path_str = str(surf_save_path)
                downloaded_files.add(surf_path_str)
                idx_sp = f"{surf_path_str}.sp.idx"
                sp_keys: dict[str, str | int] = {'typeOfLevel': 'surface', 'shortName': 'sp'}
                try:
                    with xr.open_dataset(surf_path_str, engine="cfgrib", backend_kwargs={
                        'filter_by_keys': sp_keys,
                        'indexpath': idx_sp
                    }) as ds_sp_cache:
                        lat_range = slice(target_lat - 2.5, target_lat + 2.5)
                        lon_range = slice(target_lon - 2.5, target_lon + 2.5)
                        sp_raw = ds_sp_cache['sp'].isel(step=0).load() if 'step' in ds_sp_cache.dims else ds_sp_cache['sp'].load()
                        sp_data_cache = sp_raw.sortby("latitude").sel(latitude=lat_range, longitude=lon_range)
                        sp_hpa_cache_2d = sp_data_cache / 100.0
                        np.save(terrain_2d_cache_path, sp_hpa_cache_2d.values)
                        np.save(terrain_2d_cache_path.replace(".npy", "_lat.npy"), sp_data_cache.latitude.values)
                        np.save(terrain_2d_cache_path.replace(".npy", "_lon.npy"), sp_data_cache.longitude.values)
                        del sp_raw, sp_data_cache
                finally:
                    JMAUtils.cleanup_idx(f"{surf_path_str}.sp")
                    if os.path.exists(surf_path_str):
                        try:
                            os.remove(surf_path_str)
                            JMAUtils.cleanup_idx(surf_path_str)
                        except Exception:
                            pass
        except Exception as e:
            print(f"Warning: 地形データの取得・キャッシュに失敗しました: {e}")

        # 表示領域（±1.6度）の相当温位範囲をファイル単位サブプロセスで取得（共通スケール決定）
        print("表示領域内の相当温位範囲 (全ステップ) を取得中...")
        t_min_all = float('inf')
        t_max_all = float('-inf')
        file_steps: dict[str, int] = {}

        for p_idx, save_path_str in enumerate(downloaded_target_paths):
            print(f"  [{p_idx + 1}/{len(downloaded_target_paths)}] 相当温位範囲を解析中 ({os.path.basename(save_path_str)})...", flush=True)
            range_cmd = [
                sys.executable, __file__, "--range_worker",
                "--fname", save_path_str,
                "--lat", str(target_lat),
                "--lon", str(target_lon)
            ]
            range_proc = subprocess.run(range_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if range_proc.returncode != 0:
                print(f"エラー: 相当温位範囲の取得に失敗しました ({os.path.basename(save_path_str)}):\n{range_proc.stderr}")
                sys.exit(1)

            range_result = None
            for line in range_proc.stdout.splitlines():
                if line.startswith("RANGE_RESULT_JSON:"):
                    range_result = json.loads(line.replace("RANGE_RESULT_JSON:", ""))
                    break

            if not range_result:
                print(f"エラー: 相当温位範囲の取得結果をパースできませんでした ({os.path.basename(save_path_str)})。")
                sys.exit(1)

            t_min_all = min(t_min_all, range_result['t_min'])
            t_max_all = max(t_max_all, range_result['t_max'])
            file_steps.update(range_result['file_steps'])

        delta = t_max_all - t_min_all
        c_step = 1 if delta <= 12 else 2
        vmin = float(np.floor(t_min_all / c_step) * c_step)
        vmax = float(np.ceil(t_max_all / c_step) * c_step)
        if vmin == vmax:
            vmin -= c_step
            vmax += c_step

        label_step = 2 if c_step == 1 else (4 if delta <= 40 else 8)
        if delta <= 10:
            tick_step = 1
        elif delta <= 20:
            tick_step = 2
        elif delta <= 40:
            tick_step = 5
        else:
            tick_step = 10

        print(f"表示領域内の相当温位範囲 (全ステップ): {t_min_all:.1f} K ～ {t_max_all:.1f} K (スケール: {vmin:.0f} ～ {vmax:.0f} K, 刻み: {c_step} K)")

        raw_total_steps = sum(file_steps.values())
        total_steps = min(raw_total_steps, max_steps) if (max_steps is not None and max_steps > 0) else raw_total_steps

        # ファイル単位でサブプロセスを起動して高速化しつつメモリ隔離を維持
        print(f"\n画像生成を開始します (全 {total_steps} ステップ / {len(downloaded_target_paths)} ファイル)...", flush=True)
        global_step_idx = 0
        for f_idx, save_path_str in enumerate(downloaded_target_paths):
            if max_steps is not None and max_steps > 0 and global_step_idx >= max_steps:
                break
            num_file_steps = file_steps.get(save_path_str, 1)
            steps_to_run = num_file_steps
            if max_steps is not None and max_steps > 0:
                steps_to_run = min(num_file_steps, max_steps - global_step_idx)

            print(
                f"[ファイル {f_idx + 1}/{len(downloaded_target_paths)}] "
                f"{os.path.basename(save_path_str)} ({steps_to_run}/{num_file_steps} ステップ) を処理中...",
                flush=True
            )
            t_file_start = time.time()
            try:
                worker_cmd = [
                    sys.executable, __file__, "--worker",
                    "--fname", save_path_str,
                    "--start_step", "0",
                    "--num_steps", str(steps_to_run),
                    "--temp_dir", temp_dir,
                    "--global_idx", str(global_step_idx),
                    "--base_time_str", base_time_str,
                    "--lat", str(target_lat),
                    "--lon", str(target_lon),
                    "--vmin", str(vmin),
                    "--vmax", str(vmax),
                    "--c_step", str(c_step),
                    "--label_step", str(label_step),
                    "--tick_step", str(tick_step),
                    "--terrain_cache", str(terrain_2d_cache_path)
                ]
                if f_idx == 0 and prev_fname_path:
                    worker_cmd.extend(["--prev_fname", prev_fname_path])
                res = subprocess.run(worker_cmd)
                if res.returncode != 0:
                    print(f"エラー: ファイル {os.path.basename(save_path_str)} の画像生成に失敗しました (終了コード: {res.returncode})。")
                    sys.exit(1)
                print(f"  -> 完了 ({time.time() - t_file_start:.1f} 秒)", flush=True)
                global_step_idx += steps_to_run
            finally:
                # 処理済み L-pall ファイルとインデックスを逐次削除
                JMAUtils.cleanup_idx(save_path_str)
                if os.path.exists(save_path_str):
                    try:
                        os.remove(save_path_str)
                    except Exception:
                        pass
                # ファイル 0 処理完了後に前時刻ファイルも即削除
                if f_idx == 0 and prev_fname_path:
                    JMAUtils.cleanup_idx(prev_fname_path)
                    if os.path.exists(prev_fname_path):
                        try:
                            os.remove(prev_fname_path)
                        except Exception:
                            pass
                    prev_fname_path = None

        # 動画作成（東西断面、南北断面、エマグラムの3種類）
        video_root = os.path.join(os.path.dirname(script_dir), "03_MP4", script_name)
        os.makedirs(video_root, exist_ok=True)

        for ptype in ["zonal", "meridional", "emagram"]:
            png_list = sorted(glob.glob(os.path.join(temp_dir, f"plot_{ptype}_*.png")))
            if png_list:
                out_v = os.path.join(video_root, f"{base_time_str}_{ptype}_{target_lat}N_{target_lon}E.mp4")
                print(f"動画を生成中: {out_v}")
                JMAUtils.make_video(png_list, out_v, fps=3)

        # 地形キャッシュ (.npy) の自動削除
        for f in glob.glob(os.path.join(temp_dir, "terrain_2d_*.npy")):
            try:
                os.remove(f)
            except Exception:
                pass

        # ステップ画像の削除確認
        if glob.glob(os.path.join(temp_dir, "*.png")):
            if delete_images:
                time.sleep(1)
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("ステップ画像を削除しました。")
            elif keep_images:
                print(f"ステップ画像を保持しました: {temp_dir}")
            else:
                delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
                if delete_confirm == 'y':
                    time.sleep(1)
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    print("ステップ画像を削除しました。")
        print("完了しました。")

    finally:
        gc.collect()
        time.sleep(0.5)
        for fpath in downloaded_files:
            if fpath and os.path.exists(fpath):
                deleted = False
                for _ in range(3):
                    try:
                        os.remove(fpath)
                        JMAUtils.cleanup_idx(fpath)
                        deleted = True
                        break
                    except Exception:
                        gc.collect()
                        time.sleep(0.5)
                if not deleted and os.path.exists(fpath):
                    try:
                        os.remove(fpath)
                        JMAUtils.cleanup_idx(fpath)
                    except Exception as e:
                        print(f"Warning: Could not delete file {fpath}: {e}")
            else:
                JMAUtils.cleanup_idx(fpath)


def run_range_worker(paths_json, target_lat, target_lon, fname=None):
    """表示領域（±1.6度）における相当温位の最小・最大値をJSON形式で出力する専用ワーカー。"""
    if fname:
        target_paths = [fname]
    elif paths_json:
        target_paths = json.loads(paths_json)
    else:
        target_paths = []
    lat_slice_margin = 1.6
    lat_slice = slice(target_lat - lat_slice_margin, target_lat + lat_slice_margin)
    lon_slice = slice(target_lon - lat_slice_margin, target_lon + lat_slice_margin)

    t_min_all = float('inf')
    t_max_all = float('-inf')
    file_steps: dict[str, int] = {}

    t_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}
    r_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 'r'}

    for save_path in target_paths:
        idx_t = f"{save_path}.t.idx"
        idx_r = f"{save_path}.r.idx"
        try:
            with xr.open_dataset(save_path, engine="cfgrib", backend_kwargs={
                'filter_by_keys': t_keys,
                'indexpath': idx_t
            }) as ds_t, xr.open_dataset(save_path, engine="cfgrib", backend_kwargs={
                'filter_by_keys': r_keys,
                'indexpath': idx_r
            }) as ds_r:
                n_steps = len(ds_t.step) if 'step' in ds_t.dims else 1
                file_steps[str(save_path)] = n_steps

                for s in range(n_steps):
                    da_t = ds_t['t'].isel(step=s).load() if 'step' in ds_t.dims else ds_t['t'].load()
                    da_r = ds_r['r'].isel(step=s).load() if 'step' in ds_r.dims else ds_r['r'].load()

                    sub_t = da_t.sortby("latitude").sel(latitude=lat_slice, longitude=lon_slice).sortby("isobaricInhPa", ascending=False)
                    sub_r = da_r.sortby("latitude").sel(latitude=lat_slice, longitude=lon_slice).sortby("isobaricInhPa", ascending=False)
                    del da_t, da_r

                    p_levels = sub_t.isobaricInhPa.values
                    dims_t = sub_t.dims
                    p_shape = [1] * len(dims_t)
                    p_dim_idx = dims_t.index('isobaricInhPa')
                    p_shape[p_dim_idx] = len(p_levels)
                    p_arr = p_levels.reshape(p_shape) * units.hPa

                    temp_k = sub_t.values * units.K
                    rh_raw = sub_r.reindex(isobaricInhPa=sub_t.isobaricInhPa).values
                    theta_e_arr = _compute_theta_e_clean(p_arr, temp_k, rh_raw)

                    del sub_t, sub_r, temp_k, rh_raw

                    t_min_all = min(t_min_all, float(np.nanmin(theta_e_arr)))
                    t_max_all = max(t_max_all, float(np.nanmax(theta_e_arr)))
                    del theta_e_arr
                    gc.collect()
        finally:
            gc.collect()

    res = {
        't_min': t_min_all,
        't_max': t_max_all,
        'file_steps': file_steps
    }
    print("RANGE_RESULT_JSON:" + json.dumps(res))


def _load_fh00_updraft(fname, prev_fname, lat_range, lon_range, target_levels):
    """FH00 の上昇流を前時刻ラン FT=03（第一推定値）、または現ラン FH03 で代替取得する。"""
    w_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 'w'}

    if prev_fname and prev_fname != "None" and os.path.exists(prev_fname):
        try:
            idx_prev_w = f"{prev_fname}.w.idx"
            with xr.open_dataset(prev_fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': w_keys,
                'indexpath': idx_prev_w
            }) as ds_pw:
                if 'w' in ds_pw:
                    if 'step' in ds_pw.dims and np.timedelta64(3, 'h') in ds_pw.step.values:
                        da_pw = ds_pw['w'].sel(step=np.timedelta64(3, 'h')).load()
                    elif 'step' in ds_pw.dims:
                        da_pw = ds_pw['w'].isel(step=0).load()
                    else:
                        da_pw = ds_pw['w'].load()
                    sub_pw = da_pw.sortby("latitude").sel(
                        latitude=lat_range, longitude=lon_range
                    ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels)
                    return sub_pw
        except Exception as e:
            print(f"Warning: 前時刻ファイルからの上昇流(FT=03)抽出に失敗しました: {e}")

    try:
        idx_w = f"{fname}.w.idx"
        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': w_keys,
            'indexpath': idx_w
        }) as ds_w:
            if 'w' in ds_w:
                if 'step' in ds_w.dims and np.timedelta64(3, 'h') in ds_w.step.values:
                    da_fb = ds_w['w'].sel(step=np.timedelta64(3, 'h')).load()
                elif 'step' in ds_w.dims:
                    da_fb = ds_w['w'].isel(step=0).load()
                else:
                    da_fb = ds_w['w'].load()
                sub_fb = da_fb.sortby("latitude").sel(
                    latitude=lat_range, longitude=lon_range
                ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels)
                return sub_fb
    except Exception as e:
        print(f"Warning: 代替上昇流の抽出にも失敗しました: {e}")

    return None


def run_worker(fname, start_step, num_steps, temp_dir, global_idx_start, base_time_str, t_lat, t_lon, vmin, vmax, c_step, label_step, tick_step, terrain_cache, prev_fname=None):
    try:
        os.makedirs(temp_dir, exist_ok=True)
        lat_range = slice(t_lat - 2.5, t_lat + 2.5)
        lon_range = slice(t_lon - 2.5, t_lon + 2.5)

        required_vars = ['t', 'r', 'u', 'v']
        sub_vars = {}
        ref_coords = None
        for vn in required_vars:
            loaded = False
            idx_path = f"{fname}.{vn}.idx"
            var_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': vn}
            for attempt in range(3):
                try:
                    with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                        'filter_by_keys': var_keys,
                        'indexpath': idx_path
                    }) as ds_v:
                        if vn in ds_v:
                            if 'step' in ds_v.dims:
                                da = ds_v[vn].isel(step=slice(start_step, start_step + num_steps)).sortby("latitude").sel(
                                    latitude=lat_range, longitude=lon_range
                                ).sortby("isobaricInhPa", ascending=False).load()
                            else:
                                da = ds_v[vn].sortby("latitude").sel(
                                    latitude=lat_range, longitude=lon_range
                                ).sortby("isobaricInhPa", ascending=False).expand_dims('step').load()

                            if ref_coords is None:
                                ref_coords = da.coords
                            else:
                                for c in ['latitude', 'longitude', 'time', 'step', 'valid_time']:
                                    if c in da.coords and c in ref_coords:
                                        da = da.assign_coords({c: ref_coords[c]})
                            sub_vars[vn] = da
                            loaded = True
                            break
                except Exception as e:
                    gc.collect()
                    if os.path.exists(idx_path):
                        try:
                            os.remove(idx_path)
                        except Exception:
                            pass
                    if attempt < 2:
                        time.sleep(1.0)
                    else:
                        print(f"Worker Error loading {vn} from {fname} (attempt {attempt + 1}/3): {e}")
                        traceback.print_exc()
            gc.collect()

            if not loaded:
                print(f"Worker Error: 必須変数 '{vn}' を {fname} から読み込めませんでした。")
                return False

        data_file = xr.Dataset(sub_vars).sortby("isobaricInhPa", ascending=False)
        n_available = len(data_file.step)
        ref_steps = data_file.step.values
        target_levels = data_file.isobaricInhPa

        # 上昇流 w を座標 (step) でアラインメントしてロード (FH00 は NaN になり後段で前時刻 FT=03 等を補完)
        w_da_all = None
        w_idx_path = f"{fname}.w.idx"
        w_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 'w'}
        try:
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': w_keys,
                'indexpath': w_idx_path
            }) as ds_w:
                if 'w' in ds_w:
                    if 'step' in ds_w.dims:
                        w_da_all = ds_w['w'].reindex(step=ref_steps).sortby("latitude").sel(
                            latitude=lat_range, longitude=lon_range
                        ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels).load()
                    else:
                        w_da_all = ds_w['w'].sortby("latitude").sel(
                            latitude=lat_range, longitude=lon_range
                        ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels).expand_dims('step').reindex(step=ref_steps).load()
        except Exception as e_w:
            print(f"Warning: 上昇流 w の一括読み込みに失敗しました: {e_w}")
        gc.collect()

        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

        terrain_da = None
        sp_pt = 1050.0
        if terrain_cache and os.path.exists(terrain_cache):
            try:
                terrain_values = np.load(terrain_cache)
                terrain_lat = np.load(terrain_cache.replace(".npy", "_lat.npy"))
                terrain_lon = np.load(terrain_cache.replace(".npy", "_lon.npy"))
                terrain_da = xr.DataArray(
                    terrain_values,
                    coords={'latitude': terrain_lat, 'longitude': terrain_lon},
                    dims=['latitude', 'longitude']
                )
                sp_pt_raw = float(terrain_da.interp(latitude=t_lat, longitude=t_lon, method='linear').values)
                if np.isfinite(sp_pt_raw):
                    sp_pt = float(np.clip(sp_pt_raw, 100.0, 1050.0))
            except Exception as e:
                print(f"Warning: Failed to load terrain cache: {e}")

        theta_e_levels = np.arange(vmin, vmax + c_step * 0.5, c_step)
        label_levels: list[float] = [float(lv) for lv in theta_e_levels if abs(round(lv / label_step) * label_step - lv) < 1e-6]
        tick_start = np.ceil(vmin / tick_step) * tick_step
        cbar_ticks: list[float] = [float(t) for t in np.arange(tick_start, vmax + 0.1, tick_step)]

        non_zero_temp_levels: list[int] = [lv for lv in range(-80, 41, 5) if lv != 0]
        non_zero_temp_labels: list[int] = [lv for lv in range(-80, 41, 10) if lv != 0]

        w_up_levels = [-250, -100, -70, -40, -20, -0.5]
        w_up_colors = ['#FF9900', '#FFFF00', '#808080', '#4DC4FF', '#0041FF']
        w_up_ticks: list[float] = [-100, -70, -40, -20, -0.5]

        cross_legend_handles = [
            Line2D([], [], color='black', lw=0.8, label='Theta-e'),
            Line2D([], [], color='#c00080', lw=1.8, label='0°C Isotherm'),
            Line2D([], [], color='#0000aa', lw=0.9, label='Temp (5°C)'),
            Line2D([], [], color='#333333', lw=1.0, ls='--', label='Wind (20 kt)'),
            Line2D([], [], color='#cc0000', lw=1.3, ls=':', label='Target Point'),
        ]

        # --- 描画関数 ---
        def plot_cross_section(ax, data_slice, coord_axis, coord_label, title, target_coord):
            data_slice = data_slice.squeeze()
            coord_axis = np.atleast_1d(coord_axis.values if hasattr(coord_axis, 'values') else coord_axis)
            p_levels_ax = data_slice.isobaricInhPa.values

            temp = data_slice['t'].values * units.K
            rh_raw = data_slice['r'].reindex(isobaricInhPa=data_slice.isobaricInhPa).values
            u = data_slice['u'].values * (units.m / units.s)
            v = data_slice['v'].values * (units.m / units.s)
            p_2d = p_levels_ax[:, np.newaxis] * units.hPa
            theta_e = _compute_theta_e_clean(p_2d, temp, rh_raw)

            temp_c = temp.to('degC').magnitude
            u_kt = u.to('knots').magnitude
            v_kt = v.to('knots').magnitude
            wspd_kt = np.sqrt(u_kt**2 + v_kt**2)

            # 1. 相当温位 (陰影 & 等値線) - 全ステップ共通スケール
            cf = ax.contourf(coord_axis, p_levels_ax, theta_e, levels=theta_e_levels, cmap='turbo', extend='both')
            cs = ax.contour(coord_axis, p_levels_ax, theta_e, levels=theta_e_levels, colors='black', linewidths=0.4, alpha=0.5)
            _label_contours_if_present(ax, cs, halo_width=1.6, levels=label_levels, inline=True, fontsize=7, fmt='%d')

            # 2. 等温線 (青実線、0℃ のみ太い赤紫で強調)
            cs_temp = ax.contour(
                coord_axis, p_levels_ax, temp_c, levels=non_zero_temp_levels,
                colors='#0000aa', linewidths=0.75, linestyles='solid', alpha=0.75
            )
            _label_contours_if_present(ax, cs_temp, halo_width=1.8, levels=non_zero_temp_labels, inline=True, fontsize=8, fmt='%d')

            cs_temp0 = ax.contour(
                coord_axis, p_levels_ax, temp_c, levels=[0],
                colors='#c00080', linewidths=1.8, linestyles='solid', alpha=0.95, zorder=6
            )
            try:
                cs_temp0.set_path_effects([pe.withStroke(linewidth=3.0, foreground='white', alpha=0.8), pe.Normal()])
            except Exception:
                pass
            _label_contours_if_present(ax, cs_temp0, halo_width=2.2, inline=True, fontsize=8.5, fmt='0°C', colors='#a00068')

            # 3. 等風速線 (濃灰破線)
            cs_wspd = ax.contour(
                coord_axis, p_levels_ax, wspd_kt, levels=np.arange(20, 241, 20),
                colors='#333333', linestyles='--', linewidths=1.0
            )
            _label_contours_if_present(ax, cs_wspd, halo_width=1.8, inline=True, fontsize=8, fmt='%d', colors='#333333')

            # 4. 風の矢羽根 (ハッチング視認性維持のため 2度あたり約6本)
            delta = abs(coord_axis[1] - coord_axis[0]) if len(coord_axis) > 1 else 1.0
            skip_coord = max(1, round((2.0 / 6.0) / delta))
            skip_lev = 1
            u_barb = np.nan_to_num(u_kt[::skip_lev, ::skip_coord])
            v_barb = np.nan_to_num(v_kt[::skip_lev, ::skip_coord])

            ax.barbs(
                coord_axis[::skip_coord], p_levels_ax[::skip_lev],
                u_barb, v_barb,
                length=4.5, linewidth=0.35, color='black', alpha=0.8
            )

            # 5. 上昇流 (ハッチング)
            if 'w' in data_slice:
                w_val = data_slice['w'].values * 36.0  # Pa/s -> hPa/h
                for i in range(len(w_up_levels) - 1):
                    lo, hi = w_up_levels[i], w_up_levels[i + 1]
                    if np.any(np.isfinite(w_val) & (w_val >= lo) & (w_val <= hi)):
                        try:
                            cs_w = ax.contourf(
                                coord_axis, p_levels_ax, w_val, levels=[lo, hi],
                                colors='none', hatches=['xxxxxxxxxx'], extend='neither'
                            )
                            cs_w.set_edgecolor(w_up_colors[i])
                        except Exception:
                            pass

            # 6. 解析地点マーカー (白縁付き赤鉛直点線)
            vline = ax.axvline(target_coord, color='#cc0000', linestyle=':', linewidth=1.3, alpha=0.85, zorder=8)
            vline.set_path_effects([pe.withStroke(linewidth=2.4, foreground='white', alpha=0.75), pe.Normal()])

            # 7. 地形プロファイル描画
            if terrain_da is not None:
                try:
                    interpolated_terrain_profile = None
                    if coord_label == "Longitude (°E)":
                        interpolated_terrain_profile = terrain_da.interp(latitude=t_lat, method='linear').interp(longitude=coord_axis, method='linear').values
                    elif coord_label == "Latitude (°N)":
                        interpolated_terrain_profile = terrain_da.interp(longitude=t_lon, method='linear').interp(latitude=coord_axis, method='linear').values

                    if interpolated_terrain_profile is not None:
                        terrain_p = np.clip(np.nan_to_num(interpolated_terrain_profile, nan=1050), 100.0, 1050.0)
                        ax.fill_between(coord_axis, 1050, terrain_p, color='dimgray', zorder=10)
                except Exception as e:
                    print(f"Warning: Failed to plot terrain: {e}")

            ax.set_yscale('log')
            ax.set_ylim(1000, 100)
            ax.set_ylabel("Pressure (hPa)")
            ax.set_yticks([1000, 850, 700, 600, 500, 400, 300, 200, 100])
            ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter('%g'))
            unit_suffix = "°E" if "Longitude" in coord_label else "°N"
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter(f'%g{unit_suffix}'))
            min_c = np.floor(np.min(coord_axis) * 2) / 2
            max_c = np.ceil(np.max(coord_axis) * 2) / 2
            ax.set_xticks(np.arange(min_c, max_c + 0.01, 0.5))
            ax.set_xlabel(coord_label)
            ax.set_title(title, loc='left', fontsize=12, pad=28)

            leg = ax.legend(
                handles=cross_legend_handles,
                loc='lower center',
                bbox_to_anchor=(0.5, 1.01),
                ncol=5,
                fontsize=8.5,
                facecolor='#fafafa',
                framealpha=0.95,
                edgecolor='#cccccc',
                handlelength=2.2,
                columnspacing=1.2,
                borderpad=0.35,
            )
            leg.set_zorder(12)
            return cf

        for s_local in range(n_available):
            global_idx = global_idx_start + s_local
            data_step = data_file.isel(step=s_local).copy()
            forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h')) if 'step' in data_step.coords else 0
            valid_ts = data_step.valid_time.values
            valid_dt = datetime.datetime.strptime(str(np.datetime_as_string(valid_ts, unit='s')), '%Y-%m-%dT%H:%M:%S')
            valid_time_str = valid_dt.strftime('%Y-%m-%d %H:%M UTC')
            valid_jst_str = (valid_dt + datetime.timedelta(hours=9)).strftime('%m/%d %H:%M JST')
            time_header = f"Base: {formatted_base_time} / Valid: {valid_time_str} ({valid_jst_str}) (FH{forecast_hour:02d})"

            # 該当ステップの w をアタッチ（FH00 または全欠損の場合は前時刻 FT=03 等で補完）
            w_step_da = w_da_all.isel(step=s_local) if w_da_all is not None else None
            if w_step_da is None or np.all(np.isnan(w_step_da.values)) or forecast_hour == 0:
                if forecast_hour == 0 or w_step_da is None or np.all(np.isnan(w_step_da.values)):
                    w_fb = _load_fh00_updraft(fname, prev_fname, lat_range, lon_range, target_levels)
                    if w_fb is not None:
                        w_step_da = w_fb
            if w_step_da is not None:
                data_step['w'] = xr.DataArray(
                    w_step_da.values,
                    coords=data_step['t'].coords,
                    dims=data_step['t'].dims,
                )

            # 1. 東西断面 (Zonal)
            fig_z = plt.figure(figsize=(12, 9), facecolor='white')
            ax_z = fig_z.add_subplot(111, facecolor='white')
            data_z = data_step.sel(longitude=slice(t_lon - 1.5, t_lon + 1.5)).interp(latitude=t_lat)
            title_z = f"Zonal Cross-Section at {t_lat}°N\n{time_header}"
            cf_z = plot_cross_section(ax_z, data_z, data_z.longitude, "Longitude (°E)", title_z, t_lon)

            cbar_z = fig_z.colorbar(cf_z, ax=ax_z, orientation='vertical', pad=0.02, aspect=30, shrink=0.9, ticks=cbar_ticks, format='%g')
            cbar_z.set_label('Equivalent Potential Temperature (K)')

            if 'w' in data_z:
                cmap_w = mcolors.ListedColormap(w_up_colors)
                norm_w = mcolors.BoundaryNorm(w_up_levels, cmap_w.N)
                sm_z = plt.cm.ScalarMappable(cmap=cmap_w, norm=norm_w)
                cbar_wz = fig_z.colorbar(sm_z, ax=ax_z, orientation='horizontal', pad=0.07, aspect=40, shrink=0.8, extend='min')
                cbar_wz.set_label('Upward P-Velocity (hPa/h) (Shown by hatching in the plot)')
                cbar_wz.set_ticks(w_up_ticks)

            ax_z.text(0.5, -0.20, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                      ha='center', va='top', transform=ax_z.transAxes, fontsize=10, color='gray')
            plt.savefig(os.path.join(temp_dir, f"plot_zonal_{global_idx:03d}.png"), bbox_inches='tight', dpi=300)
            plt.close(fig_z)
            del fig_z, ax_z, data_z, cf_z

            # 2. 南北断面 (Meridional)
            fig_m = plt.figure(figsize=(12, 9), facecolor='white')
            ax_m = fig_m.add_subplot(111, facecolor='white')
            data_m = data_step.sel(latitude=slice(t_lat - 1.5, t_lat + 1.5)).interp(longitude=t_lon)
            title_m = f"Meridional Cross-Section at {t_lon}°E\n{time_header}"
            cf_m = plot_cross_section(ax_m, data_m, data_m.latitude, "Latitude (°N)", title_m, t_lat)

            cbar_m = fig_m.colorbar(cf_m, ax=ax_m, orientation='vertical', pad=0.02, aspect=30, shrink=0.9, ticks=cbar_ticks, format='%g')
            cbar_m.set_label('Equivalent Potential Temperature (K)')

            if 'w' in data_m:
                cmap_w = mcolors.ListedColormap(w_up_colors)
                norm_w = mcolors.BoundaryNorm(w_up_levels, cmap_w.N)
                sm_m = plt.cm.ScalarMappable(cmap=cmap_w, norm=norm_w)
                cbar_wm = fig_m.colorbar(sm_m, ax=ax_m, orientation='horizontal', pad=0.07, aspect=40, shrink=0.8, extend='min')
                cbar_wm.set_label('Upward P-Velocity (hPa/h) (Shown by hatching in the plot)')
                cbar_wm.set_ticks(w_up_ticks)

            ax_m.text(0.5, -0.20, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                      ha='center', va='top', transform=ax_m.transAxes, fontsize=10, color='gray')
            plt.savefig(os.path.join(temp_dir, f"plot_meridional_{global_idx:03d}.png"), bbox_inches='tight', dpi=300)
            plt.close(fig_m)
            del fig_m, ax_m, data_m, cf_m

            # 3. エマグラム + 相当温位 (実大気層のみ抽出・地形マスク・湿球温度・パーセル曲線)
            fig_e = plt.figure(figsize=(16, 10), layout='constrained')
            gs = fig_e.add_gridspec(1, 2, width_ratios=[0.72, 0.28])

            ax_skew = fig_e.add_subplot(gs[0, 0])
            skew = SkewT(fig_e, rotation=45, subplot=ax_skew)
            skew.ax.set_aspect('auto')

            ax_the = fig_e.add_subplot(gs[0, 1])

            data_pt = data_step.interp(latitude=t_lat, longitude=t_lon).squeeze()
            p_all_hpa = data_pt.isobaricInhPa.values.astype(float)
            t_all_k = data_pt['t'].values.astype(float)
            r_all_raw = data_pt['r'].reindex(isobaricInhPa=data_pt.isobaricInhPa).values.astype(float)
            u_all_ms = data_pt['u'].values.astype(float)
            v_all_ms = data_pt['v'].values.astype(float)

            air_mask = p_all_hpa <= (sp_pt + 1e-3)
            if int(np.sum(air_mask)) < 2:
                air_mask = np.ones_like(p_all_hpa, dtype=bool)

            p_air_hpa = p_all_hpa[air_mask]
            t_air_k = t_all_k[air_mask]
            r_air_raw = r_all_raw[air_mask]
            u_air_kt = np.nan_to_num((u_all_ms[air_mask] * units('m/s')).to('knots').magnitude)
            v_air_kt = np.nan_to_num((v_all_ms[air_mask] * units('m/s')).to('knots').magnitude)

            p_air = p_air_hpa * units.hPa
            t_air = t_air_k * units.K
            t_air_c = t_air.to('degC').magnitude

            valid_r_mask = np.isfinite(r_air_raw)
            p_valid = p_air_hpa[valid_r_mask] * units.hPa
            t_valid = t_air_k[valid_r_mask] * units.K
            rh_valid = np.clip(r_air_raw[valid_r_mask], 0.1, 100.0) * units.percent
            td_valid = dewpoint_from_relative_humidity(t_valid, rh_valid)

            tw_valid = None
            try:
                if p_valid.size > 0:
                    tw_valid = mpcalc.wet_bulb_temperature(p_valid, t_valid, td_valid)
            except Exception as e_tw:
                print(f"Warning: Failed to calculate wet-bulb temperature: {e_tw}")

            rh_air_full = np.where(valid_r_mask, np.clip(r_air_raw, 0.1, 100.0), 0.1) * units.percent
            td_air_full = dewpoint_from_relative_humidity(t_air, rh_air_full)

            cape_val = 0.0
            cin_val = 0.0
            parcel_prof = None
            ssi_text = 'SSI: N/A'
            k_index_text = 'K-Index: N/A'
            frz_text = _compute_freezing_level_text(p_air_hpa, t_air_c)

            if p_air.size >= 2:
                try:
                    parcel_prof = mpcalc.parcel_profile(p_air, t_air[0], td_air_full[0])
                    cape_q, cin_q = mpcalc.cape_cin(p_air, t_air, td_air_full, parcel_prof)
                    cape_val = float(cape_q.to('J/kg').magnitude)
                    cin_val = float(cin_q.to('J/kg').magnitude)
                except Exception:
                    parcel_prof = None

                p_850, p_700, p_500 = 850.0, 700.0, 500.0
                if (p_valid.size >= 2 and
                        p_air_hpa.min() <= p_500 and p_valid.magnitude.min() <= p_700 and p_valid.magnitude.max() >= p_850):
                    try:
                        p_air_asc = p_air_hpa[::-1]
                        t_air_asc = t_air_c[::-1]
                        p_val_asc = p_valid.magnitude[::-1]
                        td_val_asc = td_valid.to('degC').magnitude[::-1]

                        t850c = float(np.interp(p_850, p_air_asc, t_air_asc))
                        td850c = float(np.interp(p_850, p_val_asc, td_val_asc))
                        t700c = float(np.interp(p_700, p_air_asc, t_air_asc))
                        td700c = float(np.interp(p_700, p_val_asc, td_val_asc))
                        t500c = float(np.interp(p_500, p_air_asc, t_air_asc))

                        p_ssi = p_air[p_air_hpa <= p_850]
                        t850_obs = (t850c + 273.15) * units.K
                        td850_obs = (td850c + 273.15) * units.K
                        parcel_prof_850 = mpcalc.parcel_profile(p_ssi, t850_obs, td850_obs)
                        parcel_t500c = float(np.interp(p_500, p_ssi.magnitude[::-1], parcel_prof_850.to('degC').magnitude[::-1]))
                        ssi_text = f'SSI: {t500c - parcel_t500c:.1f}'

                        k_index_val = (t850c - t500c) + td850c - (t700c - td700c)
                        k_index_text = f'K-Index: {k_index_val:.1f}'
                    except Exception:
                        pass
                else:
                    ssi_text = 'SSI: N/A (Levels out of range)'
                    k_index_text = 'K-Index: N/A (Levels out of range)'

            p0 = p_air_hpa[0]
            t0 = t_air_c[0]
            td0_str = f"{float(td_valid[0].to('degC').magnitude):.1f}" if (valid_r_mask[0] and td_valid.size > 0) else "N/A"
            tw0_str = f"{float(tw_valid[0].to('degC').magnitude):.1f}" if (valid_r_mask[0] and tw_valid is not None and tw_valid.size > 0) else "N/A"
            sfc_text = f"Sfc({p0:.0f}hPa): T={t0:.1f} / Td={td0_str} / Tw={tw0_str}°C"

            skew.plot(p_air, t_air.to('degC'), 'red', linewidth=2.0, label='Temperature')
            if p_valid.size > 0:
                skew.plot(p_valid, td_valid.to('degC'), 'blue', linewidth=2.0, label='Dewpoint')
            if tw_valid is not None and p_valid.size > 0:
                skew.plot(p_valid, tw_valid.to('degC'), '#008000', linestyle='--', linewidth=1.8, label='Wet-bulb (Tw)')
            if parcel_prof is not None:
                skew.plot(p_air, parcel_prof.to('degC'), 'black', linestyle=':', linewidth=1.3, alpha=0.85, label='Parcel')
                if cape_val > 1.0:
                    try:
                        skew.shade_cape(p_air, t_air.to('degC'), parcel_prof.to('degC'))
                        skew.shade_cin(p_air, t_air.to('degC'), parcel_prof.to('degC'), td_air_full.to('degC'))
                    except Exception:
                        pass

            skew.plot_barbs(p_air, u_air_kt, v_air_kt)

            skew.plot_dry_adiabats(t0=np.arange(-40, 200, 20) * units.degC, alpha=0.25, color='orangered', linestyle='--')
            skew.plot_moist_adiabats(t0=np.arange(-10, 40, 5) * units.degC, alpha=0.25, color='green', linestyle=':')
            skew.plot_mixing_lines(pressure=np.arange(1000, 399, -50) * units.hPa, alpha=0.25, color='teal', linestyle='-.')

            skew.ax.axvline(0, color='#0088cc', linestyle='-', linewidth=1.4, alpha=0.75)

            if sp_pt < 1050.0:
                skew.ax.axhspan(sp_pt, 1050.0, facecolor='dimgray', alpha=0.85, zorder=15)
                skew.ax.axhline(sp_pt, color='black', linewidth=1.0, zorder=16)

            skew.ax.set_ylim(1050, 100)
            skew.ax.set_xlim(-60, 40)
            skew.ax.set_yticks([1000, 850, 700, 600, 500, 400, 300, 200, 100])
            skew.ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter('%g'))
            skew.ax.set_xlabel("Temperature (°C)")
            skew.ax.set_ylabel("Pressure (hPa)")
            skew.ax.grid(True, which='both', alpha=0.3)

            info_text = "\n".join([
                sfc_text,
                frz_text,
                f"CAPE: {cape_val:.0f} J/kg / CIN: {cin_val:.0f} J/kg",
                f"{ssi_text} / {k_index_text}",
            ])
            skew.ax.text(
                0.025, 0.975, info_text, transform=skew.ax.transAxes,
                horizontalalignment='left', verticalalignment='top',
                fontsize=8.5, color='black',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='gray', alpha=0.88),
                zorder=20
            )
            skew.ax.legend(loc='upper right', fontsize=8, facecolor='white', framealpha=0.88, edgecolor='gray').set_zorder(20)

            theta_pt = potential_temperature(p_air, t_air).magnitude
            theta_e_pt = theta_pt.copy()
            if np.any(valid_r_mask):
                theta_e_pt[valid_r_mask] = equivalent_potential_temperature(p_valid, t_valid, td_valid).magnitude

            ax_the.plot(theta_e_pt, p_air_hpa, 'black', linewidth=2.5, label='Theta-e')
            ax_the.plot(theta_pt, p_air_hpa, 'blue', linestyle='--', linewidth=1.5, label='Theta')

            if sp_pt < 1050.0:
                ax_the.axhspan(sp_pt, 1050.0, facecolor='dimgray', alpha=0.85, zorder=15)
                ax_the.axhline(sp_pt, color='black', linewidth=1.0, zorder=16)

            ax_the.set_yscale('log')
            ax_the.set_ylim(1050, 100)
            ax_the.set_xlim(255, 415)
            ax_the.set_xticks([260, 280, 300, 320, 340, 360, 380, 400])
            ax_the.set_yticks([1000, 850, 700, 600, 500, 400, 300, 200, 100])
            ax_the.get_yaxis().set_major_formatter(mticker.FormatStrFormatter('%g'))
            ax_the.set_xlabel("Potential Temp (K)")
            ax_the.set_ylabel("Pressure (hPa)")
            ax_the.grid(True, which='both', alpha=0.3)
            ax_the.legend(loc='upper right', fontsize=8, facecolor='white', framealpha=0.88, edgecolor='gray').set_zorder(20)

            fig_e.text(0.5, 0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                       ha='center', va='bottom', fontsize=10, color='gray')

            plt.suptitle(f"MSM Analysis at {t_lat}°N, {t_lon}°E\n{time_header}", fontsize=14)
            plt.savefig(os.path.join(temp_dir, f"plot_emagram_{global_idx:03d}.png"), bbox_inches='tight', dpi=300)
            plt.close(fig_e)
            del fig_e, skew, ax_skew, ax_the, data_pt, data_step
            plt.close('all')
            gc.collect()

        del data_file, w_da_all
        gc.collect()
        return True
    except Exception as e:
        print(f"Worker Error: {e}")
        traceback.print_exc()
        sys.stdout.flush()
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--range_worker", action="store_true")
    parser.add_argument("--paths_json", type=str)
    parser.add_argument("--fname", type=str)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--num_steps", type=int, default=1)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--global_idx", type=int, default=0)
    parser.add_argument("--base_time_str", type=str)
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--c_step", type=float)
    parser.add_argument("--label_step", type=float)
    parser.add_argument("--tick_step", type=float)
    parser.add_argument("--terrain_cache", type=str, default=None)
    parser.add_argument("--prev_fname", type=str, default=None)
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--keep-images", action="store_true")
    parser.add_argument("--delete-images", action="store_true")
    args = parser.parse_args()
    if args.range_worker:
        run_range_worker(args.paths_json, args.lat, args.lon, fname=args.fname)
        sys.exit(0)
    elif args.worker:
        success = run_worker(
            args.fname, args.start_step, args.num_steps, args.temp_dir,
            args.global_idx, args.base_time_str, args.lat, args.lon,
            args.vmin, args.vmax, args.c_step, args.label_step, args.tick_step,
            args.terrain_cache, prev_fname=args.prev_fname
        )
        sys.exit(0 if success else 1)
    else:
        run_manager(
            init_arg=args.init,
            lat_arg=args.lat,
            lon_arg=args.lon,
            max_files=args.max_files,
            max_steps=args.max_steps,
            keep_images=args.keep_images,
            delete_images=args.delete_images
        )


if __name__ == "__main__":
    main()
