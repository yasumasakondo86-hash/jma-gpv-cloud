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
import json
import datetime
import shutil
import traceback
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
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity, potential_temperature
    from metpy.units import units
    from jma_common_utils import JMAUtils
    try:
        import dask
        dask.config.set(scheduler='synchronous')
    except Exception:
        pass
except (ImportError, KeyboardInterrupt) as e:
    if isinstance(e, KeyboardInterrupt):
        print("\nインポート中に中断されました。")
    else:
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


def _load_fh00_updraft(fname, prev_fname, lat_slice, lon_slice, target_levels):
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
                    return da_pw.sortby("latitude").sel(
                        latitude=lat_slice, longitude=lon_slice
                    ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels)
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
                return da_fb.sortby("latitude").sel(
                    latitude=lat_slice, longitude=lon_slice
                ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels)
    except Exception as e:
        print(f"Warning: 代替上昇流の抽出にも失敗しました: {e}")

    return None


def run_manager(init_arg=None, lon_arg=None, max_files=None, max_steps=None, keep_images=False, delete_images=False):
    print("MSM GPV 高層断面図 (相当温位・上昇流ハッチング・風版) 生成ツール")

    # 1. 初期時刻の指定 (非対話 --init 未指定時は run_all_msm.py と同一の 3 入力順序を維持)
    if init_arg is not None:
        user_input = init_arg.strip()
        if user_input and not (user_input.isdigit() and len(user_input) in [10, 12]):
            print(f"エラー: 初期時刻 '{user_input}' の形式が正しくありません。")
            sys.exit(1)
    else:
        print("MSM GPV 初期時刻の指定 (UTC)")
        print("  Enterのみ: 最新のデータを自動取得")
        print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
        while True:
            try:
                user_input = input(">> ").strip()
                if not user_input or (user_input.isdigit() and len(user_input) in [10, 12]):
                    break
                print("エラー: 初期時刻は 'YYYYMMDDHH' 形式（数字10桁）で入力してください。")
            except KeyboardInterrupt:
                print("\n操作がキャンセルされました。")
                sys.exit(0)

    # 2. 経度の指定
    if lon_arg is not None or init_arg is not None:
        custom_lon = float(lon_arg) if lon_arg is not None else 135.0
        if not (120 <= custom_lon <= 150):
            print("エラー: 経度は 120 から 150 の範囲で指定してください。")
            sys.exit(1)
    else:
        while True:
            print("\n断面を作成する追加の経度を指定してください (東経 120-150)")
            print("  Enterのみ: 135.0度")
            try:
                lon_raw = input("Longitude >> ").strip()
                custom_lon = float(lon_raw) if lon_raw else 135.0
                if 120 <= custom_lon <= 150:
                    break
                print("エラー: 経度は 120 から 150 の範囲で指定してください。")
            except KeyboardInterrupt:
                sys.exit(0)
            except ValueError:
                print("エラー: 経度は数字（例: 137.3）で入力してください。")

    target_longitudes = sorted(list(set([130.0, 140.0, custom_lon])))

    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
            user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
        )
    except Exception as e:
        print(f"Error getting GRIB URL: {e}")
        sys.exit(1)

    # 予報時刻 (FH) 順に明示ソート
    target_files = sorted(target_files, key=parse_fh_start)
    if max_files is not None and max_files > 0:
        target_files = target_files[:max_files]

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    downloaded_files: set[str] = set()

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
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_Meridional_CrossSection_Temp_Theta-e_Wind_UpdraftHatch")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    try:
        downloaded_target_paths: list[str] = []
        print("MSM GPV (気圧面) データをダウンロード中...")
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

        # 地形プロファイル（地上気圧）キャッシュを先頭 Lsurf から1回だけ作成して即削除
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
                    }) as ds_sp:
                        da_sp = ds_sp['sp'].isel(step=0).load() if 'step' in ds_sp.dims else ds_sp['sp'].load()
                        da_sp = da_sp.sortby("latitude").sel(latitude=slice(22.4, 47.6))
                        np.save(os.path.join(temp_dir, "terrain_lat.npy"), da_sp.latitude.values)
                        for t_lon in target_longitudes:
                            sp_col = da_sp.sel(longitude=t_lon, method='nearest').values / 100.0
                            np.save(os.path.join(temp_dir, f"terrain_lon{t_lon:.1f}.npy"), np.clip(sp_col, 100.0, 1050.0))
                        del da_sp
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

        # 相当温位範囲の取得（全経度・全ステップ完全共通スケール）
        print("表示領域内の相当温位範囲 (全経度・全ステップ) を解析中...")
        t_min_all = float('inf')
        t_max_all = float('-inf')
        file_steps: dict[str, int] = {}

        for p_idx, save_path_str in enumerate(downloaded_target_paths):
            print(f"  [{p_idx + 1}/{len(downloaded_target_paths)}] 相当温位範囲を解析中 ({os.path.basename(save_path_str)})...", flush=True)
            range_cmd = [
                sys.executable, __file__, "--range_worker",
                "--fname", save_path_str,
                "--target_longitudes", ','.join(map(str, target_longitudes))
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

        print(f"相当温位共通スケール: {t_min_all:.1f} K ～ {t_max_all:.1f} K (スケール: {vmin:.0f} ～ {vmax:.0f} K, 刻み: {c_step} K, ラベル刻み: {label_step} K, 目盛り: {tick_step} K)")

        raw_total_steps = sum(file_steps.values())
        total_steps = min(raw_total_steps, max_steps) if (max_steps is not None and max_steps > 0) else raw_total_steps

        # ファイル単位でサブプロセスを起動して高速化しつつメモリ隔離を維持
        print(f"\n子プロセスで画像を生成中 (全 {total_steps} ステップ / {len(downloaded_target_paths)} ファイル)...", flush=True)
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
                    sys.executable, __file__,
                    "--worker",
                    "--fname", save_path_str,
                    "--start_step", "0",
                    "--num_steps", str(steps_to_run),
                    "--temp_dir", temp_dir,
                    "--global_idx", str(global_step_idx),
                    "--base_time_str", base_time_str,
                    "--target_longitudes", ','.join(map(str, target_longitudes)),
                    "--vmin", str(vmin),
                    "--vmax", str(vmax),
                    "--c_step", str(c_step),
                    "--label_step", str(label_step),
                    "--tick_step", str(tick_step)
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
                JMAUtils.cleanup_idx(save_path_str)
                if os.path.exists(save_path_str):
                    try:
                        os.remove(save_path_str)
                    except Exception:
                        pass
                if f_idx == 0 and prev_fname_path:
                    JMAUtils.cleanup_idx(prev_fname_path)
                    if os.path.exists(prev_fname_path):
                        try:
                            os.remove(prev_fname_path)
                        except Exception:
                            pass
                    prev_fname_path = None

        # 地形キャッシュ (.npy) の自動削除
        for f in glob.glob(os.path.join(temp_dir, "terrain_*.npy")):
            try:
                os.remove(f)
            except Exception:
                pass

        # 動画作成
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Meridional_CrossSection_Temp_Theta-e_Wind_UpdraftHatch")
        os.makedirs(video_dir, exist_ok=True)
        for target_lon in target_longitudes:
            png_list = sorted(glob.glob(os.path.join(temp_dir, f"*_lon{target_lon:.1f}.png")))
            if png_list:
                output_video = os.path.join(video_dir, f"{base_time_str}_MSM_CrossSection_UpwardHatching_lon{target_lon:.1f}.mp4")
                print(f"\n動画を生成中 ({target_lon:.1f}E): {output_video}")
                JMAUtils.make_video(png_list, output_video, fps=3)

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
                try:
                    os.remove(fpath)
                    JMAUtils.cleanup_idx(fpath)
                except Exception:
                    pass
            else:
                JMAUtils.cleanup_idx(fpath)


def run_range_worker(fname, target_longitudes_str):
    """指定ファイル・全対象経度断面における全ステップの相当温位の最小・最大値をJSON形式で出力する専用ワーカー。"""
    target_longitudes = list(map(float, target_longitudes_str.split(',')))
    idx_t = f"{fname}.t.idx"
    idx_r = f"{fname}.r.idx"
    t_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}
    r_keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': 'r'}

    t_min_all = float('inf')
    t_max_all = float('-inf')
    file_steps: dict[str, int] = {}

    try:
        with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': t_keys,
            'indexpath': idx_t
        }) as ds_t, xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': r_keys,
            'indexpath': idx_r
        }) as ds_r:
            n_steps = len(ds_t.step) if 'step' in ds_t.dims else 1
            file_steps[str(fname)] = n_steps
            p_levels = ds_t.isobaricInhPa.values
            p_2d = p_levels[:, np.newaxis] * units.hPa

            for s in range(n_steps):
                da_t = ds_t['t'].isel(step=s).sortby("latitude").sel(latitude=slice(22.4, 47.6)) if 'step' in ds_t.dims else ds_t['t'].sortby("latitude").sel(latitude=slice(22.4, 47.6))
                da_r = ds_r['r'].isel(step=s).sortby("latitude").sel(latitude=slice(22.4, 47.6)) if 'step' in ds_r.dims else ds_r['r'].sortby("latitude").sel(latitude=slice(22.4, 47.6))

                for t_lon in target_longitudes:
                    sub_t = da_t.sel(longitude=t_lon, method='nearest').load()
                    sub_r = da_r.sel(longitude=t_lon, method='nearest').load()

                    temp_k = sub_t.values * units.K
                    rh_raw = sub_r.reindex(isobaricInhPa=p_levels).values
                    theta_e_arr = _compute_theta_e_clean(p_2d, temp_k, rh_raw)

                    t_min_all = min(t_min_all, float(np.nanmin(theta_e_arr)))
                    t_max_all = max(t_max_all, float(np.nanmax(theta_e_arr)))
                    del sub_t, sub_r, temp_k, rh_raw, theta_e_arr
                del da_t, da_r
                gc.collect()
    finally:
        JMAUtils.cleanup_idx(fname)
        gc.collect()

    res = {
        't_min': t_min_all,
        't_max': t_max_all,
        'file_steps': file_steps
    }
    print("RANGE_RESULT_JSON:" + json.dumps(res))


def run_worker(fname, start_step, num_steps, temp_dir, global_idx_start, base_time_str, target_longitudes_str,
               vmin=None, vmax=None, c_step=None, label_step=None, tick_step=None, prev_fname=None):
    target_longitudes = list(map(float, target_longitudes_str.split(',')))
    os.makedirs(temp_dir, exist_ok=True)

    if vmin is None or vmax is None or c_step is None or label_step is None or tick_step is None:
        vmin, vmax, c_step, label_step, tick_step = 220.0, 500.0, 2.0, 20.0, 40.0

    try:
        lon_min, lon_max = min(target_longitudes) - 0.5, max(target_longitudes) + 0.5
        lat_slice = slice(22.4, 47.6)
        lon_slice = slice(lon_min, lon_max)

        sub_vars = {}
        ref_coords = None
        for vn in ['t', 'r', 'u', 'v']:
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
                                    latitude=lat_slice, longitude=lon_slice
                                ).sortby("isobaricInhPa", ascending=False).load()
                            else:
                                da = ds_v[vn].sortby("latitude").sel(
                                    latitude=lat_slice, longitude=lon_slice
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
                        print(f"Worker Error loading {vn} from {fname}: {e}")
                        traceback.print_exc()
            gc.collect()
            if not loaded:
                print(f"Worker Error: 必須変数 '{vn}' を読み込めませんでした。")
                return False

        data_file = xr.Dataset(sub_vars).sortby("isobaricInhPa", ascending=False)
        n_available = len(data_file.step)
        ref_steps = data_file.step.values
        target_levels = data_file.isobaricInhPa

        # 上昇流 w を座標 (step) でアラインメントしてロード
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
                            latitude=lat_slice, longitude=lon_slice
                        ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels).load()
                    else:
                        w_da_all = ds_w['w'].sortby("latitude").sel(
                            latitude=lat_slice, longitude=lon_slice
                        ).sortby("isobaricInhPa", ascending=False).reindex(isobaricInhPa=target_levels).expand_dims('step').reindex(step=ref_steps).load()
        except Exception as e_w:
            print(f"Warning: 上昇流 w の一括読み込みに失敗しました: {e_w}")
        gc.collect()

        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

        terrain_lat_path = os.path.join(temp_dir, "terrain_lat.npy")
        terrain_lat = np.load(terrain_lat_path) if os.path.exists(terrain_lat_path) else None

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
        ]

        for s_local in range(n_available):
            global_idx = global_idx_start + s_local
            data_step = data_file.isel(step=s_local).copy()
            forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h')) if 'step' in data_step.coords else 0
            valid_ts = data_step.valid_time.values
            valid_dt = datetime.datetime.strptime(str(np.datetime_as_string(valid_ts, unit='s')), '%Y-%m-%dT%H:%M:%S')
            valid_time_str = valid_dt.strftime('%Y-%m-%d %H:%M UTC')
            valid_jst_str = (valid_dt + datetime.timedelta(hours=9)).strftime('%m/%d %H:%M JST')
            time_header = f"Base: {formatted_base_time} / Valid: {valid_time_str} ({valid_jst_str}) (FH{forecast_hour:02d})"

            w_step_da = w_da_all.isel(step=s_local) if w_da_all is not None else None
            if w_step_da is None or np.all(np.isnan(w_step_da.values)) or forecast_hour == 0:
                w_fb = _load_fh00_updraft(fname, prev_fname, lat_slice, lon_slice, target_levels)
                if w_fb is not None:
                    w_step_da = w_fb
            if w_step_da is not None:
                data_step['w'] = xr.DataArray(
                    w_step_da.values,
                    coords=data_step['t'].coords,
                    dims=data_step['t'].dims,
                )

            for target_lon in target_longitudes:
                fig = plt.figure(figsize=(12, 9), facecolor='white')
                ax = fig.add_subplot(111, facecolor='white')
                data_lon = data_step.sel(longitude=target_lon, method='nearest')

                temp = data_lon['t'].values * units.K
                rh_raw = data_lon['r'].reindex(isobaricInhPa=data_lon['isobaricInhPa']).values
                u_wind = data_lon['u'].values * (units.m / units.s)
                v_wind = data_lon['v'].values * (units.m / units.s)

                w_hPa_per_h = data_lon['w'].values * 36.0 if 'w' in data_lon else None
                w_exists = w_hPa_per_h is not None

                u_kt = u_wind.to('knots').magnitude
                v_kt = v_wind.to('knots').magnitude
                pressure = data_lon['isobaricInhPa'].values
                lat = data_lon['latitude'].values

                p_2d = pressure[:, np.newaxis] * units.hPa
                theta_e = _compute_theta_e_clean(p_2d, temp, rh_raw)
                temp_c = temp.to('degC').magnitude
                wspd_kt = np.sqrt(u_kt**2 + v_kt**2)

                # 1. 相当温位 (Theta-e) 陰影
                cf = ax.contourf(lat, pressure, theta_e, levels=theta_e_levels, cmap='turbo', extend='both')

                # 2. 上昇流 (ハッチング)
                if w_exists and w_hPa_per_h is not None:
                    for i in range(len(w_up_levels) - 1):
                        lo, hi = w_up_levels[i], w_up_levels[i + 1]
                        if np.any(np.isfinite(w_hPa_per_h) & (w_hPa_per_h >= lo) & (w_hPa_per_h <= hi)):
                            try:
                                cs_w = ax.contourf(
                                    lat, pressure, w_hPa_per_h, levels=[lo, hi],
                                    colors='none', hatches=['xxxxxxxxxx'], extend='neither'
                                )
                                cs_w.set_edgecolor(w_up_colors[i])
                                cs_w.set_linewidth(0.4)
                            except Exception:
                                pass
                else:
                    ax.text(
                        0.5, 0.05, 'P-Velocity (W) not available', transform=ax.transAxes,
                        ha='center', color='red', fontweight='bold', bbox=dict(facecolor='white', alpha=0.7)
                    )

                # 3. 相当温位 (Theta-e) 等値線・白縁ラベル
                cs_theta_e = ax.contour(lat, pressure, theta_e, levels=theta_e_levels, colors='black', linewidths=0.35, alpha=0.5)
                _label_contours_if_present(ax, cs_theta_e, halo_width=1.6, levels=label_levels, inline=True, fontsize=7, fmt='%d')

                # 4. 等温線 (青実線、0℃ のみ太赤紫＋白ハローで強調)
                cs_temp = ax.contour(lat, pressure, temp_c, levels=non_zero_temp_levels, colors='#0000aa', linewidths=0.75, linestyles='solid', alpha=0.75)
                _label_contours_if_present(ax, cs_temp, halo_width=1.8, levels=non_zero_temp_labels, inline=True, fontsize=8, fmt='%d')

                cs_temp0 = ax.contour(lat, pressure, temp_c, levels=[0], colors='#c00080', linewidths=1.8, linestyles='solid', alpha=0.95, zorder=6)
                try:
                    cs_temp0.set_path_effects([pe.withStroke(linewidth=3.0, foreground='white', alpha=0.8), pe.Normal()])
                except Exception:
                    pass
                _label_contours_if_present(ax, cs_temp0, halo_width=2.2, inline=True, fontsize=8.5, fmt='0°C', colors='#a00068')

                # 5. 等風速線 (20kt 間隔, 破線)
                cs_wspd = ax.contour(lat, pressure, wspd_kt, levels=np.arange(20, 241, 20), colors='#333333', linestyles='--', linewidths=1.0)
                _label_contours_if_present(ax, cs_wspd, halo_width=1.8, inline=True, fontsize=8, fmt='%d', colors='#333333')

                # 6. 風の矢羽根
                skip_lat, skip_lev = 8, 1
                ax.barbs(
                    lat[::skip_lat], pressure[::skip_lev],
                    np.nan_to_num(u_kt[::skip_lev, ::skip_lat]), np.nan_to_num(v_kt[::skip_lev, ::skip_lat]),
                    length=4.5, linewidth=0.35, color='black', alpha=0.8
                )

                # 7. 地形プロファイル
                cache_path = os.path.join(temp_dir, f"terrain_lon{target_lon:.1f}.npy")
                if terrain_lat is not None and os.path.exists(cache_path):
                    try:
                        sp_col = np.load(cache_path)
                        sp_interp = np.clip(np.interp(lat, terrain_lat, sp_col), 100.0, 1050.0)
                        ax.fill_between(lat, 1050, sp_interp, color='dimgray', zorder=10)
                    except Exception:
                        pass

                ax.set_yscale('log')
                ax.set_ylim(1000, 100)
                ax.set_yticks([1000, 850, 700, 600, 500, 400, 300, 200, 100])
                ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter('%g'))
                ax.set_xlim(22.4, 47.6)
                ax.set_xticks(np.arange(25, 46, 5))
                ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%g°N'))
                ax.set_ylabel('Pressure (hPa)')
                ax.set_xlabel('Latitude (°N)')
                ax.set_title(
                    f"MSM Cross-Section at {target_lon}°E (Theta-e, Temp, Wind & Upward Flow)\n{time_header}",
                    loc='left', fontsize=12, pad=28
                )

                leg = ax.legend(
                    handles=cross_legend_handles,
                    loc='lower center',
                    bbox_to_anchor=(0.5, 1.01),
                    ncol=4,
                    fontsize=8.5,
                    facecolor='#fafafa',
                    framealpha=0.95,
                    edgecolor='#cccccc',
                    handlelength=2.2,
                    columnspacing=1.4,
                    borderpad=0.35,
                )
                leg.set_zorder(12)

                cbar = fig.colorbar(cf, ax=ax, orientation='vertical', pad=0.04, aspect=30, shrink=0.9, ticks=cbar_ticks, format='%g')
                cbar.set_label('Equivalent Potential Temperature (K)')

                if w_exists:
                    cmap_w = mcolors.ListedColormap(w_up_colors)
                    norm_w = mcolors.BoundaryNorm(w_up_levels, cmap_w.N)
                    sm = plt.cm.ScalarMappable(cmap=cmap_w, norm=norm_w)
                    cbar_w = fig.colorbar(sm, ax=ax, orientation='horizontal', pad=0.07, aspect=40, shrink=0.8, extend='min')
                    cbar_w.set_label('Upward P-Velocity (hPa/h) (Shown by hatching in the plot)')
                    cbar_w.set_ticks(w_up_ticks)

                ax.text(
                    0.5, -0.20,
                    '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                    ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray'
                )

                frame_path = os.path.join(temp_dir, f"frame_{global_idx:03d}_lon{target_lon:.1f}.png")
                plt.savefig(frame_path, bbox_inches='tight', dpi=300, facecolor='white')
                plt.close(fig)

            print(f"Processed: FH{forecast_hour:02d} - Lon:{target_longitudes_str}")
            sys.stdout.flush()
            gc.collect()

        del data_file, w_da_all
        gc.collect()
        return True
    except Exception as e:
        print(f"\nWorker Error: {e}")
        traceback.print_exc()
        sys.stdout.flush()
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--range_worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--num_steps", type=int, default=1)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--global_idx", type=int, default=0)
    parser.add_argument("--base_time_str", type=str)
    parser.add_argument("--target_longitudes", type=str)
    parser.add_argument("--prev_fname", type=str, default=None)
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--c_step", type=float)
    parser.add_argument("--label_step", type=float)
    parser.add_argument("--tick_step", type=float)
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--keep-images", action="store_true")
    parser.add_argument("--delete-images", action="store_true")
    args = parser.parse_args()

    if args.range_worker:
        run_range_worker(args.fname, args.target_longitudes)
        sys.exit(0)
    elif args.worker:
        success = run_worker(
            args.fname, args.start_step, args.num_steps, args.temp_dir,
            args.global_idx, args.base_time_str, args.target_longitudes,
            args.vmin, args.vmax, args.c_step, args.label_step, args.tick_step,
            prev_fname=args.prev_fname
        )
        sys.exit(0 if success else 1)
    else:
        try:
            run_manager(
                init_arg=args.init,
                lon_arg=args.lon,
                max_files=args.max_files,
                max_steps=args.max_steps,
                keep_images=args.keep_images,
                delete_images=args.delete_images
            )
        except KeyboardInterrupt:
            print("\n操作がキャンセルされました。")
            sys.exit(0)


if __name__ == "__main__":
    main()
