import os
import sys
from jma_common_utils import JMAUtils

import re
import datetime
from pathlib import Path
import shutil
import time
import gc
import glob
import argparse
import subprocess

import xarray as xr
import numpy as np
import metpy.calc as mpcalc
from metpy.units import units
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
from matplotlib.patches import Patch
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# 日本語フォントの設定（Windows標準のMS Gothicを指定）
plt.rcParams['font.family'] = 'MS Gothic'

# MetPyの単位レジストリに PVU を定義
try:
    units.define('PVU = 10**-6 * kelvin * meter**2 / (kilogram * second) = PVU')
except Exception:
    pass

BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
# MSM L-pall (気圧面) ファイルパターン
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

# 都道府県境界データをグローバルで一度だけ定義し、ループ内での再ロードを防ぐ
PREFECTURES = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')

def open_msm_isobaric(path):
    target_levels = [100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 850, 900, 925, 950, 975, 1000]

    datasets = []
    for var_name in ["u", "v", "t"]:
        idx_p = f"{path}.{var_name}.idx"
        try:
            ds_v = xr.open_dataset(path, engine="cfgrib", backend_kwargs={
                "filter_by_keys": {"typeOfLevel": "isobaricInhPa", "shortName": var_name},
                "indexpath": idx_p
            }, chunks={'step': 1})
            p_coord = "isobaricInhPa" if "isobaricInhPa" in ds_v.coords else "level" if "level" in ds_v.coords else None
            if p_coord:
                available_levels = [l for l in target_levels if l in ds_v[p_coord].values]
                if available_levels:
                    ds_var = ds_v.sel({p_coord: available_levels})
                    if p_coord != "isobaricInhPa":
                        ds_var = ds_var.rename({p_coord: "isobaricInhPa"})
                    datasets.append(ds_var)
        finally:
            JMAUtils.cleanup_idx(idx_p)

    # 個別に読み込んだ変数をマージ
    ds = xr.merge(datasets, compat='override')

    ds = ds.sortby("latitude").sortby("isobaricInhPa", ascending=True)
    return ds

def compute_tropopause(ds):
    # PV計算
    p = ds['isobaricInhPa'].metpy.unit_array
    T = ds['t'].metpy.unit_array
    u = ds['u'].metpy.unit_array
    v = ds['v'].metpy.unit_array
    lat = ds['latitude'].metpy.unit_array
    lon = ds['longitude'].metpy.unit_array

    theta = mpcalc.potential_temperature(p[:, None, None], T)
    del T # 温度配列は不要になったので即座に解放

    dx, dy = mpcalc.lat_lon_grid_deltas(lon, lat)
    
    pv = mpcalc.potential_vorticity_baroclinic(
        theta, p[:, None, None], u, v,
        dx[None, :, :], dy[None, :, :],
        lat[None, :, None]
    )
    del theta, dx, dy, u, v # 3次元の中間配列を全て削除
    gc.collect()

    pv_pvu = pv.to('PVU').magnitude
    del pv

    abs_pv = np.abs(pv_pvu)

    # PV=2.0面の気圧補間
    from metpy.interpolate import interpolate_to_isosurface
    p_3d = np.broadcast_to(ds['isobaricInhPa'].values[:, None, None], abs_pv.shape)
    
    tp_p = interpolate_to_isosurface(abs_pv, p_3d, 2.0)
    del p_3d
    
    # 風の成分も float32 で計算
    u_vals = ds['u'].values.astype(np.float32) # ここで実データがメモリに乗る
    tp_u = interpolate_to_isosurface(abs_pv, u_vals, 2.0)
    del u_vals

    v_vals = ds['v'].values.astype(np.float32)
    tp_v = interpolate_to_isosurface(abs_pv, v_vals, 2.0)
    del v_vals
    
    del pv_pvu, abs_pv # 重い3次元配列を削除
    gc.collect()

    coords = {k: v for k, v in ds.coords.items() if k != 'isobaricInhPa'}
    return xr.Dataset({
        "tropopause_pressure": (("latitude", "longitude"), tp_p.astype(np.float32)),
        "tropopause_u": (("latitude", "longitude"), tp_u),
        "tropopause_v": (("latitude", "longitude"), tp_v),
        "tropopause_speed": (("latitude", "longitude"), np.sqrt(tp_u**2 + tp_v**2))
    }, coords=coords).expand_dims("step") # 後続の処理のためにstep次元を復元

def plot_msm_tropopause(ds_tp, step_idx, png_path):
    data = ds_tp.isel(step=step_idx)
    base_time = data.time.dt.strftime('%Y-%m-%d %H:%M UTC').item()
    valid_time = JMAUtils.format_valid_time_jst(data.valid_time)
    fh = int(data.step.values / np.timedelta64(1, 'h'))
    
    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    
    ax.add_feature(PREFECTURES, linewidth=0.5, edgecolor='gray')

    # 圏界面気圧（カラーシェード）（最上層100hPaの平坦領域を塗るため開始値を99に変更）
    levels = np.concatenate(([99], np.arange(125, 525, 25)))
    cf = ax.contourf(data.longitude, data.latitude, data.tropopause_pressure, levels=levels, cmap='turbo_r', extend="both", transform=ccrs.PlateCarree())
    cbar = plt.colorbar(cf, orientation="vertical", label="Tropopause pressure (hPa)", shrink=0.8, pad=0.02)
    cbar.set_ticks(np.arange(100, 550, 50).tolist())
    cbar.ax.invert_yaxis()

    # 圏界面のジェット気流（強風軸の強調）
    speed_kt = (data.tropopause_speed.values * units('m/s')).to('knots').magnitude

    # 80ノット以上の強風域を白の網目で描画
    if np.nanmax(speed_kt) >= 80:
        hatch_levels = [80, 120, 1000]
        hatches = ['////', 'xxxx']
        cf_hatch = ax.contourf(data.longitude, data.latitude, speed_kt, 
                               levels=hatch_levels, hatches=hatches, 
                               colors='none', transform=ccrs.PlateCarree())
        # Matplotlib 3.8+ 対応
        cf_hatch.set_edgecolor('white')
        cf_hatch.set_linewidth(0.5)

    # 等風速線を描画し、数値ラベルを追加
    speed_levels = [60, 80, 100, 120, 150, 180]
    cs = ax.contour(data.longitude, data.latitude, speed_kt, levels=speed_levels, 
                    colors='white', linewidths=1.2, alpha=0.8, transform=ccrs.PlateCarree())
    JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='black', inline=True, fontsize=10, fmt='%d', colors='white')

    u_kt = (data.tropopause_u.values * units('m/s')).to('knots').magnitude
    v_kt = (data.tropopause_v.values * units('m/s')).to('knots').magnitude
    skip_lat = 10
    skip_lon = 8
    ax.barbs(data.longitude[::skip_lon], data.latitude[::skip_lat], 
             u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon], 
             transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black')

    # 強風域（ジェット気流）の凡例を右下に追加（80-120kt と 120kt+ の2段階）
    bg_color = plt.get_cmap('turbo_r')(0.0)
    jet_80 = Patch(facecolor=bg_color, edgecolor='white', hatch='////', label='Jet Stream (80-120kt)')
    jet_120 = Patch(facecolor=bg_color, edgecolor='white', hatch='xxxx', label='Jet Stream (≥120kt)')
    ax.legend(handles=[jet_80, jet_120], loc='lower right', fontsize=10, frameon=True, facecolor='white', framealpha=0.8)

    plt.title(f"MSM Dynamical Tropopause Pressure (PV=2.0)\nBase: {base_time} / Valid: {valid_time} (FH{fh:03d})", fontsize=16)
    ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
            ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.cla()
    plt.close(fig)
    plt.close('all')

def run_worker(rel_path, fname, init_ts, temp_dir, step_start=None, step_end=None):
    """子プロセスとして実行される処理：1つの予報時間ステップの計算と描画を担当"""
    try:
        range_str = f"Indices {step_start} to {step_end}" if step_start is not None else "Full"
        print(f"\n--- Worker Start: {fname} ({range_str}) ---")
        grib_path = Path("data_msm") / fname
        ds_full = open_msm_isobaric(grib_path)

        if step_start is not None or step_end is not None:
            # step次元が存在する場合のみスライスを適用
            if 'step' in ds_full.dims:
                ds_full = ds_full.isel(step=slice(step_start, step_end))

        # スライスした範囲のみを処理
        num_steps = ds_full.sizes.get("step", 1)
        for s in range(num_steps):
            # フル解像度・全領域での計算
            ds_step = ds_full.isel(step=s) if "step" in ds_full.dims else ds_full
            ds_step = ds_step.sortby("latitude").astype(np.float32).compute()
            ds_tp = compute_tropopause(ds_step)
            
            fh_val = int(ds_step.step.values / np.timedelta64(1, 'h'))
            png_p = os.path.join(temp_dir, f"tp_{init_ts}_fh{fh_val:03d}.png")
            plot_msm_tropopause(ds_tp, 0, png_p)

            ds_step.close()
            ds_tp.close()
            print(f"  Processed MSM FH{fh_val:03d}")
            del ds_step, ds_tp, fh_val
            gc.collect()

        ds_full.close()
        print(f"--- Worker Finished: {fname} ---\n")
        return True
    except Exception as e:
        print(f"Error in worker ({fname}): {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help="Run in worker mode")
    parser.add_argument("--fname", type=str, help="GRIB file name")
    parser.add_argument("--init_ts", type=str, help="Initial timestamp")
    parser.add_argument("--rel_path", type=str, help="Relative path on server")
    parser.add_argument("--temp_dir", type=str, help="Temporary directory")
    parser.add_argument("--step_start", type=int, help="Step index start")
    parser.add_argument("--step_end", type=int, help="Step index end")
    args = parser.parse_args()

    # --- Worker Mode ---
    if args.worker:
        success = run_worker(args.rel_path, args.fname, args.init_ts, args.temp_dir, args.step_start, args.step_end)
        sys.exit(0 if success else 1)

    # --- Manager Mode ---
    print("MSM 動力学的圏界面解析 (PV=2.0PVU) - Subprocess Manager")
    
    # 引数があればそれを使用、なければ入力を促す
    user_input = getattr(args, 'init_ts', None)
    if not user_input:
        try:
            user_input = input("初期時刻 (UTC) Enter:最新 / YYYYMMDDHH:指定 >> ").strip()
        except (KeyboardInterrupt, EOFError):
            user_input = ""

    # 確認プロンプト: 全ての入力が完了した後、処理開始前に明示的な確認を求める
    print(f"\n以下の設定で処理を開始します。")
    print(f"  初期時刻: {'最新' if not user_input else user_input} UTC")
    
    try:
        confirm = input("続行するには Enter を押してください。中止する場合は 'n' を入力してください >> ").strip().lower()
        if confirm == 'n':
            print("処理が中止されました。")
            sys.exit(0)
    except KeyboardInterrupt:
        print("\n操作がキャンセルされました。")
        sys.exit(0)


    try:
        # JMAUtils を使用してパスと初期時刻を一括取得
        # 戻り値は (rel_path, init_ts, target_files) の3つなので、正しく受け取る
        rel_path, init_ts, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
        
        # target_files（ファイル名のリスト）からFH情報を抽出し、重複を除去してリスト化
        raw_files = []
        for fname in target_files:
            m = re.search(FILENAME_PATTERN, fname)
            if m:
                raw_files.append((m.group(0), m.group(1), int(m.group(2)), int(m.group(3))))
        available_files = sorted(list(set(raw_files)), key=lambda x: x[2])

        if not available_files: raise ValueError("No files found.")
        print(f"初期時刻 {init_ts}: {len(available_files)} 個のファイルを順番に処理します。")

        script_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_Dynamic_Tropopause_PVU2.0_forecast")
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Dynamic_Tropopause_PVU2.0_forecast")
        if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
        os.makedirs(temp_dir, exist_ok=True)
        os.makedirs(video_dir, exist_ok=True)
        os.makedirs("data_msm", exist_ok=True) # マネージャー側で先に作成
        
        # ファイルごとに自分自身をサブプロセスとして起動
        for f_info in available_files:
            fname, _, fh_start, fh_end = f_info
            
            # マネージャー側で一度だけダウンロード
            url = f"{BASE_URL}{rel_path}/{fname}"
            grib_path = JMAUtils.download_file(url, f"data_msm/{fname}", verify_ssl=False)

            # ファイル内の実際のステップ数を確認（3時間間隔等の実ステップ数を取得）
            try:
                with xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}}) as ds_check:
                    actual_steps = ds_check.sizes.get('step', 1)
            except Exception:
                actual_steps = 1
            
            # MSM L-pallの動力学的圏界面計算は極めてメモリ消費が激しいため、
            # 1ステップ（1予報時間）ごとにプロセスを再起動して ecCodes の内部メモリを完全にリセットします。
            for start_idx in range(0, actual_steps):
                end_idx = start_idx + 1
                
                worker_cmd = [
                    sys.executable, __file__,
                    "--worker",
                    "--fname", fname,
                    "--init_ts", init_ts,
                    "--rel_path", rel_path,
                    "--temp_dir", temp_dir,
                    "--step_start", str(start_idx),
                    "--step_end", str(end_idx)
                ]
                subprocess.run(worker_cmd, check=True)

            # ファイル単位の処理が終わったら削除
            if grib_path.exists():
                try:
                    time.sleep(0.5)
                    grib_path.unlink()
                    JMAUtils.cleanup_idx(grib_path)
                except Exception:
                    pass

        # 全ての画像が揃ったので、Managerが動画を作成
        png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
        if png_list:
            out_video = os.path.join(video_dir, f"{init_ts}_MSM_Dynamic_Tropopause_PVU2.mp4")
            print(f"Creating video: {out_video}")
            JMAUtils.make_video(png_list, out_video, fps=3)

            print(f"\n完了: {out_video}")
            delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
            if delete_confirm == 'y':
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("削除しました。")

    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user (KeyboardInterrupt). Cleaning up...")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        shutil.rmtree("data_msm", ignore_errors=True)

if __name__ == "__main__":
    main()