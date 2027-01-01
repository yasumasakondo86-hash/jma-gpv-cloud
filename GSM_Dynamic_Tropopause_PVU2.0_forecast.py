import os
import sys
from jma_common_utils import JMAUtils

import re
import datetime
from pathlib import Path
import shutil
import time
import cv2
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
import matplotlib.ticker as mticker
# 日本語フォントの設定（Windows標準のMS Gothicを指定）
plt.rcParams['font.family'] = 'MS Gothic'

# MetPyの単位レジストリに PVU を定義
try:
    units.define('PVU = 10**-6 * kelvin * meter**2 / (kilogram * second) = PVU')
except Exception:
    pass

BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
# GSM GPV (Regular Lat-Lon) ファイルパターン: Z__C_RJTD_YYYYMMDDHH0000_GSM_GPV_Rgl_FDxxxx_grib2.bin
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)

def open_gsm_isobaric(path):
    """GSM GRIB2ファイルから気圧面データを安全に開く。解像度(格子点数)の混在に対応。"""
    target_levels = [100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
    
    # GSM Rgl 格子の標準的な点数候補 (0.5度: 259920, 1.0度: 65160)
    n_points_candidates = [259920, 65160, 260281, 10512]
    
    datasets = []
    for var_name in ["u", "v", "t"]:
        ds_var = None
        for n_pts in n_points_candidates:
            # Windows環境での競合やインデックス破損を防ぐため、個別のインデックスパスを指定
            idx_p = f"{path}.{var_name}.{n_pts}.idx"
            try:
                ds_v = xr.open_dataset(path, engine="cfgrib", backend_kwargs={
                    "filter_by_keys": {
                        "typeOfLevel": "isobaricInhPa", 
                        "shortName": var_name,
                        "numberOfPoints": n_pts
                    },
                    "indexpath": idx_p
                }, chunks={'step': 1})
                
                if len(ds_v.data_vars) > 0:
                    p_coord = "isobaricInhPa" if "isobaricInhPa" in ds_v.coords else "level" if "level" in ds_v.coords else None
                    if p_coord:
                        available_levels = [l for l in target_levels if l in ds_v[p_coord].values]
                        if available_levels:
                            ds_v_sel = ds_v.sel({p_coord: available_levels})
                            if p_coord != "isobaricInhPa":
                                ds_v_sel = ds_v_sel.rename({p_coord: "isobaricInhPa"})
                            ds_var = ds_v_sel
                            datasets.append(ds_var)
                            break
            except Exception:
                continue
            finally:
                JMAUtils.cleanup_idx(idx_p)
        
        if ds_var is None:
            # フォールバック: 点数を指定せずに試行
            try:
                ds_v = xr.open_dataset(path, engine="cfgrib", backend_kwargs={
                    "filter_by_keys": {"typeOfLevel": "isobaricInhPa", "shortName": var_name}
                }, chunks={'step': 1})
                p_coord = "isobaricInhPa" if "isobaricInhPa" in ds_v.coords else "level" if "level" in ds_v.coords else None
                if p_coord:
                    available_levels = [l for l in target_levels if l in ds_v[p_coord].values]
                    if available_levels:
                        ds_v_sel = ds_v.sel({p_coord: available_levels})
                        if p_coord != "isobaricInhPa":
                            ds_v_sel = ds_v_sel.rename({p_coord: "isobaricInhPa"})
                        datasets.append(ds_v_sel)
            except: pass

    ds = xr.merge(datasets, compat='override')

    # MetPyの計算のため、緯度を南から北へ、気圧を上層から下層へソート
    ds = ds.sortby("latitude").sortby("isobaricInhPa", ascending=True)
    ds = ds.sel(latitude=slice(5, 70), longitude=slice(75, 190))
    return ds

def compute_tropopause(ds):
    """MetPyを使用してPV=2.0面の物理量を計算する"""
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

def plot_gsm_tropopause(ds_tp, png_path):
    """GSM広域（アジア太平洋）の圏界面描画"""
    data = ds_tp.isel(step=0)
    base_time = data.time.dt.strftime('%Y-%m-%d %H:%M UTC').item()
    valid_time = JMAUtils.format_valid_time_jst(data.valid_time)
    fh = int(data.step.values / np.timedelta64(1, 'h'))
    
    fig = plt.figure(figsize=(13.5, 10))
    # FXFE5782 準拠 ポーラーステレオ図法
    proj = ccrs.Stereographic(central_latitude=90, central_longitude=140, true_scale_latitude=60)
    ax = plt.axes(projection=proj)
    ax.set_extent(FXFE_EXTENT_M, crs=proj)
    
    ax.add_feature(cfeature.LAND, facecolor='whitesmoke', zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=3)
    ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5, zorder=3)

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

    # 圏界面気圧（カラーシェード）
    # 25hPa単位で塗り分けるためにレベルを設定（最上層100hPaの平坦領域を塗るため開始値を99に変更）
    levels = np.concatenate(([99], np.arange(125, 525, 25)))
    cf = ax.contourf(data.longitude, data.latitude, data.tropopause_pressure, 
                     levels=levels, cmap='turbo_r', extend="both", transform=ccrs.PlateCarree())
    cbar = plt.colorbar(cf, orientation="vertical", label="Tropopause pressure (hPa)", shrink=0.7, pad=0.02)
    cbar.set_ticks(np.arange(100, 550, 50).tolist()) # カラーバーの目盛りは見やすさのため50hPa間隔に維持
    cbar.ax.invert_yaxis()

    # 圏界面のジェット気流（強風軸の強調）
    speed_kt = (data.tropopause_speed.values * units('m/s')).to('knots').magnitude
    
    # 80ノット以上の強風域を白の網目（ハッチング）で描画
    if np.nanmax(speed_kt) >= 80:
        # 80-120kt: 斜線('////'), 120kt以上: 格子目('xxxx')
        hatch_levels = [80, 120, 1000]
        hatches = ['////', 'xxxx']
        cf_hatch = ax.contourf(data.longitude, data.latitude, speed_kt, 
                               levels=hatch_levels, hatches=hatches, 
                               colors='none', transform=ccrs.PlateCarree())
        # Matplotlib 3.8+ 対応
        cf_hatch.set_edgecolor('white')
        cf_hatch.set_linewidth(0.5)

    # 等風速線を描画し、ラベルを追加
    speed_levels = [60, 80, 100, 120, 150, 180]
    cs = ax.contour(data.longitude, data.latitude, speed_kt, levels=speed_levels, 
                    colors='white', linewidths=1.2, alpha=0.8, transform=ccrs.PlateCarree())
    JMAUtils.label_contours_with_halo(ax, cs, halo_width=1.8, halo_color='black', inline=True, fontsize=10, fmt='%d', colors='white')

    # 風の矢羽根（間引き）
    u_kt = (data.tropopause_u.values * units('m/s')).to('knots').magnitude
    v_kt = (data.tropopause_v.values * units('m/s')).to('knots').magnitude
    ax.barbs(data.longitude, data.latitude, u_kt, v_kt, regrid_shape=(32, 24), 
             transform=ccrs.PlateCarree(), length=4.5, linewidth=0.4, color='black')

    # 強風域（ジェット気流）の凡例を右下に追加（80-120kt と 120kt+ の2段階）
    bg_color = plt.get_cmap('turbo_r')(0.0)
    jet_80 = Patch(facecolor=bg_color, edgecolor='white', hatch='////', label='Jet Stream (80-120kt)')
    jet_120 = Patch(facecolor=bg_color, edgecolor='white', hatch='xxxx', label='Jet Stream (≥120kt)')
    ax.legend(handles=[jet_80, jet_120], loc='lower right', fontsize=10, frameon=True, facecolor='white', framealpha=0.8)

    plt.title(f"GSM Dynamical Tropopause Pressure (PV=2.0)\nBase: {base_time} / Valid: {valid_time} (FH{fh:03d})", fontsize=16, pad=12)
    ax.text(0.5, -0.055, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
            ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.cla()
    plt.close(fig)
    plt.close('all')

def run_worker(rel_path, fname, init_ts, temp_dir, step_start=None, step_end=None):
    """子プロセス: 1つの時間ステップの計算と描画を担当"""
    try:
        grib_path = Path("data_gsm") / fname
        ds_full = open_gsm_isobaric(grib_path)

        if step_start is not None or step_end is not None:
            if 'step' in ds_full.dims:
                ds_full = ds_full.isel(step=slice(step_start, step_end))

        num_steps = ds_full.sizes.get("step", 1)
        for s in range(num_steps):
            ds_step = ds_full.isel(step=s) if "step" in ds_full.dims else ds_full
            ds_step = ds_step.astype(np.float32).compute()
            ds_tp = compute_tropopause(ds_step)
            
            fh_val = int(ds_step.step.values / np.timedelta64(1, 'h'))
            png_p = os.path.join(temp_dir, f"tp_{init_ts}_fh{fh_val:03d}.png")
            plot_gsm_tropopause(ds_tp, png_p)
            
            print(f"  Processed GSM FH{fh_val:03d}")
            ds_step.close()
            ds_tp.close()
            del ds_step, ds_tp
            gc.collect()

        ds_full.close()
        return True
    except Exception as e:
        print(f"Error in worker ({fname}): {e}")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--init_ts", type=str)
    parser.add_argument("--rel_path", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--step_start", type=int, help="Step index start")
    parser.add_argument("--step_end", type=int, help="Step index end")
    args = parser.parse_args()

    if args.worker:
        success = run_worker(args.rel_path, args.fname, args.init_ts, args.temp_dir, args.step_start, args.step_end)
        sys.exit(0 if success else 1)

    print("GSM 動力学的圏界面解析 (PV=2.0PVU) - Subprocess Manager")
    user_input = input("初期時刻 (UTC) Enter:最新 / YYYYMMDDHH:指定 >> ").strip()

    try:
        print(f"\n以下の設定で処理を開始します。")
        print(f"  初期時刻: {'最新' if not user_input else user_input} UTC")
        confirm = input("続行するには Enter を押してください。中止する場合は 'n' を入力してください >> ").strip().lower()
        if confirm == 'n':
            print("処理が中止されました。")
            sys.exit(0)

        rel_path, init_ts, target_files = JMAUtils.get_remote_url_info(user_input, model_type="GSM", pattern=FILENAME_PATTERN, verify_ssl=False)
        if not target_files: raise ValueError("No files found.")

        # GSMの配信完全性チェック（配信途中の場合は警告と続行確認を表示）
        target_files = JMAUtils.check_gsm_completeness(target_files, init_ts, interactive=True)
        if not target_files:
            print("処理対象のファイルが見つかりませんでした。")
            sys.exit(0)
        
        print(f"初期時刻 {init_ts}: {len(target_files)} 個のファイルを処理します。")

        script_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_Dynamic_Tropopause_PVU2.0_forecast")
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_Dynamic_Tropopause_PVU2.0_forecast")
        
        if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
        os.makedirs(temp_dir, exist_ok=True)
        os.makedirs(video_dir, exist_ok=True)
        os.makedirs("data_gsm", exist_ok=True)
        
        for fname in target_files:
            url = f"{BASE_URL}{rel_path}/{fname}"
            grib_path = JMAUtils.download_file(url, f"data_gsm/{fname}", is_gsm=True, verify_ssl=False)

            # ファイル内のステップ数を確認
            try:
                with xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}}) as ds_check:
                    actual_steps = ds_check.sizes.get('step', 1)
            except:
                actual_steps = 1

            # 1ステップ（1予報時間）ごとにプロセスを再起動して ecCodes の内部メモリをリセット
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

            if grib_path.exists():
                try:
                    time.sleep(0.5)
                    grib_path.unlink()
                    JMAUtils.cleanup_idx(grib_path)
                except: pass

        # 動画作成
        png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
        if png_list:
            out_video = os.path.join(video_dir, f"GSM_Tropopause_{init_ts}.mp4")
            print(f"Creating video: {out_video}")
            JMAUtils.make_video(png_list, out_video, fps=3)

            print(f"\n完了: {out_video}")
            delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
            if delete_confirm == 'y':
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("削除しました。")
            
            shutil.rmtree("data_gsm", ignore_errors=True)

    except KeyboardInterrupt:
        print("\nCancelled by user.")
        shutil.rmtree("data_gsm", ignore_errors=True)
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()