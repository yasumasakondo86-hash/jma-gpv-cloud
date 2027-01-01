import os
import sys
import time
import glob
import re
import argparse
import subprocess
import gc
import datetime
import shutil

try:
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
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    sys.exit(1)

BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
FXFE_EXTENT_M = [-4634000.0, 2202000.0, -8544000.0, -3267000.0]  # FXFE5782 実測投影座標 (m)

def run_worker(fname, formatted_base_time, temp_dir, global_step_idx, prev_fname=None):
    """子プロセス: 1ファイルの計算と描画を担当"""
    target_levels = [850, 700]
    JMAUtils.cleanup_idx(fname)
    
    try:
        # 解析値と予報値の不一致を回避するため、変数を個別にロード
        var_datasets = []
        for vn in ['t', 'u', 'v', 'w']:
            try:
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': 700 if vn == 'w' else target_levels, 'shortName': vn},
                    'indexpath': f"{fname}.{vn}.idx"
                })
                if len(ds_v.data_vars) > 0:
                    var_datasets.append(ds_v.load())
                    ds_v.close()
            except Exception:
                continue

        if not var_datasets:
            print(f"  Warning: Required variables not found in {fname}")
            return False

        ds_file = xr.merge(var_datasets, compat='override', join='outer')

        try:
            num_file_steps = len(ds_file.step) if 'step' in ds_file.dims else 1
            for s in range(num_file_steps):
                data_step = ds_file.isel(step=s) if 'step' in ds_file.dims else ds_file
                data_step = data_step.sortby("latitude").sortby("longitude")
                data_step = data_step.sel(latitude=slice(5, 70), longitude=slice(75, 190)).load()
                
                if 'step' in data_step.coords:
                    forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
                else:
                    m = re.search(r"FD(\d{2})(\d{2})", fname)
                    if m:
                        forecast_hour = int(m.group(1)) * 24 + int(m.group(2))
                    else:
                        forecast_hour = 0
                
                # 変数の取得 (座標名の不一致や解析値での変数欠落に柔軟に対応)
                try:
                    def get_da_at_level(da, level):
                        if 'isobaricInhPa' in da.dims:
                            return da.sel(isobaricInhPa=level)
                        return da

                    t_850_da = get_da_at_level(data_step['t'], 850)
                    t_850 = t_850_da.values - 273.15  # 高速NumPy演算
                    u_850 = get_da_at_level(data_step['u'], 850)
                    v_850 = get_da_at_level(data_step['v'], 850)
                    u_kt = u_850.values * 1.943844  # 高速NumPy演算
                    v_kt = v_850.values * 1.943844

                    lat, lon = data_step.latitude, data_step.longitude
                    p_vel_700 = np.full((len(lat), len(lon)), np.nan, dtype=np.float32)

                    if forecast_hour == 0:
                        # 【第一推定値利用方式】前時刻ラン (6時間前) の FT=06 (現時刻検証値) を利用
                        w_loaded = False
                        if prev_fname and prev_fname != "None" and os.path.exists(prev_fname):
                            try:
                                print("  初期時刻 (FH00) の鉛直流 (P-VEL) を前時刻 FT=06 (第一推定値) より抽出中...")
                                idx_prev_w = f"{prev_fname}.w700.idx"
                                with xr.open_dataset(prev_fname, engine="cfgrib", backend_kwargs={
                                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': 700, 'shortName': 'w'},
                                    'indexpath': idx_prev_w
                                }) as ds_pw:
                                    if 'w' in ds_pw:
                                        da_pw = ds_pw['w'].load()
                                        da_pw = da_pw.sortby("latitude").sortby("longitude")
                                        da_pw = da_pw.sel(latitude=slice(5, 70), longitude=slice(75, 190)).squeeze()
                                        if da_pw.shape != t_850.shape:
                                            da_pw = da_pw.reindex_like(t_850_da.squeeze(), method='nearest')
                                        p_vel_700 = da_pw.values * 36.0  # Pa/s -> hPa/h
                                        w_loaded = True
                                        del da_pw
                            except Exception as e:
                                print(f"  Warning: 前時刻ファイルからの700hPa上昇流(FT=06)抽出に失敗しました: {e}")

                        # 前時刻データが利用できない場合のフォールバック (現ランのFD0006ファイルが存在する場合はそこから読み込む)
                        if not w_loaded:
                            dir_name = os.path.dirname(fname)
                            base_name = os.path.basename(fname)
                            fd06_name = re.sub(r"FD\d{4}", "FD0006", base_name)
                            fd06_path = os.path.join(dir_name, fd06_name)
                            if os.path.exists(fd06_path):
                                try:
                                    print("  Warning: 前時刻データ不在のため、現ランFD0006の鉛直流で代替します...")
                                    with xr.open_dataset(fd06_path, engine="cfgrib", backend_kwargs={
                                        'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': 700, 'shortName': 'w'},
                                        'indexpath': f"{fd06_path}.w700.idx"
                                    }) as ds_fb:
                                        if 'w' in ds_fb:
                                            da_fb = ds_fb['w'].load()
                                            da_fb = da_fb.sortby("latitude").sortby("longitude")
                                            da_fb = da_fb.sel(latitude=slice(5, 70), longitude=slice(75, 190)).squeeze()
                                            if da_fb.shape != t_850.shape:
                                                da_fb = da_fb.reindex_like(t_850_da.squeeze(), method='nearest')
                                            p_vel_700 = da_fb.values * 36.0
                                            w_loaded = True
                                            del da_fb
                                except Exception as e:
                                    print(f"  Warning: 代替上昇流の抽出にも失敗しました: {e}")
                    else:
                        if 'w' in data_step:
                            w_700_da = get_da_at_level(data_step['w'], 700)
                            p_vel_700 = np.squeeze(w_700_da.values) * 36.0

                except (KeyError, ValueError, AttributeError) as e:
                    print(f"  Warning: Required variables not found in FH{forecast_hour:03d}: {e}")
                    continue

                fig = plt.figure(figsize=(13.5, 10))
                proj = ccrs.Stereographic(central_latitude=90, central_longitude=140, true_scale_latitude=60)
                ax = plt.axes(projection=proj)
                ax.set_extent(FXFE_EXTENT_M, crs=proj)
                
                ax.add_feature(cfeature.LAND, facecolor='whitesmoke', zorder=0)
                ax.add_feature(cfeature.COASTLINE, linewidth=1.0, zorder=4)
                ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.7, zorder=4)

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

                # 1. 気温 (850hPa) 陰影 (turbo, 通常向きカラーバー)
                t_levs = np.arange(-30, 28, 3)  # -30 ~ +27℃ (3℃刻み)
                cf = ax.contourf(lon, lat, t_850, levels=t_levs, cmap='turbo', extend='both',
                                 transform=ccrs.PlateCarree(), zorder=1)
                cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.82)
                cbar.set_ticks(list(range(-30, 28, 6)))
                cbar.set_label('850hPa Temperature (℃)')

                # 2. 気温 (850hPa) 補助等値線 (6℃刻み暗灰線 + 0℃強調線)
                t_levs_main = [v for v in range(-30, 31, 6) if v != 0]
                ax.contour(lon, lat, t_850, levels=t_levs_main, colors='#222222',
                           linewidths=0.6, linestyles='solid', alpha=0.55,
                           transform=ccrs.PlateCarree(), zorder=2)

                if np.nanmin(t_850) <= 0.0 <= np.nanmax(t_850):
                    cs_0 = ax.contour(lon, lat, t_850, levels=[0.0], colors='black',
                                      linewidths=1.4, linestyles='solid',
                                      transform=ccrs.PlateCarree(), zorder=2.2)
                    if hasattr(cs_0, 'set_path_effects'):
                        cs_0.set_path_effects([pe.Stroke(linewidth=2.6, foreground='white', alpha=0.85), pe.Normal()])
                    elif hasattr(cs_0, 'collections'):
                        for col in cs_0.collections:
                            col.set_path_effects([pe.Stroke(linewidth=2.6, foreground='white', alpha=0.85), pe.Normal()])
                    clbls_0 = ax.clabel(cs_0, inline=True, fontsize=9, fmt='0℃', colors='black')
                    if clbls_0:
                        plt.setp(clbls_0, clip_on=True,
                                 path_effects=[pe.Stroke(linewidth=2.2, foreground='white', alpha=0.9), pe.Normal()],
                                 weight='bold')

                # 3. 鉛直流 (700hPa) 上昇流強調表示 (案A: 半透明スモーク + 3段階白ハッチ + 白縁取り黒等値線)
                if p_vel_700 is not None and not np.isnan(p_vel_700).all() and np.nanmax(np.abs(p_vel_700)) > 0:
                    w_min = float(np.nanmin(p_vel_700))
                    if w_min <= -10.0:
                        up_levels = [-1000.0, -60.0, -30.0, -10.0]
                        smoke_colors = [(0.0, 0.0, 0.0, 0.48), (0.0, 0.0, 0.0, 0.32), (0.0, 0.0, 0.0, 0.16)]
                        ax.contourf(lon, lat, p_vel_700, levels=up_levels, colors=smoke_colors,
                                    transform=ccrs.PlateCarree(), zorder=2.5)

                        cf_hatch = ax.contourf(lon, lat, p_vel_700, levels=up_levels,
                                               hatches=['xxxx', 'xx', '///'], colors='none',
                                               transform=ccrs.PlateCarree(), zorder=2.8)
                        if hasattr(cf_hatch, 'set_edgecolor'):
                            cf_hatch.set_edgecolor('white')
                            cf_hatch.set_linewidth(0.55)
                        elif hasattr(cf_hatch, 'collections'):
                            for col in cf_hatch.collections:
                                col.set_edgecolor('white')
                                col.set_linewidth(0.55)

                        w_clevs = [lv for lv in [-100, -80, -60, -40, -20, -10] if w_min <= lv]
                        if w_clevs:
                            w_lws = [1.05 if lv <= -20 else 0.7 for lv in w_clevs]
                            cs_w = ax.contour(lon, lat, p_vel_700, levels=w_clevs, colors='black',
                                              linewidths=w_lws, linestyles='solid',
                                              transform=ccrs.PlateCarree(), zorder=3.2)
                            if hasattr(cs_w, 'set_path_effects'):
                                cs_w.set_path_effects([pe.Stroke(linewidth=1.6, foreground='white', alpha=0.72), pe.Normal()])
                            elif hasattr(cs_w, 'collections'):
                                for col in cs_w.collections:
                                    col.set_path_effects([pe.Stroke(linewidth=1.6, foreground='white', alpha=0.72), pe.Normal()])
                            w_label_levs = [lv for lv in [-100, -80, -60, -40, -20] if w_min <= lv]
                            if w_label_levs:
                                clbls_w = ax.clabel(cs_w, levels=w_label_levs, inline=True, fontsize=8.5, fmt='%d', colors='black')
                                if clbls_w:
                                    plt.setp(clbls_w, clip_on=True,
                                             path_effects=[pe.Stroke(linewidth=2.0, foreground='white', alpha=0.9), pe.Normal()],
                                             weight='bold')
                else:
                    ax.text(0.5, 0.05, f'Vertical Velocity Not Available (FH{forecast_hour:03d})', 
                            transform=ax.transAxes, ha='center', color='red', weight='bold',
                            bbox=dict(facecolor='white', alpha=0.8), zorder=8)

                # 4. 風 (850hPa) 矢羽根 (細い白縁取り)
                barbs = ax.barbs(lon.values, lat.values, u_kt, v_kt, regrid_shape=(32, 24),
                                 transform=ccrs.PlateCarree(), length=4.5, linewidth=0.45, color='black', zorder=5)
                barbs.set_path_effects([pe.Stroke(linewidth=0.85, foreground='white', alpha=0.85), pe.Normal()])

                # 5. 上昇流凡例 (右下)
                up_10 = Patch(facecolor=(0.35, 0.35, 0.35, 0.45), edgecolor='white', hatch='///', label='700hPa Upward (-10 to -30 hPa/h)')
                up_30 = Patch(facecolor=(0.20, 0.20, 0.20, 0.65), edgecolor='white', hatch='xx', label='700hPa Upward (-30 to -60 hPa/h)')
                up_60 = Patch(facecolor=(0.08, 0.08, 0.08, 0.85), edgecolor='white', hatch='xxxx', label='700hPa Upward (≤ -60 hPa/h)')
                leg = ax.legend(handles=[up_10, up_30, up_60], loc='lower right', fontsize=8.8,
                                frameon=True, facecolor='white', framealpha=0.88)
                leg.set_zorder(8)

                valid_time = JMAUtils.format_valid_time_jst(data_step.valid_time)
                plt.title(f"GSM 850hPa TEMP (℃) & Wind / 700hPa P-Vel\nBase: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:03d})", fontsize=16, pad=12)
                ax.text(0.5, -0.055, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
                frame_path = os.path.join(temp_dir, f"frame_{global_step_idx:03d}.png")
                plt.savefig(frame_path, bbox_inches='tight', dpi=300)
                plt.close(fig)
                p_status = "Available (FG: FT06)" if forecast_hour == 0 and not np.isnan(p_vel_700).all() else ("Available" if not np.isnan(p_vel_700).all() else "No Data")
                print(f"  Processed: FH{forecast_hour:03d} (P-Vel: {p_status})")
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
    parser.add_argument("--prev_fname", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        success = run_worker(args.fname, args.base_time, args.temp_dir, args.g_idx, args.prev_fname)
        sys.exit(0 if success else 1)

    print("GSM 850hPa 気温・風 / 700hPa 鉛直流 初期時刻の指定 (UTC)")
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

    downloaded_files = set()

    # ひとつ前の初期時刻 (6時間前) のデータを取得 (FH00 700hPa鉛直流: FT=06第一推定値用)
    prev_time_dt = base_time_dt - datetime.timedelta(hours=6)
    prev_fname_path = None
    print("ひとつ前の初期時刻のデータを取得中 (FH00 700hPa鉛直流: FT=06第一推定値用)...")
    try:
        prev_rel_path, _, prev_target_files = JMAUtils.get_remote_url_info(
            prev_time_dt.strftime("%Y%m%d%H%M"), model_type="GSM", pattern=FILENAME_PATTERN, verify_ssl=False)
        # FT=06 (FD0006) ファイルを探索
        prev_file = next((f for f in prev_target_files if "FD0006" in f), None)
        if prev_file:
            prev_url = f"{BASE_ARCHIVE_URL}{prev_rel_path}/{prev_file}"
            prev_fname_path = JMAUtils.download_file(prev_url, prev_file, is_gsm=True, verify_ssl=False)
            if prev_fname_path:
                downloaded_files.add(str(prev_fname_path))
    except Exception as e:
        print(f"Warning: 前時刻データの取得に失敗しました (FH00鉛直流は現ランFD0006等で代替します): {e}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_850hPa_Temp_Wind_700hPa_P-VEL_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    global_step_idx = 0
    print("データをダウンロードし、子プロセスで画像を生成中...")
    try:
        for idx, fname in enumerate(target_files):
            url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
            save_path = JMAUtils.download_file(url, fname, is_gsm=True, verify_ssl=False)
            if save_path:
                downloaded_files.add(str(save_path))

            worker_cmd = [
                sys.executable, __file__,
                "--worker",
                "--fname", str(save_path),
                "--base_time", formatted_base_time,
                "--temp_dir", temp_dir,
                "--g_idx", str(global_step_idx)
            ]
            if idx == 0 and prev_fname_path:
                worker_cmd.extend(["--prev_fname", str(prev_fname_path)])

            subprocess.run(worker_cmd, check=True)
            global_step_idx += 1

            if os.path.exists(save_path):
                os.remove(save_path)
                JMAUtils.cleanup_idx(save_path)

            if idx == 0 and prev_fname_path and os.path.exists(prev_fname_path):
                try:
                    os.remove(prev_fname_path)
                    JMAUtils.cleanup_idx(prev_fname_path)
                except Exception:
                    pass

        png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
        if png_list:
            video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_850hPa_Temp_Wind_700hPa_P-VEL_forecast")
            os.makedirs(video_dir, exist_ok=True)
            output_video = os.path.join(video_dir, f"{base_time_str}_GSM850hPa_Temp_Wind_700hPa_P-Vel_forecast.mp4")
            print(f"\n動画を生成中: {output_video}")
            JMAUtils.make_video(png_list, output_video, fps=4)

            print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
            delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
            if delete_confirm == 'y':
                time.sleep(1)
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("ステップ画像を削除しました。")

    finally:
        gc.collect()
        for fpath in downloaded_files:
            if fpath and os.path.exists(fpath):
                try:
                    os.remove(fpath)
                    JMAUtils.cleanup_idx(fpath)
                except Exception:
                    pass

if __name__ == "__main__":
    main()