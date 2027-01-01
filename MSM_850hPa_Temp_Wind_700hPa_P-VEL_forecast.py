import os
import sys
import time
import glob
import gc
import argparse
import subprocess
import datetime
import shutil

try:
    import requests
    import xarray as xr
    import numpy as np
    import scipy.ndimage as ndimage
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import matplotlib.patheffects as pe
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python cmocean")
    print("For Anaconda users, also run:")
    print("conda install -c conda-forge eccodes cfgrib beautifulsoup4 opencv cmocean")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"


def apply_contour_halo(cs, halo_lw, alpha=0.85):
    """等値線に白い縁取り (ハロー効果) を適用する。"""
    effects = [pe.Stroke(linewidth=halo_lw, foreground='white', alpha=alpha), pe.Normal()]
    if hasattr(cs, 'set_path_effects'):
        cs.set_path_effects(effects)
    elif hasattr(cs, 'collections'):
        for collection in cs.collections:
            collection.set_path_effects(effects)


def run_worker(fname, temp_dir, base_time_str, frame_idx_start, prev_fname=None):
    """子プロセス: 1ファイルの解析・描画を実行"""
    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    frame_idx = frame_idx_start
    steps_processed = 0

    print(f"\n--- 読み込み・解析処理開始: {fname} ---")
    JMAUtils.cleanup_idx(fname)

    try:
        # 変数ごとの個別オープン (850hPaのt, u, v と 700hPaのw)
        # 必要な気圧面のみを指定してオープンすることで高速化・省メモリ化
        var_datasets = []
        for vn in ['t', 'u', 'v', 'w']:
            try:
                lv = 700 if vn == 'w' else 850
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': lv, 'shortName': vn},
                    'indexpath': f"{fname}.{vn}.idx"
                })
                if len(ds_v.data_vars) > 0:
                    var_datasets.append(ds_v)
            except Exception:
                continue

        if not var_datasets:
            print(f"  Warning: Required variables not found in {fname}")
            return

        ds_p = xr.merge(var_datasets, compat='override', join='outer')

        # ステップ数の取得
        steps = sorted(ds_p.step.values) if 'step' in ds_p.coords else [np.timedelta64(0, 'ns')]
        print(f"  {len(steps)} ステップの画像を生成中...")

        for step_val in steps:
            data_step = ds_p.sel(step=step_val).sortby("latitude") if 'step' in ds_p.coords else ds_p.sortby("latitude")
            forecast_hour = int(step_val / np.timedelta64(1, 'h')) if 'step' in ds_p.coords else 0

            # 850hPa 気温 (K -> ℃: 高速NumPy演算)
            t_da = data_step['t']
            if 'isobaricInhPa' in t_da.dims:
                t_850_k = t_da.sel(isobaricInhPa=850).values
            else:
                t_850_k = t_da.values
            t_850 = np.squeeze(t_850_k) - 273.15

            # 850hPa 風速 (m/s -> kt: 高速NumPy演算)
            u_da = data_step['u']
            v_da = data_step['v']
            u_850_val = u_da.sel(isobaricInhPa=850).values if 'isobaricInhPa' in u_da.dims else u_da.values
            v_850_val = v_da.sel(isobaricInhPa=850).values if 'isobaricInhPa' in v_da.dims else v_da.values
            u_kt = np.squeeze(u_850_val) * 1.943844
            v_kt = np.squeeze(v_850_val) * 1.943844

            lat = data_step['latitude']
            lon = data_step['longitude']

            # 初期時刻 (FH00) または予報時刻の鉛直流 (700hPa)
            p_vel_700 = np.full((len(lat), len(lon)), np.nan, dtype=np.float32)
            if forecast_hour == 0:
                # 【案B】前時刻ランの FT=03 (現時刻検証値 / 第一推定値 FG) を利用
                w_loaded = False
                if prev_fname and prev_fname != "None" and os.path.exists(prev_fname):
                    try:
                        print("  初期時刻 (FH00) の鉛直流 (P-VEL) を前時刻 FT=03 (第一推定値) より抽出中...")
                        idx_prev_w = f"{prev_fname}.w700.idx"
                        with xr.open_dataset(prev_fname, engine="cfgrib", backend_kwargs={
                            'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': 700, 'shortName': 'w'},
                            'indexpath': idx_prev_w
                        }) as ds_pw:
                            if 'w' in ds_pw:
                                da_pw = None
                                if 'step' in ds_pw.dims and np.timedelta64(3, 'h') in ds_pw.step.values:
                                    da_pw = ds_pw['w'].sel(step=np.timedelta64(3, 'h')).load()
                                elif 'step' in ds_pw.dims:
                                    da_pw = ds_pw['w'].isel(step=min(1, len(ds_pw.step) - 1)).load()
                                else:
                                    da_pw = ds_pw['w'].load()

                                if da_pw is not None:
                                    da_pw = da_pw.sortby("latitude").squeeze()
                                    p_vel_700 = da_pw.values * 36.0  # Pa/s -> hPa/h
                                    w_loaded = True
                                    del da_pw
                    except Exception as e:
                        print(f"  Warning: 前時刻ファイルからの700hPa上昇流(FT=03)抽出に失敗しました: {e}")

                # 前時刻データが利用できない場合のフォールバック (現ランのステップ1 / FH03またはFH01)
                if not w_loaded:
                    try:
                        if 'w' in ds_p:
                            w_ds = ds_p['w']
                            if 'step' in w_ds.dims and len(w_ds.step) > 0:
                                da_fb = None
                                for s in w_ds.step.values:
                                    sub_check = w_ds.sel(step=s)
                                    if not np.isnan(sub_check.values).all():
                                        da_fb = sub_check.load()
                                        break
                                if da_fb is not None:
                                    p_vel_700 = da_fb.sortby("latitude").squeeze().values * 36.0
                                    w_loaded = True
                                    print("  Warning: 前時刻データ不在のため、現ランの有効な鉛直流で代替しました。")
                    except Exception as e:
                        print(f"  Warning: 代替上昇流の抽出にも失敗しました: {e}")

                if not w_loaded:
                    p_vel_700 = np.full((len(lat), len(lon)), np.nan)
            else:
                if 'w' in data_step and not np.isnan(data_step['w'].values).all():
                    w_da = data_step['w']
                    w_val = w_da.sel(isobaricInhPa=700).values if 'isobaricInhPa' in w_da.dims else w_da.values
                    p_vel_700 = np.squeeze(w_val) * 36.0  # Pa/s -> hPa/h
                else:
                    p_vel_700 = np.full((len(lat), len(lon)), np.nan)

            # 描画
            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.9, edgecolor='#222222', zorder=4)
            ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='#444444', alpha=0.75, zorder=4)

            # 1. 気温 (850hPa) 陰影 (案T1: -30 ~ +27℃, 3℃刻み, turbo, 通常向きカラーバー)
            raw_t = np.asarray(t_850, dtype=np.float32)
            t_levs = np.arange(-30, 28, 3)
            cf = ax.contourf(
                lon, lat, raw_t, levels=t_levs, cmap='turbo', extend='both',
                transform=ccrs.PlateCarree(), zorder=1
            )
            cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.82)
            cbar.set_ticks(list(range(-30, 28, 6)))
            cbar.set_label('850hPa Temperature (℃)')

            # 2. 気温 (850hPa) 補助等温線 (軽い平滑化 + 6℃暗灰細線 + 0℃太黒線)
            t_nan_mask = np.isnan(raw_t)
            if not np.all(t_nan_mask):
                filled_t = np.where(t_nan_mask, float(np.nanmean(raw_t)), raw_t)
                t_smooth = ndimage.gaussian_filter(filled_t, sigma=1.0, mode='nearest')
                t_smooth = np.where(t_nan_mask, np.nan, t_smooth)
                t_min, t_max = float(np.nanmin(t_smooth)), float(np.nanmax(t_smooth))

                t_levs_main = [v for v in range(-30, 31, 6) if v != 0 and t_min <= v <= t_max]
                if t_levs_main:
                    ax.contour(
                        lon, lat, t_smooth, levels=t_levs_main, colors='#222222',
                        linewidths=0.6, linestyles='solid', alpha=0.55,
                        transform=ccrs.PlateCarree(), zorder=2
                    )

                # 0℃線の強調表示
                if t_min <= 0.0 <= t_max:
                    cs_0 = ax.contour(
                        lon, lat, t_smooth, levels=[0.0], colors='black',
                        linewidths=1.4, linestyles='solid', transform=ccrs.PlateCarree(), zorder=2.2
                    )
                    apply_contour_halo(cs_0, 2.6, alpha=0.85)
                    clbls_0 = ax.clabel(cs_0, inline=True, fontsize=9, fmt='0℃', colors='black')
                    if clbls_0:
                        plt.setp(
                            clbls_0, clip_on=True,
                            path_effects=[pe.Stroke(linewidth=2.2, foreground='white', alpha=0.9), pe.Normal()],
                            weight='bold'
                        )

            # 3. 鉛直流 (700hPa) 上昇流強調表示 (案W1: -10 / -30 / -60 hPa/h, 軽平滑化 sigma=0.8)
            if p_vel_700 is not None and not np.isnan(p_vel_700).all() and np.nanmax(np.abs(p_vel_700)) > 0:
                w_raw = np.asarray(p_vel_700, dtype=np.float32)
                w_nan_mask = np.isnan(w_raw)
                w_filled = np.where(w_nan_mask, 0.0, w_raw)
                w_smooth = ndimage.gaussian_filter(w_filled, sigma=0.8, mode='nearest')
                w_smooth = np.where(w_nan_mask, np.nan, w_smooth)
                w_min = float(np.nanmin(w_smooth))

                if w_min <= -10.0:
                    up_levels = [-2000.0, -60.0, -30.0, -10.0]
                    smoke_colors = [(0.0, 0.0, 0.0, 0.48), (0.0, 0.0, 0.0, 0.32), (0.0, 0.0, 0.0, 0.16)]
                    ax.contourf(
                        lon, lat, w_smooth, levels=up_levels, colors=smoke_colors,
                        transform=ccrs.PlateCarree(), zorder=2.5
                    )

                    cf_hatch = ax.contourf(
                        lon, lat, w_smooth, levels=up_levels,
                        hatches=['xxxx', 'xx', '///'], colors='none',
                        transform=ccrs.PlateCarree(), zorder=2.8
                    )
                    if hasattr(cf_hatch, 'set_edgecolor'):
                        cf_hatch.set_edgecolor('white')
                        cf_hatch.set_linewidth(0.55)
                    elif hasattr(cf_hatch, 'collections'):
                        for col in cf_hatch.collections:
                            col.set_edgecolor('white')
                            col.set_linewidth(0.55)

                    w_clevs = [lv for lv in [-150, -100, -80, -60, -40, -20, -10] if w_min <= lv]
                    if w_clevs:
                        w_lws = [1.05 if lv <= -20 else 0.7 for lv in w_clevs]
                        cs_w = ax.contour(
                            lon, lat, w_smooth, levels=w_clevs, colors='black',
                            linewidths=w_lws, linestyles='solid',
                            transform=ccrs.PlateCarree(), zorder=3.2
                        )
                        apply_contour_halo(cs_w, 1.6, alpha=0.72)
                        w_label_levs = [lv for lv in [-150, -100, -80, -60, -40, -20] if w_min <= lv]
                        if w_label_levs:
                            clbls_w = ax.clabel(cs_w, levels=w_label_levs, inline=True, fontsize=8.5, fmt='%d', colors='black')
                            if clbls_w:
                                plt.setp(
                                    clbls_w, clip_on=True,
                                    path_effects=[pe.Stroke(linewidth=2.0, foreground='white', alpha=0.9), pe.Normal()],
                                    weight='bold'
                                )

                w_status = "Available (FG: FT03)" if forecast_hour == 0 else "Available"
            else:
                w_status = "No Data/Zero"
                ax.text(0.5, 0.05, 'Vertical Velocity Data Not Available at this step',
                        transform=ax.transAxes, ha='center', color='red', weight='bold',
                        bbox=dict(facecolor='white', alpha=0.8), zorder=8)

            # 4. 風 (850hPa) 矢羽根 (Barbs, 細い白縁取り)
            skip_lat = 10
            skip_lon = 8
            barbs = ax.barbs(
                lon.values[::skip_lon], lat.values[::skip_lat],
                u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                transform=ccrs.PlateCarree(), length=4.5, linewidth=0.45,
                color='black', zorder=5
            )
            barbs.set_path_effects([pe.Stroke(linewidth=0.85, foreground='white', alpha=0.85), pe.Normal()])

            # 5. 上昇流凡例 (右下)
            up_10 = Patch(facecolor=(0.35, 0.35, 0.35, 0.45), edgecolor='white', hatch='///', label='700hPa Upward (-10 to -30 hPa/h)')
            up_30 = Patch(facecolor=(0.20, 0.20, 0.20, 0.65), edgecolor='white', hatch='xx', label='700hPa Upward (-30 to -60 hPa/h)')
            up_60 = Patch(facecolor=(0.08, 0.08, 0.08, 0.85), edgecolor='white', hatch='xxxx', label='700hPa Upward (≤ -60 hPa/h)')
            leg = ax.legend(
                handles=[up_10, up_30, up_60], loc='lower right', fontsize=8.8,
                frameon=True, facecolor='white', framealpha=0.88
            )
            leg.set_zorder(8)

            valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
            plt.title(f"MSM 850hPa TEMP (℃) & Wind / 700hPa P-Vel\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14)
            ax.text(0.5, -0.01, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                    ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')

            # フレームを一時保存
            frame_path = os.path.join(temp_dir, f"frame_{frame_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=200)
            plt.close(fig)
            print(f"Processed: Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d}) (P-Vel: {w_status})")
            frame_idx += 1
            steps_processed += 1

        # クローズとメモリ解放
        ds_p.close()
        xr.backends.file_manager.FILE_CACHE.clear()
        gc.collect()

        with open(os.path.join(temp_dir, "step_count.txt"), "w") as f_step:
            f_step.write(str(steps_processed))

        print(f"--- 読み込み・解析・描画完了: {fname} ---")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nError processing file: {e}")
        sys.exit(1)


def run_manager():
    """親プロセス: 全体ダウンロード、子プロセス管理、動画生成"""
    print("MSM GPV 初期時刻の指定 (UTC)")
    print("  Enterのみ: 最新のデータを自動取得")
    print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
    try:
        user_input = input(">> ").strip()
    except (EOFError, KeyboardInterrupt):
        user_input = ""
    print(f"入力内容: '{user_input}' を受け付けました。処理を開始します...")

    # 指定された(または最新の)初期時刻に紐づく全てのURL情報を取得
    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
    except Exception as e:
        print(f"Error getting GRIB URL: {e}")
        sys.exit(1)

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    downloaded_files = set()

    # ひとつ前の初期時刻のデータを取得 (FH00 700hPa鉛直流に FT=03 第一推定値を利用)
    prev_time_dt = base_time_dt - datetime.timedelta(hours=3)
    prev_fname_path = None
    print("ひとつ前の初期時刻のデータを取得中 (FH00 700hPa鉛直流: FT=03第一推定値用)...")
    try:
        prev_rel_path, _, prev_target_files = JMAUtils.get_remote_url_info(
            prev_time_dt.strftime("%Y%m%d%H%M"), model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
        prev_file = next((f for f in prev_target_files if "_FH00-" in f), prev_target_files[0] if prev_target_files else None)
        if prev_file:
            prev_url = f"{BASE_ARCHIVE_URL}{prev_rel_path}/{prev_file}"
            prev_fname_path = JMAUtils.download_file(prev_url, prev_file, verify_ssl=False)
            if prev_fname_path:
                downloaded_files.add(str(prev_fname_path))
    except Exception as e:
        print(f"Warning: 前時刻データの取得に失敗しました (FH00鉛直流は現ランFH03等で代替します): {e}")

    # 動画作成の準備
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_850hPa_Temp_Wind_700hPa_P-VEL_forecast")
    if os.path.exists(temp_dir): 
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    frame_idx = 0
    print("\nデータをダウンロードし、子プロセスで画像を生成中...")
    try:
        for idx, fname in enumerate(target_files):
            url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
            save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
            if save_path:
                downloaded_files.add(str(save_path))

            worker_cmd = [
                sys.executable, __file__,
                "--worker",
                "--fname", str(save_path),
                "--temp_dir", temp_dir,
                "--base_time_str", base_time_str,
                "--frame_idx_start", str(frame_idx)
            ]
            if idx == 0 and prev_fname_path:
                worker_cmd.extend(["--prev_fname", str(prev_fname_path)])

            res = subprocess.run(worker_cmd)

            # ファイル処理完了後のクリーンアップ
            if save_path and os.path.exists(save_path):
                os.remove(save_path)
                JMAUtils.cleanup_idx(save_path)

            if idx == 0 and prev_fname_path and os.path.exists(prev_fname_path):
                try:
                    os.remove(prev_fname_path)
                    JMAUtils.cleanup_idx(prev_fname_path)
                except Exception:
                    pass

            if res.returncode != 0:
                print(f"Error processing {fname}. Aborting.")
                sys.exit(1)

            try:
                with open(os.path.join(temp_dir, "step_count.txt"), "r") as f:
                    steps_processed = int(f.read().strip())
                frame_idx += steps_processed
            except Exception:
                pass

        # 動画の作成 (JMAUtils.make_video)
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_850hPa_Temp_Wind_700hPa_P-VEL_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_MSM850hPa_Temp_Wind_700hPa_P-Vel_forecast.mp4")

        frame_files = sorted(glob.glob(os.path.join(temp_dir, "frame_*.png")))
        if not frame_files:
            print("エラー: フレーム画像が生成されていません。")
            sys.exit(1)

        print(f"\n動画を生成中: {output_video}")
        JMAUtils.make_video(frame_files, output_video, fps=2)

        print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
        try:
            delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            delete_confirm = "n"
        if delete_confirm == 'y':
            time.sleep(1)
            shutil.rmtree(temp_dir, ignore_errors=True)
            print("ステップ画像を削除しました。")
        else:
            step_count_file = os.path.join(temp_dir, "step_count.txt")
            if os.path.exists(step_count_file):
                os.remove(step_count_file)
            print(f"ステップ画像は保持されました: {temp_dir}")

        print(f"完了しました。ファイルを確認してください: {os.path.abspath(output_video)}")

    finally:
        gc.collect()
        for fpath in downloaded_files:
            if fpath and os.path.exists(fpath):
                try:
                    os.remove(fpath)
                    JMAUtils.cleanup_idx(fpath)
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--base_time_str", type=str)
    parser.add_argument("--frame_idx_start", type=int)
    parser.add_argument("--prev_fname", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.fname, args.temp_dir, args.base_time_str, args.frame_idx_start, args.prev_fname)
    else:
        run_manager()


if __name__ == "__main__":
    main()
