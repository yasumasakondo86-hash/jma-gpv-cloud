import os
import sys
import re
import time
import gc
import argparse
import datetime
import shutil
import warnings
import urllib3

# Windows環境でconda activate未実行時でもOpenCV/Cartopy/PROJ/GEOSのDLLを安全に読み込む処理
if sys.platform == 'win32':
    conda_lib_bin = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(conda_lib_bin):
        os.environ['PATH'] = conda_lib_bin + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(conda_lib_bin)

try:
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import Patch
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    sys.exit(1)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings('ignore', message='Some vectors at source domain corners may not have been transformed correctly')

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"
TARGET_LEVEL = 850
MS_TO_KT = 1.9438444924406
DEFAULT_VIDEO_FPS = 2


def parse_fh_start(fname: str) -> int:
    """MSM ファイル名から開始予報時間 (FH) を抽出する。"""
    m = re.search(r"FH(\d{2})-(\d{2})", fname)
    return int(m.group(1)) if m else 999


def cleanup_files(file_paths: list[str]):
    """一時ダウンロードした GRIB2 とインデックスファイルを削除する。"""
    for fpath in file_paths:
        if fpath and os.path.exists(fpath):
            try:
                os.remove(fpath)
            except Exception:
                pass
            JMAUtils.cleanup_idx(fpath)


def load_msm_850hpa_file(fname: str):
    """MSM L-pall ファイルから 850 hPa の gh, t, u, v のみを個別に安全読み込みしてマージする。"""
    JMAUtils.cleanup_idx(fname)
    var_datasets = []
    for vn in ['gh', 't', 'u', 'v']:
        keys: dict[str, str | int] = {
            'typeOfLevel': 'isobaricInhPa',
            'level': TARGET_LEVEL,
            'shortName': vn,
        }
        try:
            with xr.open_dataset(
                fname,
                engine="cfgrib",
                backend_kwargs={'filter_by_keys': keys, 'indexpath': ''},
            ) as ds_v:
                if len(ds_v.data_vars) > 0:
                    var_datasets.append(ds_v.load())
        except Exception as e:
            print(f"  Warning: {fname} からの '{vn}' (850hPa) 読み込み中にエラー: {e}")

    if not var_datasets:
        return None
    return xr.merge(var_datasets, compat='override', join='outer')


def plot_msm_850hpa(
    lon, lat, gh, temp_c, u_kt, v_kt, wspd_kt,
    formatted_base_time: str, valid_time_str: str, forecast_hour: int, frame_path: str
):
    """MSM 850hPa 高度・気温・風を描画して PNG に保存する。"""
    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=3)
    ax.add_feature(cfeature.BORDERS, linestyle=':', zorder=3)

    # 1. 気温 (850hPa) 陰影 (-24〜+27℃, 3℃間隔)
    t_levs = np.arange(-24, 28, 3)
    cf = ax.contourf(
        lon, lat, temp_c, levels=t_levs, cmap='turbo', extend='both',
        transform=ccrs.PlateCarree(), zorder=1
    )
    cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
    cbar.set_ticks(list(range(-24, 28, 3)))
    cbar.set_label('850hPa Temperature (℃)')

    has_wspd = np.any(np.isfinite(wspd_kt))
    max_wspd = float(np.nanmax(wspd_kt)) if has_wspd else 0.0

    # 2. 強風域 / 下層ジェットのハッチング (40-60kt, ≥60kt, 白網掛け)
    if max_wspd >= 40.0:
        hatch_levels = [40.0, 60.0, 1000.0]
        hatches = ['////', 'xxxx']
        cf_hatch = ax.contourf(
            lon, lat, wspd_kt, levels=hatch_levels, hatches=hatches,
            colors='none', transform=ccrs.PlateCarree(), zorder=2
        )
        if hasattr(cf_hatch, 'set_edgecolor'):
            cf_hatch.set_edgecolor('white')
            cf_hatch.set_linewidth(0.6)
        elif hasattr(cf_hatch, 'collections'):
            for col in cf_hatch.collections:
                col.set_edgecolor('white')
                col.set_linewidth(0.6)

    # 強風域の凡例
    jet_40 = Patch(facecolor='dimgray', edgecolor='white', hatch='////', label='Wind (40-60kt)')
    jet_60 = Patch(facecolor='dimgray', edgecolor='white', hatch='xxxx', label='Wind (≥60kt)')
    leg = ax.legend(
        handles=[jet_40, jet_60], loc='lower right',
        fontsize=9, frameon=True, facecolor='white', framealpha=0.85
    )
    leg.set_zorder(8)

    # 3. 等風速線 (20-100kt, 10kt間隔, 破線, 白, ラベルは20kt間隔)
    if max_wspd >= 20.0:
        w_levs = np.arange(20, 101, 10)
        cs_w = ax.contour(
            lon, lat, wspd_kt, levels=w_levs, colors='white',
            linestyles='--', linewidths=0.9, alpha=0.85, transform=ccrs.PlateCarree(), zorder=3.5
        )
        w_label_levs = [lv for lv in range(20, 101, 20) if lv <= max_wspd]
        if w_label_levs:
            clbls_w = ax.clabel(
                cs_w, levels=w_label_levs, inline=True, fontsize=8,
                fmt='%d', colors='white'
            )
            if clbls_w:
                plt.setp(
                    clbls_w,
                    clip_on=True,
                    path_effects=[pe.Stroke(linewidth=1.4, foreground='#111111', alpha=0.65), pe.Normal()],
                )

    # 4. 高度 (850hPa) 等値線 (30m間隔, 1260/1380/1500/1620m を太線)
    z_levs = np.arange(1140, 1681, 30)
    bold_levels = {1260, 1380, 1500, 1620}
    z_lws = [1.4 if int(z) in bold_levels else 0.7 for z in z_levs]
    cs = ax.contour(
        lon, lat, gh, levels=z_levs, colors='black',
        linewidths=z_lws, transform=ccrs.PlateCarree(), zorder=4
    )
    clbls = ax.clabel(cs, inline=True, fontsize=9.5, fmt='%d')
    if clbls:
        plt.setp(
            clbls,
            clip_on=True,
            path_effects=[pe.Stroke(linewidth=1.5, foreground='white', alpha=0.75), pe.Normal()],
        )

    # 5. 風 (矢羽根: knots, 細い白縁取りで濃色域でも視認性を確保)
    skip_lat = 10
    skip_lon = 8
    lon_vals = np.asarray(lon.values)
    lat_vals = np.asarray(lat.values)
    barbs = ax.barbs(
        lon_vals[::skip_lon], lat_vals[::skip_lat],
        u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
        transform=ccrs.PlateCarree(), length=4.5, linewidth=0.45, color='black', zorder=6
    )
    barbs.set_path_effects([pe.Stroke(linewidth=0.85, foreground='white', alpha=0.85), pe.Normal()])

    # タイトルとクレジット
    plt.title(
        f"MSM {TARGET_LEVEL}hPa Height (m), TEMP (℃) & Wind\n"
        f"Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})",
        fontsize=14
    )
    ax.text(
        0.5, -0.015,
        '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
        ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray'
    )

    plt.savefig(frame_path, bbox_inches='tight', dpi=200)
    plt.close('all')


def parse_args():
    parser = argparse.ArgumentParser(description="MSM 850hPa Height, Temperature & Wind Plotter")
    parser.add_argument("--init", type=str, default=None, help="初期時刻 (UTC, YYYYMMDDHH / 空文字で最新取得)")
    parser.add_argument("--fps", type=int, default=DEFAULT_VIDEO_FPS, help="MP4動画のフレームレート (デフォルト: 2)")
    parser.add_argument("--max-files", type=int, default=None, help="処理する最大ファイル数 (テスト用)")
    parser.add_argument("--max-steps", type=int, default=None, help="処理する最大ステップ数 (テスト用)")
    img_group = parser.add_mutually_exclusive_group()
    img_group.add_argument("--keep-images", action="store_true", help="完了後にステップ画像を保持する")
    img_group.add_argument("--delete-images", action="store_true", help="完了後にステップ画像を削除する")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("=== MSM 850hPa 高度・気温・風 解析・予報プロット作成 ===")
    print("=" * 70)

    if args.init is not None:
        user_input = args.init.strip()
    else:
        print("MSM 850hPa 高度・気温・風 解析 初期時刻 (UTC)")
        print("  Enterのみ: 最新のデータを自動取得")
        print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
        try:
            user_input = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n処理が中断されました。")
            sys.exit(0)

    # 指定された(または最新の)初期時刻に紐づく全てのURLを取得
    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
            user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
        )
    except Exception as e:
        print(f"Error getting GRIB URL: {e}")
        sys.exit(1)

    target_files = sorted(target_files, key=parse_fh_start)
    if args.max_files is not None and args.max_files > 0:
        target_files = target_files[:args.max_files]

    if not target_files:
        print("対象となる MSM GRIB2 ファイルが見つかりませんでした。")
        sys.exit(1)

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_850hPa_GH_Temp_Wind_forecast")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    frame_files: list[str] = []
    processed_fhs: set[int] = set()
    stop_early = False

    print(f"初期時刻: {formatted_base_time} / 対象ファイル数: {len(target_files)}")

    for fname in target_files:
        if stop_early:
            break
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        local_path = None
        ds = None

        try:
            local_path = str(JMAUtils.download_file(url, fname, verify_ssl=False))
            print(f"\nダウンロード完了: {fname} ({TARGET_LEVEL}hPa 読み込み中...)")
            ds = load_msm_850hpa_file(local_path)
            if ds is None:
                continue

            steps = sorted(ds.step.values) if 'step' in ds.coords else [np.timedelta64(0, 'ns')]
            for step_val in steps:
                if args.max_steps is not None and len(frame_files) >= args.max_steps:
                    stop_early = True
                    break

                data_step = ds.sel(step=step_val).sortby("latitude") if 'step' in ds.coords else ds.sortby("latitude")
                forecast_hour = int(step_val / np.timedelta64(1, 'h')) if 'step' in ds.coords else 0
                if forecast_hour in processed_fhs:
                    continue
                processed_fhs.add(forecast_hour)

                gh = np.squeeze(data_step['gh'].values)
                temp_c = np.squeeze(data_step['t'].values) - 273.15
                u_kt = np.squeeze(data_step['u'].values) * MS_TO_KT
                v_kt = np.squeeze(data_step['v'].values) * MS_TO_KT
                wspd_kt = np.hypot(u_kt, v_kt)
                lat = data_step['latitude']
                lon = data_step['longitude']

                if 'valid_time' in data_step:
                    valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
                else:
                    valid_dt = base_time_dt + datetime.timedelta(hours=forecast_hour)
                    valid_time_str = JMAUtils.format_valid_time_jst(valid_dt)

                frame_path = os.path.join(temp_dir, f"frame_{len(frame_files):03d}.png")
                plot_msm_850hpa(
                    lon, lat, gh, temp_c, u_kt, v_kt, wspd_kt,
                    formatted_base_time, valid_time_str, forecast_hour, frame_path
                )
                frame_files.append(frame_path)
                print(f"  Processed: FH{forecast_hour:02d} -> {os.path.basename(frame_path)}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"処理エラー ({fname}): {e}")
        finally:
            if ds is not None:
                ds.close()
            if local_path:
                cleanup_files([local_path])
            gc.collect()

    # 動画の作成
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_850hPa_GH_Temp_Wind_forecast")
    os.makedirs(video_dir, exist_ok=True)
    output_video = os.path.join(video_dir, f"{base_time_str}_MSM850hPa_Height_Temp_Wind_forecast.mp4")

    if frame_files:
        print(f"\n動画を生成中: {output_video}")
        JMAUtils.make_video(frame_files, output_video, fps=args.fps)
        print(f"動画の生成が完了しました: {os.path.abspath(output_video)}")

        if args.keep_images:
            delete_confirm = 'n'
        elif args.delete_images:
            delete_confirm = 'y'
        else:
            try:
                delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                delete_confirm = 'n'

        if delete_confirm == 'y':
            time.sleep(1)
            shutil.rmtree(temp_dir, ignore_errors=True)
            print("ステップ画像を削除しました。")
        else:
            print(f"ステップ画像は保持されました: {temp_dir}")
    else:
        print("画像が生成されなかったため、動画は作成されませんでした。")

    print("完了しました。")


if __name__ == "__main__":
    main()
