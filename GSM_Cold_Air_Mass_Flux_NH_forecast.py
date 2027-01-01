import os
import sys
import time
import glob
import gc
import argparse
import subprocess

# Windows環境でconda activate未実行時でもOpenCV/Cartopy/PROJ/GEOSのDLLを安全に読み込む処理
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
    import requests
    import xarray as xr
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.path as mpath
    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.util import add_cyclic_point
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    print("\nPlease install required libraries by running:")
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python")
    sys.exit(1)

# 1. データダウンロードの設定
BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rgl_FD(\d{4})_grib2\.bin$"
DEFAULT_THETA_THRESHOLD = 280.0
TARGET_LEVELS = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100]
QUIVER_REGRID_SHAPE = 36
QUIVER_SCALE = 65000
QUIVER_KEY_VALUE = 5000


def compute_cold_air_mass_flux(p_levels, t_3d, u_3d, v_3d, sp_2d, theta_threshold=280.0):
    """
    東北大学 寒気解析ツール (isen_cam) の定式化に基づく寒気質量 (DP) および寒気質量フラックス (MF) の計算
    """
    K, NY, NX = t_3d.shape
    p_3d = p_levels[:, None, None]
    # 温位 θ = T * (1000 / p) ** (Rd / cp)
    theta_3d = t_3d * (1000.0 / p_3d) ** 0.2857

    dp_total = np.zeros((NY, NX), dtype=np.float64)
    mf_u_total = np.zeros((NY, NX), dtype=np.float64)
    mf_v_total = np.zeros((NY, NX), dtype=np.float64)
    is_active = np.ones((NY, NX), dtype=bool)

    # 地上側から上空に向かって層ごとに積算
    for k in range(K - 1):
        p_k0 = p_levels[k]      # 層の下限気圧 (e.g. 1000 hPa)
        p_k1 = p_levels[k + 1]  # 層の上限気圧 (e.g. 925 hPa)

        # 地表面より上の部分のみを対象
        p_low = np.minimum(p_k0, sp_2d)
        p_high = p_k1

        valid_layer = (p_low > p_high) & is_active
        if not np.any(valid_layer):
            continue

        # p_low における変数の線形補間
        frac_low = (p_k0 - p_low) / (p_k0 - p_k1)
        theta_low = theta_3d[k] + frac_low * (theta_3d[k + 1] - theta_3d[k])
        u_low = u_3d[k] + frac_low * (u_3d[k + 1] - u_3d[k])
        v_low = v_3d[k] + frac_low * (v_3d[k + 1] - v_3d[k])

        theta_high = theta_3d[k + 1]
        u_high = u_3d[k + 1]
        v_high = v_3d[k + 1]

        # 1. 層全体が閾値温位以上の場合（寒気終了）
        case_warm = (theta_low >= theta_threshold) & valid_layer
        is_active[case_warm] = False

        # 2. 層全体が閾値温位未満の場合（全層寒気）
        case_cold = (theta_high < theta_threshold) & valid_layer & (~case_warm)

        # 3. 層内で閾値温位面と交差する場合
        case_cross = valid_layer & (~case_warm) & (~case_cold)

        # case_cold の積算
        dp_c = (p_low - p_high) * case_cold
        mf_u_c = 0.5 * (u_low + u_high) * dp_c
        mf_v_c = 0.5 * (v_low + v_high) * dp_c

        # case_cross の積算 (θ == θ_threshold となる気圧面 p_cross を補間)
        dtheta = np.maximum(theta_high - theta_low, 1e-6)
        w_cross = np.clip((theta_threshold - theta_low) / dtheta, 0.0, 1.0)
        p_cross = p_low + w_cross * (p_high - p_low)
        u_cross = u_low + w_cross * (u_high - u_low)
        v_cross = v_low + w_cross * (v_high - v_low)

        dp_cross = (p_low - p_cross) * case_cross
        mf_u_cross = 0.5 * (u_low + u_cross) * dp_cross
        mf_v_cross = 0.5 * (v_low + v_cross) * dp_cross

        dp_total += (dp_c + dp_cross)
        mf_u_total += (mf_u_c + mf_u_cross)
        mf_v_total += (mf_v_c + mf_v_cross)

        # 交差したグリッドは寒気層の上限に達したため非アクティブ化
        is_active[case_cross] = False

    return dp_total, mf_u_total, mf_v_total

def run_worker(fname, formatted_base_time, temp_dir, global_idx, theta_threshold=280.0):
    """子プロセス: 1ファイルの計算と描画を担当"""
    os.makedirs(temp_dir, exist_ok=True)
    JMAUtils.cleanup_idx(fname)

    try:
        # 1. 等圧面データ (t, u, v) の読み込み
        target_levels = TARGET_LEVELS
        n_points_candidates = [259920, 65160, 260281, 10512]
        var_datasets = []
        for vn in ['t', 'u', 'v']:
            ds_loaded = None
            for n_pts in n_points_candidates + [None]:
                try:
                    keys: dict[str, str | int] = {'typeOfLevel': 'isobaricInhPa', 'shortName': vn}
                    if n_pts is not None:
                        keys['numberOfPoints'] = n_pts
                    ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                        'filter_by_keys': keys,
                        'indexpath': ''
                    })
                    if len(ds_v.data_vars) > 0:
                        p_coord = "isobaricInhPa" if "isobaricInhPa" in ds_v.coords else "level" if "level" in ds_v.coords else None
                        if p_coord:
                            avail_levels = [l for l in target_levels if l in ds_v[p_coord].values]
                            if avail_levels:
                                ds_v_sel = ds_v[vn].sel({p_coord: avail_levels}).load()
                                if p_coord != "isobaricInhPa":
                                    ds_v_sel = ds_v_sel.rename({p_coord: "isobaricInhPa"})
                                ds_loaded = ds_v_sel
                                ds_v.close()
                                break
                    ds_v.close()
                except Exception:
                    continue

            if ds_loaded is not None:
                var_datasets.append(ds_loaded)

        if len(var_datasets) < 3:
            print(f"  Warning: Required isobaric variables (t, u, v) not found in {fname}")
            return False

        ds_isobaric = xr.merge(
            [da.to_dataset(name=vn) for vn, da in zip(['t', 'u', 'v'], var_datasets)],
            compat='override',
            join='inner'
        )

        # 2. 地上気圧 (sp) および 海面更正気圧 (prmsl) の読み込み
        try:
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'surface', 'shortName': 'sp'},
                'indexpath': ''
            }) as ds_sp_raw:
                da_sp = ds_sp_raw['sp'].load()
        except Exception:
            print(f"  Warning: Surface pressure (sp) not found in {fname}")
            return False

        try:
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'meanSea'},
                'indexpath': ''
            }) as ds_msl_raw:
                da_msl = ds_msl_raw['prmsl'].load()
        except Exception:
            print(f"  Warning: Mean sea level pressure (prmsl) not found in {fname}")
            return False

        # 3. データの整理と領域クロップ
        num_file_steps = len(ds_isobaric.step) if 'step' in ds_isobaric.dims else 1
        for s in range(num_file_steps):
            data_step_iso = ds_isobaric.isel(step=s) if 'step' in ds_isobaric.dims else ds_isobaric
            data_step_sp = da_sp.isel(step=s) if 'step' in da_sp.dims else da_sp
            data_step_msl = da_msl.isel(step=s) if 'step' in da_msl.dims else da_msl

            # 座標の昇順ソート & 気圧面の降順ソート
            data_step_iso = data_step_iso.sortby("latitude").sortby("longitude").sortby("isobaricInhPa", ascending=False)
            data_step_sp = data_step_sp.sortby("latitude").sortby("longitude")
            data_step_msl = data_step_msl.sortby("latitude").sortby("longitude")

            # 北半球全域 (15°N-90°N, 全経度) を抽出
            data_step_iso = data_step_iso.sel(latitude=slice(15, 90)).load()
            data_step_sp = data_step_sp.sel(latitude=slice(15, 90)).load()
            data_step_msl = data_step_msl.sel(latitude=slice(15, 90)).load()

            if 'step' in data_step_iso.coords:
                forecast_hour = int(data_step_iso.step.values / np.timedelta64(1, 'h'))
            else:
                forecast_hour = 0

            lat = data_step_iso.latitude
            lon = data_step_iso.longitude
            if data_step_sp.shape != data_step_iso['t'].isel(isobaricInhPa=0).shape:
                data_step_sp = data_step_sp.interp(latitude=lat, longitude=lon, method='linear')

            lat_vals, lon_vals = lat.values, lon.values
            lon_msl, lat_msl = data_step_msl.longitude.values, data_step_msl.latitude.values

            p_levels_arr = data_step_iso['isobaricInhPa'].values.astype(np.float64)
            t_vals = data_step_iso['t'].values
            u_vals = data_step_iso['u'].values
            v_vals = data_step_iso['v'].values
            sp_vals_hpa = data_step_sp.values / 100.0
            prmsl_hpa = data_step_msl.values / 100.0

            # 寒気質量 DP および 寒気質量フラックス MF の計算
            dp_val, mf_u_val, mf_v_val = compute_cold_air_mass_flux(
                p_levels_arr, t_vals, u_vals, v_vals, sp_vals_hpa, theta_threshold=theta_threshold
            )
            mf_mag_val = np.sqrt(mf_u_val ** 2 + mf_v_val ** 2)

            # 0°E 経線上の継ぎ目を解消するため周期境界点を追加
            mf_mag_cyc, lon_cyc = add_cyclic_point(mf_mag_val, coord=lon_vals)
            dp_cyc, _ = add_cyclic_point(dp_val, coord=lon_vals)
            prmsl_cyc, lon_msl_cyc = add_cyclic_point(prmsl_hpa, coord=lon_msl)

            # 北極点特異点および寒気極小域での不要な微小矢印を除外
            lat_q_mask = lat_vals < 89.0
            valid_q = (dp_val[lat_q_mask] > 20.0) & (mf_mag_val[lat_q_mask] >= 300.0)
            mf_u_plot = np.where(valid_q, mf_u_val[lat_q_mask], np.nan)
            mf_v_plot = np.where(valid_q, mf_v_val[lat_q_mask], np.nan)

            # 4. 描画処理 (北極中心の円形ポーラーステレオ投影, 東経140度を真下)
            fig = plt.figure(figsize=(12, 11))
            ax = plt.axes(projection=ccrs.NorthPolarStereo(central_longitude=140))
            ax.set_extent([-180, 180, 20, 90], crs=ccrs.PlateCarree())

            theta_circle = np.linspace(0, 2 * np.pi, 100)
            center, radius = [0.5, 0.5], 0.5
            verts = np.vstack([np.sin(theta_circle), np.cos(theta_circle)]).T
            circle = mpath.Path(verts * radius + center)
            ax.set_boundary(circle, transform=ax.transAxes)

            ax.add_feature(cfeature.LAND, facecolor='whitesmoke', zorder=0)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor='#333333', zorder=3)
            ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5, edgecolor='#555555', alpha=0.7, zorder=3)

            gl = ax.gridlines(
                crs=ccrs.PlateCarree(),
                draw_labels=True,
                x_inline=False,
                y_inline=False,
                linewidth=0.5,
                color='gray',
                alpha=0.5,
                linestyle=':',
                zorder=2,
            )
            gl.xlocator = mticker.FixedLocator(list(range(-180, 181, 30)))
            gl.ylocator = mticker.FixedLocator([20, 40, 60, 80])
            gl.rotate_labels = False
            gl.xlabel_style = {'size': 8.5, 'color': '#333333'}
            gl.ylabel_style = {'size': 8.0, 'color': '#444444'}

            # 1. 寒気質量フラックスの大きさ (陰影: turbo カラーマップ)
            mf_levels = np.arange(500, 5001, 250)
            cf = ax.contourf(
                lon_cyc, lat_vals, mf_mag_cyc, levels=mf_levels,
                cmap='turbo', extend='max', alpha=0.85, transform=ccrs.PlateCarree(), zorder=1
            )
            cbar = plt.colorbar(cf, orientation='vertical', pad=0.06, aspect=40, shrink=0.78)
            cbar.set_ticks(np.arange(500, 5001, 500).tolist())
            cbar.set_label(f'Cold Air Mass Flux Magnitude (hPa·m/s, θ ≤ {theta_threshold:g}K)', fontsize=11)

            # 2. 寒気質量 DP (等値線: 青系破線, 100hPa間隔)
            dp_levels = np.arange(100, 1001, 100)
            cs_dp = ax.contour(
                lon_cyc, lat_vals, dp_cyc, levels=dp_levels,
                colors='#003366', linewidths=0.9, linestyles='--', alpha=0.8, transform=ccrs.PlateCarree(), zorder=4
            )
            JMAUtils.label_contours_with_halo(ax, cs_dp, halo_width=1.8, halo_color='white', inline=True, fontsize=7.5, fmt='%d', colors='#003366')

            # 3. 海面更正気圧 MSLP (等値線: 黒実線, 北半球全体向けに 8hPa間隔, 16hPaごとに太線・ラベル)
            mslp_levs = np.arange(936, 1065, 8)
            mslp_lws = [1.3 if (p - 1000) % 16 == 0 else 0.65 for p in mslp_levs]
            cs_mslp = ax.contour(
                lon_msl_cyc, lat_msl, prmsl_cyc, levels=mslp_levs,
                colors='black', linewidths=mslp_lws, alpha=0.55, transform=ccrs.PlateCarree(), zorder=4
            )
            mslp_label_levs = [p for p in mslp_levs if (p - 1000) % 16 == 0]
            JMAUtils.label_contours_with_halo(ax, cs_mslp, halo_width=1.8, halo_color='white', levels=mslp_label_levs, inline=True, fontsize=7.5, fmt='%d', colors='black')

            # 4. 寒気質量フラックス ベクトル (Quiver: 長さ・太さを調整し白縁取りを付与)
            qvr = ax.quiver(
                lon_vals, lat_vals[lat_q_mask], mf_u_plot, mf_v_plot,
                regrid_shape=QUIVER_REGRID_SHAPE, transform=ccrs.PlateCarree(),
                color='black', alpha=0.92,
                scale=QUIVER_SCALE, width=0.0021, headwidth=3.4, headlength=4.3, headaxislength=3.8,
                zorder=6
            )
            qvr.set_path_effects([pe.Stroke(linewidth=0.9, foreground='white'), pe.Normal()])
            qk = ax.quiverkey(
                qvr, 0.88, 0.06, QUIVER_KEY_VALUE, f'{QUIVER_KEY_VALUE} hPa·m/s', labelpos='S', coordinates='axes',
                fontproperties={'size': 9.5, 'weight': 'bold'}
            )
            qk.set_zorder(7)

            # タイトルと注記
            valid_time = JMAUtils.format_valid_time_jst(data_step_iso.valid_time)
            plt.title(
                f"GSM Cold Air Mass Flux (NH 20°N-90°N, θ ≤ {theta_threshold:g}K), DP & MSLP\n"
                f"Base: {formatted_base_time} / Valid: {valid_time} (FH{forecast_hour:03d})",
                fontsize=14, pad=18
            )
            ax.text(
                0.5, -0.045,
                '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
                ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray'
            )

            frame_path = os.path.join(temp_dir, f"frame_{global_idx:03d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=300)
            plt.close('all')
            print(f"    -> 描画完了: FH{forecast_hour:03d} (Valid: {valid_time})")

            del data_step_iso, data_step_sp, data_step_msl
            gc.collect()

        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nWorker Error for {fname}: {e}")
        return False
    finally:
        JMAUtils.cleanup_idx(fname)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--base_time", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--g_idx", type=int)
    parser.add_argument("--theta_threshold", type=float, default=280.0)
    args = parser.parse_args()

    if args.worker:
        success = run_worker(args.fname, args.base_time, args.temp_dir, args.g_idx, args.theta_threshold)
        sys.exit(0 if success else 1)

    # 実行処理 (Manager)
    print("=== GSM 寒気質量フラックス (北半球 20°N-90°N) 予測図生成ツール ===")
    print("GSM GPV 初期時刻の指定 (UTC)")
    print("  Enterのみ: 最新データ / YYYYMMDDHH: 指定時刻")
    try:
        user_input = input(">> ").strip()
    except (EOFError, KeyboardInterrupt):
        user_input = ""

    print("\n寒気を定義する閾値温位 θ_T [K] を入力してください (例: 275, 280, 285)")
    print("  Enterのみ: 280 K を使用")
    try:
        theta_input = input(">> ").strip()
    except (EOFError, KeyboardInterrupt):
        theta_input = ""

    theta_threshold = DEFAULT_THETA_THRESHOLD
    if theta_input:
        try:
            theta_threshold = float(theta_input)
        except ValueError:
            print("無効な数値入力のため、デフォルトの 280.0 K を使用します。")
            theta_threshold = DEFAULT_THETA_THRESHOLD
    print(f"閾値温位: {theta_threshold} K で処理を開始します...")

    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(
            user_input, model_type="GSM", pattern=FILENAME_PATTERN, verify_ssl=False
        )
        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    # GSMの配信完全性チェック（配信途中の場合は警告と続行確認を表示）
    target_files = JMAUtils.check_gsm_completeness(target_files, base_time_str, interactive=True)
    if not target_files:
        print("処理対象のファイルが見つかりませんでした。")
        sys.exit(0)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "GSM_Cold_Air_Mass_Flux_NH_forecast")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    total_files = len(target_files)
    print(f"\nデータをダウンロードし、子プロセスで画像を生成中 (全 {total_files} ファイル)...")
    for i, fname in enumerate(target_files, 1):
        print(f"[{i:02d}/{total_files:02d}] 処理中: {fname}")
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        save_path = JMAUtils.download_file(url, fname, is_gsm=True, verify_ssl=False)

        # サブプロセスを起動してメモリを隔離
        worker_cmd = [
            sys.executable, __file__,
            "--worker",
            "--fname", str(save_path),
            "--base_time", formatted_base_time,
            "--temp_dir", temp_dir,
            "--g_idx", str(i - 1),
            "--theta_threshold", str(theta_threshold)
        ]
        try:
            subprocess.run(worker_cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[エラー] {fname} の処理に失敗しました (終了コード: {e.returncode})")

        # ダウンロードしたファイルを削除
        if os.path.exists(save_path):
            os.remove(save_path)
            JMAUtils.cleanup_idx(save_path)

    # 4. 動画の作成
    png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    if png_list:
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "GSM_Cold_Air_Mass_Flux_NH_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_GSM_Cold_Air_Mass_Flux_NH_forecast.mp4")
        print(f"\n動画を生成中: {output_video}")
        JMAUtils.make_video(png_list, output_video, fps=4)

        print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
        try:
            delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            delete_confirm = 'n'
        if delete_confirm == 'y':
            time.sleep(1)
            shutil.rmtree(temp_dir, ignore_errors=True)
            print("ステップ画像を削除しました。")
    else:
        print("画像が生成されなかったため、動画は作成されませんでした。")


if __name__ == "__main__":
    main()

