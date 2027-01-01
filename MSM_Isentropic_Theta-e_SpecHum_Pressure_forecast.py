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
from metpy.interpolate import interpolate_to_isosurface
from metpy.units import units
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
import scipy.ndimage as ndimage

# 日本語フォントの設定（Windows標準のMS Gothicを指定）
plt.rcParams['font.family'] = 'MS Gothic'

BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
# MSM L-pall (気圧面) ファイルパターン
FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

# 都道府県境界データをグローバルで一度だけ定義し、ループ内での再ロードを防ぐ
PREFECTURES = cfeature.NaturalEarthFeature(
    category='cultural',
    name='admin_1_states_provinces_lines',
    scale='10m',
    facecolor='none'
)


def open_msm_isobaric(path):
    """MSM気圧面GRIB2ファイルから u, v, t, r を読み込み、16層(100-1000hPa)に揃えて返す。"""
    target_levels = [100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 850, 900, 925, 950, 975, 1000]

    datasets = []
    for var_name in ["u", "v", "t", "r"]:
        idx_p = f"{path}.{var_name}.idx"
        try:
            ds_v = xr.open_dataset(
                path,
                engine="cfgrib",
                backend_kwargs={
                    "filter_by_keys": {"typeOfLevel": "isobaricInhPa", "shortName": var_name},
                    "indexpath": idx_p,
                },
                chunks={'step': 1},
            )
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

    if not datasets:
        raise ValueError(f"No valid isobaric variables found in {path}")

    # 座標の微小差による重複を防ぐため、先頭変数の座標に統一してからマージ
    ref_coords = datasets[0].coords
    standardized = []
    for ds_v in datasets:
        for c in ['latitude', 'longitude', 'time', 'step', 'valid_time']:
            if c in ds_v.coords and c in ref_coords:
                ds_v = ds_v.assign_coords({c: ref_coords[c]})
        standardized.append(ds_v)

    # 相対湿度(r: 1000-300hPaの12層)と他変数(1000-100hPaの16層)を outer join で結合
    ds = xr.merge(standardized, compat='override', join='outer')
    ds = ds.sortby("latitude").sortby("isobaricInhPa", ascending=True)

    # 上層(250-100hPa)など相対湿度の欠損値を 0.1% で補完し、[0.1, 100.0] にクリップ
    if 'r' in ds:
        ds['r'] = ds['r'].reindex(isobaricInhPa=ds['isobaricInhPa']).fillna(0.1).clip(0.1, 100.0)

    return ds


def compute_moist_isentropic_spechum(ds, theta_e_target, bottom_up_search=True):
    """3次元の相当温位 (Theta-e) と比湿 (g/kg) を計算し、指定等相当温位面へ鉛直内挿する。"""
    p = ds['isobaricInhPa'].metpy.unit_array
    T = ds['t'].metpy.unit_array

    if 'r' in ds:
        rh_vals = np.clip(np.nan_to_num(ds['r'].values, nan=0.1), 0.1, 100.0)
    else:
        rh_vals = np.full_like(T.magnitude, 0.1)
    rh = rh_vals * units.percent

    # 露点温度・相当温位 (Theta-e)・比湿 (g/kg) を算出
    td = mpcalc.dewpoint_from_relative_humidity(T, rh)
    theta_e = mpcalc.equivalent_potential_temperature(p[:, None, None], T, td)
    q = mpcalc.specific_humidity_from_dewpoint(p[:, None, None], td)

    theta_e_vals = theta_e.to('kelvin').magnitude.astype(np.float32)
    q_gkg = q.to('g/kg').magnitude.astype(np.float32)
    del T, rh, rh_vals, td, theta_e, q
    gc.collect()

    # 指定等相当温位面 (theta_e_target) への等値面垂直内挿
    # isobaricInhPa は昇順(100 -> 1000 hPa)のため、bottom_up_search=True で100hPa側から探索
    u_vals = ds['u'].values.astype(np.float32)
    v_vals = ds['v'].values.astype(np.float32)
    p_3d = np.broadcast_to(ds['isobaricInhPa'].values[:, None, None], theta_e_vals.shape).astype(np.float32)

    is_q = interpolate_to_isosurface(theta_e_vals, q_gkg, theta_e_target, bottom_up_search=bottom_up_search)
    is_q = np.where(np.isnan(is_q), np.nan, np.maximum(is_q, 0.0)).astype(np.float32)
    del q_gkg

    is_u = interpolate_to_isosurface(theta_e_vals, u_vals, theta_e_target, bottom_up_search=bottom_up_search)
    del u_vals
    is_v = interpolate_to_isosurface(theta_e_vals, v_vals, theta_e_target, bottom_up_search=bottom_up_search)
    del v_vals
    is_p = interpolate_to_isosurface(theta_e_vals, p_3d, theta_e_target, bottom_up_search=bottom_up_search)
    del p_3d, theta_e_vals
    gc.collect()

    coords = {k: v for k, v in ds.coords.items() if k != 'isobaricInhPa'}
    return xr.Dataset({
        "isentropic_p": (("latitude", "longitude"), is_p),
        "isentropic_q": (("latitude", "longitude"), is_q),
        "isentropic_u": (("latitude", "longitude"), is_u),
        "isentropic_v": (("latitude", "longitude"), is_v),
        "isentropic_speed": (("latitude", "longitude"), np.sqrt(is_u**2 + is_v**2)),
    }, coords=coords).expand_dims("step")


def get_auto_q_scale(theta_e_target, bottom_up_search=True, qmax_override=None):
    """等相当温位面・探索方向（または --qmax 指定値）に応じて比湿スケール (q_max, q_step, tick_step) を自動決定する。"""
    if qmax_override is not None and qmax_override > 0:
        q_max = float(qmax_override)
        if q_max <= 2.0:
            q_step, tick_step = 0.1, 0.5
        elif q_max <= 6.0:
            q_step, tick_step = 0.2, 1.0
        elif q_max <= 12.0:
            q_step, tick_step = 0.25, 1.0
        else:
            q_step, tick_step = 0.5, 2.0
        return q_max, q_step, tick_step

    if not bottom_up_search:
        # 下層 (1000 hPa) から上空へ探索する場合
        if theta_e_target >= 330.0:
            return 20.0, 0.5, 2.0
        elif theta_e_target > 315.0:
            return 16.0, 0.5, 2.0
        else:
            return 12.0, 0.25, 1.0

    # 上空 (100 hPa) から下層へ探索する場合 (標準)
    if theta_e_target <= 320.0:
        return 16.0, 0.5, 2.0
    elif theta_e_target <= 335.0:
        return 12.0, 0.25, 1.0
    elif theta_e_target <= 345.0:
        return 8.0, 0.25, 1.0
    else:
        return 4.0, 0.1, 0.5


def plot_msm_moist_isentropic_spechum(ds_is, step_idx, png_path, theta_e_target, bottom_up_search=True, qmax_override=None):
    """等相当温位面上の比湿・気圧・風・ジェット気流を描画し、PNGとして保存する。"""
    data = ds_is.isel(step=step_idx)
    base_time = data.time.dt.strftime('%Y-%m-%d %H:%M UTC').item()
    valid_time = JMAUtils.format_valid_time_jst(data.valid_time)
    fh = int(data.step.values / np.timedelta64(1, 'h'))

    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(PREFECTURES, linewidth=0.5, edgecolor='gray')

    # 1. 比湿 (Specific Humidity) カラーシェード (自動調整スケール, g/kg)
    q_max, q_step, tick_step = get_auto_q_scale(
        theta_e_target, bottom_up_search=bottom_up_search, qmax_override=qmax_override
    )
    q_levels = np.arange(0, q_max + q_step * 0.5, q_step)
    cf = ax.contourf(
        data.longitude, data.latitude, data.isentropic_q,
        levels=q_levels, cmap='turbo', extend="max", transform=ccrs.PlateCarree()
    )
    cbar = plt.colorbar(
        cf, orientation="vertical",
        label=f"{theta_e_target:g}K (Theta-e) Specific Humidity (g/kg)",
        shrink=0.8, pad=0.02
    )
    cbar_ticks = np.round(np.arange(0, q_max + tick_step * 0.5, tick_step), 4).tolist()
    cbar.set_ticks(cbar_ticks)

    # 2. 等相当温位面 気圧 (等圧線: ガウシアン平滑化 + 30hPa間隔、60hPa毎に太線 + 白線・黒縁取り)
    raw_p = data.isentropic_p.values
    nan_mask = np.isnan(raw_p)
    if not np.all(nan_mask):
        filled_p = np.where(nan_mask, np.nanmean(raw_p) if not np.isnan(np.nanmean(raw_p)) else 500.0, raw_p)
        p_smooth = ndimage.gaussian_filter(filled_p, sigma=1.5, mode='nearest')
        p_smooth = np.where(nan_mask, np.nan, p_smooth)

        min_p = np.nanmin(p_smooth)
        max_p = np.nanmax(p_smooth)
        p_levels = np.arange(np.floor(min_p / 30) * 30, np.ceil(max_p / 30) * 30 + 30, 30)
        p_lws = [1.6 if round(p_val) % 60 == 0 else 0.9 for p_val in p_levels]

        cs_p = ax.contour(
            data.longitude, data.latitude, p_smooth,
            levels=p_levels, colors='white', linewidths=p_lws, transform=ccrs.PlateCarree(),
            zorder=4
        )
        if hasattr(cs_p, 'set_path_effects'):
            cs_p.set_path_effects([pe.Stroke(linewidth=2.0, foreground='black'), pe.Normal()])
        elif hasattr(cs_p, 'collections'):
            for collection in cs_p.collections:
                collection.set_path_effects([pe.Stroke(linewidth=2.0, foreground='black'), pe.Normal()])

        label_levels = [p_val for p_val in p_levels if round(p_val) % 60 == 0 or len(p_levels) <= 12]
        clbls = ax.clabel(
            cs_p, levels=label_levels, inline=True, fontsize=9.5,
            fmt='%d hPa', colors='white', inline_spacing=8
        )
        if clbls:
            plt.setp(clbls, path_effects=[pe.Stroke(linewidth=2.5, foreground='black'), pe.Normal()], weight='bold')

    # 3. 等相当温位面上の風 (kt)
    u_kt = (data.isentropic_u.values * units('m/s')).to('knots').magnitude
    v_kt = (data.isentropic_v.values * units('m/s')).to('knots').magnitude
    speed_kt = np.sqrt(u_kt**2 + v_kt**2)

    # 強風域（ジェット気流: 80kt以上、120kt以上）のハッチング描画
    if not np.all(np.isnan(speed_kt)) and np.nanmax(speed_kt) >= 80:
        hatch_levels = [80, 120, 1000]
        hatches = ['////', 'xxxx']
        cf_hatch = ax.contourf(
            data.longitude, data.latitude, speed_kt,
            levels=hatch_levels, hatches=hatches,
            colors='none', transform=ccrs.PlateCarree(), zorder=3
        )
        cf_hatch.set_edgecolor('white')
        cf_hatch.set_linewidth(0.4)

    # 風の矢羽根 (淡黄色＋黒縁取りで乾燥域でも湿潤域でも明瞭にしつつ白等圧線と区別する)
    skip_lat = 12
    skip_lon = 10
    barbs = ax.barbs(
        data.longitude[::skip_lon], data.latitude[::skip_lat],
        u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
        transform=ccrs.PlateCarree(), length=5.5, linewidth=0.9, color='#FFEE58', zorder=6
    )
    barbs.set_path_effects([pe.Stroke(linewidth=2.2, foreground='black'), pe.Normal()])

    # 凡例の追加 (ジェット気流)
    bg_color = plt.get_cmap('turbo')(0.0)
    legend_handles = [
        Patch(facecolor=bg_color, edgecolor='white', hatch='////', label='Jet (80-120kt)'),
        Patch(facecolor=bg_color, edgecolor='white', hatch='xxxx', label='Jet (≥120kt)'),
    ]
    ax.legend(handles=legend_handles, loc='lower right', fontsize=9, frameon=True, facecolor='white', framealpha=0.85)

    # タイトルおよびクレジット
    plt.title(
        f"MSM {theta_e_target:g}K Moist Isentropic (Theta-e) Specific Humidity (g/kg), Pressure (hPa) & Wind\n"
        f"Base: {base_time} / Valid: {valid_time} (FH{fh:02d})",
        fontsize=13
    )
    ax.text(
        0.5, -0.01,
        '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。',
        ha='center', va='top', transform=ax.transAxes, fontsize=9, color='gray'
    )

    fig.savefig(png_path, bbox_inches='tight', dpi=200)
    plt.close(fig)


def run_worker(
    rel_path,
    fname,
    init_ts,
    temp_dir,
    theta_e_target,
    step_start=None,
    step_end=None,
    bottom_up_search=True,
    qmax_override=None,
):
    """単一ファイル（または指定ステップ範囲）の等相当温位面比湿計算と描画を行うワーカー。"""
    grib_path = Path("data_msm") / fname
    if not grib_path.exists():
        url = f"{BASE_URL}{rel_path}/{fname}"
        grib_path = JMAUtils.download_file(url, f"data_msm/{fname}", verify_ssl=False)

    dir_label = "top-down (100hPa->1000hPa)" if bottom_up_search else "bottom-up (1000hPa->100hPa)"
    print(f"\n--- Worker Processing: {fname} (Theta-e={theta_e_target:g}K, Search={dir_label}, Step: {step_start} to {step_end}) ---")
    try:
        ds_full = open_msm_isobaric(grib_path)

        if step_start is not None or step_end is not None:
            if 'step' in ds_full.dims:
                ds_full = ds_full.isel(step=slice(step_start, step_end))

        num_steps = ds_full.sizes.get("step", 1)
        for s in range(num_steps):
            ds_step = ds_full.isel(step=s) if "step" in ds_full.dims else ds_full
            ds_step = ds_step.sortby("latitude").astype(np.float32).compute()
            ds_is = compute_moist_isentropic_spechum(
                ds_step, theta_e_target, bottom_up_search=bottom_up_search
            )

            fh_val = int(ds_step.step.values / np.timedelta64(1, 'h'))
            theta_str = f"{int(theta_e_target)}" if theta_e_target.is_integer() else f"{theta_e_target}"
            png_p = os.path.join(temp_dir, f"isentropic_theta_e_spechum_{theta_str}K_{init_ts}_fh{fh_val:03d}.png")
            plot_msm_moist_isentropic_spechum(
                ds_is, 0, png_p, theta_e_target,
                bottom_up_search=bottom_up_search, qmax_override=qmax_override
            )

            ds_step.close()
            ds_is.close()
            print(f"  Processed MSM FH{fh_val:03d}")
            del ds_step, ds_is, fh_val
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
    parser = argparse.ArgumentParser(
        description="MSM Moist Isentropic (Theta-e) Specific Humidity, Pressure & Wind forecast tool"
    )
    parser.add_argument("--worker", action="store_true", help="Run in worker mode")
    parser.add_argument("--fname", type=str, help="GRIB file name")
    parser.add_argument("--init_ts", type=str, help="Initial timestamp")
    parser.add_argument("--rel_path", type=str, help="Relative path on server")
    parser.add_argument("--temp_dir", type=str, help="Temporary directory")
    parser.add_argument("--theta", type=float, default=335.0, help="Target equivalent potential temperature in K (default: 335.0)")
    parser.add_argument("--qmax", type=float, default=None, help="Override max specific humidity in g/kg (default: auto)")
    parser.add_argument("--step_start", type=int, help="Step index start")
    parser.add_argument("--step_end", type=int, help="Step index end")
    parser.add_argument(
        "--bottom_up",
        action="store_true",
        help="Search from lower atmosphere (1000 hPa) upward instead of top-down from 100 hPa",
    )
    args = parser.parse_args()

    # --- Worker Mode ---
    if args.worker:
        success = run_worker(
            args.rel_path, args.fname, args.init_ts, args.temp_dir,
            args.theta, args.step_start, args.step_end,
            bottom_up_search=not args.bottom_up,
            qmax_override=args.qmax,
        )
        sys.exit(0 if success else 1)

    # --- Manager Mode ---
    print("MSM 等相当温位面解析 (比湿 g/kg & 気圧 hPa) - Subprocess Manager")

    # 初期時刻の指定
    user_input = getattr(args, 'init_ts', None)
    if not user_input:
        try:
            user_input = input("初期時刻 (UTC) Enter:最新 / YYYYMMDDHH:指定 >> ").strip()
        except (KeyboardInterrupt, EOFError):
            user_input = ""

    # 等相当温位面の指定
    theta_input = getattr(args, 'theta', None)
    if theta_input is None or (isinstance(theta_input, float) and theta_input == 335.0):
        try:
            t_str = input("解析対象の等相当温位面 (Theta-e) [K] (Enter: 335K / 数値指定 例: 315, 325, 330, 335, 345, 350) >> ").strip()
            theta_e_target = float(t_str) if t_str else 335.0
        except (KeyboardInterrupt, EOFError):
            theta_e_target = 335.0
        except ValueError:
            print("入力値が無効なため、デフォルト値 335.0K を使用します。")
            theta_e_target = 335.0
    else:
        theta_e_target = float(theta_input)

    # 鉛直内挿の探索方向の指定 (--bottom_up 未指定時は対話入力で選択)
    if args.bottom_up:
        use_bottom_up = True
    else:
        try:
            dir_str = input("鉛直内挿の探索方向 [Enter/1: 上空(100hPa)から下層へ探索 (標準) / 2: 下層(1000hPa)から上空へ探索] >> ").strip()
            if dir_str in ("", "1"):
                use_bottom_up = False
            elif dir_str == "2":
                use_bottom_up = True
            else:
                print("入力値が無効なため、標準（上空 100hPa から下層へ探索）を使用します。")
                use_bottom_up = False
        except (KeyboardInterrupt, EOFError):
            use_bottom_up = False

    bottom_up_search = not use_bottom_up
    search_desc = "下層 (1000 hPa) から上空へ探索" if use_bottom_up else "上空 (100 hPa) から下層へ探索 (標準)"
    q_max, q_step, tick_step = get_auto_q_scale(
        theta_e_target, bottom_up_search=bottom_up_search, qmax_override=args.qmax
    )

    print(f"\n以下の設定で処理を開始します。")
    print(f"  初期時刻      : {'最新' if not user_input else user_input} UTC")
    print(f"  等相当温位面  : {theta_e_target:g} K")
    print(f"  探索方向      : {search_desc}")
    print(f"  比湿スケール  : 0 ～ {q_max:g} g/kg (刻み {q_step:g} g/kg, 目盛り {tick_step:g} g/kg)")

    try:
        confirm = input("続行するには Enter を押してください。中止する場合は 'n' を入力してください >> ").strip().lower()
        if confirm == 'n':
            print("処理が中止されました。")
            sys.exit(0)
    except KeyboardInterrupt:
        print("\n操作がキャンセルされました。")
        sys.exit(0)

    try:
        rel_path, init_ts, target_files = JMAUtils.get_remote_url_info(
            user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False
        )

        raw_files = []
        for fname in target_files:
            m = re.search(FILENAME_PATTERN, fname)
            if m:
                raw_files.append((m.group(0), m.group(1), int(m.group(2)), int(m.group(3))))
        available_files = sorted(list(set(raw_files)), key=lambda x: x[2])

        if not available_files:
            raise ValueError("No files found.")
        print(f"初期時刻 {init_ts}: {len(available_files)} 個のファイルを順番に処理します。")

        script_dir = os.path.dirname(os.path.abspath(__file__))
        theta_tag = f"{int(theta_e_target)}K" if theta_e_target.is_integer() else f"{theta_e_target}K"
        temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", f"MSM_Isentropic_Theta-e_{theta_tag}_SpecHum_Pressure_forecast")
        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_Isentropic_Theta-e_SpecHum_Pressure_forecast")
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
        os.makedirs(temp_dir, exist_ok=True)
        os.makedirs(video_dir, exist_ok=True)
        os.makedirs("data_msm", exist_ok=True)

        for f_info in available_files:
            fname, _, fh_start, fh_end = f_info

            url = f"{BASE_URL}{rel_path}/{fname}"
            grib_path = JMAUtils.download_file(url, f"data_msm/{fname}", verify_ssl=False)

            try:
                with xr.open_dataset(
                    grib_path,
                    engine="cfgrib",
                    backend_kwargs={'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}},
                ) as ds_check:
                    actual_steps = ds_check.sizes.get('step', 1)
            except Exception:
                actual_steps = 1

            for start_idx in range(0, actual_steps):
                end_idx = start_idx + 1

                worker_cmd = [
                    sys.executable, __file__,
                    "--worker",
                    "--fname", fname,
                    "--init_ts", init_ts,
                    "--rel_path", rel_path,
                    "--temp_dir", temp_dir,
                    "--theta", str(theta_e_target),
                    "--step_start", str(start_idx),
                    "--step_end", str(end_idx),
                ]
                if use_bottom_up:
                    worker_cmd.append("--bottom_up")
                if args.qmax is not None:
                    worker_cmd.extend(["--qmax", str(args.qmax)])
                subprocess.run(worker_cmd, check=True)

            if grib_path.exists():
                try:
                    time.sleep(0.5)
                    grib_path.unlink()
                    JMAUtils.cleanup_idx(grib_path)
                except Exception:
                    pass

        png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
        if png_list:
            out_video = os.path.join(video_dir, f"{init_ts}_MSM_Isentropic_Theta-e_{theta_tag}_SpecHum_Pressure.mp4")
            print(f"\nCreating video: {out_video}")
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
