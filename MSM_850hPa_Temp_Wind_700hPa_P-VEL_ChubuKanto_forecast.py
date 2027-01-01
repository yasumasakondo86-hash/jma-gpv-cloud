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
    print("pip install xarray cfgrib metpy matplotlib cartopy requests beautifulsoup4 opencv-python cmocean scipy")
    print("For Anaconda users, also run:")
    print("conda install -c conda-forge eccodes cfgrib beautifulsoup4 opencv cmocean scipy")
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


def calculate_fh00_p_vel_700(fname, surf_fname=None):
    """
    初期時刻 (FH00) における700hPa鉛直流 (P-Velocity) を運動学的手法 (Kinematic Method with O'Brien boundary adjustment) により算出
    FH00の風場自身の発散鉛直積分と地形強制上昇流のみを使用し、前時刻データへの依存や非物理的アドホック加算を排除。
    """
    lat_m, lat_x, lon_m, lon_x = 22.0, 48.0, 120.0, 150.0

    # 1. 気圧面風速データ (u, v) の読み込み
    try:
        ds_iso = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': {'typeOfLevel': 'isobaricInhPa'},
            'indexpath': f"{fname}.idx"
        })
    except Exception:
        # フォールバック: 変数ごとに個別オープン
        u_ds = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'shortName': 'u'},
            'indexpath': f"{fname}.u.idx"
        })
        v_ds = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
            'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'shortName': 'v'},
            'indexpath': f"{fname}.v.idx"
        })
        ds_iso = xr.merge([u_ds, v_ds], compat='override')

    step_idx = 0
    if 'step' in ds_iso.dims:
        data_step = ds_iso.isel(step=step_idx)
    else:
        data_step = ds_iso

    data_step = data_step.sortby("latitude").sortby("isobaricInhPa", ascending=False).sel(
        latitude=slice(lat_m, lat_x), longitude=slice(lon_m, lon_x)).load()
    ds_iso.close()

    lats = data_step.latitude.values
    lons = data_step.longitude.values
    p_levels = data_step.isobaricInhPa.values  # 降順: [1000, 975, ..., 100]

    # 2. 地上データ (地上気圧 sp, 10m風速 u10/v10) の読み込み
    sp_val = None
    u_s, v_s = None, None

    if surf_fname and os.path.exists(surf_fname):
        try:
            with xr.open_dataset(surf_fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'surface', 'stepType': 'instant'},
                'indexpath': f"{surf_fname}.sp.idx"
            }) as ds_sp:
                sp_da = ds_sp['sp'].sortby("latitude").sel(
                    latitude=slice(lat_m - 0.5, lat_x + 0.5), longitude=slice(lon_m - 0.5, lon_x + 0.5)
                ).interp(latitude=data_step.latitude, longitude=data_step.longitude, method='linear')
                sp_val = np.nan_to_num(sp_da.values.astype(np.float32) / 100.0)  # Pa -> hPa
        except Exception:
            pass

        try:
            with xr.open_dataset(surf_fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'heightAboveGround', 'level': 10},
                'indexpath': f"{surf_fname}.w10.idx"
            }) as ds_w10:
                u10_da = ds_w10['u10'].sortby("latitude").sel(
                    latitude=slice(lat_m - 0.5, lat_x + 0.5), longitude=slice(lon_m - 0.5, lon_x + 0.5)
                ).interp(latitude=data_step.latitude, longitude=data_step.longitude, method='linear')
                v10_da = ds_w10['v10'].sortby("latitude").sel(
                    latitude=slice(lat_m - 0.5, lat_x + 0.5), longitude=slice(lon_m - 0.5, lon_x + 0.5)
                ).interp(latitude=data_step.latitude, longitude=data_step.longitude, method='linear')
                u_s = np.nan_to_num(u10_da.values.astype(np.float32))
                v_s = np.nan_to_num(v10_da.values.astype(np.float32))
        except Exception:
            pass

    if sp_val is None:
        sp_val = np.full((len(lats), len(lons)), 1013.25, dtype=np.float32)
    if u_s is None or v_s is None:
        u_s = np.nan_to_num(data_step['u'].isel(isobaricInhPa=0).values.astype(np.float32))
        v_s = np.nan_to_num(data_step['v'].isel(isobaricInhPa=0).values.astype(np.float32))

    # 3. 球面座標メトリックの算出
    lat_rad = np.deg2rad(lats)
    lon_rad = np.deg2rad(lons)
    R = 6371000.0
    dy = R * np.gradient(lat_rad)
    dx = R * np.cos(lat_rad)[:, np.newaxis] * np.gradient(lon_rad)

    # 4. 地形性強制上昇流: omega_surf = (u_s * d(ps)/dx + v_s * d(ps)/dy) * 3600 (hPa/h)
    grad_ps_lat = np.nan_to_num(np.gradient(sp_val, axis=0) / dy[:, np.newaxis])
    grad_ps_lon = np.nan_to_num(np.gradient(sp_val, axis=1) / dx)
    omega_surf = np.nan_to_num((u_s * grad_ps_lon + v_s * grad_ps_lat) * 3600.0)

    # 5. 水平発散の算出 (球面座標系)
    # div = du/dx + dv/dy - (v * tan(lat) / R)
    u_vals = data_step['u'].values.astype(np.float32)
    v_vals = data_step['v'].values.astype(np.float32)

    du_dx = np.gradient(u_vals, axis=2) / dx[np.newaxis, :, :]
    dv_dy = np.gradient(v_vals, axis=1) / dy[np.newaxis, :, np.newaxis]
    div = du_dx + dv_dy - (v_vals * np.tan(lat_rad)[np.newaxis, :, np.newaxis] / R)

    # 6. 連続の式の鉛直積分: omega(p) = omega_surf + integral_{p}^{ps} div dp
    omega = np.zeros_like(div)
    cur_o = omega_surf.copy()
    omega[0] = np.where(p_levels[0] < sp_val, cur_o, 0)

    for k in range(len(p_levels) - 1):
        dp = np.maximum(0, np.minimum(p_levels[k], sp_val) - p_levels[k+1])
        omega_layer = (div[k] + div[k+1]) * 0.5 * dp * 3600.0  # hPa/h
        cur_o += omega_layer
        omega[k+1] = np.where(p_levels[k+1] < sp_val, cur_o, 0)

    # 7. O'Brien (1970) 上端補正 (最上層 100hPa で omega = 0 とする二次重み補正)
    top_err = omega[-1].copy()
    if np.nanmax(np.abs(top_err)) > 1e-3:
        for k in range(len(p_levels)):
            weight = np.clip((sp_val - p_levels[k]) / np.maximum(sp_val - p_levels[-1], 1.0), 0, 1) ** 2
            omega[k] -= weight * top_err
            omega[k] = np.where(p_levels[k] < sp_val, omega[k], 0)

    # 8. 700hPa面の抽出と微小ノイズ平滑化
    idx_700 = int(np.argmin(np.abs(p_levels - 700)))
    raw_p_vel_700 = np.nan_to_num(omega[idx_700])
    p_vel_700 = ndimage.gaussian_filter(raw_p_vel_700, sigma=0.8)

    # クリーンアップ
    data_step.close()
    xr.backends.file_manager.FILE_CACHE.clear()
    JMAUtils.cleanup_idx(fname)
    if surf_fname:
        JMAUtils.cleanup_idx(surf_fname)

    return xr.DataArray(p_vel_700, coords={'latitude': lats, 'longitude': lons}, dims=['latitude', 'longitude'])


def run_worker(fname, temp_dir, base_time_str, frame_idx_start, surf_fname=None):
    """子プロセス: 1ファイルの解析・描画を実行"""
    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')
    frame_idx = frame_idx_start
    steps_processed = 0

    print(f"\n--- 読み込み・解析処理開始: {fname} ---")
    JMAUtils.cleanup_idx(fname)

    try:
        # 気圧面データの一括オープン
        try:
            ds_p = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'isobaricInhPa'},
                'indexpath': f"{fname}.idx"
            })
        except Exception:
            # 変数ごとのフォールバック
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
            ds_p = xr.merge(var_datasets, compat='override')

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
            t_850 = t_850_k - 273.15

            # 850hPa 風速 (m/s -> kt: 高速NumPy演算)
            u_da = data_step['u']
            v_da = data_step['v']
            u_850_val = u_da.sel(isobaricInhPa=850).values if 'isobaricInhPa' in u_da.dims else u_da.values
            v_850_val = v_da.sel(isobaricInhPa=850).values if 'isobaricInhPa' in v_da.dims else v_da.values
            u_kt = u_850_val * 1.943844
            v_kt = v_850_val * 1.943844

            lat = data_step['latitude']
            lon = data_step['longitude']

            # 初期時刻 (FH00) または予報時刻の鉛直流 (700hPa)
            is_kinematic = False
            if forecast_hour == 0:
                try:
                    print("  初期時刻 (FH00) の鉛直流 (P-VEL) を運動学的計算法により算出中...")
                    p_vel_700_da = calculate_fh00_p_vel_700(fname, surf_fname)
                    p_vel_700_aligned = p_vel_700_da.reindex_like(data_step['u'].isel(isobaricInhPa=0) if 'isobaricInhPa' in data_step['u'].dims else data_step['u'], method='nearest')
                    p_vel_700 = p_vel_700_aligned.values
                    is_kinematic = True
                except Exception as e:
                    print(f"  Warning: FH00 P-VEL calculation fallback to NaN. Error: {e}")
                    p_vel_700 = np.full((len(lat), len(lon)), np.nan)
            else:
                if 'w' in data_step:
                    w_da = data_step['w']
                    w_val = w_da.sel(isobaricInhPa=700).values if 'isobaricInhPa' in w_da.dims else w_da.values
                    p_vel_700 = w_val * 36.0  # Pa/s -> hPa/h
                else:
                    p_vel_700 = np.full((len(lat), len(lon)), np.nan)
            # 描画用領域へ事前スライス (ラベル配置の最適化と高速化)
            lat_vals = np.asarray(lat.values)
            lon_vals = np.asarray(lon.values)
            lat_mask = (lat_vals >= 32.5) & (lat_vals <= 38.5)
            lon_mask = (lon_vals >= 134.5) & (lon_vals <= 142.5)
            lat_plot = lat_vals[lat_mask]
            lon_plot = lon_vals[lon_mask]
            t_plot = np.squeeze(np.asarray(t_850, dtype=np.float32))[np.ix_(lat_mask, lon_mask)]
            u_plot = np.squeeze(np.asarray(u_kt, dtype=np.float32))[np.ix_(lat_mask, lon_mask)]
            v_plot = np.squeeze(np.asarray(v_kt, dtype=np.float32))[np.ix_(lat_mask, lon_mask)]
            w_plot = None
            if p_vel_700 is not None:
                w_plot = np.squeeze(np.asarray(p_vel_700, dtype=np.float32))[np.ix_(lat_mask, lon_mask)]

            # 描画
            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_facecolor('white')  # 海（背景）の色
            ax.set_extent([135.0, 142.0, 33.0, 38.0], crs=ccrs.PlateCarree())

            # 陸地・海岸線・境界線・都道府県境 (スモーク/ハッチより前面に配置)
            ax.add_feature(cfeature.LAND, facecolor='whitesmoke', zorder=0)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='#222222', zorder=4)
            ax.add_feature(cfeature.BORDERS, linestyle=':', edgecolor='#444444', zorder=4)

            prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
            ax.add_feature(prefectures, linewidth=0.45, edgecolor='#222222', alpha=0.65, zorder=4)

            # 1. 気温 (850hPa) 陰影 (案T1: -30 ~ +27℃, 1℃刻み, turbo, 通常向きカラーバー)
            t_levs = np.arange(-30.0, 27.1, 1.0)
            cf = ax.contourf(
                lon_plot, lat_plot, t_plot, levels=t_levs, cmap='turbo', extend='both',
                transform=ccrs.PlateCarree(), zorder=1
            )
            cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40, shrink=0.82)
            cbar.set_ticks(list(range(-30, 28, 6)))
            cbar.set_label('850hPa Temperature (℃)')

            # 2. 気温 (850hPa) 補助等温線 (軽い平滑化 + 3℃細線 + 6℃主線 + 0℃強調線)
            t_nan_mask = np.isnan(t_plot)
            if not np.all(t_nan_mask):
                filled_t = np.where(t_nan_mask, float(np.nanmean(t_plot)), t_plot)
                t_smooth = ndimage.gaussian_filter(filled_t, sigma=0.8, mode='nearest')
                t_smooth = np.where(t_nan_mask, np.nan, t_smooth)
                t_min, t_max = float(np.nanmin(t_smooth)), float(np.nanmax(t_smooth))

                t_levs_sub = [v for v in range(-30, 31, 3) if v % 6 != 0 and t_min <= v <= t_max]
                if t_levs_sub:
                    ax.contour(
                        lon_plot, lat_plot, t_smooth, levels=t_levs_sub, colors='#222222',
                        linewidths=0.65, linestyles='solid', alpha=0.55,
                        transform=ccrs.PlateCarree(), zorder=2
                    )

                t_levs_main = [v for v in range(-30, 31, 6) if v != 0 and t_min <= v <= t_max]
                if t_levs_main:
                    cs_t_main = ax.contour(
                        lon_plot, lat_plot, t_smooth, levels=t_levs_main, colors='#111111',
                        linewidths=0.9, linestyles='solid', alpha=0.72,
                        transform=ccrs.PlateCarree(), zorder=2.1
                    )
                    clbls_t = ax.clabel(cs_t_main, inline=True, fontsize=8.5, fmt='%d℃', colors='#111111')
                    if clbls_t:
                        plt.setp(
                            clbls_t, clip_on=True,
                            path_effects=[pe.Stroke(linewidth=1.8, foreground='white', alpha=0.85), pe.Normal()]
                        )

                # 0℃線の強調表示
                if t_min <= 0.0 <= t_max:
                    cs_0 = ax.contour(
                        lon_plot, lat_plot, t_smooth, levels=[0.0], colors='black',
                        linewidths=1.6, linestyles='solid', transform=ccrs.PlateCarree(), zorder=2.2
                    )
                    apply_contour_halo(cs_0, 2.8, alpha=0.85)
                    clbls_0 = ax.clabel(cs_0, inline=True, fontsize=9.5, fmt='0℃', colors='black')
                    if clbls_0:
                        plt.setp(
                            clbls_0, clip_on=True,
                            path_effects=[pe.Stroke(linewidth=2.4, foreground='white', alpha=0.9), pe.Normal()],
                            weight='bold'
                        )

            # 3. 鉛直流 (700hPa) 上昇流強調表示 (案W1: -10 / -30 / -60 hPa/h, 予報値のみ軽平滑化 sigma=0.6)
            if w_plot is not None and not np.isnan(w_plot).all() and np.nanmax(np.abs(w_plot)) > 0:
                if is_kinematic:
                    w_smooth = w_plot
                else:
                    w_nan_mask = np.isnan(w_plot)
                    w_filled = np.where(w_nan_mask, 0.0, w_plot)
                    w_smooth = ndimage.gaussian_filter(w_filled, sigma=0.6, mode='nearest')
                    w_smooth = np.where(w_nan_mask, np.nan, w_smooth)
                w_min = float(np.nanmin(w_smooth))

                if w_min <= -10.0:
                    up_levels = [-2000.0, -60.0, -30.0, -10.0]
                    smoke_colors = [(0.0, 0.0, 0.0, 0.48), (0.0, 0.0, 0.0, 0.32), (0.0, 0.0, 0.0, 0.16)]
                    ax.contourf(
                        lon_plot, lat_plot, w_smooth, levels=up_levels, colors=smoke_colors,
                        transform=ccrs.PlateCarree(), zorder=2.5
                    )

                    cf_hatch = ax.contourf(
                        lon_plot, lat_plot, w_smooth, levels=up_levels,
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

                    w_clevs = [lv for lv in [-200, -150, -100, -80, -60, -40, -20, -10] if w_min <= lv]
                    if w_clevs:
                        w_lws = [1.05 if lv <= -20 else 0.7 for lv in w_clevs]
                        cs_w = ax.contour(
                            lon_plot, lat_plot, w_smooth, levels=w_clevs, colors='black',
                            linewidths=w_lws, linestyles='solid',
                            transform=ccrs.PlateCarree(), zorder=3.2
                        )
                        apply_contour_halo(cs_w, 1.6, alpha=0.72)
                        w_label_levs = [lv for lv in [-200, -150, -100, -80, -60, -40, -20] if w_min <= lv]
                        if w_label_levs:
                            clbls_w = ax.clabel(cs_w, levels=w_label_levs, inline=True, fontsize=8.5, fmt='%d', colors='black')
                            if clbls_w:
                                plt.setp(
                                    clbls_w, clip_on=True,
                                    path_effects=[pe.Stroke(linewidth=2.0, foreground='white', alpha=0.9), pe.Normal()],
                                    weight='bold'
                                )

                w_status = "Available (Kinematic)" if is_kinematic else "Available"
            else:
                w_status = "No Data/Zero"
                ax.text(0.5, 0.05, 'Vertical Velocity Data Not Available at this step',
                        transform=ax.transAxes, ha='center', color='red', weight='bold',
                        bbox=dict(facecolor='white', alpha=0.8), zorder=8)

            # 4. 風 (850hPa) 矢羽根 (Barbs, 細い白縁取り)
            skip_lat = 2
            skip_lon = 2
            barbs = ax.barbs(
                lon_plot[::skip_lon], lat_plot[::skip_lat],
                u_plot[::skip_lat, ::skip_lon], v_plot[::skip_lat, ::skip_lon],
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
            p_vel_title_str = "700hPa P-Vel (Kinematic)" if is_kinematic else "700hPa P-Vel"
            plt.title(f"MSM 850hPa TEMP (℃) & Wind / {p_vel_title_str} (Chubu-Kanto)\nBase: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14)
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
    print("MSM GPV 中部・関東 850hPa 気温・風 / 700hPa 鉛直流 初期時刻の指定 (UTC)")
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

    surf_save_path = None

    # FH00の上昇流計算用に地上データ (Lsurf) を取得
    if target_files:
        first_pall_file = target_files[0]
        surf_fname = JMAUtils.get_msm_surf_filename(first_pall_file)
        surf_url = f"{BASE_ARCHIVE_URL}{rel_path}/{surf_fname}"
        try:
            surf_save_path = JMAUtils.download_file(surf_url, surf_fname, check_cfgrib=False, verify_ssl=False)
        except Exception as e:
            print(f"Warning: Could not download surface data ({surf_fname}). FH00 P-VEL calculation will use standard surface pressure. Error: {e}")

    # 動画作成の準備
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_850hPa_Temp_Wind_700hPa_P-VEL_ChubuKanto_forecast")
    if os.path.exists(temp_dir): 
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    frame_idx = 0
    print("\nデータをダウンロードし、子プロセスで画像を生成中...")
    for idx, fname in enumerate(target_files):
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        save_path = JMAUtils.download_file(url, fname, verify_ssl=False)

        worker_cmd = [
            sys.executable, __file__,
            "--worker",
            "--fname", str(save_path),
            "--temp_dir", temp_dir,
            "--base_time_str", base_time_str,
            "--frame_idx_start", str(frame_idx)
        ]
        # FH00計算用地上データは最初のファイル処理時のみ渡す
        if idx == 0 and surf_save_path:
            worker_cmd.extend(["--surf_fname", str(surf_save_path)])

        res = subprocess.run(worker_cmd)

        # ファイル処理完了後のクリーンアップ
        if save_path and os.path.exists(save_path):
            os.remove(save_path)
            JMAUtils.cleanup_idx(save_path)

        # 最初のファイル処理完了後、FH00計算用の地上ファイルを削除
        if idx == 0 and surf_save_path and os.path.exists(surf_save_path):
            try:
                os.remove(surf_save_path)
                JMAUtils.cleanup_idx(surf_save_path)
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
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_850hPa_Temp_Wind_700hPa_P-VEL_ChubuKanto_forecast")
    os.makedirs(video_dir, exist_ok=True)
    output_video = os.path.join(video_dir, f"{base_time_str}_MSM850hPa_Temp_Wind_700hPa_P-Vel_ChubuKanto_forecast.mp4")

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str)
    parser.add_argument("--temp_dir", type=str)
    parser.add_argument("--base_time_str", type=str)
    parser.add_argument("--frame_idx_start", type=int)
    parser.add_argument("--surf_fname", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.fname, args.temp_dir, args.base_time_str, args.frame_idx_start, args.surf_fname)
    else:
        run_manager()


if __name__ == "__main__":
    main()
