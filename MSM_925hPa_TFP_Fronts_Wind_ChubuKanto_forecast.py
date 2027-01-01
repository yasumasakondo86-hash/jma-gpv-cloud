import os
import sys
import time
import glob

try:
    import re
    import datetime
    import shutil
    import cv2
    from bs4 import BeautifulSoup
    import requests
    import xarray as xr
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnchoredText
    import scipy.ndimage as ndimage
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from metpy.calc import equivalent_potential_temperature, dewpoint_from_relative_humidity
    from metpy.units import units
    from jma_common_utils import JMAUtils
except ImportError as e:
    print(f"Error: Missing dependency '{e.name}'.")
    sys.exit(1)

def compute_tfp_and_advection(theta_e_vals, u_vals, v_vals, lat_vals, lon_vals, sigma=2.0):
    """
    球面座標系において平滑化した相当温位場から
    ・温位勾配強度 |∇θe|
    ・Thermal Front Parameter (TFP)
    ・熱的移流 Adv = -v · ∇θe
    を算出する。
    """
    # 1. 高周波ノイズ低減のための2次元ガウシアンフィルタリング
    theta_smooth = ndimage.gaussian_filter(theta_e_vals, sigma=sigma)
    
    # 2. 球面座標系での距離メトリクス (m)
    R_earth = 6371000.0
    lat_rad = np.deg2rad(lat_vals).astype(np.float64)
    lon_rad = np.deg2rad(lon_vals).astype(np.float64)
    
    dlat = np.gradient(lat_rad)
    dlon = np.gradient(lon_rad)
    
    dy = R_earth * dlat[:, np.newaxis] # (Nlat, 1)
    dx = R_earth * np.cos(lat_rad)[:, np.newaxis] * dlon[np.newaxis, :] # (Nlat, Nlon)
    
    # 3. 相当温位の1階水平空間微分 ∇θe = (dθ/dx, dθ/dy)
    dtheta_dy = np.gradient(theta_smooth, axis=0) / dy
    dtheta_dx = np.gradient(theta_smooth, axis=1) / dx
    
    # 勾配強度 |∇θe| [K/m]
    grad_theta_mag = np.sqrt(dtheta_dx**2 + dtheta_dy**2)
    
    # 単位法線ベクトル n = ∇θe / |∇θe| （高温側を向く）
    eps = 1e-10
    norm_x = dtheta_dx / (grad_theta_mag + eps)
    norm_y = dtheta_dy / (grad_theta_mag + eps)
    
    # 4. 勾配強度の空間変化 ∇|∇θe|
    dgrad_dy = np.gradient(grad_theta_mag, axis=0) / dy
    dgrad_dx = np.gradient(grad_theta_mag, axis=1) / dx
    
    # 5. Thermal Front Parameter (TFP) = -∇|∇θe| · n
    tfp_raw = -(dgrad_dx * norm_x + dgrad_dy * norm_y)
    
    # 単位換算:
    # 勾配強度: K / 100km (100km = 10^5 m)
    grad_theta_100km = grad_theta_mag * 1e5
    
    # TFP: K / (100km)^2 ( (100km)^2 = 10^10 m^2 )
    tfp_100km2 = tfp_raw * 1e10
    
    # 6. 熱的移流 (Thermal Advection): Adv = - (u * dθ/dx + v * dθ/dy)
    # [K/s] -> [K/hour] (* 3600)
    adv_k_per_h = -(u_vals * dtheta_dx + v_vals * dtheta_dy) * 3600.0
    
    return grad_theta_100km, tfp_100km2, adv_k_per_h, theta_smooth

def get_tfp_cmap_and_norm(vmax=10.0):
    """
    TFP表示用の正負色分け連続カラーマップとNormを生成する。
    正（暖気側縁辺/前線位置）: 白(0) -> 淡黄 -> 黄橙 -> 橙 -> 明赤 -> 濃深紅(+vmax) の連続変化
    負（寒気側縁辺/傾度強まり）: 極暗紺(-vmax) -> 濃青 -> 青 -> 空色 -> 淡青 -> 白(0) の連続変化
    """
    colors = [
        (0.00, '#081d58'),  # -vmax: 極暗紺
        (0.10, '#08519c'),  # -0.8*vmax: 濃青
        (0.20, '#2171b5'),  # -0.6*vmax: 鮮青
        (0.30, '#4292c6'),  # -0.4*vmax: 中青
        (0.40, '#6baed6'),  # -0.2*vmax: 空色
        (0.46, '#c6dbef'),  # -0.08*vmax: 淡青
        (0.50, '#ffffff'),  #  0.0: 白（中央）
        (0.54, '#fff7bc'),  # +0.08*vmax: 淡黄
        (0.60, '#fec44f'),  # +0.2*vmax: 黄橙
        (0.70, '#fe9929'),  # +0.4*vmax: 橙
        (0.80, '#f03b20'),  # +0.6*vmax: 鮮赤
        (0.90, '#d7301f'),  # +0.8*vmax: 赤
        (1.00, '#67000d'),  # +vmax: 濃深紅
    ]
    cmap = LinearSegmentedColormap.from_list('tfp_continuous', colors, N=256)
    cmap.set_under('#020b24')
    cmap.set_over('#3f0006')
    norm = Normalize(vmin=-vmax, vmax=vmax)
    tfp_levels = np.linspace(-vmax, vmax, 101)
    return cmap, norm, tfp_levels

def determine_tfp_scale(max_val):
    """
    TFPの分布最大値に基づき、適切なvmax、目盛り間隔、等値線レベルを決定する。
    """
    if max_val <= 6.0:
        vmax = 6.0
        interval = 2.0
    elif max_val <= 8.0:
        vmax = 8.0
        interval = 2.0
    elif max_val <= 10.0:
        vmax = 10.0
        interval = 2.0
    elif max_val <= 12.0:
        vmax = 12.0
        interval = 2.0
    elif max_val <= 16.0:
        vmax = 16.0
        interval = 4.0
    elif max_val <= 20.0:
        vmax = 20.0
        interval = 4.0
    else:
        vmax = float(np.ceil(max_val / 5.0) * 5.0)
        interval = 5.0

    ticks = np.arange(-vmax, vmax + 0.1, interval)
    pos_levels = np.arange(interval, vmax + 0.1, interval)
    neg_levels = np.arange(-vmax, -interval + 0.1, interval)
    
    n_pos = len(pos_levels)
    pos_lws = np.linspace(0.8, 2.0, n_pos)
    neg_lws = np.linspace(2.0, 0.8, len(neg_levels))
    
    pos_palette = ['#e65100', '#d50000', '#c62828', '#880e4f', '#4a148c', '#311b92']
    neg_palette = ['#011f4b', '#0d47a1', '#1565c0', '#1976d2', '#29b6f6', '#4fc3f7']
    
    if n_pos <= len(pos_palette):
        pos_colors = pos_palette[:n_pos]
        neg_colors = neg_palette[:len(neg_levels)]
    else:
        pos_colors = [plt.cm.autumn_r(x) for x in np.linspace(0.2, 0.95, n_pos)]
        neg_colors = [plt.cm.Blues(x) for x in np.linspace(0.95, 0.5, len(neg_levels))]
        
    return vmax, interval, ticks, pos_levels, neg_levels, pos_lws, neg_lws, pos_colors, neg_colors


def main():
    # 1. データダウンロードの設定
    BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
    FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

    # ユーザーによる初期時刻の指定
    print("=" * 70)
    print("MSM 925hPa Thermal Front Parameter (TFP), MSLP & Wind (Chubu-Kanto) Forecast")
    print("=" * 70)
    print("MSM GPV 初期時刻の指定 (UTC)")
    print("  Enterのみ: 最新のデータを自動取得")
    print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
    user_input = input(">> ").strip()
    print(f"入力内容: '{user_input}' を受け付けました。処理を開始します...")

    # 指定された(または最新の)初期時刻に紐づく全てのURLを取得し、ダウンロード
    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
    except Exception as e:
        print(f"Error getting GRIB URL: {e}")
        sys.exit(1)

    target_filenames = []
    surf_filenames = []
    for fname in target_files:
        # L-pall ファイルのダウンロード (925hPa 気温・湿度・風)
        url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
        save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
        target_filenames.append(str(save_path))

        # Lsurf ファイルのダウンロード (海面更正気圧 prmsl)
        fname_surf = JMAUtils.get_msm_surf_filename(fname)
        url_surf = f"{BASE_ARCHIVE_URL}{rel_path}/{fname_surf}"
        save_path_surf = JMAUtils.download_file(url_surf, fname_surf, verify_ssl=False)
        surf_filenames.append(str(save_path_surf))

    # ターゲットにする気圧面 (hPa)
    target_level = 925

    print(f"ダウンロード完了。{target_level}hPa および 海面更正気圧のデータを解析中...")

    # 2. データの読み込み
    try:
        datasets = []
        for fname in target_filenames:
            # 既存のインデックスファイルを削除して破損を防止
            JMAUtils.cleanup_idx(fname)

            with xr.open_dataset(fname, engine="cfgrib", 
                                 backend_kwargs={
                                     'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'level': target_level},
                                     'indexpath': ''
                                 }) as ds_p:
                datasets.append(ds_p.load())
        
        # 複数のファイルを時間軸(step)で結合し、ソートする
        ds = xr.concat(datasets, dim="step").sortby("step")

        surf_datasets = []
        for fname_surf in surf_filenames:
            JMAUtils.cleanup_idx(fname_surf)
            with xr.open_dataset(fname_surf, engine="cfgrib", 
                                 backend_kwargs={
                                     'filter_by_keys': {'typeOfLevel': 'meanSea'},
                                     'indexpath': ''
                                 }) as ds_s:
                surf_datasets.append(ds_s.load())
        
        ds_surf = xr.concat(surf_datasets, dim="step").sortby("step")
    except Exception as e:
        print(f"\nError opening file: {e}")
        print("-" * 60)
        print("The 'cfgrib' engine requires the ecCodes binary library.")
        print("Since you are using Anaconda, please run the following command in your terminal:")
        print("conda install -c conda-forge eccodes cfgrib")
        print("-" * 60)
        sys.exit(1)

    base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
    formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

    # 3. 連番画像の生成準備
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_925hPa_TFP_Fronts_Wind_ChubuKanto_forecast")
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)

    num_steps = len(ds.step)

    # 中部関東領域 (135E-142E, 33N-38N) のTFP分布を事前スキャンして統一カラースケールを決定
    print("予報期間全体の中部・関東領域TFP分布を解析し、最適なカラースケールを算定中...")
    global_max_tfp = 0.0
    for i in range(num_steps):
        data_step_scan = ds.isel(step=i).sortby("latitude")
        temp_s = data_step_scan['t']
        rh_s = data_step_scan['r']
        u_s = data_step_scan['u']
        v_s = data_step_scan['v']
        lat_s = data_step_scan.latitude
        lon_s = data_step_scan.longitude

        dewpoint_s = dewpoint_from_relative_humidity(temp_s.values * units.K, rh_s.values * units.percent)
        theta_e_s = equivalent_potential_temperature(target_level * units.hPa, temp_s.values * units.K, dewpoint_s).magnitude
        _, tfp_step, _, _ = compute_tfp_and_advection(
            theta_e_s, u_s.values, v_s.values, lat_s.values, lon_s.values, sigma=2.0
        )
        
        # 中部関東領域 (135.0-142.0E, 33.0-38.0N) のマスク
        chubu_mask = (lat_s.values >= 33.0)[:, np.newaxis] & (lat_s.values <= 38.0)[:, np.newaxis] & \
                     (lon_s.values >= 135.0)[np.newaxis, :] & (lon_s.values <= 142.0)[np.newaxis, :]
        tfp_region = tfp_step[chubu_mask]
        if len(tfp_region) > 0:
            step_max = float(np.percentile(np.abs(tfp_region), 99.8))
            if step_max > global_max_tfp:
                global_max_tfp = step_max

    vmax, interval, tfp_ticks, pos_levels, neg_levels, pos_lws, neg_lws, pos_colors, neg_colors = determine_tfp_scale(global_max_tfp)
    tfp_cmap, tfp_norm, tfp_levels = get_tfp_cmap_and_norm(vmax)
    print(f"解析完了: 期間中中部関東最大TFP={global_max_tfp:.1f} K/(100km)² -> カラースケール範囲: ±{vmax:.0f} (目盛り間隔: {interval:.0f})")


    frame_files = []
    print(f"全 {num_steps} ステップの画像を生成中...")

    for i in range(num_steps):
        # 特定のステップ（時刻）を選択
        data_step = ds.isel(step=i).sortby("latitude")
        forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
        
        # 変数の取得
        temp = data_step['t']
        rh = data_step['r']
        u = data_step['u']
        v = data_step['v']
        lat = data_step.latitude
        lon = data_step.longitude

        # 海面更正気圧の取得 (Lsurf)
        step_val = data_step.step.values
        data_step_surf = ds_surf.sel(step=step_val, method='nearest').sortby("latitude")
        prmsl_hpa = data_step_surf['prmsl'].values / 100.0
        lat_surf = data_step_surf.latitude.values
        lon_surf = data_step_surf.longitude.values

        # 相当温位 (Theta-e) の計算
        dewpoint = dewpoint_from_relative_humidity(temp.values * units.K, rh.values * units.percent)
        theta_e = equivalent_potential_temperature(target_level * units.hPa, temp.values * units.K, dewpoint).magnitude

        # TFP と熱的移流の計算
        grad_theta, tfp, adv, theta_smooth = compute_tfp_and_advection(
            theta_e, u.values, v.values, lat.values, lon.values, sigma=2.0
        )

        # 描画
        fig = plt.figure(figsize=(13, 11), facecolor='white')
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent([135.0, 142.0, 33.0, 38.0], crs=ccrs.PlateCarree())
        
        # 地理的特徴の追加（10m 高解像度スケール）
        ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.8, edgecolor='#333333', zorder=5)
        ax.add_feature(cfeature.BORDERS.with_scale('10m'), linestyle=':', linewidth=0.6, edgecolor='#555555', zorder=5)
        ax.add_feature(cfeature.LAKES.with_scale('10m'), facecolor='none', edgecolor='#333333', linewidth=0.5, zorder=5)
        
        # 都道府県境界
        prefectures = cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none')
        ax.add_feature(prefectures, linewidth=0.35, edgecolor='gray', zorder=5)

        # 1. TFP カラーシェーディング表示（正負色分け・濃淡の連続変化）
        cf_tfp = ax.contourf(lon, lat, tfp, levels=tfp_levels,
                             cmap=tfp_cmap, norm=tfp_norm, extend='both', alpha=0.85, zorder=1)

        # 2. TFP 極大線・極小線の輪郭強調コンター
        # 正の極大線 (暖気側縁辺・前線位置): 実線
        cs_pos = ax.contour(lon, lat, tfp, levels=pos_levels,
                            colors=pos_colors, linewidths=pos_lws, zorder=3)

        # 負の極大線 (寒気側縁辺・傾度強まり): 破線
        cs_neg = ax.contour(lon, lat, tfp, levels=neg_levels,
                            colors=neg_colors, linewidths=neg_lws, linestyles='--', zorder=3)

        # TFP=0 線 (相当温位傾度極大軸): グレー点線
        ax.contour(lon, lat, tfp, levels=[0.0],
                   colors=['#777777'], linewidths=[0.75], linestyles=[':'], zorder=3)

        # 3. 海面更正気圧 (MSLP) の等圧線コンター (2hPa間隔, 4hPa毎太線)
        mslp_levels = np.arange(920, 1061, 2)
        mslp_lws = [1.3 if l % 4 == 0 else 0.65 for l in mslp_levels]
        cs_mslp = ax.contour(lon_surf, lat_surf, prmsl_hpa, levels=mslp_levels,
                             colors='black', linewidths=mslp_lws, alpha=0.85,
                             transform=ccrs.PlateCarree(), zorder=4)
        JMAUtils.label_contours_with_halo(ax, cs_mslp, halo_width=1.8, halo_color='white', inline=True, fontsize=8, fmt='%d', colors='black')

        # 4. 風を国際式の矢羽根 (925hPa Barbs, knots) で表示（中部関東向け間引き: skip=2）
        u_kt = (u.values * units('m/s')).to('knots').magnitude
        v_kt = (v.values * units('m/s')).to('knots').magnitude

        skip_lat = 2
        skip_lon = 2
        ax.barbs(lon.values[::skip_lon], lat.values[::skip_lat],
                 u_kt[::skip_lat, ::skip_lon], v_kt[::skip_lat, ::skip_lon],
                 transform=ccrs.PlateCarree(), length=4.5, linewidth=0.45, color='#111111', zorder=6)


        # カラーバー (TFP: 分布に応じた連続変化)
        cbar = plt.colorbar(cf_tfp, orientation='vertical', pad=0.02, aspect=35, shrink=0.88,
                            ticks=tfp_ticks)
        cbar.set_label('Thermal Front Parameter (TFP)  $\\mathrm{[K / (100km)^2]}$', fontsize=10)
        cbar.ax.tick_params(labelsize=8.5)

        # タイトル
        valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
        plt.title(f"MSM {target_level}hPa (Chubu-Kanto): TFP, MSLP & Wind\n"
                  f"Base: {formatted_base_time} / Valid: {valid_time_str} (FH{forecast_hour:02d})",
                  fontsize=13, fontweight='bold', pad=10)

        # 凡例ボックス (Legend: 地図枠外の右下に配置)
        legend_elements = [
            Patch(facecolor='#d50000', edgecolor='#880e4f', alpha=0.8, label='TFP > 0 (暖気側縁辺: 正の極大線＝前線解析位置)'),
            Patch(facecolor='#1976d2', edgecolor='#0d47a1', alpha=0.8, label='TFP < 0 (寒気側縁辺: 負の極大線＝傾度強まり域)'),
            Line2D([0], [0], color='black', lw=1.3, label='海面更正気圧 MSLP (2hPa間隔, 4hPa毎太線)'),
            Line2D([0], [0], color='black', marker='|', linestyle='None', markersize=10, label=f'{target_level}hPa 風速矢羽根 (kt)')
        ]
        leg = ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, -0.04),
                        borderaxespad=0.0, borderpad=0.4,
                        fontsize=8.5, framealpha=0.95, facecolor='white', edgecolor='#999999')

        # 客観前線解析・TFP条件の説明テキスト (AnchoredText: 地図枠外の左下に配置し凡例と上端の高さを完全一致)
        diag_text = (
            "【Thermal Front Parameter (TFP)】\n"
            "・TFP = -∇|∇θe|·(∇θe/|∇θe|) [K/(100km)²]\n"
            "・正領域 (暖色・連続濃淡): 暖気側縁辺 (正の極大線＝前線軸)\n"
            "・負領域 (寒色・連続濃淡): 寒気側縁辺 (負の極大線＝寒気縁)\n"
            "・TFP=0 (点線): 相当温位傾度|∇θe|の極大軸"
        )
        at = AnchoredText(diag_text, loc='upper left', bbox_to_anchor=(0.0, -0.04),
                          bbox_transform=ax.transAxes,
                          pad=0.4, borderpad=0.0,
                          prop=dict(size=8.5, family='MS Gothic'))
        at.patch.set_boxstyle('square,pad=0')
        at.patch.set_facecolor('white')
        at.patch.set_alpha(0.95)
        at.patch.set_edgecolor('#999999')
        ax.add_artist(at)

        # フッター出典 (最下部中央に配置)
        ax.text(0.5, -0.17, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                ha='center', va='top', transform=ax.transAxes, fontsize=8.5, color='gray')
        
        # 緯度・経度線のグリッド
        gl = ax.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False, linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': 9}
        gl.ylabel_style = {'size': 9}

        # フレームを一時保存
        frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
        plt.savefig(frame_path, bbox_inches='tight', dpi=200)
        frame_files.append(frame_path)
        plt.close(fig)
        print(f"Processed [{i+1:02d}/{num_steps:02d}]: Valid: {valid_time_str} (FH{forecast_hour:02d})")


    # 4. 動画の作成 (OpenCV)
    video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_925hPa_TFP_Fronts_Wind_ChubuKanto_forecast")
    os.makedirs(video_dir, exist_ok=True)
    output_video = os.path.join(video_dir, f"{base_time_str}_MSM925hPa_TFP_Fronts_Wind_ChubuKanto_forecast.mp4")
    fps = 2  # 1秒間に2コマ

    print(f"\n動画を生成中: {output_video}")
    sample_img = cv2.imread(frame_files[0])
    if sample_img is None:
        print("エラー: フレーム画像を読み込めませんでした。")
        sys.exit(1)

    height, width, _ = sample_img.shape
    # OpenCV VideoWriter (H.264またはmp4v)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    for f in frame_files:
        img = cv2.imread(f)
        if img is not None:
            if (img.shape[1], img.shape[0]) != (width, height):
                img = cv2.resize(img, (width, height))
            video.write(img)

    video.release()
    ds.close()
    ds_surf.close()

    # 動画生成完了後、ステップ画像の削除要否を確認
    print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
    delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
    if delete_confirm == 'y':
        time.sleep(1)
        shutil.rmtree(temp_dir, ignore_errors=True)
        print("ステップ画像を削除しました。")
    else:
        print(f"ステップ画像は保持されました: {temp_dir}")

    # ダウンロードしたGRIB2ファイルと付随するインデックスファイルを削除
    for f in target_filenames + surf_filenames:
        if os.path.exists(f):
            os.remove(f)
        for idx_file in glob.glob(f + "*.idx*"):
            try: os.remove(idx_file)
            except: pass

    print(f"完了しました。ファイルを確認してください: {os.path.abspath(output_video)}")

if __name__ == "__main__":
    main()

