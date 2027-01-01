import os
import sys
import time
import glob
import gc # For garbage collection
import argparse
import subprocess

try:
    import re
    import datetime
    import shutil
    import cv2
    from bs4 import BeautifulSoup
    import requests
    import xarray as xr
    import numpy as np
    import cmocean
    import matplotlib.pyplot as plt
    # 日本語フォントの設定（Windows標準のMS Gothicを指定）
    plt.rcParams['font.family'] = 'MS Gothic'

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import metpy
    from metpy.calc import specific_humidity_from_dewpoint, dewpoint_from_relative_humidity
    from metpy.units import units
    import metpy.constants as mpconst # For earth_gravity
    from jma_common_utils import JMAUtils

    # デバッグ情報：実際に使用されているMetPyのバージョンとパスを表示
    # print(f"DEBUG: MetPy version: {metpy.__version__}")
    # print(f"DEBUG: MetPy path: {metpy.__file__}")

    # vertically_integrate_pressure: MetPyに存在する場合はそれを使用し、なければ台形積分で算出
    if hasattr(metpy.calc, 'vertically_integrate_pressure'):
        vertically_integrate_pressure = getattr(metpy.calc, 'vertically_integrate_pressure')
    else:
        def vertically_integrate_pressure(data, pressure):
            """気圧面鉛直積分関数（台形積分: -integral(data dp)）"""
            # data: (level, lat, lon), pressure: (level,)
            # NumPy 2.0で削除された np.trapz の代わりに np.trapezoid を使用
            if hasattr(np, 'trapezoid'):
                res = np.trapezoid(data.magnitude, pressure.magnitude, axis=0)
            else:
                res = np.trapz(data.magnitude, pressure.magnitude, axis=0)
            return -res * (data.units * pressure.units)

    def run_worker(fname, step_idx, temp_dir, global_idx, base_time_str):
        """子プロセスとして実行される処理：1つの時間ステップのみを担当"""
        idx_path = f"{fname}.{step_idx}.idx"
        try:
            var_datasets = []
            for vn in ['t', 'u', 'v', 'r']:
                ds_v = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={
                    'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'shortName': vn},
                    'indexpath': idx_path
                })
                if len(ds_v.data_vars) > 0:
                    var_datasets.append(ds_v)
            
            if not var_datasets: return False
            
            ds_file = xr.merge(var_datasets, compat='override')
            data_step = ds_file.isel(step=step_idx).sortby("latitude").sortby("isobaricInhPa", ascending=False).load()
            data_step = data_step.dropna(dim='isobaricInhPa', subset=['r'])
            
            forecast_hour = int(data_step.step.values / np.timedelta64(1, 'h'))
            temp = data_step['t'].metpy.unit_array
            rh = data_step['r'].metpy.unit_array
            u = data_step['u'].metpy.unit_array
            v = data_step['v'].metpy.unit_array
            lat, lon = data_step['latitude'], data_step['longitude']
            pressure_levels = data_step['isobaricInhPa'].metpy.unit_array

            dewpoint = dewpoint_from_relative_humidity(temp, rh)
            q = specific_humidity_from_dewpoint(pressure_levels[:, None, None], dewpoint)
            qvf_u_3d, qvf_v_3d = q * u, q * v

            pressure_levels_pa = pressure_levels.to('Pa')
            viwvf_u = vertically_integrate_pressure(qvf_u_3d, pressure_levels_pa) / mpconst.earth_gravity
            viwvf_v = vertically_integrate_pressure(qvf_v_3d, pressure_levels_pa) / mpconst.earth_gravity
            viwvf_u, viwvf_v = viwvf_u.to('kg / (m * s)'), viwvf_v.to('kg / (m * s)')
            viwvf_mag = np.sqrt(viwvf_u**2 + viwvf_v**2)

            fig = plt.figure(figsize=(12, 10))
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.set_extent([120, 150, 20, 50], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8); ax.add_feature(cfeature.BORDERS, linestyle=':')
            ax.add_feature(cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces_lines', scale='10m', facecolor='none'), linewidth=0.5, edgecolor='gray')

            levels = np.arange(0, 1001, 50)
            cf = ax.contourf(lon, lat, viwvf_mag.magnitude, levels=levels, cmap='turbo', extend='both', transform=ccrs.PlateCarree())
            cbar = plt.colorbar(cf, orientation='vertical', pad=0.02, aspect=40)
            cbar.set_label('VIWVF Magnitude (kg/(m*s))')

            skip_vec = 12
            qvr = ax.quiver(lon.values[::skip_vec], lat.values[::skip_vec], 
                            viwvf_u.magnitude[::skip_vec, ::skip_vec], viwvf_v.magnitude[::skip_vec, ::skip_vec],
                            transform=ccrs.PlateCarree(), color='darkslategray', alpha=0.7, scale=3750, width=0.002, headwidth=3)
            ax.quiverkey(qvr, 0.85, 0.02, 500, '500 kg/(m*s)', labelpos='E', coordinates='axes', fontproperties={'size': 10})

            valid_time_str = JMAUtils.format_valid_time_jst(data_step.valid_time)
            plt.title(f"MSM VIWVF\nBase: {base_time_str} / Valid: {valid_time_str} (FH{forecast_hour:02d})", fontsize=14, pad=10)
            ax.text(0.5, -0.02, '※気象庁数値予報GPVデータを京都大学生存圏研究所の生存圏データベースから取得し利用しました。', 
                    ha='center', va='top', transform=ax.transAxes, fontsize=10, color='gray')
            
            plt.savefig(os.path.join(temp_dir, f"frame_{global_idx:03d}.png"), bbox_inches='tight', dpi=300)
            plt.close(fig)
            
            ds_file.close()
            for d in var_datasets: d.close()
            return True
        except Exception as e:
            print(f"Error in worker: {e}"); return False
        finally:
            if os.path.exists(idx_path):
                try: os.remove(idx_path)
                except: pass

except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fname", type=str); parser.add_argument("--step", type=int)
    parser.add_argument("--temp_dir", type=str); parser.add_argument("--g_idx", type=int)
    parser.add_argument("--base_time", type=str)
    args = parser.parse_args()

    if args.worker:
        success = run_worker(args.fname, args.step, args.temp_dir, args.g_idx, args.base_time)
        sys.exit(0 if success else 1)

    BASE_ARCHIVE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
    FILENAME_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"

    print("MSM 鉛直積算水蒸気フラックス 解析 初期時刻 (UTC)")
    user_input = input(">> ").strip()

    try:
        rel_path, base_time_str, target_files = JMAUtils.get_remote_url_info(user_input, model_type="MSM", pattern=FILENAME_PATTERN, verify_ssl=False)
        base_time_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        formatted_base_time = base_time_dt.strftime('%Y-%m-%d %H:%M UTC')

        script_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(os.path.dirname(script_dir), "02_jpeg", "MSM_VIWVF_forecast")
        if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
        os.makedirs(temp_dir, exist_ok=True)

        global_step_idx = 0
        for fname in target_files:
            url = f"{BASE_ARCHIVE_URL}{rel_path}/{fname}"
            save_path = JMAUtils.download_file(url, fname, verify_ssl=False)
            
            # ステップ数を特定
            try:
                with xr.open_dataset(save_path, engine="cfgrib", backend_kwargs={'filter_by_keys': {'typeOfLevel': 'isobaricInhPa', 'shortName': 't'}}) as ds:
                    num_steps = len(ds.step)
            except: num_steps = 1

            for s in range(num_steps):
                cmd = [sys.executable, __file__, "--worker", "--fname", str(save_path), "--step", str(s), "--temp_dir", temp_dir, "--g_idx", str(global_step_idx), "--base_time", formatted_base_time]
                subprocess.run(cmd, check=True)
                global_step_idx += 1
            
            # ファイル削除
            if os.path.exists(save_path):
                time.sleep(1); JMAUtils.cleanup_idx(save_path)
                try: os.remove(save_path)
                except: pass

        video_dir = os.path.join(os.path.dirname(script_dir), "03_MP4", "MSM_VIWVF_forecast")
        os.makedirs(video_dir, exist_ok=True)
        output_video = os.path.join(video_dir, f"{base_time_str}_MSM_VIWVF_forecast.mp4")
        png_list = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
        if png_list:
            JMAUtils.make_video(png_list, output_video, fps=3)

            # 動画生成完了後、ステップ画像を削除要否を確認
            print(f"\n動画の生成が完了しました: {os.path.abspath(output_video)}")
            delete_confirm = input(f"ステップ画像 ({temp_dir}) を削除しますか？ (y/n): ").strip().lower()
            if delete_confirm == 'y':
                time.sleep(1)
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("ステップ画像を削除しました。")
            else:
                print(f"ステップ画像は保持されました: {temp_dir}")

    except Exception as e: print(f"Error: {e}")

if __name__ == "__main__":
    main()