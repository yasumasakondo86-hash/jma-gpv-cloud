import os
import sys

# Windows環境下でAnaconda/Minicondaのbase環境のDLLが誤って優先ロードされ、
# numpy/scipy/cv2等で STATUS_PROCEDURE_NOT_FOUND (0xc06d007f) が発生するのを防止
if sys.platform == "win32":
    _env_dir = sys.prefix
    _conda_bin_dirs = [
        os.path.join(_env_dir, "Library", "bin"),
        os.path.join(_env_dir, "Library", "mingw-w64", "bin"),
        os.path.join(_env_dir, "Library", "usr", "bin"),
        os.path.join(_env_dir, "bin"),
        os.path.join(_env_dir, "Scripts"),
    ]
    for _d in reversed(_conda_bin_dirs):
        if os.path.isdir(_d):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(_d)
                except Exception:
                    pass
            _cur = os.environ.get("PATH", "")
            if not _cur.startswith(_d + os.pathsep):
                os.environ["PATH"] = _d + os.pathsep + _cur

import time
import requests
import pathlib
import re
from bs4 import BeautifulSoup
import cv2
import numpy as np
import glob
import datetime
from urllib3.util import Retry
import xarray as xr
from requests.adapters import HTTPAdapter

def patch_cfgrib_multifield_leak():
    """
    cfgribのマルチフィールドGRIB2読み込みにおけるecCodesハンドルリーク
    (Message.from_file内のスキップされた中間フィールドがcodes_releaseされないバグ)
    を解消するモンキーパッチ。
    これを行わないと、MSM等のマルチフィールドファイルを読み進めるにつれて
    Cヒープメモリが数GB〜数十GB肥大化し、MemoryAllocationErrorが発生します。
    """
    try:
        import cfgrib.messages
        import eccodes

        if getattr(cfgrib.messages.Message, "_leak_patched", False):
            return

        def patched_from_file(cls, file, offset=None, **kwargs):
            field_in_message = 0
            if isinstance(offset, tuple):
                offset, field_in_message = offset
            if offset is not None:
                file.seek(offset)
            codes_id = None
            if field_in_message == 0:
                codes_id = eccodes.codes_grib_new_from_file(file)
            else:
                with cfgrib.messages.multi_enabled(file):
                    for _ in range(field_in_message):
                        prev_id = eccodes.codes_grib_new_from_file(file)
                        if prev_id is not None:
                            eccodes.codes_release(prev_id)
                    codes_id = eccodes.codes_grib_new_from_file(file)

            if codes_id is None:
                raise EOFError("End of file: %r" % file)
            return cls(codes_id=codes_id, **kwargs)

        setattr(cfgrib.messages.Message, "from_file", classmethod(patched_from_file))
        setattr(cfgrib.messages.Message, "_leak_patched", True)
    except Exception:
        pass

patch_cfgrib_multifield_leak()

class JMAUtils:
    BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"

    @staticmethod
    def cleanup_idx(path):
        """GRIBインデックスファイルを削除する"""
        # cfgribが作成する一時的なインデックスファイル（.idx.XXXXX）も含めて削除
        for idx in glob.glob(str(path) + "*.idx*"):
            try: os.remove(idx)
            except: pass

    @staticmethod
    def get_msm_surf_filename(pall_name):
        """MSMのL-pallファイル名から対応するLsurfファイル名を取得する。FH表現の違いを吸収する。"""
        surf_name = pall_name.replace("L-pall", "Lsurf")
        if "FH18-33" in surf_name:
            surf_name = surf_name.replace("FH18-33", "FH16-33")
        elif "FH36-39" in surf_name:
            surf_name = surf_name.replace("FH36-39", "FH34-39")
        elif "FH42-51" in surf_name:
            surf_name = surf_name.replace("FH42-51", "FH40-51")
        elif "FH54-78" in surf_name:
            surf_name = surf_name.replace("FH54-78", "FH52-78")
        return surf_name

    @staticmethod
    def get_session(verify_ssl=True):
        """再試行設定付きのリクエストセッションを返す"""
        session = requests.Session()
        # サーバーによる拒否を防ぐため、標準的なブラウザの User-Agent を設定
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })
        retries = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retries)
        session.mount('https://', adapter)
        session.mount('http://', adapter)
        session.verify = verify_ssl
        return session

    @staticmethod
    def get_latest_directory(model_type="MSM", base_url=None, auth=None, verify_ssl=True):
        """RISHの階層構造を辿って最新の年/月/日パスを返す（まずUTC当日・前日を直接確認して高速化）"""
        session = JMAUtils.get_session(verify_ssl=verify_ssl)
        effective_base_url = base_url if base_url else JMAUtils.BASE_URL

        # 高速経路: UTC 当日 → 前日のディレクトリを直接確認し、4階層探索を回避
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        for offset_days in (0, 1):
            dt = now_utc - datetime.timedelta(days=offset_days)
            rel_path = dt.strftime("%Y/%m/%d")
            try:
                res = session.get(f"{effective_base_url}{rel_path}/", timeout=(45, 90), auth=auth)
                if res.status_code == 200 and ('.bin' in res.text or '.tar' in res.text):
                    return rel_path, dt.strftime("%Y%m%d")
            except requests.RequestException:
                pass

        # フォールバック: 従来の 4 階層探索
        def get_last_link(url, pattern):
            res = session.get(url, timeout=(45, 90), auth=auth)
            res.raise_for_status()
            soup = BeautifulSoup(res.text, 'html.parser')
            links = sorted([a.text.strip('/') for a in soup.find_all('a') if re.match(pattern, a.text) and a.text.strip('/') != '..']) # '..'を除外
            return links[-1] if links else None

        y = get_last_link(effective_base_url, r'^\d{4}/$')
        m = get_last_link(f"{effective_base_url}{y}/", r'^\d{2}/$')
        d = get_last_link(f"{effective_base_url}{y}/{m}/", r'^\d{2}/$')

        if not all([y, m, d]):
            raise RuntimeError("Failed to traverse remote directories.")
        return f"{y}/{m}/{d}", f"{y}{m}{d}"

    @staticmethod
    def get_remote_url_info(user_input, model_type="MSM", pattern=None, base_archive_url=None, auth=None, verify_ssl=True):
        """初期時刻に基づき、リモートのパスとファイルリストを特定する共通ロジック"""
        session = JMAUtils.get_session(verify_ssl=verify_ssl)
        effective_base_url = base_archive_url if base_archive_url else JMAUtils.BASE_URL # ここは変更なし

        if not pattern:
            raise ValueError("引数 'pattern' に検索パターン（正規表現）を指定してください。")

        rel_path = None
        init_ts = None
        all_matches = None

        if user_input:
            if len(user_input) == 12:
                dt = datetime.datetime.strptime(user_input, "%Y%m%d%H%M")
                init_ts = dt.strftime("%Y%m%d%H%M00")
            else:
                dt = datetime.datetime.strptime(user_input, "%Y%m%d%H")
                init_ts = dt.strftime("%Y%m%d%H0000")
            rel_path = dt.strftime("%Y/%m/%d")
        else:
            # 高速経路: UTC 当日 → 前日を 1 リクエストで直接確認（5回→1回に削減）
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            for offset_days in (0, 1):
                dt = now_utc - datetime.timedelta(days=offset_days)
                cand_rel_path = dt.strftime("%Y/%m/%d")
                cand_url = f"{effective_base_url}{cand_rel_path}/"
                try:
                    res = session.get(cand_url, timeout=(45, 90), auth=auth)
                    if res.status_code == 200:
                        soup = BeautifulSoup(res.text, 'html.parser')
                        cand_matches = []
                        for a in soup.find_all('a'):
                            m = re.search(pattern, a.text)
                            if m:
                                cand_matches.append(m)
                        if cand_matches:
                            rel_path = cand_rel_path
                            all_matches = cand_matches
                            break
                except requests.RequestException:
                    pass

            if rel_path is None:
                rel_path, _ = JMAUtils.get_latest_directory(model_type=model_type, base_url=effective_base_url, auth=auth, verify_ssl=verify_ssl)

        if all_matches is None:
            url = f"{effective_base_url}{rel_path}/"
            res = session.get(url, timeout=(45, 90), auth=auth)
            res.raise_for_status()
            soup = BeautifulSoup(res.text, 'html.parser')

            all_matches = []
            for a in soup.find_all('a'):
                m = re.search(pattern, a.text)
                if m:
                    all_matches.append(m)

        if init_ts is None:
            # キャプチャグループのいずれかに存在する時刻文字列を取得
            all_ts = sorted([next(g for g in m.groups() if g) for m in all_matches if any(m.groups())])
            if not all_ts:
                raise ValueError(f"No valid timestamp found in directory {rel_path}")
            init_ts = str(all_ts[-1])

        # 12桁と14桁の形式が混在する場合に対応するため、前方一致または完全一致で判定
        target_files = [m.group(0) for m in all_matches if any(g and (g == init_ts or init_ts.startswith(g) or g.startswith(init_ts)) for g in m.groups())]
        return rel_path, init_ts, sorted(target_files, key=lambda f: (JMAUtils.parse_fh_start(f), f))

    @staticmethod
    def parse_fh_start(fname: str) -> int:
        """MSMファイル名などから予報開始時刻 (FHxx-yy の xx) を整数で返す"""
        m = re.search(r"FH(\d+)-(\d+)", str(fname))
        return int(m.group(1)) if m is not None else 9999

    @staticmethod
    def format_valid_time_jst(valid_time_obj) -> str:
        """valid_time (DataArray / datetime64 / Timestamp / datetime / UTC文字列) を 'YYYY-MM-DD HH:MM UTC (MM/DD HH:MM JST)' 形式に整形する"""
        import pandas as pd

        val = valid_time_obj
        if hasattr(val, "values"):
            val = val.values
        if hasattr(val, "item") and getattr(val, "ndim", 0) == 0:
            val = val.item()
        elif isinstance(val, np.ndarray) and val.size == 1:
            val = val.reshape(-1)[0]

        if isinstance(val, str):
            val_clean = val.strip()
            if val_clean.endswith(" UTC"):
                val_clean = val_clean[:-4]
            ts = pd.to_datetime(val_clean)
        else:
            ts = pd.to_datetime(val)

        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)

        jst = ts + pd.Timedelta(hours=9)
        return f"{ts.strftime('%Y-%m-%d %H:%M UTC')} ({jst.strftime('%m/%d %H:%M JST')})"

    @staticmethod
    def label_contours_with_halo(
        ax,
        cs,
        halo_width: float = 1.8,
        halo_color: str = "white",
        halo_alpha: float = 0.9,
        **kwargs,
    ):
        """等値線ラベルを空セグメント安全に描画し、縁取り (halo) を付与する共通関数"""
        if cs is None or not hasattr(cs, "allsegs") or not any(len(segs) > 0 for segs in cs.allsegs):
            return []

        if "levels" in kwargs and kwargs["levels"] is not None:
            req_levels = np.atleast_1d(np.asarray(kwargs["levels"], dtype=float))
            cs_levels = np.asarray(cs.levels, dtype=float)
            valid_levels = [float(lv) for lv in req_levels if np.any(np.isclose(cs_levels, lv, atol=1e-6))]
            if not valid_levels:
                return []
            kwargs["levels"] = valid_levels

        try:
            clbls = ax.clabel(cs, **kwargs)
        except Exception:
            return []

        if clbls:
            import matplotlib.patheffects as pe

            effects = [pe.withStroke(linewidth=halo_width, foreground=halo_color, alpha=halo_alpha), pe.Normal()]
            for txt in clbls:
                txt.set_clip_on(True)
                txt.set_path_effects(effects)
        return clbls if clbls else []

    @staticmethod
    def check_gsm_completeness(target_files, base_time_str, interactive=True):
        """
        GSMのファイルリストが初期時刻に対して完全（全ステップ配信済み）か検証する。
        配信途中で欠落がある場合は警告・配信スケジュール案内を表示し、続行確認を行う。
        """
        if not target_files:
            return target_files

        try:
            base_dt = datetime.datetime.strptime(base_time_str, "%Y%m%d%H%M%S")
        except Exception:
            try:
                base_dt = datetime.datetime.strptime(base_time_str[:10], "%Y%m%d%H")
            except Exception:
                return target_files

        init_hour = base_dt.hour
        # 00UTC / 12UTC は最長264時間(45ファイル), 06UTC / 18UTC は最長132時間(23ファイル)
        if init_hour in [0, 12]:
            expected_count = 45
            max_desc = "264時間 (11日先)"
            schedule_note = "※ 00/12 UTCの後半データ(138h〜264h)は、初期時刻から約7〜8時間後 (00UTCなら17:30 JST/08:30 UTC頃) に配信完了します。"
        else:
            expected_count = 23
            max_desc = "132時間 (5.5日先)"
            schedule_note = "※ 06/18 UTCのデータは、初期時刻から約4〜5時間後に配信完了します。"

        if len(target_files) < expected_count:
            # 最新のファイルから予報時間を抽出
            latest_file = target_files[-1]
            m = re.search(r"FD(\d{2})(\d{2})", latest_file)
            if m:
                d, h = int(m.group(1)), int(m.group(2))
                latest_ft = d * 24 + h
                step_info = f"FD{d:02d}{h:02d} (FT{latest_ft:03d} = {d}日{h}時間先)"
            else:
                step_info = latest_file

            print("\n" + "="*75)
            print(f"[警告] GSM数値予報データが全件揃っていません (配信途中の可能性があります)")
            print(f"  対象初期時刻: {base_dt.strftime('%Y-%m-%d %H:%M UTC')}")
            print(f"  検出ファイル: {len(target_files)} / {expected_count} 件 (本来の最長予報: {max_desc})")
            print(f"  最新の取得可能データ: {step_info}")
            print(f"  {schedule_note}")
            print("="*75)

            if interactive:
                ans = input("\n現在配信済みのデータのみで処理を続行しますか？ (y/n): ").strip().lower()
                if ans != 'y':
                    print("処理を中止しました。データ配信完了後に再度実行してください。")
                    sys.exit(0)
                print("現在配信済みのデータで処理を続行します...\n")

        return target_files

    @staticmethod
    def check_grib2_file(file_path, is_gsm=False):
        """
        既存のGRIB2ファイルをバイナリレベルで簡易検証する。
        (ecCodesの定義ファイルがない環境でもPDT 50008等を通すため)
        """
        file_path = pathlib.Path(file_path)
        # レーダー2.5kmデータは約150KB程度のため閾値を調整
        if not file_path.exists() or file_path.stat().st_size < 10000:
            raise ValueError(f"File '{file_path}' is too small or does not exist.")

        try:
            with open(file_path, "rb") as f:
                content = f.read()
                # ヘッダーとフッター(7777)の存在確認
                if not (content.startswith(b"GRIB") and b"7777" in content[-10:]):
                    raise ValueError(f"File '{file_path}' is not a valid GRIB2 format.")
        finally:
            JMAUtils.cleanup_idx(file_path)

    @staticmethod
    def download_file(url, save_path, min_size=5000, is_gsm=False, check_cfgrib=True, auth=None, verify_ssl=True, max_retries=5, retry_delay=3) -> pathlib.Path:
        """GRIB2ファイルのダウンロードと検証を行う共通関数 (自動リトライ・一時ファイル保護機能付き)"""
        save_path = pathlib.Path(save_path)
        if save_path.exists(): # 既存ファイルがある場合の処理
            if save_path.stat().st_size > min_size:
                if not check_cfgrib:
                    return save_path
                try:
                    with open(save_path, "rb") as f:
                        if f.read(4) == b"GRIB":
                            return save_path
                except Exception:
                    pass
            # 不完全なファイルは削除
            JMAUtils.cleanup_idx(save_path)
            try:
                save_path.unlink(missing_ok=True)
            except Exception:
                pass

        temp_save_path = save_path.with_name(save_path.name + ".tmp")

        for attempt in range(1, max_retries + 1):
            if attempt == 1:
                print(f"Downloading: {url}")
            else:
                print(f"Downloading (再試行 {attempt}/{max_retries}): {url}")

            # 既存の不完全な一時ファイルがあれば削除
            if temp_save_path.exists():
                try:
                    temp_save_path.unlink()
                except Exception:
                    pass

            session = JMAUtils.get_session(verify_ssl=verify_ssl)
            try:
                # 接続・TLSハンドシェイクタイムアウト 45秒, 読み込みタイムアウト 90秒
                with session.get(url, stream=True, timeout=(45, 90), auth=auth) as r:
                    r.raise_for_status()
                    # 期待されるファイルサイズを取得
                    expected_size = int(r.headers.get('content-length', 0))
                    with open(temp_save_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=512 * 1024):
                            if chunk:
                                f.write(chunk)
                    
                    # ネットワーク切断による不完全なダウンロードをチェック
                    actual_size = temp_save_path.stat().st_size
                    if expected_size > 0 and actual_size < expected_size:
                        raise ValueError(f"Download incomplete: {actual_size}/{expected_size} bytes received.")

                if check_cfgrib: # Perform check only if requested
                    JMAUtils.check_grib2_file(temp_save_path, is_gsm=is_gsm)

                # 検証にパスしたら一時ファイルを正式ファイル名に置換
                if save_path.exists():
                    try:
                        save_path.unlink()
                    except Exception:
                        pass
                temp_save_path.replace(save_path)
                return save_path

            except Exception as e:
                # 一時ファイルを削除
                if temp_save_path.exists():
                    try:
                        temp_save_path.unlink()
                    except Exception:
                        pass
                if save_path.exists():
                    try:
                        save_path.unlink()
                    except Exception:
                        pass

                print(f"[警告] ダウンロード中にエラーが発生しました ({e})")
                if attempt < max_retries:
                    wait_time = retry_delay * attempt
                    print(f"       {wait_time}秒後に再試行します (試行 {attempt + 1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"[エラー] {max_retries}回試行しましたがダウンロードに失敗しました: {url}")
                    raise e
        raise RuntimeError(f"Failed to download: {url}")

    @staticmethod
    def setup_japanese_font():
        """
        OS横断で最適な日本語フォントを設定する（Windows: MS Gothic 優先 / Linux・Colab: Noto Sans CJK JP・IPAGothic 等）。
        インストール済みのフォントのみをリストに設定することで findfont 警告を抑止しつつ、
        DejaVu Sans を末尾に含めて上付き文字や記号のグリフフォールバックを有効化する。
        """
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        # Linux / Google Colab で apt-get 直後でもフォントキャッシュ再構築なしに認識させる
        if sys.platform != "win32":
            extra_font_dirs = [
                "/usr/share/fonts/opentype/noto",
                "/usr/share/fonts/truetype/noto",
                "/usr/share/fonts/opentype/ipafont-gothic",
                "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
                "/usr/share/fonts/truetype/takao-gothic",
            ]
            for fdir in extra_font_dirs:
                if os.path.isfile(fdir):
                    try:
                        font_manager.fontManager.addfont(fdir)
                    except Exception:
                        pass
                elif os.path.isdir(fdir):
                    for root, _dirs, files in os.walk(fdir):
                        for fn in files:
                            if fn.lower().endswith((".ttf", ".otf", ".ttc")):
                                try:
                                    font_manager.fontManager.addfont(os.path.join(root, fn))
                                except Exception:
                                    pass

        available = {f.name for f in font_manager.fontManager.ttflist}
        candidates = [
            "MS Gothic",
            "Noto Sans CJK JP",
            "Noto Sans JP",
            "IPAGothic",
            "IPAexGothic",
            "IPAPGothic",
            "TakaoGothic",
            "VL Gothic",
            "Hiragino Sans",
            "Hiragino Kaku Gothic ProN",
            "Yu Gothic",
            "Meiryo",
            "DejaVu Sans",
        ]
        selected = [name for name in candidates if name in available]
        if not selected:
            selected = ["sans-serif"]

        plt.rcParams["font.family"] = selected
        matplotlib.rcParams["font.family"] = selected
        return selected

    @staticmethod
    def make_video(png_paths, output_path, fps=3, max_width=1920):
        """PNGリストからMP4動画を作成する共通関数（ブラウザ再生対応 H.264 / Linux・Colab 対応）"""
        import shutil
        import subprocess

        valid_pngs = [str(p) for p in png_paths if os.path.exists(p)]
        if not valid_pngs:
            return

        sample_img = cv2.imread(valid_pngs[0])
        if sample_img is None:
            print("最初の画像の読み込みに失敗しました。")
            return
            
        height, width, _ = sample_img.shape
        
        # 画像サイズが大きすぎる場合は縮小
        if width > max_width:
            scale = max_width / width
            width = max_width
            height = int(height * scale)
            
        # H.264エンコーダの制限対策（縦横サイズを偶数にする）
        if height % 2 != 0:
            height -= 1
        if width % 2 != 0:
            width -= 1

        output_str = str(output_path)
        encoded_ok = False

        # Linux / Google Colab 環境では PyPI 版 OpenCV に libx264 (avc1) が含まれないため、
        # ffmpeg が利用可能な場合は HTML5 <video> 互換の H.264 (yuv420p + faststart) で優先出力する
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and sys.platform != "win32":
            try:
                cmd = [
                    ffmpeg_bin, "-y",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}",
                    "-r", str(fps),
                    "-i", "-",
                    "-an",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-crf", "20",
                    "-preset", "fast",
                    "-movflags", "+faststart",
                    output_str,
                ]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                assert proc.stdin is not None
                for p in valid_pngs:
                    img = cv2.imread(p)
                    if img is not None:
                        if (img.shape[1], img.shape[0]) != (width, height):
                            img = cv2.resize(img, (width, height))
                        proc.stdin.write(img.tobytes())
                proc.stdin.close()
                proc.wait()
                if proc.returncode == 0 and os.path.exists(output_str) and os.path.getsize(output_str) > 1024:
                    encoded_ok = True
            except Exception as e_ff:
                print(f"  Info: ffmpeg エンコード失敗のため OpenCV にフォールバックします ({e_ff})")

        if not encoded_ok:
            # より高画質な H.264 コーデック (avc1) の使用を試みる（環境により mp4v にフォールバック）
            for codec_tag in ('avc1', 'mp4v'):
                fourcc = cv2.VideoWriter_fourcc(*codec_tag)
                video = cv2.VideoWriter(output_str, fourcc, fps, (width, height), True)
                if not video.isOpened():
                    video.release()
                    continue
                for p in valid_pngs:
                    img = cv2.imread(p)
                    if img is not None:
                        if (img.shape[1], img.shape[0]) != (width, height):
                            img = cv2.resize(img, (width, height))
                        video.write(img)
                video.release()
                if os.path.exists(output_str) and os.path.getsize(output_str) > 1024:
                    encoded_ok = True
                    break

        # Windows 等で avc1 が使えず mp4v にも失敗した場合の最終 ffmpeg フォールバック
        if not encoded_ok and ffmpeg_bin:
            try:
                cmd = [
                    ffmpeg_bin, "-y",
                    "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-preset", "fast", "-movflags", "+faststart",
                    output_str,
                ]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                assert proc.stdin is not None
                for p in valid_pngs:
                    img = cv2.imread(p)
                    if img is not None:
                        if (img.shape[1], img.shape[0]) != (width, height):
                            img = cv2.resize(img, (width, height))
                        proc.stdin.write(img.tobytes())
                proc.stdin.close()
                proc.wait()
            except Exception:
                pass

        print(f"Video saved: {output_path}")

    @staticmethod
    def calculate_relative_vorticity(u, v, lat, lon):
        """
        相対渦度を球面座標系のフラックス形式に基づき高精度に計算する。
        低解像度データでの負渦度強度の消失を防ぐため、u*cos(lat)を微分項に含める
        厳密な形式を採用しています。
        """
        import metpy.constants as mpconst
        from metpy.units import units

        # 精度確保のため float64 で計算
        phi = np.deg2rad(lat.values if hasattr(lat, 'values') else lat).astype(np.float64)
        lam = np.deg2rad(lon.values if hasattr(lon, 'values') else lon).astype(np.float64)
        u_arr = np.nan_to_num(u.to('m/s').magnitude.astype(np.float64))
        v_arr = np.nan_to_num(v.to('m/s').magnitude.astype(np.float64))
        R = mpconst.earth_avg_radius.magnitude

        cos_phi = np.cos(phi)
        ucos = u_arr * cos_phi[:, np.newaxis]
        
        dphi = phi[1] - phi[0]
        dlam = lam[1] - lam[0]

        # dv/dlam (経度微分) - 全球データの周期境界対応
        is_global = lam.size > 2 and np.abs((np.rad2deg(lam[-1]) - np.rad2deg(lam[0])) - (360 - np.abs(np.rad2deg(lam[1]-lam[0])))) < 0.5
        if is_global:
            v_padded = np.pad(v_arr, ((0, 0), (1, 1)), mode='wrap')
            dv_dlam = (v_padded[:, 2:] - v_padded[:, :-2]) / (2 * dlam)
        else:
            dv_dlam = np.gradient(v_arr, axis=1) / dlam

        # d(u*cos)/dphi (緯度微分)
        ducos_dphi = np.gradient(ucos, axis=0) / dphi

        # 渦度 ζ = (1 / (R * cosφ)) * (dv/dλ - d(ucosφ)/dφ)
        vort_val = (dv_dlam - ducos_dphi) / (R * np.maximum(cos_phi[:, np.newaxis], 1e-6))

        # 極点付近のマスク
        vort_val[np.abs(np.rad2deg(phi)) > 88, :] = 0

        return (np.nan_to_num(vort_val) * (1/units.s)).astype(np.float32)