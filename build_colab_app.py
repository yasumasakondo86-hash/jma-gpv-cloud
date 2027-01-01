"""
Google Colab 用 JPCZ クラウド実行フォームアプリ (.ipynb) ビルドツール

01_python 内の以下の最新コードを読み込み、単一ファイルで Google Colab にアップロードして
すぐ実行できる `JPCZ_Cloud_App_Colab.ipynb` を生成・更新します。
  - jma_common_utils.py
  - jpcz_cloud_runner.py
  - *JPCZ*.py (全6種 + 新規追加分も自動同梱)

使い方:
    python build_colab_app.py
"""

from __future__ import annotations

import base64
import glob
import io
import json
import lzma
import os
import pathlib
import sys
import tarfile


def build_embedded_payload_b64(src_dir: pathlib.Path) -> tuple[str, list[str]]:
    """必要スクリプト群を tar.xz (LZMA最高圧縮) + Base64 文字列にパックする。"""
    target_names = ["jma_common_utils.py", "jpcz_cloud_runner.py"]
    jpcz_files = sorted(os.path.basename(p) for p in glob.glob(str(src_dir / "*JPCZ*.py")))
    for fn in jpcz_files:
        if fn not in target_names:
            target_names.append(fn)

    buf = io.BytesIO()
    with lzma.open(buf, mode="wb", preset=9 | lzma.PRESET_EXTREME) as xz_stream:
        with tarfile.open(fileobj=xz_stream, mode="w") as tar:
            for fn in target_names:
                fpath = src_dir / fn
                if not fpath.is_file():
                    raise FileNotFoundError(f"必須ファイルが見つかりません: {fpath}")
                data = fpath.read_bytes()
                info = tarfile.TarInfo(name=fn)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    # 読みやすさのため 100 文字ごとに改行
    wrapped = "\n".join(b64_str[i : i + 100] for i in range(0, len(b64_str), 100))
    return wrapped, target_names


def _lines(text: str) -> list[str]:
    """Jupyter .ipynb cell source 配列形式 (各行末に \\n) に変換する。"""
    raw = text.strip("\n").split("\n")
    return [line + "\n" if idx < len(raw) - 1 else line for idx, line in enumerate(raw)]


def build_notebook_dict(payload_b64: str, bundled_files: list[str]) -> dict:
    file_list_md = "\n".join(f"- `{fn}`" for fn in bundled_files if "JPCZ" in fn)

    md_intro = f"""# ❄️ JMA 数値予報GPV 降雪・JPCZ 2パネル解析 クラウド実行アプリ

気象庁 **MSM (5km/10km)** および **GSM (Rjp 0.1°)** GPV データと京都大学生存圏研究所 (**RISH**) アーカイブを連携し、**JPCZ（日本海寒帯気団収束帯）・降雪強度・雨雪判別（地上湿球温度 $T_w$）・上空寒気** の2パネル解析図およびMP4動画をクラウド（Google Colab）上で生成・閲覧・ダウンロードするアプリです。

### 🚀 使い方（3ステップ）
1. **Step 1 `クラウド環境セットアップ`** の左にある **`[ ▶ ]` 実行ボタン** を押します（初回のみ・約45〜60秒）。
2. **Step 2 `RISHサーバー配信状況の事前チェック`** で、指定日または最新日の配信済み初期時刻（UTC/JST・最大予報時間）を一覧確認できます。
3. **Step 3 `JPCZ解析スクリプト選択・初期時刻設定・クラウド実行フォーム`** で対象スクリプト（単一・複数可）、初期時刻、予報時間上限、FPSを選択して **`[ ▶ ]`** を押すと、クラウド上で描画が実行され、完了後に **MP4動画プレビュー・コマ送り画像ビューア・一括ダウンロードボタン** が自動表示されます。

<details>
<summary>📦 同梱されている解析スクリプト一覧（単体ファイルで即実行可能）</summary>

{file_list_md}
</details>
"""

    cell1_setup = f'''#@title 1️⃣ クラウド環境セットアップ（初回のみ実行） {{ display-mode: "form" }}
#@markdown Google Colab 上に GRIB2 解析環境（`ecCodes` / `cfgrib` / `Cartopy` / `MetPy` / 日本語フォント / `ffmpeg`）を構築し、`*JPCZ*.py` スクリプト群を展開します。
mount_google_drive = False #@param {{type:"boolean"}}
#@markdown ※ 生成した MP4 / ZIP を Google Drive にも自動保存したい場合はチェックを入れてください。
drive_output_folder = "JMA_JPCZ_Output" #@param {{type:"string"}}
#@markdown ※ Google Drive 上に独自の `01_python` フォルダがあり、そちらの `.py` を優先使用する場合はパスを指定（空欄で同梱版を使用）：
custom_drive_python_dir = "" #@param {{type:"string"}}

import base64
import io
import lzma
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    WORK_ROOT = pathlib.Path("/content/JMA_JPCZ_Workspace")
    SCRIPT_DIR = WORK_ROOT / "01_python"
    os.makedirs(SCRIPT_DIR, exist_ok=True)
    os.makedirs(WORK_ROOT / "02_jpeg", exist_ok=True)
    os.makedirs(WORK_ROOT / "03_MP4", exist_ok=True)
else:
    # ローカル Jupyter / VS Code 実行時はカレントディレクトリを使用
    SCRIPT_DIR = pathlib.Path.cwd().resolve()
    WORK_ROOT = SCRIPT_DIR.parent

DRIVE_EXPORT_DIR = None
if IN_COLAB and mount_google_drive:
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive", force_remount=False)
    if drive_output_folder.strip():
        DRIVE_EXPORT_DIR = f"/content/drive/MyDrive/{{drive_output_folder.strip().strip('/')}}"
        os.makedirs(DRIVE_EXPORT_DIR, exist_ok=True)
        print(f"📁 Google Drive 自動保存先: {{DRIVE_EXPORT_DIR}}")

if IN_COLAB:
    print("🔧 [1/3] システムライブラリ (ecCodes / GEOS / PROJ / 日本語フォント / ffmpeg) を確認・インストール中...")
    if shutil.which("grib_ls") is None or not os.path.isdir("/usr/share/fonts/opentype/ipafont-gothic"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(
            [
                "apt-get", "install", "-y", "-qq",
                "libeccodes-dev", "libeccodes-tools",
                "libgeos-dev", "libproj-dev", "proj-data", "proj-bin",
                "fonts-noto-cjk", "fonts-ipafont-gothic", "ffmpeg",
            ],
            check=True,
        )

    print("📦 [2/3] Python 気象解析パッケージ (cfgrib / metpy / cartopy / jma_grib2) を確認・インストール中...")
    try:
        import cfgrib  # noqa: F401
        import cartopy  # noqa: F401
        import metpy  # noqa: F401
        import jma_grib2  # noqa: F401
    except ImportError:
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "cfgrib", "eccodes", "metpy", "cartopy", "xarray",
                "cmocean", "jma_grib2", "beautifulsoup4", "requests", "urllib3",
            ],
            check=True,
        )

# 同梱スクリプトアーカイブの展開（未配置時または Colab 環境）
_EMBEDDED_TAR_XZ_B64 = """
{payload_b64}
""".strip()

print("📂 [3/3] JPCZ 解析スクリプト群を準備中...")
if IN_COLAB:
    raw_bytes = base64.b64decode(_EMBEDDED_TAR_XZ_B64)
    with lzma.open(io.BytesIO(raw_bytes), mode="rb") as xz_f:
        with tarfile.open(fileobj=xz_f, mode="r") as tar:
            try:
                tar.extractall(path=SCRIPT_DIR, filter="data")
            except TypeError:
                tar.extractall(path=SCRIPT_DIR)

    # Google Drive 上のカスタム 01_python 指定があれば上書き同期
    if custom_drive_python_dir.strip() and os.path.isdir(custom_drive_python_dir.strip()):
        src_custom = pathlib.Path(custom_drive_python_dir.strip())
        copied = 0
        for py_f in src_custom.glob("*.py"):
            shutil.copy2(py_f, SCRIPT_DIR / py_f.name)
            copied += 1
        print(f"🔄 Google Drive から {{copied}} 個の .py ファイルを同期しました: {{src_custom}}")

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from jma_common_utils import JMAUtils
import jpcz_cloud_runner

selected_fonts = JMAUtils.setup_japanese_font()

# Cartopy 10m 海岸線・県境データを初回のみ事前キャッシュ（描画中の警告抑止）
try:
    import cartopy.feature as cfeature
    for feat in (
        cfeature.LAND.with_scale("10m"),
        cfeature.COASTLINE.with_scale("10m"),
        cfeature.BORDERS.with_scale("10m"),
        cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m"),
    ):
        _ = list(feat.geometries())[:1]
except Exception:
    pass

scripts_found = jpcz_cloud_runner.discover_jpcz_scripts(SCRIPT_DIR)
print("✅ セットアップ完了！")
print(f"   作業ディレクトリ : {{SCRIPT_DIR}}")
print(f"   日本語フォント   : {{selected_fonts[0]}}")
print(f"   検出スクリプト数 : {{len(scripts_found)}} 種 ({{', '.join(s.filename for s in scripts_found)}})")
'''

    cell2_rish = '''#@title 2️⃣ RISHサーバー配信状況の事前チェック（配信済み初期時刻一覧の表示） { display-mode: "form" }
#@markdown 京都大学 RISH アーカイブを事前チェックし、選択した日付（または最新日）で配信済みの初期時刻一覧・ファイル数・最大予報時間を表示します。
check_mode = "最新配信日を自動検出" #@param ["最新配信日を自動検出", "指定した日付をチェック"]
check_date = "2026-12-30" #@param {type:"date"}

from IPython.display import HTML, display
import jpcz_cloud_runner

target_q = None if check_mode == "最新配信日を自動検出" else check_date
summary = jpcz_cloud_runner.check_rish_availability(target_q)
display(HTML(jpcz_cloud_runner.render_rish_summary_html(summary)))
'''

    cell3_run = '''#@title 3️⃣ JPCZ解析スクリプト選択・初期時刻設定・クラウド実行フォーム { display-mode: "form" }
#@markdown ### 📌 1. 実行する `*JPCZ*.py` スクリプトを選択（単一または複数チェック可）
MSM_全国 = True #@param {type:"boolean"}
MSM_近畿中部 = False #@param {type:"boolean"}
MSM_中部関東 = False #@param {type:"boolean"}
MSM_中国四国 = False #@param {type:"boolean"}
GSM_全国 = False #@param {type:"boolean"}
GSM_近畿中部 = False #@param {type:"boolean"}

#@markdown ---
#@markdown ### 🕒 2. 初期時刻の指定（最新自動取得 または カレンダー＋UTC時刻選択）
init_time_mode = "最新データを自動取得" #@param ["最新データを自動取得", "カレンダー＋UTC時刻を指定"]
init_date = "2026-12-30" #@param {type:"date"}
init_utc_hour = "00 UTC (09:00 JST) [MSM・GSM両対応]" #@param ["00 UTC (09:00 JST) [MSM・GSM両対応]", "03 UTC (12:00 JST) [MSMのみ]", "06 UTC (15:00 JST) [MSM・GSM両対応]", "09 UTC (18:00 JST) [MSMのみ]", "12 UTC (21:00 JST) [MSM・GSM両対応]", "15 UTC (翌日00:00 JST) [MSMのみ]", "18 UTC (翌日03:00 JST) [MSM・GSM両対応]", "21 UTC (翌日06:00 JST) [MSMのみ]"]
#@markdown ※ 任意：Step 2 の `指定コード`（10桁 `YYYYMMDDHH`）を直接入力した場合はこちらが最優先されます（空欄で上の設定を使用）：
manual_init_code = "" #@param {type:"string"}

#@markdown ---
#@markdown ### ⚡ 3. 予報時間の上限（高速実行オプション）と動画 FPS
max_forecast_hours = "全期間（制限なし）" #@param ["全期間（制限なし）", "15時間先まで (FT15・最速テスト)", "24時間先まで (FT24・1日)", "33時間先まで (FT33)", "39時間先まで (FT39)", "48時間先まで (FT48・2日)", "78時間先まで (FT78・MSM最長)", "132時間先まで (FT132・GSM 5.5日)", "264時間先まで (FT264・GSM 11日)"]
video_fps = 3 #@param {type:"slider", min:1, max:10, step:1}

import importlib
import jpcz_cloud_runner

importlib.reload(jpcz_cloud_runner)

selected_scripts = []
if MSM_全国:
    selected_scripts.append("MSM_Snowfall_JPCZ_forecast.py")
if MSM_近畿中部:
    selected_scripts.append("MSM_Snowfall_JPCZ_KinkiChubu_forecast.py")
if MSM_中部関東:
    selected_scripts.append("MSM_Snowfall_JPCZ_ChubuKanto_forecast.py")
if MSM_中国四国:
    selected_scripts.append("MSM_Snowfall_JPCZ_ChugokuShikoku_forecast.py")
if GSM_全国:
    selected_scripts.append("GSM_Snowfall_JPCZ_forecast.py")
if GSM_近畿中部:
    selected_scripts.append("GSM_Snowfall_JPCZ_KinkiChubu_forecast.py")

init_arg = jpcz_cloud_runner.resolve_init_time_arg(
    init_mode=init_time_mode,
    init_date=init_date,
    init_utc_hour=init_utc_hour,
    manual_init_code=manual_init_code,
)
max_hours_int = jpcz_cloud_runner.parse_max_hours_option(max_forecast_hours)

_results, _bundle_zip = jpcz_cloud_runner.run_batch_with_ui(
    selected_filenames=selected_scripts,
    script_dir=SCRIPT_DIR,
    init_arg=init_arg,
    max_hours=max_hours_int,
    fps=int(video_fps),
    drive_export_dir=globals().get("DRIVE_EXPORT_DIR"),
)
'''

    cell4_download = '''#@title 4️⃣ 一括ダウンロードフォーム（ブラウザから直接ダウンロードする場合） { display-mode: "form" }
#@markdown Step 3 のビューア上のボタンからもダウンロードできますが、ブラウザのポップアップ制限等でボタンが反応しない場合はこのセルを実行してください。
download_target = "MP4動画ファイル" #@param ["MP4動画ファイル", "全フレームPNG画像 (ZIP)", "全スクリプトまとめZIP (MP4 + PNG)"]

import jpcz_cloud_runner

last_results = [r for r in jpcz_cloud_runner.LAST_RUN_STATE.get("results", []) if getattr(r, "success", False)]
last_bundle = jpcz_cloud_runner.LAST_RUN_STATE.get("bundle_zip")

if not last_results:
    print("⚠️ まだ実行結果がありません。先に Step 3 を実行してください。")
elif download_target == "全スクリプトまとめZIP (MP4 + PNG)":
    if last_bundle:
        jpcz_cloud_runner.trigger_browser_download(str(last_bundle))
    else:
        # 単一スクリプト実行時は MP4 と PNG ZIP を両方ダウンロード
        for r in last_results:
            if r.mp4_path:
                jpcz_cloud_runner.trigger_browser_download(r.mp4_path)
            if r.zip_path:
                jpcz_cloud_runner.trigger_browser_download(r.zip_path)
elif download_target == "MP4動画ファイル":
    for r in last_results:
        if r.mp4_path:
            jpcz_cloud_runner.trigger_browser_download(r.mp4_path)
else:
    for r in last_results:
        if r.zip_path:
            jpcz_cloud_runner.trigger_browser_download(r.zip_path)
'''

    cell5_gui = '''#@title 🎛️ 【オプション】ワン画面インタラクティブGUIダッシュボードを起動 { display-mode: "form" }
#@markdown Colab フォームの代わりに、1つの画面内で「RISHチェック → 配信済み初期時刻の自動ドロップダウン選択 → スクリプト選択 → 実行 → ビューア」を操作したい場合はこちらを実行してください（Step 1 実行後に利用可能）。

import importlib
import jpcz_cloud_runner

importlib.reload(jpcz_cloud_runner)
jpcz_cloud_runner.launch_interactive_dashboard(
    script_dir=SCRIPT_DIR,
    drive_export_dir=globals().get("DRIVE_EXPORT_DIR"),
)
'''

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "name": "JPCZ_Cloud_App_Colab.ipynb",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"id": "intro_markdown"},
                "source": _lines(md_intro),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "step1_env_setup", "cellView": "form"},
                "outputs": [],
                "source": _lines(cell1_setup),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "step2_rish_check", "cellView": "form"},
                "outputs": [],
                "source": _lines(cell2_rish),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "step3_run_form", "cellView": "form"},
                "outputs": [],
                "source": _lines(cell3_run),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "step4_direct_dl", "cellView": "form"},
                "outputs": [],
                "source": _lines(cell4_download),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "step5_gui_dashboard", "cellView": "form"},
                "outputs": [],
                "source": _lines(cell5_gui),
            },
        ],
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    src_dir = pathlib.Path(__file__).resolve().parent
    payload_b64, bundled = build_embedded_payload_b64(src_dir)
    nb_dict = build_notebook_dict(payload_b64, bundled)

    out_ipynb = src_dir / "JPCZ_Cloud_App_Colab.ipynb"
    out_ipynb.write_text(json.dumps(nb_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    size_kb = out_ipynb.stat().st_size / 1024
    print(f"[OK] Google Colab アプリを生成しました: {out_ipynb}")
    print(f"     ノートブックサイズ: {size_kb:.1f} KB (同梱ファイル {len(bundled)} 個)")
    for fn in bundled:
        print(f"     - {fn}")


if __name__ == "__main__":
    main()
