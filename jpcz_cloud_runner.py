"""
JPCZ 降雪・寒気解析スクリプト (*JPCZ*.py) クラウド実行バックエンド (Google Colab / Jupyter 対応)

機能:
1. 対象スクリプト (*JPCZ*.py 6種 + 自動検出) のカタログ管理
2. 京都大学生存圏研究所 (RISH) サーバーの配信状況事前チェッカー (日付指定 / 最新日自動検出)
3. サブプロセス実行ランナー (リアルタイム進捗バー・ログ表示・初期時刻/最大予報時間/FPS指定)
4. ブラウザ上でのインライン H.264 MP4 動画プレビュー・ipywidgets コマ送り画像ビューア・一括 ZIP/MP4 ダウンロード
"""

from __future__ import annotations

import base64
import dataclasses
import datetime
import glob
import html
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import zipfile
from typing import Callable

import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from jma_common_utils import JMAUtils

RISH_GPV_BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"
MSM_PALL_PATTERN = r"Z__C_RJTD_(\d{14})_MSM_GPV_Rjp_L-pall_FH(\d{2})-(\d{2})_grib2\.bin$"
GSM_PALL_PATTERN = r"Z__C_RJTD_(\d{14})_GSM_GPV_Rjp_Gll0p1deg_L-pall_FD(\d{4})-(\d{4})_grib2\.bin$"


@dataclasses.dataclass(frozen=True)
class JPCZScriptInfo:
    """実行可能な *JPCZ*.py スクリプトの定義情報"""

    filename: str
    model: str  # "MSM" or "GSM"
    region_label: str
    short_label: str
    description: str
    valid_utc_hours: tuple[int, ...]
    default_max_ft: int


# 標準 6 種の *JPCZ*.py カタログ
KNOWN_JPCZ_SCRIPTS: tuple[JPCZScriptInfo, ...] = (
    JPCZScriptInfo(
        filename="MSM_Snowfall_JPCZ_forecast.py",
        model="MSM",
        region_label="全国",
        short_label="MSM 全国 (5km/10km)",
        description="MSM GPV 925hPa力学(渦度・収束・θe) + 1h降水/地上Tw/850・500hPa寒気 [日本列島全域]",
        valid_utc_hours=(0, 3, 6, 9, 12, 15, 18, 21),
        default_max_ft=78,
    ),
    JPCZScriptInfo(
        filename="MSM_Snowfall_JPCZ_KinkiChubu_forecast.py",
        model="MSM",
        region_label="近畿・中部",
        short_label="MSM 近畿・中部",
        description="MSM GPV JPCZ直撃域クローズアップ [北陸・近畿・東海]",
        valid_utc_hours=(0, 3, 6, 9, 12, 15, 18, 21),
        default_max_ft=78,
    ),
    JPCZScriptInfo(
        filename="MSM_Snowfall_JPCZ_ChubuKanto_forecast.py",
        model="MSM",
        region_label="中部・関東",
        short_label="MSM 中部・関東",
        description="MSM GPV 上越・北陸東部・甲信・関東山沿いクローズアップ",
        valid_utc_hours=(0, 3, 6, 9, 12, 15, 18, 21),
        default_max_ft=78,
    ),
    JPCZScriptInfo(
        filename="MSM_Snowfall_JPCZ_ChugokuShikoku_forecast.py",
        model="MSM",
        region_label="中国・四国",
        short_label="MSM 中国・四国",
        description="MSM GPV 山陰・中国山地・関門・四国クローズアップ",
        valid_utc_hours=(0, 3, 6, 9, 12, 15, 18, 21),
        default_max_ft=78,
    ),
    JPCZScriptInfo(
        filename="GSM_Snowfall_JPCZ_forecast.py",
        model="GSM",
        region_label="全国",
        short_label="GSM 全国 (Rjp 0.1°・長期)",
        description="GSM Rjp 0.1° 925hPa力学 + 降水強度/地上Tw/寒気 [全国・最長11日先(FT264)]",
        valid_utc_hours=(0, 6, 12, 18),
        default_max_ft=264,
    ),
    JPCZScriptInfo(
        filename="GSM_Snowfall_JPCZ_KinkiChubu_forecast.py",
        model="GSM",
        region_label="近畿・中部",
        short_label="GSM 近畿・中部 (Rjp 0.1°・長期)",
        description="GSM Rjp 0.1° 近畿・中部・北陸クローズアップ [最長11日先(FT264)]",
        valid_utc_hours=(0, 6, 12, 18),
        default_max_ft=264,
    ),
)


@dataclasses.dataclass
class FrameMeta:
    """生成された個別フレーム画像のメタデータ"""

    path: str
    index: int
    label: str


@dataclasses.dataclass
class ScriptRunResult:
    """単一スクリプトの実行結果"""

    script_info: JPCZScriptInfo
    base_time_str: str  # YYYYMMDDHHMMSS or YYYYMMDDHH
    success: bool
    return_code: int
    elapsed_sec: float
    mp4_path: str | None
    png_dir: str | None
    frames: list[FrameMeta]
    zip_path: str | None
    drive_mp4_path: str | None = None
    drive_zip_path: str | None = None
    error_message: str = ""
    log_tail: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class CycleStatus:
    """特定初期時刻 (UTC) における RISH 配信状況"""

    utc_hour: int
    init_10digit: str  # YYYYMMDDHH
    jst_label: str  # MM/DD HH:00 JST
    msm_count: int
    msm_expected: int
    msm_max_fh: int | None
    msm_state: str  # "complete", "partial", "none"
    gsm_applicable: bool
    gsm_count: int
    gsm_expected: int
    gsm_max_fh: int | None
    gsm_state: str  # "complete", "partial", "none", "na"


@dataclasses.dataclass
class RishDaySummary:
    """1日分の RISH 配信状況サマリー"""

    date_str: str  # YYYY-MM-DD
    rel_path: str  # YYYY/MM/DD
    directory_url: str
    exists: bool
    cycles: list[CycleStatus]
    latest_msm_init: str | None
    latest_gsm_init: str | None
    error: str = ""


def discover_jpcz_scripts(script_dir: str | os.PathLike[str] | None = None) -> list[JPCZScriptInfo]:
    """
    指定ディレクトリ内の *JPCZ*.py を検出し、カタログ順で返す。
    新規に追加された *JPCZ*.py があれば末尾に自動追加する。
    """
    base_dir = pathlib.Path(script_dir or os.path.dirname(os.path.abspath(__file__)))
    known_map = {item.filename: item for item in KNOWN_JPCZ_SCRIPTS}
    results: list[JPCZScriptInfo] = []

    for item in KNOWN_JPCZ_SCRIPTS:
        if (base_dir / item.filename).is_file():
            results.append(item)

    for p in sorted(base_dir.glob("*JPCZ*.py")):
        if p.name not in known_map and p.name != os.path.basename(__file__):
            is_gsm = p.name.upper().startswith("GSM")
            model = "GSM" if is_gsm else "MSM"
            results.append(
                JPCZScriptInfo(
                    filename=p.name,
                    model=model,
                    region_label="カスタム",
                    short_label=p.stem,
                    description=f"{model} カスタム JPCZ 解析スクリプト ({p.name})",
                    valid_utc_hours=(0, 6, 12, 18) if is_gsm else (0, 3, 6, 9, 12, 15, 18, 21),
                    default_max_ft=264 if is_gsm else 78,
                )
            )
    return results


def _parse_fd_token_hours(tok: str) -> int:
    return int(tok[:2]) * 24 + int(tok[2:4])


def check_rish_availability(target_date: str | None = None) -> RishDaySummary:
    """
    京都大学 RISH サーバーへアクセスし、指定日（未指定時は最新日）の
    MSM / GSM (Rjp 0.1°) 各初期時刻の配信ファイル数・最大予報時間を取得する。
    """
    from bs4 import BeautifulSoup

    session = JMAUtils.get_session(verify_ssl=False)
    cleaned = (target_date or "").strip()

    try:
        if not cleaned or cleaned.lower() in ("latest", "auto", "最新", "最新日を自動検出"):
            rel_path, ymd = JMAUtils.get_latest_directory(
                model_type="MSM", base_url=RISH_GPV_BASE_URL, verify_ssl=False
            )
            dt_day = datetime.datetime.strptime(ymd, "%Y%m%d").date()
        else:
            digits = re.sub(r"\D", "", cleaned)
            if len(digits) < 8:
                raise ValueError(f"日付は YYYY-MM-DD または YYYYMMDD 形式で指定してください: {target_date}")
            dt_day = datetime.datetime.strptime(digits[:8], "%Y%m%d").date()
            rel_path = dt_day.strftime("%Y/%m/%d")
    except Exception as exc:
        today = datetime.datetime.now(datetime.timezone.utc).date()
        return RishDaySummary(
            date_str=today.strftime("%Y-%m-%d"),
            rel_path=today.strftime("%Y/%m/%d"),
            directory_url=f"{RISH_GPV_BASE_URL}{today.strftime('%Y/%m/%d')}/",
            exists=False,
            cycles=[],
            latest_msm_init=None,
            latest_gsm_init=None,
            error=str(exc),
        )

    dir_url = f"{RISH_GPV_BASE_URL}{rel_path}/"
    try:
        res = session.get(dir_url, timeout=15)
        if res.status_code == 404:
            return RishDaySummary(
                date_str=dt_day.strftime("%Y-%m-%d"),
                rel_path=rel_path,
                directory_url=dir_url,
                exists=False,
                cycles=[],
                latest_msm_init=None,
                latest_gsm_init=None,
                error=f"RISHサーバー上に {dt_day.strftime('%Y-%m-%d')} のディレクトリがまだ作成されていません (HTTP 404)。",
            )
        res.raise_for_status()
    except Exception as exc:
        return RishDaySummary(
            date_str=dt_day.strftime("%Y-%m-%d"),
            rel_path=rel_path,
            directory_url=dir_url,
            exists=False,
            cycles=[],
            latest_msm_init=None,
            latest_gsm_init=None,
            error=f"RISHサーバー接続エラー: {exc}",
        )

    soup = BeautifulSoup(res.text, "html.parser")
    msm_by_hour: dict[int, list[tuple[int, int]]] = {h: [] for h in (0, 3, 6, 9, 12, 15, 18, 21)}
    gsm_by_hour: dict[int, list[tuple[int, int]]] = {h: [] for h in (0, 6, 12, 18)}

    for a_tag in soup.find_all("a"):
        fname = a_tag.text.strip()
        m_msm = re.search(MSM_PALL_PATTERN, fname)
        if m_msm:
            ts14, fh_s, fh_e = m_msm.group(1), int(m_msm.group(2)), int(m_msm.group(3))
            hr = int(ts14[8:10])
            if hr in msm_by_hour:
                msm_by_hour[hr].append((fh_s, fh_e))
            continue

        m_gsm = re.search(GSM_PALL_PATTERN, fname)
        if m_gsm:
            ts14, fd_s, fd_e = (
                m_gsm.group(1),
                _parse_fd_token_hours(m_gsm.group(2)),
                _parse_fd_token_hours(m_gsm.group(3)),
            )
            hr = int(ts14[8:10])
            if hr in gsm_by_hour:
                gsm_by_hour[hr].append((fd_s, fd_e))

    cycles: list[CycleStatus] = []
    latest_msm_init: str | None = None
    latest_gsm_init: str | None = None

    for hr in (0, 3, 6, 9, 12, 15, 18, 21):
        dt_utc = datetime.datetime(dt_day.year, dt_day.month, dt_day.day, hr, 0)
        dt_jst = dt_utc + datetime.timedelta(hours=9)
        init_10 = dt_utc.strftime("%Y%m%d%H")
        jst_lbl = dt_jst.strftime("%m/%d %H:%M JST")

        # MSM 判定 (00/12UTC は FT78=5ファイル標準、その他は FT39=3ファイル標準・FT78配信時は5ファイル)
        m_ranges = msm_by_hour.get(hr, [])
        m_cnt = len(m_ranges)
        m_max_fh = max((r[1] for r in m_ranges), default=None)
        m_exp = 5 if (hr in (0, 12) or (m_max_fh is not None and m_max_fh > 39)) else 3
        if m_cnt == 0:
            m_state = "none"
        elif m_cnt >= m_exp:
            m_state = "complete"
            latest_msm_init = init_10
        else:
            m_state = "partial"
            latest_msm_init = init_10

        # GSM 判定 (00/12UTC は 45ファイル=FT264, 06/18UTC は 23ファイル=FT132)
        g_app = hr in (0, 6, 12, 18)
        if g_app:
            g_ranges = gsm_by_hour.get(hr, [])
            g_cnt = len(g_ranges)
            g_max_fh = max((r[1] for r in g_ranges), default=None)
            g_exp = 45 if hr in (0, 12) else 23
            if g_cnt == 0:
                g_state = "none"
            elif g_cnt >= g_exp:
                g_state = "complete"
                latest_gsm_init = init_10
            else:
                g_state = "partial"
                latest_gsm_init = init_10
        else:
            g_cnt = 0
            g_exp = 0
            g_max_fh = None
            g_state = "na"

        cycles.append(
            CycleStatus(
                utc_hour=hr,
                init_10digit=init_10,
                jst_label=jst_lbl,
                msm_count=m_cnt,
                msm_expected=m_exp,
                msm_max_fh=m_max_fh,
                msm_state=m_state,
                gsm_applicable=g_app,
                gsm_count=g_cnt,
                gsm_expected=g_exp,
                gsm_max_fh=g_max_fh,
                gsm_state=g_state,
            )
        )

    return RishDaySummary(
        date_str=dt_day.strftime("%Y-%m-%d"),
        rel_path=rel_path,
        directory_url=dir_url,
        exists=True,
        cycles=cycles,
        latest_msm_init=latest_msm_init,
        latest_gsm_init=latest_gsm_init,
    )


def render_rish_summary_html(summary: RishDaySummary) -> str:
    """RishDaySummary を Colab / Jupyter 上で見やすい HTML テーブルへ変換する。"""
    if not summary.exists:
        return (
            '<div style="padding:12px 16px;border-left:4px solid #d93025;background:#fce8e6;'
            'color:#5f2120;border-radius:6px;font-family:sans-serif;">'
            f"<b>⚠️ 配信データが見つかりません ({html.escape(summary.date_str)})</b><br>"
            f"{html.escape(summary.error)}</div>"
        )

    def _badge(state: str, cnt: int, exp: int, max_fh: int | None) -> str:
        if state == "na":
            return '<span style="color:#888;font-size:12px;">— (MSMのみ)</span>'
        if state == "none":
            return '<span style="color:#999;font-size:12px;">未配信</span>'
        fh_txt = f"FT{max_fh:02d}まで" if max_fh is not None else ""
        if state == "complete":
            return (
                '<span style="background:#e6f4ea;color:#137333;padding:3px 8px;'
                'border-radius:12px;font-weight:bold;font-size:12px;">'
                f"✅ 全件配信済 ({cnt}/{exp}件・{fh_txt})</span>"
            )
        return (
            '<span style="background:#fef7e0;color:#b06000;padding:3px 8px;'
            'border-radius:12px;font-weight:bold;font-size:12px;">'
            f"⏳ 配信途中 ({cnt}/{exp}件・{fh_txt})</span>"
        )

    rows_html: list[str] = []
    for c in summary.cycles:
        msm_b = _badge(c.msm_state, c.msm_count, c.msm_expected, c.msm_max_fh)
        gsm_b = _badge(c.gsm_state, c.gsm_count, c.gsm_expected, c.gsm_max_fh)
        row_bg = "#ffffff" if (c.msm_state != "none" or c.gsm_state not in ("none", "na")) else "#fafafa"
        rows_html.append(
            f'<tr style="background:{row_bg};border-bottom:1px solid #e0e0e0;">'
            f'<td style="padding:7px 10px;font-weight:bold;color:#1a73e8;">{c.utc_hour:02d} UTC</td>'
            f'<td style="padding:7px 10px;color:#333;">{html.escape(c.jst_label)}</td>'
            f'<td style="padding:7px 10px;">{msm_b}</td>'
            f'<td style="padding:7px 10px;">{gsm_b}</td>'
            f'<td style="padding:7px 10px;font-family:monospace;color:#444;">{c.init_10digit}</td>'
            "</tr>"
        )

    latest_info = (
        f"最新MSM: <b>{summary.latest_msm_init or 'なし'}</b> &nbsp;|&nbsp; "
        f"最新GSM: <b>{summary.latest_gsm_init or 'なし'}</b>"
    )
    return f"""
    <div style="font-family:'Hiragino Sans','Noto Sans JP',sans-serif;border:1px solid #dadce0;border-radius:8px;overflow:hidden;margin:6px 0;">
      <div style="background:#f1f3f4;padding:10px 14px;border-bottom:1px solid #dadce0;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div><b>📡 京都大学 RISH 配信状況 ({html.escape(summary.date_str)})</b>
          <a href="{html.escape(summary.directory_url)}" target="_blank" style="margin-left:8px;font-size:12px;color:#1a73e8;">[アーカイブを開く ↗]</a>
        </div>
        <div style="font-size:12.5px;color:#3c4043;">{latest_info}</div>
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:13px;text-align:left;">
        <thead>
          <tr style="background:#f8f9fa;border-bottom:2px solid #dadce0;color:#3c4043;">
            <th style="padding:8px 10px;">初期時刻 (UTC)</th>
            <th style="padding:8px 10px;">日本時間 (JST)</th>
            <th style="padding:8px 10px;">MSM (5km/10km)</th>
            <th style="padding:8px 10px;">GSM (Rjp 0.1°)</th>
            <th style="padding:8px 10px;">指定コード</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
    </div>
    """


def parse_max_hours_option(option_value: str | int | None) -> int | None:
    """フォームの予報時間上限文字列（例: '48時間先まで (FT48)'）を整数時間または None に変換する。"""
    if option_value is None:
        return None
    if isinstance(option_value, int):
        return option_value if option_value > 0 else None
    text = str(option_value).strip()
    if not text or "制限なし" in text or "全期間" in text or text.lower() in ("none", "all"):
        return None
    m = re.search(r"FT(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m_num = re.match(r"^(\d+)", text)
    if m_num:
        val = int(m_num.group(1))
        return val if val > 0 else None
    return None


def resolve_init_time_arg(
    init_mode: str,
    init_date: str | None,
    init_utc_hour: str | int | None,
    manual_init_code: str | None = None,
) -> str:
    """
    フォーム入力からスクリプトへ渡す `--init` 引数文字列 ('' または 'YYYYMMDDHH') を組み立てる。
    '' (空文字列) の場合はスクリプト側で RISH 最新初期時刻を自動取得する。
    """
    if manual_init_code and manual_init_code.strip():
        code = re.sub(r"\D", "", manual_init_code.strip())
        if len(code) in (10, 12, 14):
            return code[:10]
        raise ValueError(f"手入力の初期時刻コードは YYYYMMDDHH (10桁) で指定してください: {manual_init_code}")

    if "自動" in init_mode or init_mode.lower() in ("auto", "latest", ""):
        return ""

    if not init_date:
        raise ValueError("カレンダーで日付を選択してください。")
    digits = re.sub(r"\D", "", str(init_date))
    if len(digits) < 8:
        raise ValueError(f"日付形式が不正です: {init_date}")
    ymd = digits[:8]

    if isinstance(init_utc_hour, int):
        hr = init_utc_hour
    else:
        m_hr = re.match(r"^\s*(\d{1,2})", str(init_utc_hour or "00"))
        hr = int(m_hr.group(1)) if m_hr else 0

    if hr not in (0, 3, 6, 9, 12, 15, 18, 21):
        raise ValueError(f"UTC時刻は 00, 03, 06, 09, 12, 15, 18, 21 のいずれかを指定してください: {hr}")

    return f"{ymd}{hr:02d}"


def create_frames_zip(frames: list[FrameMeta], zip_output_path: str | os.PathLike[str]) -> str | None:
    """生成された PNG フレーム群を一括ダウンロード用 ZIP にまとめる。"""
    valid = [f for f in frames if os.path.isfile(f.path)]
    if not valid:
        return None
    zip_str = str(zip_output_path)
    os.makedirs(os.path.dirname(os.path.abspath(zip_str)), exist_ok=True)
    with zipfile.ZipFile(zip_str, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fr in valid:
            zf.write(fr.path, arcname=os.path.basename(fr.path))
    return zip_str


def create_bundle_zip(results: list[ScriptRunResult], zip_output_path: str | os.PathLike[str]) -> str | None:
    """複数スクリプトの実行結果 (MP4 + フレーム画像) を 1 つの ZIP にまとめる。"""
    zip_str = str(zip_output_path)
    added = 0
    os.makedirs(os.path.dirname(os.path.abspath(zip_str)), exist_ok=True)
    with zipfile.ZipFile(zip_str, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for res in results:
            if not res.success:
                continue
            stem = pathlib.Path(res.script_info.filename).stem
            if res.mp4_path and os.path.isfile(res.mp4_path):
                zf.write(res.mp4_path, arcname=f"{stem}/{os.path.basename(res.mp4_path)}")
                added += 1
            for fr in res.frames:
                if os.path.isfile(fr.path):
                    zf.write(fr.path, arcname=f"{stem}/frames/{os.path.basename(fr.path)}")
                    added += 1
    if added == 0:
        try:
            os.remove(zip_str)
        except OSError:
            pass
        return None
    return zip_str


def run_single_jpcz_script(
    script_info: JPCZScriptInfo,
    script_dir: str | os.PathLike[str],
    init_arg: str = "",
    max_hours: int | None = None,
    fps: int = 3,
    drive_export_dir: str | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> ScriptRunResult:
    """
    指定された *JPCZ*.py をサブプロセスで実行し、進捗をリアルタイム解析して結果オブジェクトを返す。
    """
    t0 = time.time()
    base_dir = pathlib.Path(script_dir).resolve()
    script_path = base_dir / script_info.filename
    script_stem = script_path.stem

    if not script_path.is_file():
        return ScriptRunResult(
            script_info=script_info,
            base_time_str=init_arg or "unknown",
            success=False,
            return_code=-1,
            elapsed_sec=0.0,
            mp4_path=None,
            png_dir=None,
            frames=[],
            zip_path=None,
            error_message=f"スクリプトが見つかりません: {script_path}",
        )

    # GSM 非対応の初期時刻 (03/09/15/21 UTC) チェック
    if init_arg and len(init_arg) >= 10:
        req_hr = int(init_arg[8:10])
        if req_hr not in script_info.valid_utc_hours:
            valid_str = ", ".join(f"{h:02d}" for h in script_info.valid_utc_hours)
            msg = (
                f"{script_info.short_label} は {req_hr:02d} UTC 初期時刻に非対応です "
                f"（対応時刻: {valid_str} UTC）。スキップしました。"
            )
            if on_log:
                on_log(f"⚠️ {msg}")
            return ScriptRunResult(
                script_info=script_info,
                base_time_str=init_arg,
                success=False,
                return_code=-2,
                elapsed_sec=0.0,
                mp4_path=None,
                png_dir=None,
                frames=[],
                zip_path=None,
                error_message=msg,
            )

    cmd = [
        sys.executable,
        "-u",
        str(script_path),
        "--init",
        init_arg,
        "--fps",
        str(fps),
        "--keep-images",
    ]
    if max_hours is not None and max_hours > 0:
        cmd.extend(["--max-hours", str(max_hours)])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    total_steps = 0
    done_steps = 0
    detected_base_time = init_arg
    frame_labels: dict[str, str] = {}
    detected_mp4: str | None = None
    log_lines: list[str] = []

    re_total = re.compile(r"全\s*(\d+)\s*ステップ")
    re_frame = re.compile(r"Generated:\s*(frame_\d+\.png)\s*\((.+)\)")
    re_video = re.compile(r"(?:動画を生成中|Video saved):\s*(.+\.mp4)")
    re_basetime = re.compile(r"Z__C_RJTD_(\d{14})_")

    if on_progress:
        on_progress(0, 1, f"{script_info.short_label}: RISHサーバー確認・GRIB2ダウンロード準備中...")

    proc = subprocess.Popen(
        cmd,
        cwd=str(base_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        bufsize=1,
    )

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        log_lines.append(line)
        if len(log_lines) > 200:
            log_lines.pop(0)
        if on_log:
            on_log(line)

        if not detected_base_time or len(detected_base_time) < 14:
            m_bt = re_basetime.search(line)
            if m_bt:
                detected_base_time = m_bt.group(1)

        m_tot = re_total.search(line)
        if m_tot:
            total_steps = max(int(m_tot.group(1)), 1)
            if on_progress:
                on_progress(done_steps, total_steps, f"{script_info.short_label}: 画像描画を開始 (全 {total_steps} フレーム)")
            continue

        m_fr = re_frame.search(line)
        if m_fr:
            fname_png, meta_txt = m_fr.group(1), m_fr.group(2)
            frame_labels[fname_png] = meta_txt
            done_steps += 1
            eff_tot = max(total_steps, done_steps)
            if on_progress:
                on_progress(done_steps, eff_tot, f"{script_info.short_label}: {fname_png} ({meta_txt})")
            continue

        m_vid = re_video.search(line)
        if m_vid:
            cand = m_vid.group(1).strip()
            if os.path.isabs(cand):
                detected_mp4 = cand
            else:
                detected_mp4 = str((base_dir / cand).resolve())

    ret = proc.wait()
    elapsed = time.time() - t0

    project_root = base_dir.parent
    png_dir_path = project_root / "02_jpeg" / script_stem
    video_dir_path = project_root / "03_MP4" / script_stem

    png_files = sorted(glob.glob(str(png_dir_path / "frame_*.png")))
    frames: list[FrameMeta] = []
    for idx, pf in enumerate(png_files):
        bn = os.path.basename(pf)
        lbl = frame_labels.get(bn, bn)
        frames.append(FrameMeta(path=pf, index=idx, label=f"[{idx + 1}/{len(png_files)}] {lbl}"))

    if not detected_mp4 or not os.path.isfile(detected_mp4):
        mp4_candidates = sorted(glob.glob(str(video_dir_path / "*.mp4")), key=os.path.getmtime)
        if mp4_candidates:
            detected_mp4 = mp4_candidates[-1]
            if not detected_base_time:
                m_vbt = re.match(r"^(\d{10,14})_", os.path.basename(detected_mp4))
                if m_vbt:
                    detected_base_time = m_vbt.group(1)

    eff_bt = detected_base_time or init_arg or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d%H")
    zip_out: str | None = None
    if frames:
        zip_target = video_dir_path / f"{eff_bt}_{script_stem}_frames.zip"
        zip_out = create_frames_zip(frames, zip_target)

    drive_mp4: str | None = None
    drive_zip: str | None = None
    if ret == 0 and drive_export_dir:
        try:
            os.makedirs(drive_export_dir, exist_ok=True)
            if detected_mp4 and os.path.isfile(detected_mp4):
                dst_m = os.path.join(drive_export_dir, os.path.basename(detected_mp4))
                shutil.copy2(detected_mp4, dst_m)
                drive_mp4 = dst_m
            if zip_out and os.path.isfile(zip_out):
                dst_z = os.path.join(drive_export_dir, os.path.basename(zip_out))
                shutil.copy2(zip_out, dst_z)
                drive_zip = dst_z
        except Exception as exc_drv:
            if on_log:
                on_log(f"⚠️ Google Drive へのコピー中に警告: {exc_drv}")

    ok = ret == 0 and (bool(frames) or (detected_mp4 is not None and os.path.isfile(detected_mp4)))
    err_msg = "" if ok else (log_lines[-1] if log_lines else f"終了コード: {ret}")

    if on_progress:
        final_tot = max(total_steps, len(frames), 1)
        status_msg = (
            f"✅ {script_info.short_label} 完了 ({len(frames)}枚, {elapsed:.1f}秒)"
            if ok
            else f"❌ {script_info.short_label} エラー ({err_msg})"
        )
        on_progress(final_tot if ok else done_steps, final_tot, status_msg)

    return ScriptRunResult(
        script_info=script_info,
        base_time_str=eff_bt,
        success=ok,
        return_code=ret,
        elapsed_sec=elapsed,
        mp4_path=detected_mp4 if (detected_mp4 and os.path.isfile(detected_mp4)) else None,
        png_dir=str(png_dir_path) if png_dir_path.is_dir() else None,
        frames=frames,
        zip_path=zip_out,
        drive_mp4_path=drive_mp4,
        drive_zip_path=drive_zip,
        error_message=err_msg,
        log_tail=log_lines[-40:],
    )


def trigger_browser_download(file_path: str) -> bool:
    """Google Colab 環境ではブラウザダウンロードを発火し、ローカル環境では案内を表示する。"""
    if not file_path or not os.path.isfile(file_path):
        print(f"ファイルが見つかりません: {file_path}")
        return False
    try:
        from google.colab import files as colab_files  # type: ignore

        colab_files.download(file_path)
        return True
    except ImportError:
        print(f"ローカル保存先: {os.path.abspath(file_path)}")
        return False


def build_mp4_player_html(mp4_path: str, max_embed_mb: float = 45.0) -> str:
    """MP4 ファイルをブラウザ上でインライン再生する HTML5 <video> タグを生成する。"""
    if not mp4_path or not os.path.isfile(mp4_path):
        return '<div style="color:#888;padding:8px;">MP4動画ファイルが見つかりません。</div>'
    size_mb = os.path.getsize(mp4_path) / (1024 * 1024)
    fname = html.escape(os.path.basename(mp4_path))
    if size_mb > max_embed_mb:
        return (
            '<div style="padding:12px;background:#fff8e1;border:1px solid #ffe082;border-radius:6px;">'
            f"🎬 <b>{fname}</b> ({size_mb:.1f} MB) はサイズが大きいため、"
            "下のダウンロードボタンから端末に保存して再生してください。</div>"
        )
    with open(mp4_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"""
    <div style="margin:6px 0;">
      <div style="font-size:12.5px;color:#444;margin-bottom:4px;">
        🎬 <b>{fname}</b> ({size_mb:.2f} MB) — 再生・一時停止・全画面表示が可能
      </div>
      <video controls loop playsinline style="width:100%;max-width:1180px;border:1px solid #ccc;border-radius:6px;background:#000;">
        <source src="data:video/mp4;base64,{b64}" type="video/mp4">
        お使いのブラウザは video タグをサポートしていません。
      </video>
    </div>
    """


def display_results_viewer(results: list[ScriptRunResult], bundle_zip_path: str | None = None) -> None:
    """
    実行完了後の結果ビューア（スクリプト切替・MP4動画プレビュー・コマ送り画像スライダー・一括ダウンロード）を
    Colab / Jupyter セル出力に描画する。
    """
    from IPython.display import HTML, display
    import ipywidgets as widgets

    ok_results = [r for r in results if r.success]
    failed_results = [r for r in results if not r.success]

    if failed_results:
        err_items = "".join(
            f"<li><b>{html.escape(r.script_info.short_label)}</b>: {html.escape(r.error_message)}</li>"
            for r in failed_results
        )
        display(
            HTML(
                '<div style="padding:10px 14px;margin-bottom:10px;border-left:4px solid #f29900;'
                'background:#fef7e0;border-radius:6px;font-size:13px;">'
                f"<b>⚠️ スキップまたはエラー ({len(failed_results)}件)</b><ul style='margin:4px 0 0 18px;'>{err_items}</ul></div>"
            )
        )

    if not ok_results:
        display(HTML('<div style="padding:12px;color:#c5221f;font-weight:bold;">表示可能な実行結果がありません。</div>'))
        return

    # 上部: 全スクリプト一括 ZIP ダウンロードボタン（複数成功時）
    top_bar_items: list[widgets.Widget] = []
    dl_status = widgets.HTML(value="")

    if bundle_zip_path and os.path.isfile(bundle_zip_path) and len(ok_results) > 1:
        b_size = os.path.getsize(bundle_zip_path) / (1024 * 1024)
        btn_all = widgets.Button(
            description=f"📦 全{len(ok_results)}種の結果をまとめてZIPダウンロード ({b_size:.1f} MB)",
            button_style="success",
            layout=widgets.Layout(width="auto", padding="0 14px"),
        )

        def _on_dl_all(_b):
            dl_status.value = "<span style='color:#137333;'>📦 一括ZIPのダウンロードを開始しました...</span>"
            trigger_browser_download(bundle_zip_path)

        btn_all.on_click(_on_dl_all)
        top_bar_items.append(btn_all)

    # スクリプト選択ドロップダウン
    options = [
        (f"{r.script_info.short_label} | Base: {r.base_time_str[:10]} UTC ({len(r.frames)}枚)", idx)
        for idx, r in enumerate(ok_results)
    ]
    script_dropdown = widgets.Dropdown(
        options=options,
        value=0,
        description="表示対象:",
        style={"description_width": "75px"},
        layout=widgets.Layout(width="480px"),
    )

    btn_dl_mp4 = widgets.Button(
        description="🎬 MP4動画をダウンロード",
        button_style="primary",
        layout=widgets.Layout(width="auto"),
    )
    btn_dl_zip = widgets.Button(
        description="🖼️ 全PNG画像 (ZIP) をダウンロード",
        button_style="info",
        layout=widgets.Layout(width="auto"),
    )

    def _on_mp4_click(_b):
        cur = ok_results[script_dropdown.value]
        if cur.mp4_path and os.path.isfile(cur.mp4_path):
            dl_status.value = f"<span style='color:#1a73e8;'>🎬 {html.escape(os.path.basename(cur.mp4_path))} をダウンロード中...</span>"
            trigger_browser_download(cur.mp4_path)
        else:
            dl_status.value = "<span style='color:#c5221f;'>MP4ファイルが存在しません。</span>"

    def _on_zip_click(_b):
        cur = ok_results[script_dropdown.value]
        if cur.zip_path and os.path.isfile(cur.zip_path):
            dl_status.value = f"<span style='color:#1a7333;'>🖼️ {html.escape(os.path.basename(cur.zip_path))} をダウンロード中...</span>"
            trigger_browser_download(cur.zip_path)
        else:
            dl_status.value = "<span style='color:#c5221f;'>ZIPファイルが存在しません。</span>"

    btn_dl_mp4.on_click(_on_mp4_click)
    btn_dl_zip.on_click(_on_zip_click)

    # タブ構成: [Tab 1: コマ送り画像ビューア] [Tab 2: MP4動画プレーヤー]
    video_html_widget = widgets.HTML(value="")

    frame_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=0,
        step=1,
        description="フレーム:",
        continuous_update=False,
        style={"description_width": "70px"},
        layout=widgets.Layout(width="420px"),
    )
    play_widget = widgets.Play(
        value=0,
        min=0,
        max=0,
        step=1,
        interval=450,
        description="再生",
    )
    widgets.jslink((play_widget, "value"), (frame_slider, "value"))

    btn_prev = widgets.Button(description="◀ 前へ", layout=widgets.Layout(width="75px"))
    btn_next = widgets.Button(description="次へ ▶", layout=widgets.Layout(width="75px"))
    frame_Select = widgets.Dropdown(
        options=[("-", 0)],
        value=0,
        description="予報時刻:",
        style={"description_width": "70px"},
        layout=widgets.Layout(width="460px"),
    )
    frame_caption = widgets.HTML(value="")
    image_widget = widgets.Image(format="png", layout=widgets.Layout(max_width="1180px", width="100%"))

    _syncing = {"busy": False}

    def _load_frame(res: ScriptRunResult, idx: int) -> None:
        if not res.frames:
            image_widget.value = b""
            frame_caption.value = "<i>フレーム画像がありません</i>"
            return
        safe_idx = max(0, min(idx, len(res.frames) - 1))
        fr = res.frames[safe_idx]
        if os.path.isfile(fr.path):
            with open(fr.path, "rb") as f:
                image_widget.value = f.read()
        frame_caption.value = (
            f"<div style='font-size:13px;font-weight:bold;color:#1a73e8;margin:4px 0;'>"
            f"🖼️ {html.escape(fr.label)}</div>"
        )

    def _refresh_script_view(idx: int) -> None:
        _syncing["busy"] = True
        try:
            res = ok_results[idx]
            video_html_widget.value = build_mp4_player_html(res.mp4_path or "")
            max_idx = max(len(res.frames) - 1, 0)
            frame_slider.max = max_idx
            play_widget.max = max_idx
            frame_slider.value = 0
            if res.frames:
                frame_Select.options = [(fr.label, i) for i, fr in enumerate(res.frames)]
                frame_Select.value = 0
            else:
                frame_Select.options = [("画像なし", 0)]
                frame_Select.value = 0

            drive_note = ""
            if res.drive_mp4_path:
                drive_note = f" <span style='color:#137333;font-size:12px;'>(Google Drive保存済: {html.escape(res.drive_mp4_path)})</span>"
            dl_status.value = (
                f"<span style='font-size:12.5px;color:#555;'>実行時間: {res.elapsed_sec:.1f}秒 | "
                f"フレーム数: {len(res.frames)}枚</span>{drive_note}"
            )
            _load_frame(res, 0)
        finally:
            _syncing["busy"] = False

    def _on_script_change(change):
        if change["name"] == "value" and change["new"] is not None:
            _refresh_script_view(int(change["new"]))

    def _on_slider_change(change):
        if _syncing["busy"]:
            return
        if change["name"] == "value" and change["new"] is not None:
            _syncing["busy"] = True
            try:
                val = int(change["new"])
                frame_Select.value = val
                _load_frame(ok_results[script_dropdown.value], val)
            finally:
                _syncing["busy"] = False

    def _on_dropdown_frame_change(change):
        if _syncing["busy"]:
            return
        if change["name"] == "value" and change["new"] is not None:
            _syncing["busy"] = True
            try:
                val = int(change["new"])
                frame_slider.value = val
                _load_frame(ok_results[script_dropdown.value], val)
            finally:
                _syncing["busy"] = False

    def _on_prev(_b):
        if frame_slider.value > 0:
            frame_slider.value -= 1

    def _on_next(_b):
        if frame_slider.value < frame_slider.max:
            frame_slider.value += 1

    script_dropdown.observe(_on_script_change, names="value")
    frame_slider.observe(_on_slider_change, names="value")
    frame_Select.observe(_on_dropdown_frame_change, names="value")
    btn_prev.on_click(_on_prev)
    btn_next.on_click(_on_next)

    controls_row1 = widgets.HBox(
        [play_widget, btn_prev, btn_next, frame_slider],
        layout=widgets.Layout(align_items="center", flex_flow="row wrap", gap="8px"),
    )
    frame_tab = widgets.VBox([controls_row1, frame_Select, frame_caption, image_widget])
    video_tab = widgets.VBox([video_html_widget])

    tabs = widgets.Tab(children=[video_tab, frame_tab])
    tabs.set_title(0, "🎬 MP4 動画プレビュー")
    tabs.set_title(1, "🖼️ コマ送り画像ビューア")

    header_row = widgets.HBox(
        [script_dropdown, btn_dl_mp4, btn_dl_zip] + top_bar_items,
        layout=widgets.Layout(align_items="center", flex_flow="row wrap", gap="8px", margin="0 0 6px 0"),
    )

    _refresh_script_view(0)
    display(widgets.VBox([header_row, dl_status, tabs]))

# 直近の実行結果を保持（別セルからの直接ダウンロード用）
LAST_RUN_STATE: dict[str, object] = {
    "results": [],
    "bundle_zip": None,
}


def run_batch_with_ui(
    selected_filenames: list[str],
    script_dir: str | os.PathLike[str],
    init_arg: str = "",
    max_hours: int | None = None,
    fps: int = 3,
    drive_export_dir: str | None = None,
) -> tuple[list[ScriptRunResult], str | None]:
    """
    選択された複数の *JPCZ*.py を順次実行し、Colab / Jupyter 上にリアルタイム進捗バー・ログと
    完了後の動画プレビュー・コマ送りビューア・ダウンロードボタンを一括描画する。
    """
    from IPython.display import HTML, display
    import ipywidgets as widgets

    base_dir = pathlib.Path(script_dir).resolve()
    catalog = {s.filename: s for s in discover_jpcz_scripts(base_dir)}
    targets = [catalog[fn] for fn in selected_filenames if fn in catalog]

    if not targets:
        display(
            HTML(
                '<div style="padding:12px;background:#fce8e6;color:#c5221f;border-left:4px solid #c5221f;border-radius:6px;">'
                "<b>⚠️ 実行対象のスクリプトが選択されていません。</b> 1つ以上のスクリプトにチェックを入れてください。</div>"
            )
        )
        return [], None

    init_disp = f"{init_arg[:4]}-{init_arg[4:6]}-{init_arg[6:8]} {init_arg[8:10]}:00 UTC" if len(init_arg) >= 10 else "最新自動取得 (RISH)"
    ft_disp = f"FT{max_hours}h まで" if max_hours else "全期間 (制限なし)"

    overall_header = widgets.HTML(
        value=(
            f"<div style='font-family:sans-serif;padding:8px 12px;background:#e8f0fe;border-radius:6px;margin-bottom:6px;'>"
            f"🚀 <b>JPCZ クラウド解析実行中</b> &nbsp;|&nbsp; 対象: <b>{len(targets)} スクリプト</b> "
            f"&nbsp;|&nbsp; 初期時刻: <b>{html.escape(init_disp)}</b> "
            f"&nbsp;|&nbsp; 予報上限: <b>{html.escape(ft_disp)}</b> &nbsp;|&nbsp; FPS: <b>{fps}</b></div>"
        )
    )
    progress_bar = widgets.IntProgress(
        value=0,
        min=0,
        max=100,
        description="進捗:",
        bar_style="info",
        style={"description_width": "55px"},
        layout=widgets.Layout(width="100%", max_width="900px"),
    )
    status_html = widgets.HTML(value="<span style='font-size:13px;color:#333;'>初期化中...</span>")
    log_html = widgets.HTML(
        value="<pre style='margin:0;padding:8px;background:#1e1e1e;color:#d4d4d4;font-size:11.5px;border-radius:6px;max-height:190px;overflow:auto;'>ログ待機中...</pre>"
    )
    log_accordion = widgets.Accordion(children=[log_html])
    log_accordion.set_title(0, "📜 リアルタイム実行ログ (クリックで開閉)")
    log_accordion.selected_index = 0

    display(widgets.VBox([overall_header, progress_bar, status_html, log_accordion]))

    recent_logs: list[str] = []
    results: list[ScriptRunResult] = []

    for s_idx, s_info in enumerate(targets, 1):
        prefix = f"[{s_idx}/{len(targets)}] "

        def _on_prog(done: int, total: int, msg: str, _s_idx=s_idx) -> None:
            script_frac = (done / max(total, 1)) if total > 0 else 0.0
            overall_pct = int(round(((_s_idx - 1 + script_frac) / len(targets)) * 100))
            progress_bar.value = max(0, min(100, overall_pct))
            status_html.value = f"<span style='font-size:13px;font-weight:bold;color:#1a73e8;'>{prefix}{html.escape(msg)}</span>"

        def _on_log(line: str) -> None:
            recent_logs.append(line)
            if len(recent_logs) > 22:
                recent_logs.pop(0)
            escaped = html.escape("\n".join(recent_logs))
            log_html.value = (
                "<pre style='margin:0;padding:8px;background:#1e1e1e;color:#d4d4d4;"
                f"font-size:11.5px;border-radius:6px;max-height:190px;overflow:auto;'>{escaped}</pre>"
            )

        res = run_single_jpcz_script(
            script_info=s_info,
            script_dir=base_dir,
            init_arg=init_arg,
            max_hours=max_hours,
            fps=fps,
            drive_export_dir=drive_export_dir,
            on_progress=_on_prog,
            on_log=_on_log,
        )
        results.append(res)

    ok_cnt = sum(1 for r in results if r.success)
    progress_bar.value = 100
    progress_bar.bar_style = "success" if ok_cnt == len(targets) else ("warning" if ok_cnt > 0 else "danger")
    log_accordion.selected_index = None  # 完了時はログを折りたたんでビューアを見やすくする

    bundle_zip: str | None = None
    if ok_cnt > 1:
        bt_tag = next((r.base_time_str[:10] for r in results if r.success), "batch")
        bundle_target = base_dir.parent / "03_MP4" / f"{bt_tag}_JPCZ_All_{ok_cnt}scripts_Bundle.zip"
        bundle_zip = create_bundle_zip(results, bundle_target)
        if bundle_zip and drive_export_dir:
            try:
                os.makedirs(drive_export_dir, exist_ok=True)
                shutil.copy2(bundle_zip, os.path.join(drive_export_dir, os.path.basename(bundle_zip)))
            except Exception:
                pass

    status_html.value = (
        f"<span style='font-size:13.5px;font-weight:bold;color:#137333;'>"
        f"✅ 全処理完了: 成功 {ok_cnt} / {len(targets)} 件</span>"
    )

    LAST_RUN_STATE["results"] = results
    LAST_RUN_STATE["bundle_zip"] = bundle_zip

    display_results_viewer(results, bundle_zip_path=bundle_zip)
    return results, bundle_zip


def launch_interactive_dashboard(
    script_dir: str | os.PathLike[str],
    drive_export_dir: str | None = None,
) -> None:
    """
    1つの画面で「RISH事前チェック → 初期時刻クリック選択 → *JPCZ*.py 複数選択 → 実行 → プレビュー＆DL」まで
    完結できる Web アプリ風インタラクティブ GUI パネルを Colab / Jupyter 上に起動する。
    """
    from IPython.display import HTML, clear_output, display
    import ipywidgets as widgets

    base_dir = pathlib.Path(script_dir).resolve()
    scripts = discover_jpcz_scripts(base_dir)

    title_banner = widgets.HTML(
        value=(
            "<div style='background:linear-gradient(90deg,#0d47a1,#1976d2);color:white;padding:12px 16px;"
            "border-radius:8px;font-family:sans-serif;margin-bottom:8px;'>"
            "<div style='font-size:16px;font-weight:bold;'>❄️ JMA GPV 降雪・JPCZ 2パネル解析 クラウド実行アプリ</div>"
            "<div style='font-size:12px;opacity:0.92;margin-top:2px;'>"
            "京都大学 RISH アーカイブ連携 | MSM (5km) &amp; GSM (0.1°) | H.264 MP4 &amp; コマ送りビューア</div></div>"
        )
    )

    # 1. RISH 事前チェック UI
    today_utc = datetime.datetime.now(datetime.timezone.utc).date()
    rish_mode = widgets.ToggleButtons(
        options=[("最新配信日を自動検出", "latest"), ("日付を指定", "date")],
        value="latest",
        description="RISH確認:",
        style={"description_width": "75px", "button_width": "155px"},
    )
    rish_date_picker = widgets.DatePicker(
        description="対象日(UTC):",
        value=today_utc,
        disabled=True,
        style={"description_width": "85px"},
    )
    btn_check_rish = widgets.Button(
        description="🔍 RISH配信状況をチェック",
        button_style="info",
        layout=widgets.Layout(width="220px"),
    )
    rish_out = widgets.Output()

    def _on_rish_mode_change(change):
        if change["name"] == "value":
            rish_date_picker.disabled = change["new"] == "latest"

    rish_mode.observe(_on_rish_mode_change, names="value")

    # 2. 初期時刻・オプション UI
    init_select = widgets.Dropdown(
        options=[("🔄 最新データを自動取得 (RISH最新)", "")],
        value="",
        description="初期時刻:",
        style={"description_width": "80px"},
        layout=widgets.Layout(width="460px"),
    )
    manual_date = widgets.DatePicker(
        description="任意日(UTC):",
        value=today_utc,
        style={"description_width": "85px"},
    )
    manual_hour = widgets.Dropdown(
        options=[
            ("00 UTC (09 JST) [MSM+GSM]", 0),
            ("03 UTC (12 JST) [MSMのみ]", 3),
            ("06 UTC (15 JST) [MSM+GSM]", 6),
            ("09 UTC (18 JST) [MSMのみ]", 9),
            ("12 UTC (21 JST) [MSM+GSM]", 12),
            ("15 UTC (翌00 JST) [MSMのみ]", 15),
            ("18 UTC (翌03 JST) [MSM+GSM]", 18),
            ("21 UTC (翌06 JST) [MSMのみ]", 21),
        ],
        value=0,
        description="時刻:",
        style={"description_width": "45px"},
        layout=widgets.Layout(width="250px"),
    )
    use_manual_chk = widgets.Checkbox(
        value=False,
        description="下の任意カレンダー日時を優先使用する",
        indent=False,
        layout=widgets.Layout(width="auto"),
    )

    def _on_check_rish(_b):
        with rish_out:
            clear_output(wait=True)
            display(HTML("<div style='color:#1a73e8;padding:6px;'>📡 RISHサーバーへ問い合わせ中...</div>"))
            q_date = None if rish_mode.value == "latest" else (
                rish_date_picker.value.strftime("%Y-%m-%d") if rish_date_picker.value else None
            )
            summary = check_rish_availability(q_date)
            clear_output(wait=True)
            display(HTML(render_rish_summary_html(summary)))
            if summary.exists:
                new_opts = [("🔄 最新データを自動取得 (RISH最新)", "")]
                for c in reversed(summary.cycles):
                    if c.msm_state != "none" or c.gsm_state not in ("none", "na"):
                        tags = []
                        if c.msm_state != "none":
                            tags.append(f"MSM:FT{c.msm_max_fh}")
                        if c.gsm_state not in ("none", "na"):
                            tags.append(f"GSM:FT{c.gsm_max_fh}")
                        lbl = f"📅 {summary.date_str} {c.utc_hour:02d} UTC ({c.jst_label}) [{' / '.join(tags)}]"
                        new_opts.append((lbl, c.init_10digit))
                init_select.options = new_opts
                if len(new_opts) > 1:
                    init_select.value = new_opts[1][1]

    btn_check_rish.on_click(_on_check_rish)

    # 3. スクリプト選択チェックボックス
    chk_map: dict[str, widgets.Checkbox] = {}
    chk_widgets: list[widgets.Widget] = []
    for i, s in enumerate(scripts):
        cb = widgets.Checkbox(
            value=(i == 0),
            description=f"{s.short_label} — {s.filename}",
            indent=False,
            layout=widgets.Layout(width="98%"),
        )
        chk_map[s.filename] = cb
        chk_widgets.append(cb)

    btn_sel_msm = widgets.Button(description="MSM全選択", layout=widgets.Layout(width="105px"))
    btn_sel_gsm = widgets.Button(description="GSM全選択", layout=widgets.Layout(width="105px"))
    btn_sel_clear = widgets.Button(description="選択解除", layout=widgets.Layout(width="95px"))

    def _sel_model(target_m: str | None):
        for s in scripts:
            chk_map[s.filename].value = (s.model == target_m) if target_m else False

    btn_sel_msm.on_click(lambda _b: _sel_model("MSM"))
    btn_sel_gsm.on_click(lambda _b: _sel_model("GSM"))
    btn_sel_clear.on_click(lambda _b: _sel_model(None))

    # 4. 高速実行オプション
    max_ft_drop = widgets.Dropdown(
        options=[
            ("全期間（制限なし）", 0),
            ("15時間先まで (FT15・最速確認)", 15),
            ("24時間先まで (FT24・1日)", 24),
            ("33時間先まで (FT33)", 33),
            ("39時間先まで (FT39)", 39),
            ("48時間先まで (FT48・2日)", 48),
            ("78時間先まで (FT78・MSM最長)", 78),
            ("132時間先まで (FT132・GSM 5.5日)", 132),
            ("264時間先まで (FT264・GSM 11日)", 264),
        ],
        value=0,
        description="予報上限:",
        style={"description_width": "75px"},
        layout=widgets.Layout(width="310px"),
    )
    fps_slider = widgets.IntSlider(
        value=3,
        min=1,
        max=10,
        step=1,
        description="動画FPS:",
        style={"description_width": "70px"},
        layout=widgets.Layout(width="260px"),
    )

    btn_run = widgets.Button(
        description="🚀 選択したJPCZ解析をクラウド実行",
        button_style="primary",
        layout=widgets.Layout(width="320px", height="38px"),
    )
    run_out = widgets.Output()

    def _on_run(_b):
        selected_fns = [fn for fn, cb in chk_map.items() if cb.value]
        if use_manual_chk.value:
            if not manual_date.value:
                with run_out:
                    clear_output(wait=True)
                    display(HTML("<b style='color:#c5221f;'>⚠️ 任意日カレンダーを選択してください。</b>"))
                return
            eff_init = f"{manual_date.value.strftime('%Y%m%d')}{int(manual_hour.value):02d}"
        else:
            eff_init = str(init_select.value or "")

        eff_max_h = int(max_ft_drop.value) if int(max_ft_drop.value) > 0 else None
        btn_run.disabled = True
        try:
            with run_out:
                clear_output(wait=True)
                run_batch_with_ui(
                    selected_filenames=selected_fns,
                    script_dir=base_dir,
                    init_arg=eff_init,
                    max_hours=eff_max_h,
                    fps=int(fps_slider.value),
                    drive_export_dir=drive_export_dir,
                )
        finally:
            btn_run.disabled = False

    btn_run.on_click(_on_run)

    sec1 = widgets.VBox(
        [
            widgets.HTML("<b>① RISHサーバー配信状況の事前チェック</b>"),
            widgets.HBox([rish_mode, rish_date_picker, btn_check_rish], layout=widgets.Layout(flex_flow="row wrap", gap="8px")),
            rish_out,
        ],
        layout=widgets.Layout(padding="10px", border="1px solid #dadce0", border_radius="8px", margin="0 0 8px 0"),
    )
    sec2 = widgets.VBox(
        [
            widgets.HBox(
                [widgets.HTML("<b>② 実行する *JPCZ*.py スクリプトを選択（単一・複数可）</b>"), btn_sel_msm, btn_sel_gsm, btn_sel_clear],
                layout=widgets.Layout(align_items="center", gap="8px", flex_flow="row wrap"),
            ),
            widgets.VBox(chk_widgets, layout=widgets.Layout(margin="4px 0 0 4px")),
        ],
        layout=widgets.Layout(padding="10px", border="1px solid #dadce0", border_radius="8px", margin="0 0 8px 0"),
    )
    sec3 = widgets.VBox(
        [
            widgets.HTML("<b>③ 初期時刻・予報上限・FPS 設定</b>"),
            init_select,
            widgets.HBox([use_manual_chk, manual_date, manual_hour], layout=widgets.Layout(align_items="center", flex_flow="row wrap", gap="8px")),
            widgets.HBox([max_ft_drop, fps_slider], layout=widgets.Layout(align_items="center", flex_flow="row wrap", gap="12px", margin="4px 0 0 0")),
        ],
        layout=widgets.Layout(padding="10px", border="1px solid #dadce0", border_radius="8px", margin="0 0 10px 0"),
    )

    display(widgets.VBox([title_banner, sec1, sec2, sec3, btn_run, run_out]))
