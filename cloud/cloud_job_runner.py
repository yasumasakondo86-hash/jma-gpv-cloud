"""
MSM / GSM クラウド一括実行 ＆ Google ドライブ自動保存オーケストレーター

GitHub Actions (`workflow_dispatch`) から呼び出され、以下を実行します:
1. RISH サーバーの最新配信状況チェック (および `gpv-status` への保存)
2. 選択された `MSM_*.py` / `GSM_*.py` (1本〜複数本) の順次サブプロセス実行
   - `cloud/sitecustomize.py` による対話 `input()` 自動応答・Linux日本語フォント適用・GRIB2キャッシュ共有
3. 生成された **MP4動画** ＋ **全フレーム個別PNG画像** の自動検出と Google ドライブ並列アップロード
4. GitHub Actions Job Summary (Markdown) および Android PWA 用 `gpv-status` JSON の出力
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

# ルート (01_python) と cloud/ を import パスに追加
CLOUD_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = CLOUD_DIR.parent
for _p in (str(ROOT_DIR), str(CLOUD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gdrive_uploader import GoogleDriveUploader, UploadedScriptAssets
from github_status_reporter import GitHubStatusReporter
from rish_transport import install_requests_rish_hook, probe_rish_transport


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def snapshot_files(directory: pathlib.Path, suffixes: tuple[str, ...]) -> dict[str, float]:
    """指定ディレクトリ配下の対象ファイルの {絶対パス: mtime} スナップショットを取得する。"""
    snap: dict[str, float] = {}
    if not directory.is_dir():
        return snap
    for p in directory.rglob("*"):
        if p.is_file() and p.suffix.lower() in suffixes:
            try:
                snap[str(p.resolve())] = p.stat().st_mtime
            except OSError:
                pass
    return snap


def detect_updated_files(
    directory: pathlib.Path,
    before_snap: dict[str, float],
    suffixes: tuple[str, ...],
) -> list[pathlib.Path]:
    """実行前スナップショットと比較し、新規作成または更新されたファイル一覧を返す。"""
    after_snap = snapshot_files(directory, suffixes)
    changed: list[pathlib.Path] = []
    for path_str, mtime in after_snap.items():
        prev_mtime = before_snap.get(path_str)
        if prev_mtime is None or mtime > prev_mtime + 1e-3:
            changed.append(pathlib.Path(path_str))
    return sorted(changed, key=lambda p: p.name)


def format_run_folder_name(base_time_str: str, model: str) -> str:
    """`20270101000000` + `MSM` -> `2027-01-01_00UTC_MSM` に整形する。"""
    digits = re.sub(r"\D", "", base_time_str or "")
    if len(digits) >= 10:
        yyyy, mm, dd, hh = digits[:4], digits[4:6], digits[6:8], digits[8:10]
        return f"{yyyy}-{mm}-{dd}_{hh}UTC_{model}"
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    return f"{today}_LATEST_{model}"


def check_and_export_rish(target_date: str | None, reporter: GitHubStatusReporter | None) -> dict[str, Any]:
    """jpcz_cloud_runner.check_rish_availability を利用して RISH 配信状況を取得する。"""
    try:
        import jpcz_cloud_runner

        summary = jpcz_cloud_runner.check_rish_availability(target_date)
        payload = {
            "checked_at": utc_now_iso(),
            "date_str": summary.date_str,
            "directory_url": summary.directory_url,
            "exists": summary.exists,
            "latest_msm_init": summary.latest_msm_init,
            "latest_gsm_init": summary.latest_gsm_init,
            "error": summary.error,
            "cycles": [dataclasses.asdict(c) for c in summary.cycles],
        }
        if reporter:
            reporter.publish_rish_status(payload)
        return payload
    except Exception as exc:
        print(f"[RISH Check] Warning: {exc}")
        return {"checked_at": utc_now_iso(), "exists": False, "error": str(exc), "cycles": []}


def validate_script_name(name: str, root_dir: pathlib.Path) -> pathlib.Path:
    """パストラバーサル防止および MSM_*.py / GSM_*.py ホワイトリスト検証。"""
    clean = name.strip()
    if "/" in clean or "\\" in clean or not clean.endswith(".py"):
        raise ValueError(f"不正なスクリプト名です: {name}")
    if not (clean.startswith("MSM_") or clean.startswith("GSM_")):
        raise ValueError(f"MSM_*.py または GSM_*.py のみ実行可能です: {name}")
    full = (root_dir / clean).resolve()
    if full.parent != root_dir.resolve() or not full.is_file():
        raise FileNotFoundError(f"スクリプトが見つかりません: {clean}")
    return full


def run_single_script(
    script_path: pathlib.Path,
    *,
    init_arg: str,
    max_hours: str,
    lat: str,
    lon: str,
    theta: str,
    search_dir: str,
    level_hpa: str,
    grib_cache_dir: pathlib.Path,
    on_frame_progress: Any,
) -> dict[str, Any]:
    t0 = time.time()
    script_name = script_path.name
    script_stem = script_path.stem
    model = "GSM" if script_name.startswith("GSM_") else "MSM"

    # GSM は 00/06/12/18 UTC のみ対応
    if model == "GSM" and init_arg and len(init_arg) >= 10:
        req_hr = int(init_arg[8:10])
        if req_hr not in (0, 6, 12, 18):
            msg = f"GSMスクリプトは {req_hr:02d} UTC 初期時刻に非対応です (対応: 00, 06, 12, 18 UTC)"
            print(f"⚠️ Skip {script_name}: {msg}")
            return {
                "script": script_name,
                "model": model,
                "success": False,
                "skipped": True,
                "error": msg,
                "elapsed_sec": 0.0,
                "base_time_str": init_arg,
                "mp4_path": None,
                "png_paths": [],
            }

    jpeg_root = ROOT_DIR.parent / "02_jpeg"
    mp4_root = ROOT_DIR.parent / "03_MP4"
    jpeg_root.mkdir(parents=True, exist_ok=True)
    mp4_root.mkdir(parents=True, exist_ok=True)

    before_pngs = snapshot_files(jpeg_root, (".png", ".jpg", ".jpeg"))
    before_mp4s = snapshot_files(mp4_root, (".mp4",))

    # sitecustomize.py を最優先で読み込ませる環境変数を構築
    env = os.environ.copy()
    existing_py_path = env.get("PYTHONPATH", "")
    py_paths = [str(CLOUD_DIR), str(ROOT_DIR)]
    if existing_py_path:
        py_paths.append(existing_py_path)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"

    env["JMA_CLOUD_RUNNER"] = "1"
    env["JMA_INIT_TIME"] = init_arg
    env["JMA_MAX_HOURS"] = max_hours
    env["JMA_TARGET_LAT"] = lat
    env["JMA_TARGET_LON"] = lon
    env["JMA_TARGET_THETA"] = theta
    env["JMA_SEARCH_DIR"] = search_dir
    env["JMA_TARGET_LEVEL_HPA"] = level_hpa
    env["JMA_GRIB_CACHE_DIR"] = str(grib_cache_dir)

    cmd = [sys.executable, "-u", str(script_path)]
    # `--max-hours` を正式サポートしているスクリプトには引数でも渡す
    script_text = script_path.read_text(encoding="utf-8", errors="replace")
    if max_hours and ('"--max-hours"' in script_text or "'--max-hours'" in script_text):
        if '"--init"' in script_text or "'--init'" in script_text:
            cmd.extend(["--init", init_arg, "--keep-images", "--max-hours", max_hours])

    print("\n" + "=" * 72)
    print(f"🚀 Starting [{model}] {script_name} (init={init_arg or 'LATEST'})")
    print("=" * 72)

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        bufsize=1,
    )

    re_basetime = re.compile(r"Z__C_RJTD_(\d{14})_")
    re_total = re.compile(r"全\s*(\d+)\s*(?:ステップ|フレーム)")
    re_step = re.compile(r"(?:Generated:\s*frame_\d+\.png|Processed:\s*FH\d+|Step\s+\d+/\d+|\[\s*\d+/\d+\])")

    detected_bt = init_arg
    total_frames = 0
    done_frames = 0
    tail_logs: list[str] = []

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        print(line, flush=True)
        tail_logs.append(line)
        if len(tail_logs) > 40:
            tail_logs.pop(0)

        if not detected_bt or len(detected_bt) < 14:
            m_bt = re_basetime.search(line)
            if m_bt:
                detected_bt = m_bt.group(1)

        m_tot = re_total.search(line)
        if m_tot:
            total_frames = max(total_frames, int(m_tot.group(1)))
            on_frame_progress(done_frames, total_frames, f"{script_stem}: 全{total_frames}フレーム描画開始")
            continue

        if re_step.search(line):
            done_frames += 1
            on_frame_progress(done_frames, total_frames, f"{script_stem}: {done_frames}枚描画済")

    ret = proc.wait()
    elapsed = round(time.time() - t0, 1)

    new_pngs = detect_updated_files(jpeg_root, before_pngs, (".png", ".jpg", ".jpeg"))
    new_mp4s = detect_updated_files(mp4_root, before_mp4s, (".mp4",))

    # 万が一スナップショット時刻差で取りこぼした場合のフォールバック
    if not new_pngs:
        fallback_dir = jpeg_root / script_stem
        if fallback_dir.is_dir():
            new_pngs = sorted(fallback_dir.glob("*.png"))
    if not new_mp4s:
        fallback_vdir = mp4_root / script_stem
        if fallback_vdir.is_dir():
            cands = sorted(fallback_vdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
            if cands:
                new_mp4s = [cands[-1]]

    mp4_file = str(new_mp4s[-1]) if new_mp4s else None
    if mp4_file and (not detected_bt or len(detected_bt) < 10):
        m_v = re.match(r"^(\d{10,14})_", os.path.basename(mp4_file))
        if m_v:
            detected_bt = m_v.group(1)

    ok = ret == 0 and (mp4_file is not None or len(new_pngs) > 0)
    err = "" if ok else (tail_logs[-1] if tail_logs else f"Exit code {ret}")

    # 次スクリプトとの混在を防ぐため、ステージング領域へ移動退避
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"stage_{script_stem}_"))
    staged_mp4: str | None = None
    if mp4_file and os.path.isfile(mp4_file):
        dst_mp4 = stage_dir / os.path.basename(mp4_file)
        shutil.copy2(mp4_file, dst_mp4)
        staged_mp4 = str(dst_mp4)

    staged_pngs: list[str] = []
    frames_stage = stage_dir / "frames"
    frames_stage.mkdir(parents=True, exist_ok=True)
    for pf in new_pngs:
        dst_png = frames_stage / pf.name
        shutil.copy2(pf, dst_png)
        staged_pngs.append(str(dst_png))

    print(
        f"{'✅' if ok else '❌'} Finished {script_name} in {elapsed}s "
        f"(MP4={'Yes' if staged_mp4 else 'No'}, PNGs={len(staged_pngs)})"
    )

    return {
        "script": script_name,
        "script_stem": script_stem,
        "model": model,
        "success": ok,
        "skipped": False,
        "return_code": ret,
        "error": err,
        "elapsed_sec": elapsed,
        "base_time_str": detected_bt or init_arg or "",
        "mp4_path": staged_mp4,
        "png_paths": staged_pngs,
        "stage_dir": str(stage_dir),
    }


def write_github_step_summary(final_state: dict[str, Any]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return

    lines = [
        "## 🌦️ JMA 数値予報 GPV クラウド解析 実行結果",
        "",
        f"- **初期時刻指定**: `{final_state.get('init_arg') or '最新自動 (LATEST)'}`",
        f"- **RISH通信モード**: `{final_state.get('rish_transport', '-')}`",
        f"- **成功 / 選択スクリプト数**: **{final_state.get('succeeded_scripts')} / {final_state.get('total_scripts')}**",
        f"- **総実行時間**: `{final_state.get('elapsed_sec')} 秒`",
        "",
        "| スクリプト | 状態 | 初期時刻(UTC) | PNG枚数 | Google ドライブ保存先 |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in final_state.get("results", []):
        status_icon = "✅ 成功" if r.get("success") else ("⏭️ スキップ" if r.get("skipped") else "❌ 失敗")
        links = []
        if r.get("drive_mp4_url"):
            links.append(f"[🎬 MP4動画]({r['drive_mp4_url']})")
        if r.get("drive_frames_url"):
            links.append(f"[🖼️ 全PNGフォルダ]({r['drive_frames_url']})")
        elif r.get("drive_script_folder_url"):
            links.append(f"[📁 フォルダ]({r['drive_script_folder_url']})")
        link_txt = " / ".join(links) if links else (r.get("error") or "—")
        lines.append(
            f"| `{r.get('script')}` | {status_icon} | `{r.get('base_time_str') or '-'}` | "
            f"{r.get('frame_count', 0)}枚 | {link_txt} |"
        )

    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_scripts_arg(raw_scripts: str) -> list[str]:
    """カンマ区切り・改行区切り・JSON配列いずれの指定形式もスクリプト名リストに展開する。"""
    s = (raw_scripts or "").strip()
    if not s:
        return []
    if s.startswith("["):
        arr = json.loads(s)
        return [str(x).strip() for x in arr if str(x).strip()]
    parts = re.split(r"[,\n;]+", s)
    return [p.strip() for p in parts if p.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="JMA GPV Cloud Batch Runner & Google Drive Uploader")
    parser.add_argument("--scripts", type=str, default="", help="Comma-separated or JSON array of MSM/GSM .py filenames")
    parser.add_argument("--init", type=str, default="", help="Initial UTC timestamp YYYYMMDDHH (empty for latest)")
    parser.add_argument("--max-hours", type=str, default="", help="Optional forecast hour limit (e.g. 39, 78)")
    parser.add_argument("--lat", type=str, default="", help="Optional latitude (20-50)")
    parser.add_argument("--lon", type=str, default="", help="Optional longitude (120-150)")
    parser.add_argument("--theta", type=str, default="", help="Optional potential temperature [K]")
    parser.add_argument("--search-dir", type=str, default="", help="Optional vertical search dir (1 or 2)")
    parser.add_argument("--level-hpa", type=str, default="", help="Optional pressure level [hPa]")
    parser.add_argument("--rish-check-only", action="store_true", help="Only check RISH availability and exit")
    parser.add_argument("--skip-drive-upload", action="store_true", help="Skip Google Drive upload (local test)")
    args = parser.parse_args()

    started_at = utc_now_iso()
    t_job_start = time.time()

    reporter = GitHubStatusReporter.from_env()
    uploader = None if args.skip_drive_upload else GoogleDriveUploader.from_env()

    if not args.skip_drive_upload and uploader is None and not args.rish_check_only:
        print(
            "⚠️ [警告] Google Drive OAuth 環境変数 (GDRIVE_CLIENT_ID / GDRIVE_CLIENT_SECRET / GDRIVE_REFRESH_TOKEN) "
            "が未設定です。解析のみ実行しアップロードはスキップします。"
        )

    # 0. RISH サーバーへの到達可能な通信モードを高速自動判定 (最大約20秒・40分ハング防止)
    transport_mode, transport_detail = probe_rish_transport()
    if transport_mode == "unreachable":
        elapsed_fail = round(time.time() - t_job_start, 1)
        err_msg = (
            "京都大学RISHサーバーが米国GitHubサーバーからの直接接続をすべて無応答遮断しています。"
            "リポジトリ同梱の東京リージョン無料中継 (Vercel hnd1 等) の URL を RISH_PROXY_URL に設定してください。"
            f" [詳細: {transport_detail}]"
        )
        print(f"❌ {err_msg}", flush=True)
        fail_state: dict[str, Any] = {
            "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "status": "failed",
            "init_arg": args.init.strip(),
            "rish_transport": "unreachable (海外IP遮断)",
            "total_scripts": len(parse_scripts_arg(args.scripts)),
            "succeeded_scripts": 0,
            "elapsed_sec": elapsed_fail,
            "detected_base_times": [],
            "drive_run_folder_urls": [],
            "current_message": "❌ 京大RISH海外IP遮断のため東京中継設定が必要です",
            "results": [
                {
                    "script": fn,
                    "model": "GSM" if fn.startswith("GSM_") else "MSM",
                    "success": False,
                    "skipped": False,
                    "base_time_str": "-",
                    "elapsed_sec": 0.0,
                    "frame_count": 0,
                    "error": err_msg,
                }
                for fn in (parse_scripts_arg(args.scripts) or ["RISH接続テスト"])
            ],
        }
        write_github_step_summary(fail_state)
        if reporter:
            reporter.record_final_summary(fail_state)
        raise SystemExit(1)

    os.environ["JMA_RISH_TRANSPORT_MODE"] = transport_mode
    install_requests_rish_hook(transport_mode)

    # RISH 最新配信状況を事前チェックして記録
    init_clean = re.sub(r"\D", "", args.init.strip())
    init_arg = init_clean[:10] if len(init_clean) >= 10 else ""
    rish_date = init_arg[:8] if len(init_arg) >= 8 else None
    rish_info = check_and_export_rish(rish_date, reporter)
    print(
        f"📡 RISH Status ({rish_info.get('date_str', 'latest')}): "
        f"latest_msm={rish_info.get('latest_msm_init')}, latest_gsm={rish_info.get('latest_gsm_init')}"
    )

    if args.rish_check_only:
        print("✅ RISH availability check completed.")
        return

    script_names = parse_scripts_arg(args.scripts)
    if not script_names:
        raise SystemExit("❌ 実行するスクリプト (--scripts) が指定されていません。")

    validated_paths = [validate_script_name(fn, ROOT_DIR) for fn in script_names]
    total_scripts = len(validated_paths)

    live_state: dict[str, Any] = {
        "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "started_at": started_at,
        "finished_at": None,
        "status": "in_progress",
        "init_arg": init_arg,
        "rish_transport": f"{transport_mode} ({transport_detail})",
        "current_index": 0,
        "total_scripts": total_scripts,
        "current_script": "",
        "current_message": "クラウド環境準備完了・解析を開始します...",
        "done_frames": 0,
        "total_frames": 0,
        "results": [],
    }
    if reporter:
        reporter.update_run_progress(live_state, force=True)

    grib_cache_dir = pathlib.Path(tempfile.mkdtemp(prefix="jma_grib_cache_"))
    results_summary: list[dict[str, Any]] = []
    run_folder_urls: list[str] = []
    detected_bts: list[str] = []

    try:
        for idx, spath in enumerate(validated_paths, 1):
            live_state["current_index"] = idx
            live_state["current_script"] = spath.name
            live_state["done_frames"] = 0
            live_state["total_frames"] = 0
            live_state["current_message"] = f"[{idx}/{total_scripts}] {spath.name}: GRIB2取得・初期化中..."
            if reporter:
                reporter.update_run_progress(live_state, force=True)

            def _on_progress(done_f: int, tot_f: int, msg: str) -> None:
                live_state["done_frames"] = done_f
                live_state["total_frames"] = tot_f
                live_state["current_message"] = f"[{idx}/{total_scripts}] {msg}"
                if reporter:
                    reporter.update_run_progress(live_state, force=False)

            res = run_single_script(
                spath,
                init_arg=init_arg,
                max_hours=args.max_hours.strip(),
                lat=args.lat.strip(),
                lon=args.lon.strip(),
                theta=args.theta.strip(),
                search_dir=args.search_dir.strip(),
                level_hpa=args.level_hpa.strip(),
                grib_cache_dir=grib_cache_dir,
                on_frame_progress=_on_progress,
            )

            bt = res.get("base_time_str") or ""
            if bt and bt not in detected_bts:
                detected_bts.append(bt)

            uploaded: UploadedScriptAssets | None = None
            upload_err = ""
            if res["success"] and uploader is not None:
                run_folder_name = format_run_folder_name(bt, res["model"])
                png_count = len(res["png_paths"])
                print(
                    f"☁️ Uploading to Google Drive: {run_folder_name}/{res['script_stem']} "
                    f"(MP4 + {png_count} PNG frames)..."
                )
                live_state["current_message"] = (
                    f"[{idx}/{total_scripts}] {spath.stem}: Googleドライブへ保存中 (MP4 + {png_count}枚のPNG)..."
                )
                if reporter:
                    reporter.update_run_progress(live_state, force=True)

                try:
                    uploaded = uploader.upload_script_outputs(
                        run_folder_name=run_folder_name,
                        script_folder_name=res["script_stem"],
                        mp4_path=res["mp4_path"],
                        png_paths=res["png_paths"],
                        on_progress=lambda u_done, u_tot: print(
                            f"   Uploaded PNGs: {u_done}/{u_tot}", flush=True
                        ),
                    )
                    if uploaded.run_folder_url not in run_folder_urls:
                        run_folder_urls.append(uploaded.run_folder_url)
                    print(f"✅ Google Drive upload complete: {uploaded.script_folder_url}")
                except Exception as exc_up:
                    upload_err = f"Google Drive upload failed: {exc_up}"
                    print(f"❌ {upload_err}")

            # ステージング一時ディレクトリのクリーンアップ
            stage_dir_str = res.get("stage_dir")
            if stage_dir_str and os.path.isdir(stage_dir_str):
                shutil.rmtree(stage_dir_str, ignore_errors=True)

            item_summary = {
                "script": res["script"],
                "model": res["model"],
                "success": bool(res["success"] and not upload_err),
                "skipped": res["skipped"],
                "base_time_str": bt,
                "elapsed_sec": res["elapsed_sec"],
                "frame_count": len(res["png_paths"]),
                "has_mp4": bool(res["mp4_path"]),
                "drive_run_folder_url": uploaded.run_folder_url if uploaded else None,
                "drive_script_folder_url": uploaded.script_folder_url if uploaded else None,
                "drive_mp4_url": uploaded.mp4_url if uploaded else None,
                "drive_frames_url": uploaded.frames_folder_url if uploaded else None,
                "error": upload_err or res.get("error", ""),
            }
            results_summary.append(item_summary)
            live_state["results"] = results_summary
            if reporter:
                reporter.update_run_progress(live_state, force=True)

    finally:
        shutil.rmtree(grib_cache_dir, ignore_errors=True)

    succeeded = sum(1 for r in results_summary if r["success"])
    total_elapsed = round(time.time() - t_job_start, 1)
    overall_status = "success" if succeeded > 0 and succeeded == len(
        [r for r in results_summary if not r["skipped"]]
    ) else ("partial" if succeeded > 0 else "failed")

    final_state = {
        **live_state,
        "finished_at": utc_now_iso(),
        "status": overall_status,
        "succeeded_scripts": succeeded,
        "elapsed_sec": total_elapsed,
        "detected_base_times": detected_bts,
        "drive_run_folder_urls": run_folder_urls,
        "current_message": f"完了 ({succeeded}/{total_scripts} 成功, {total_elapsed}秒)",
        "results": results_summary,
    }

    write_github_step_summary(final_state)
    if reporter:
        reporter.record_final_summary(final_state)

    if succeeded == 0:
        raise SystemExit("❌ すべての対象スクリプトが失敗またはスキップされました。ログを確認してください。")
    print(f"\n🎉 All done! ({succeeded}/{total_scripts} scripts succeeded in {total_elapsed}s)")


if __name__ == "__main__":
    main()
