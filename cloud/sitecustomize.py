"""
クラウド実行専用 Python 起動フック (sitecustomize.py)

環境変数 `JMA_CLOUD_RUNNER=1` が設定されている場合のみ有効化され、
既存の MSM_*.py / GSM_*.py (計75本) を1行も書き換えることなく以下を自動処理します:

1. 対話 `input()` プロンプトへの自動応答:
   - ステップ画像削除確認 -> 常に 'n' (Googleドライブ個別PNG保存のため全フレーム保持)
   - GSM配信途中の続行確認 -> 常に 'y'
   - 実行前の Enter 続行確認 -> '' (続行)
   - 緯度・経度・温位・探索方向・気圧面番号 -> 環境変数から自動供給 (未指定時はデフォルト '')
   - 初期時刻指定 -> 環境変数 `JMA_INIT_TIME` (最新自動時は '')
   - 万が一のバリデーション再入力ループ防止ガード付き

2. Linux コンテナ環境での日本語フォント自動マッピング:
   - スクリプト内で `plt.rcParams['font.family'] = 'MS Gothic'` 等が実行されても、
     Linux 上で利用可能な日本語フォント (Noto Sans CJK JP / IPAGothic 等) に自動変換。

3. 同一ジョブ内での GRIB2 ファイル共有ハードリンクキャッシュ & 予報時間上限フィルタ:
   - `JMA_GRIB_CACHE_DIR` 指定時、複数スクリプト連続実行での GRIB2 再ダウンロードをゼロ化。
   - `JMA_MAX_HOURS` 指定時、`JMAUtils.get_remote_url_info` の対象ファイルを予報時間上限で自動フィルタ。
"""

from __future__ import annotations

import builtins
import os
import pathlib
import re
import shutil
import sys

if os.environ.get("JMA_CLOUD_RUNNER") == "1":
    _RECENT_PRINTS: list[str] = []
    _ORIG_PRINT = builtins.print
    _ORIG_INPUT = builtins.input
    _INIT_CONSUMED = False
    _PROMPT_COUNTS: dict[str, int] = {}

    def _hooked_print(*args, **kwargs):
        try:
            text = " ".join(str(a) for a in args)
            for line in text.splitlines():
                s = line.strip()
                if s:
                    _RECENT_PRINTS.append(s)
                    if len(_RECENT_PRINTS) > 25:
                        _RECENT_PRINTS.pop(0)
        except Exception:
            pass
        return _ORIG_PRINT(*args, **kwargs)

    def _match_pressure_level_index(target_hpa_str: str) -> str:
        """直前の print 出力 `[ 6]  850 hPa` から希望気圧面に最も近い選択肢番号を返す。"""
        if not target_hpa_str:
            return ""
        try:
            target_hpa = float(target_hpa_str)
        except ValueError:
            return ""

        candidates: list[tuple[int, float]] = []
        pattern = re.compile(r"\[\s*(\d+)\s*\]\s*(\d+(?:\.\d+)?)\s*hPa", re.IGNORECASE)
        for line in _RECENT_PRINTS:
            m = pattern.search(line)
            if m:
                candidates.append((int(m.group(1)), float(m.group(2))))
        if not candidates:
            return ""
        best_idx, _ = min(candidates, key=lambda item: abs(item[1] - target_hpa))
        return str(best_idx)

    def _decide_input_answer(prompt_str: str) -> str:
        global _INIT_CONSUMED

        key = f"{prompt_str}|{_INIT_CONSUMED}"
        _PROMPT_COUNTS[key] = _PROMPT_COUNTS.get(key, 0) + 1
        # 無限ループ防止: 同じプロンプトが3回以上繰り返されたら空Enter(デフォルト値)へフォールバック
        if _PROMPT_COUNTS[key] >= 3:
            if "削除しますか" in prompt_str:
                return "n"
            if "続行しますか" in prompt_str:
                return "y"
            return ""

        recent_ctx = " / ".join(_RECENT_PRINTS[-5:])
        combined = f"{recent_ctx} || {prompt_str}"

        # 1. 終了時のステップ画像削除確認 -> 必ず保持 ('n')
        if "削除しますか" in prompt_str or "削除しますか" in recent_ctx[-80:]:
            return "n"

        # 2. GSM 配信途中データの続行確認 (y/n) -> 必ず続行 ('y')
        if "続行しますか" in prompt_str and ("(y/n)" in prompt_str or "配信済み" in prompt_str):
            return "y"

        # 3. 実行開始前の Enter 確認 ("続行するには Enter を押してください。中止する場合は 'n'")
        if "中止する場合は" in prompt_str or "続行するには Enter" in prompt_str:
            return ""

        # 4. 気圧面インデックス選択 (MSM_Point_Vorticity_Map_forecast.py)
        if "気圧面の番号" in prompt_str:
            return _match_pressure_level_index(os.environ.get("JMA_TARGET_LEVEL_HPA", "").strip())

        # 5. 鉛直内挿の探索方向 (MSM_Isentropic_Theta-e_*)
        if "探索方向" in prompt_str:
            val = os.environ.get("JMA_SEARCH_DIR", "").strip()
            return val if val in ("1", "2") else ""

        # 6. 緯度 (Latitude)
        if "latitude" in prompt_str.lower() or "緯度" in prompt_str:
            return os.environ.get("JMA_TARGET_LAT", "").strip()

        # 7. 経度 (Longitude)
        if "longitude" in prompt_str.lower() or "経度" in prompt_str:
            return os.environ.get("JMA_TARGET_LON", "").strip()

        # 8. 等温位面 / 寒気閾値温位 (Theta / 温位)
        if (
            "温位" in prompt_str
            or "theta" in prompt_str.lower()
            or (_INIT_CONSUMED and ("温位" in combined or "280 K" in combined))
        ):
            return os.environ.get("JMA_TARGET_THETA", "").strip()

        # 9. 初期時刻 (UTC)
        if not _INIT_CONSUMED or "初期時刻" in combined or "YYYYMMDDHH" in combined:
            _INIT_CONSUMED = True
            return os.environ.get("JMA_INIT_TIME", "").strip()

        # その他未知のプロンプトはデフォルト値 (空Enter)
        return ""

    def _hooked_input(prompt: object = "") -> str:
        prompt_str = str(prompt) if prompt is not None else ""
        ans = _decide_input_answer(prompt_str)
        _ORIG_PRINT(f"{prompt_str}{ans}  [auto-input]")
        return ans

    builtins.print = _hooked_print
    builtins.input = _hooked_input

    # ------------------------------------------------------------------
    # Linux 環境での Matplotlib 日本語フォント自動置換フック
    # ------------------------------------------------------------------
    def _install_linux_font_hook() -> None:
        if sys.platform == "win32":
            return
        try:
            import matplotlib
            from matplotlib import font_manager

            extra_dirs = [
                "/usr/share/fonts/opentype/noto",
                "/usr/share/fonts/truetype/noto",
                "/usr/share/fonts/opentype/ipafont-gothic",
                "/usr/share/fonts/truetype/ipafont-gothic",
                "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
            ]
            for d in extra_dirs:
                if os.path.isfile(d):
                    try:
                        font_manager.fontManager.addfont(d)
                    except Exception:
                        pass
                elif os.path.isdir(d):
                    for root, _, files in os.walk(d):
                        for fn in files:
                            if fn.lower().endswith((".ttf", ".otf", ".ttc")):
                                try:
                                    font_manager.fontManager.addfont(os.path.join(root, fn))
                                except Exception:
                                    pass

            available = {f.name for f in font_manager.fontManager.ttflist}
            preferred = [
                name
                for name in (
                    "Noto Sans CJK JP",
                    "Noto Sans JP",
                    "IPAGothic",
                    "IPAexGothic",
                    "VL Gothic",
                    "TakaoGothic",
                    "DejaVu Sans",
                )
                if name in available
            ]
            if not preferred:
                return

            win_only_fonts = {"ms gothic", "meiryo", "yu gothic", "ms pgothic", "BIZ UDGothic".lower()}
            orig_setitem = matplotlib.RcParams.__setitem__

            def _patched_setitem(self, key, val):
                if key == "font.family":
                    if isinstance(val, str):
                        if val.lower() in win_only_fonts and val not in available:
                            val = preferred
                    elif isinstance(val, (list, tuple)):
                        cleaned = [v for v in val if v in available]
                        val = cleaned if cleaned else preferred
                return orig_setitem(self, key, val)

            matplotlib.RcParams.__setitem__ = _patched_setitem
            orig_setitem(matplotlib.rcParams, "font.family", preferred)
            orig_setitem(matplotlib.rcParams, "axes.unicode_minus", False)
        except Exception:
            pass

    _install_linux_font_hook()

    # ------------------------------------------------------------------
    # JMAUtils フック (GRIB2 ハードリンクキャッシュ共有 & 予報時間上限フィルタ)
    # ------------------------------------------------------------------
    def _install_jma_utils_hooks() -> None:
        cache_dir_str = os.environ.get("JMA_GRIB_CACHE_DIR", "").strip()
        max_hours_str = os.environ.get("JMA_MAX_HOURS", "").strip()
        if not cache_dir_str and not max_hours_str:
            return

        try:
            from jma_common_utils import JMAUtils
        except Exception:
            return

        # 1. GRIB2 ダウンロードキャッシュ共有
        if cache_dir_str:
            cache_dir = pathlib.Path(cache_dir_str)
            cache_dir.mkdir(parents=True, exist_ok=True)
            orig_download = JMAUtils.download_file

            def _cached_download(url, save_path, min_size=5000, *args, **kwargs):
                dst = pathlib.Path(save_path)
                cached = cache_dir / dst.name
                if cached.is_file() and cached.stat().st_size > min_size:
                    try:
                        with open(cached, "rb") as f:
                            if f.read(4) == b"GRIB":
                                if not dst.exists():
                                    dst.parent.mkdir(parents=True, exist_ok=True)
                                    try:
                                        os.link(cached, dst)
                                    except OSError:
                                        shutil.copy2(cached, dst)
                                _ORIG_PRINT(f"[Cache Hit] Reusing GRIB2: {dst.name}")
                                return dst
                    except Exception:
                        pass

                result_path = pathlib.Path(orig_download(url, save_path, min_size=min_size, *args, **kwargs))
                if result_path.is_file() and not cached.exists():
                    try:
                        os.link(result_path, cached)
                    except OSError:
                        try:
                            shutil.copy2(result_path, cached)
                        except OSError:
                            pass
                return result_path

            JMAUtils.download_file = staticmethod(_cached_download)

        # 2. 予報時間上限フィルタ (JMA_MAX_HOURS 指定時のみ)
        if max_hours_str:
            try:
                max_hours = int(max_hours_str)
            except ValueError:
                max_hours = 0

            if max_hours > 0:
                orig_get_remote = JMAUtils.get_remote_url_info

                def _file_start_hour(fname: str) -> int:
                    # MSM: FH00-15, FH18-33, ...
                    m_fh = re.search(r"FH(\d+)-(\d+)", fname)
                    if m_fh:
                        return int(m_fh.group(1))
                    # GSM Rjp: FD0000-0312 -> 開始時刻
                    m_fd_range = re.search(r"FD(\d{2})(\d{2})-(\d{2})(\d{2})", fname)
                    if m_fd_range:
                        return int(m_fd_range.group(1)) * 24 + int(m_fd_range.group(2))
                    # GSM Rgl: FD0112 -> 単一予報時刻
                    m_fd_single = re.search(r"FD(\d{2})(\d{2})_grib2", fname)
                    if m_fd_single:
                        return int(m_fd_single.group(1)) * 24 + int(m_fd_single.group(2))
                    return 0

                def _filtered_get_remote(*args, **kwargs):
                    rel_path, init_ts, target_files = orig_get_remote(*args, **kwargs)
                    filtered = [f for f in target_files if _file_start_hour(f) <= max_hours]
                    if filtered:
                        target_files = filtered
                    return rel_path, init_ts, target_files

                JMAUtils.get_remote_url_info = staticmethod(_filtered_get_remote)

    # ------------------------------------------------------------------
    # RISH 通信トランスポート自動適用フック (HTTP Port 80 / TLS1.2 / IPv4 / 東京中継)
    # ------------------------------------------------------------------
    def _install_rish_network_hook() -> None:
        mode = os.environ.get("JMA_RISH_TRANSPORT_MODE", "").strip()
        if not mode:
            return
        try:
            import rish_transport

            rish_transport.install_requests_rish_hook(mode)
        except Exception as exc:
            _ORIG_PRINT(f"[sitecustomize] Warning: failed to install RISH hook: {exc}")

    _install_rish_network_hook()
    _install_jma_utils_hooks()
