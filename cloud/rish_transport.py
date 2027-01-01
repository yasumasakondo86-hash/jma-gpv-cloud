"""
京都大学 RISH アーカイブ (database.rish.kyoto-u.ac.jp) クラウド接続トランスポート層

GitHub Actions (米国 Azure Ubuntu 24.04 / OpenSSL 3.x) から RISH サーバーへ接続する際、
以下の要因による SSL ハンドシェイク無応答 (ReadTimeoutError 45s × リトライ = 40分超) を防ぎます:
1. OpenSSL 3 / TLS 1.3 ClientHello パケット破棄・DH鍵長制限 -> TLSv1.2 + DEFAULT@SECLEVEL=1 アダプタ
2. Azure デュアルスタック環境の IPv6 経路不整合 -> IPv4 (AF_INET) 強制解決
3. ポート 443 (HTTPS) ファイアウォール制限 -> ポート 80 (平文 HTTP) 自動フォールバック
4. 海外IP (米国データセンター) 遮断時 -> 東京リージョン中継 (`RISH_PROXY_URL`) 対応 + 18秒以内の高速診断
"""

from __future__ import annotations

import os
import socket
import ssl
import time
import urllib.parse
from typing import Any

import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
import urllib3.util.connection as urllib3_conn

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

RISH_HOST = "database.rish.kyoto-u.ac.jp"
RISH_PROBE_PATH = "/arch/jmadata/data/gpv/original/"
POLITE_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 (JMA-GPV-Research-Tool)"
)


class _IPv4OnlyContext:
    """RISH 接続時のみ DNS 解決を IPv4 (AF_INET) に固定するコンテキスト"""

    def __enter__(self):
        self._orig = urllib3_conn.allowed_gai_family
        urllib3_conn.allowed_gai_family = lambda: socket.AF_INET
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        urllib3_conn.allowed_gai_family = self._orig


def force_ipv4_globally() -> None:
    """クラウドランナープロセス内の urllib3 通信を IPv4 優先に固定する。"""
    urllib3_conn.allowed_gai_family = lambda: socket.AF_INET


class TLS12SecLevel1Adapter(HTTPAdapter):
    """OpenSSL 3.x 環境で TLS 1.3 ハンドシェイクハングや弱い DH 鍵エラーを回避するアダプタ"""

    def __init__(self, max_retries: Retry | int = 1, **kwargs: Any) -> None:
        super().__init__(max_retries=max_retries, **kwargs)

    def _build_ssl_context(self) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        if hasattr(ssl, "TLSVersion"):
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        for cipher_str in ("DEFAULT:@SECLEVEL=1", "HIGH:!DH:!aNULL:@SECLEVEL=1", "DEFAULT"):
            try:
                ctx.set_ciphers(cipher_str)
                break
            except ssl.SSLError:
                continue
        if hasattr(ssl, "OP_LEGACY_SERVER_CONNECT"):
            ctx.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT")
        return ctx

    def init_poolmanager(self, connections: int, maxsize: int, block: bool = False, **pool_kwargs: Any) -> None:
        pool_kwargs["ssl_context"] = self._build_ssl_context()
        pool_kwargs["assert_hostname"] = False
        pool_kwargs["cert_reqs"] = "CERT_NONE"
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)


def rewrite_rish_url(url: str, mode: str, proxy_base_url: str = "") -> str:
    """選択された通信モードに応じて `database.rish.kyoto-u.ac.jp` の URL を変換する。"""
    if RISH_HOST not in url:
        return url

    parsed = urllib.parse.urlsplit(url)
    if parsed.hostname != RISH_HOST:
        return url

    path_and_query = parsed.path or "/"
    if parsed.query:
        path_and_query = f"{path_and_query}?{parsed.query}"

    if mode == "proxy" and proxy_base_url:
        base = proxy_base_url.rstrip("/")
        # クエリ形式 (?path=/arch/jmadata/...) とパス連結形式の両対応
        if base.endswith("/api/rish") or "path=" in base:
            sep = "&" if "?" in base else "?"
            return f"{base}{sep}path={urllib.parse.quote(path_and_query, safe='/')}"
        return f"{base}{path_and_query}"

    if mode == "http_ipv4":
        return urllib.parse.urlunsplit(("http", RISH_HOST, parsed.path, parsed.query, parsed.fragment))

    # tls12_ipv4 / https_ipv4
    return urllib.parse.urlunsplit(("https", RISH_HOST, parsed.path, parsed.query, parsed.fragment))


def probe_rish_transport(timeout_sec: float = 7.0) -> tuple[str, str]:
    """
    ジョブ開始時に RISH サーバーへの到達可能な通信モードを高速自動判定する（最大約20秒）。
    戻り値: (mode, detail_message)
      mode: "proxy" | "http_ipv4" | "tls12_ipv4" | "https_ipv4" | "unreachable"
    """
    force_ipv4_globally()
    proxy_url = os.environ.get("RISH_PROXY_URL", "").strip()
    proxy_token = os.environ.get("RISH_PROXY_TOKEN", "").strip()

    candidates: list[tuple[str, str]] = []
    if proxy_url:
        candidates.append(("proxy", f"東京リージョン中継 ({proxy_url})"))
    candidates.extend(
        [
            ("http_ipv4", "HTTP (Port 80 / IPv4 直結)"),
            ("tls12_ipv4", "HTTPS (Port 443 / TLSv1.2 SECLEVEL=1 / IPv4)"),
            ("https_ipv4", "HTTPS (Port 443 / 標準TLS / IPv4)"),
        ]
    )

    errors: list[str] = []
    base_test_url = f"https://{RISH_HOST}{RISH_PROBE_PATH}"

    for mode, label in candidates:
        test_url = rewrite_rish_url(base_test_url, mode, proxy_base_url=proxy_url)
        sess = requests.Session()
        sess.headers.update({"User-Agent": POLITE_USER_AGENT, "Connection": "close"})
        if mode == "proxy" and proxy_token:
            sess.headers["X-Relay-Token"] = proxy_token

        no_retry = Retry(total=0, connect=0, read=0, redirect=2)
        if mode == "tls12_ipv4":
            sess.mount("https://", TLS12SecLevel1Adapter(max_retries=no_retry))
        else:
            sess.mount("https://", HTTPAdapter(max_retries=no_retry))
            sess.mount("http://", HTTPAdapter(max_retries=no_retry))

        t0 = time.time()
        try:
            with _IPv4OnlyContext():
                resp = sess.get(
                    test_url,
                    timeout=(timeout_sec, timeout_sec + 4.0),
                    verify=(mode == "proxy"),
                )
            elapsed = time.time() - t0
            if resp.status_code == 200 and ("<a " in resp.text.lower() or "202" in resp.text):
                msg = f"{label} で接続成功 ({elapsed:.2f}秒)"
                print(f"[RISH Transport] ✅ {msg}", flush=True)
                return mode, msg
            errors.append(f"{mode}: HTTP {resp.status_code} ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            short_err = f"{type(exc).__name__}: {str(exc)[:110]}"
            print(f"[RISH Transport] ⚠️ {label} 失敗 ({elapsed:.1f}s) -> {short_err}", flush=True)
            errors.append(f"{mode} -> {short_err}")
        finally:
            sess.close()

    return "unreachable", " / ".join(errors)


def install_requests_rish_hook(mode: str) -> None:
    """
    `requests.Session.request` をフックし、既存75スクリプトを1行も変更することなく
    RISH 向けの全リクエストを選択済みトランスポート＆適正タイムアウトで実行する。
    """
    if getattr(requests.Session, "_jma_rish_hooked", False):
        return

    force_ipv4_globally()
    proxy_url = os.environ.get("RISH_PROXY_URL", "").strip()
    proxy_token = os.environ.get("RISH_PROXY_TOKEN", "").strip()
    orig_request = requests.Session.request

    fast_retry = Retry(
        total=2,
        connect=1,
        read=2,
        backoff_factor=1.0,
        status_forcelist=[500, 502, 503, 504],
    )
    tls12_adapter = TLS12SecLevel1Adapter(max_retries=fast_retry)
    plain_adapter = HTTPAdapter(max_retries=fast_retry)

    last_req_ts = [0.0]

    def _patched_request(self: requests.Session, method: str, url: str, **kwargs: Any):
        url_str = str(url)
        if RISH_HOST in url_str:
            # サーバー負荷軽減のため連続リクエスト間に最小 0.25 秒の間隔を確保
            gap = time.time() - last_req_ts[0]
            if gap < 0.25:
                time.sleep(0.25 - gap)

            new_url = rewrite_rish_url(url_str, mode, proxy_base_url=proxy_url)

            # 45秒×6回=270秒もの長時間ハングを防ぐため接続タイムアウトを最大12秒に制限
            cur_timeout = kwargs.get("timeout")
            is_stream = bool(kwargs.get("stream"))
            read_to = 150.0 if is_stream else 30.0
            if cur_timeout is None:
                kwargs["timeout"] = (12.0, read_to)
            elif isinstance(cur_timeout, tuple) and len(cur_timeout) == 2:
                kwargs["timeout"] = (min(float(cur_timeout[0]), 12.0), max(float(cur_timeout[1]), 25.0))
            elif isinstance(cur_timeout, (int, float)):
                kwargs["timeout"] = (min(float(cur_timeout), 12.0), max(float(cur_timeout), 25.0))

            headers = dict(self.headers or {})
            if kwargs.get("headers"):
                headers.update(kwargs["headers"])
            headers.setdefault("User-Agent", POLITE_USER_AGENT)

            if mode == "proxy" and proxy_token:
                headers["X-Relay-Token"] = proxy_token
                kwargs["verify"] = True
            elif mode == "tls12_ipv4":
                self.mount(f"https://{RISH_HOST}", tls12_adapter)
                kwargs["verify"] = False
            elif mode == "http_ipv4":
                self.mount(f"http://{RISH_HOST}", plain_adapter)
                kwargs.pop("verify", None)
            else:
                self.mount(f"https://{RISH_HOST}", plain_adapter)

            kwargs["headers"] = headers
            url_str = new_url
            last_req_ts[0] = time.time()

        return orig_request(self, method, url_str, **kwargs)

    requests.Session.request = _patched_request  # type: ignore[assignment]
    setattr(requests.Session, "_jma_rish_hooked", True)
