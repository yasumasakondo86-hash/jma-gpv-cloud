"""
Google Drive API v3 並列アップローダー (MP4動画 ＋ 全フレーム個別PNG保存)

個人 Google アカウントの OAuth 2.0 リフレッシュトークンを使用し、
外部ライブラリ不要（標準 `urllib` + `requests` のみ）で高速・安定に
MP4動画および全フレームPNG画像を Google ドライブへ個別アップロードします。

保存先フォルダ階層:
  マイドライブ / <root_folder_name> / <YYYY-MM-DD_HHUTC_MODEL> / <script_stem> /
      ├── <YYYYMMDDHHMMSS>_<script>.mp4
      └── frames /
          ├── frame_000.png
          ├── frame_001.png
          └── ...
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import mimetypes
import os
import pathlib
import threading
import time
from typing import Callable

import requests

OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"


@dataclasses.dataclass
class UploadedScriptAssets:
    """1スクリプト分の Google Drive アップロード結果 URL 群"""

    run_folder_id: str
    run_folder_url: str
    script_folder_id: str
    script_folder_url: str
    mp4_file_id: str | None
    mp4_url: str | None
    frames_folder_id: str | None
    frames_folder_url: str | None
    uploaded_png_count: int


class GoogleDriveUploader:
    """OAuth 2.0 リフレッシュトークン方式の Google Drive 高速並列アップローダー"""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        root_folder_name: str = "JMA_GPV_Output",
        root_folder_id: str | None = None,
        max_workers: int = 6,
    ) -> None:
        self.client_id = client_id.strip()
        self.client_secret = client_secret.strip()
        self.refresh_token = refresh_token.strip()
        self.root_folder_name = root_folder_name.strip() or "JMA_GPV_Output"
        self.explicit_root_id = (root_folder_id or "").strip() or None
        self.max_workers = max(1, min(max_workers, 10))

        self._token_lock = threading.Lock()
        self._folder_lock = threading.Lock()
        self._access_token: str | None = None
        self._token_expiry: float = 0.0
        self._folder_cache: dict[tuple[str, str], str] = {}

    @classmethod
    def from_env(cls) -> GoogleDriveUploader | None:
        """環境変数 (GitHub Secrets) からアップローダーを初期化する。未設定時は None を返す。"""
        cid = os.environ.get("GDRIVE_CLIENT_ID", "").strip()
        csec = os.environ.get("GDRIVE_CLIENT_SECRET", "").strip()
        rtok = os.environ.get("GDRIVE_REFRESH_TOKEN", "").strip()
        if not (cid and csec and rtok):
            return None
        root_name = os.environ.get("GDRIVE_ROOT_FOLDER_NAME", "JMA_GPV_Output").strip()
        root_id = os.environ.get("GDRIVE_ROOT_FOLDER_ID", "").strip() or None
        return cls(
            client_id=cid,
            client_secret=csec,
            refresh_token=rtok,
            root_folder_name=root_name,
            root_folder_id=root_id,
        )

    def _get_access_token(self, force_refresh: bool = False) -> str:
        with self._token_lock:
            now = time.time()
            if not force_refresh and self._access_token and now < self._token_expiry - 60:
                return self._access_token

            resp = requests.post(
                OAUTH_TOKEN_URL,
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "refresh_token": self.refresh_token,
                    "grant_type": "refresh_token",
                },
                timeout=30,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Google Drive OAuth トークン更新に失敗しました (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            payload = resp.json()
            self._access_token = payload["access_token"]
            self._token_expiry = now + float(payload.get("expires_in", 3600))
            return self._access_token

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        data: bytes | None = None,
        json_body: dict | None = None,
        max_retries: int = 5,
    ) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            token = self._get_access_token(force_refresh=(attempt > 1 and last_exc is None))
            req_headers = {"Authorization": f"Bearer {token}"}
            if headers:
                req_headers.update(headers)
            try:
                resp = requests.request(
                    method,
                    url,
                    params=params,
                    headers=req_headers,
                    data=data,
                    json=json_body,
                    timeout=(30, 180),
                )
                if resp.status_code == 401 and attempt < max_retries:
                    self._get_access_token(force_refresh=True)
                    continue
                if resp.status_code in (403, 429, 500, 502, 503, 504) and attempt < max_retries:
                    wait_s = min(2.0 * (1.8 ** (attempt - 1)), 25.0)
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                return resp
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    wait_s = min(2.0 * (1.8 ** (attempt - 1)), 25.0)
                    time.sleep(wait_s)
                else:
                    raise
        raise RuntimeError(f"Google Drive API request failed: {last_exc}")

    def ensure_folder(self, name: str, parent_id: str = "root") -> str:
        """指定した親フォルダ配下に同名フォルダが存在すれば再利用し、なければ新規作成して ID を返す。"""
        cache_key = (parent_id, name)
        with self._folder_lock:
            if cache_key in self._folder_cache:
                return self._folder_cache[cache_key]

            escaped_name = name.replace("\\", "\\\\").replace("'", "\\'")
            q = (
                f"name = '{escaped_name}' and "
                f"mimeType = '{FOLDER_MIME}' and "
                f"'{parent_id}' in parents and "
                "trashed = false"
            )
            resp = self._request_with_retry(
                "GET",
                DRIVE_FILES_URL,
                params={"q": q, "fields": "files(id, name)", "pageSize": 5},
            )
            files = resp.json().get("files", [])
            if files:
                folder_id = files[0]["id"]
            else:
                create_resp = self._request_with_retry(
                    "POST",
                    DRIVE_FILES_URL,
                    params={"fields": "id"},
                    json_body={
                        "name": name,
                        "mimeType": FOLDER_MIME,
                        "parents": [parent_id],
                    },
                )
                folder_id = create_resp.json()["id"]

            self._folder_cache[cache_key] = folder_id
            return folder_id

    def get_root_folder_id(self) -> str:
        if self.explicit_root_id:
            return self.explicit_root_id
        return self.ensure_folder(self.root_folder_name, parent_id="root")

    def upload_single_file(
        self,
        local_path: str | os.PathLike[str],
        parent_id: str,
        remote_name: str | None = None,
        overwrite_existing: bool = True,
    ) -> tuple[str, str]:
        """
        単一ファイルを Resumable Upload 方式で Google Drive にアップロードし、
        (file_id, web_view_url) を返す。同名ファイルがある場合は上書き更新する。
        """
        fpath = pathlib.Path(local_path)
        fname = remote_name or fpath.name
        mime_type, _ = mimetypes.guess_type(fname)
        if not mime_type:
            mime_type = "video/mp4" if fname.lower().endswith(".mp4") else "application/octet-stream"

        file_bytes = fpath.read_bytes()
        existing_id: str | None = None

        if overwrite_existing:
            escaped_name = fname.replace("\\", "\\\\").replace("'", "\\'")
            q = f"name = '{escaped_name}' and '{parent_id}' in parents and trashed = false"
            search_resp = self._request_with_retry(
                "GET",
                DRIVE_FILES_URL,
                params={"q": q, "fields": "files(id)", "pageSize": 1},
            )
            found = search_resp.json().get("files", [])
            if found:
                existing_id = found[0]["id"]

        # Resumable upload セッション開始
        if existing_id:
            init_url = f"{DRIVE_UPLOAD_URL}/{existing_id}"
            init_method = "PATCH"
            meta_body: dict = {"name": fname}
        else:
            init_url = DRIVE_UPLOAD_URL
            init_method = "POST"
            meta_body = {"name": fname, "parents": [parent_id]}

        init_resp = self._request_with_retry(
            init_method,
            init_url,
            params={"uploadType": "resumable", "fields": "id, webViewLink"},
            headers={
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(len(file_bytes)),
                "Content-Type": "application/json; charset=UTF-8",
            },
            data=json.dumps(meta_body).encode("utf-8"),
        )
        session_uri = init_resp.headers["Location"]

        # チャンク一括送信
        put_resp = self._request_with_retry(
            "PUT",
            session_uri,
            headers={
                "Content-Type": mime_type,
                "Content-Length": str(len(file_bytes)),
            },
            data=file_bytes,
        )
        info = put_resp.json()
        fid = info["id"]
        view_url = info.get("webViewLink") or f"https://drive.google.com/file/d/{fid}/view"
        return fid, view_url

    def upload_script_outputs(
        self,
        *,
        run_folder_name: str,
        script_folder_name: str,
        mp4_path: str | None,
        png_paths: list[str],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> UploadedScriptAssets:
        """
        1スクリプト分の生成結果 (MP4動画 ＋ 全フレーム個別PNG画像) を
        Google ドライブの整理済みフォルダへ並列アップロードする。
        """
        root_id = self.get_root_folder_id()
        run_folder_id = self.ensure_folder(run_folder_name, parent_id=root_id)
        script_folder_id = self.ensure_folder(script_folder_name, parent_id=run_folder_id)

        mp4_file_id: str | None = None
        mp4_url: str | None = None
        if mp4_path and os.path.isfile(mp4_path):
            mp4_file_id, mp4_url = self.upload_single_file(mp4_path, parent_id=script_folder_id)

        valid_pngs = [p for p in png_paths if os.path.isfile(p)]
        frames_folder_id: str | None = None
        uploaded_pngs = 0

        if valid_pngs:
            frames_folder_id = self.ensure_folder("frames", parent_id=script_folder_id)
            total_pngs = len(valid_pngs)

            def _upload_one(png_file: str) -> str:
                fid, _ = self.upload_single_file(
                    png_file,
                    parent_id=frames_folder_id,  # type: ignore[arg-type]
                    overwrite_existing=True,
                )
                return fid

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = [pool.submit(_upload_one, p) for p in valid_pngs]
                for fut in concurrent.futures.as_completed(futures):
                    _ = fut.result()
                    uploaded_pngs += 1
                    if on_progress and (uploaded_pngs == total_pngs or uploaded_pngs % 10 == 0):
                        on_progress(uploaded_pngs, total_pngs)

        return UploadedScriptAssets(
            run_folder_id=run_folder_id,
            run_folder_url=f"https://drive.google.com/drive/folders/{run_folder_id}",
            script_folder_id=script_folder_id,
            script_folder_url=f"https://drive.google.com/drive/folders/{script_folder_id}",
            mp4_file_id=mp4_file_id,
            mp4_url=mp4_url,
            frames_folder_id=frames_folder_id,
            frames_folder_url=(
                f"https://drive.google.com/drive/folders/{frames_folder_id}" if frames_folder_id else None
            ),
            uploaded_png_count=uploaded_pngs,
        )
