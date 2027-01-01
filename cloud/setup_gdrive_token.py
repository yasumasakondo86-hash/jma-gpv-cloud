"""
Google ドライブ自動保存用 OAuth 2.0 リフレッシュトークン取得ツール (初回1回のみPCで実行)

Google Cloud Console で作成した「デスクトップ アプリ」用の OAuth クライアント JSON
(`client_secret_*.json`) を使い、ブラウザで Google アカウント認可を行って
GitHub Secrets に登録するための3つの値を画面に表示します:
  1. GDRIVE_CLIENT_ID
  2. GDRIVE_CLIENT_SECRET
  3. GDRIVE_REFRESH_TOKEN

使い方 (Windows PowerShell / コマンドプロンプト):
    python cloud/setup_gdrive_token.py path/to/client_secret.json
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import pathlib
import secrets
import sys
import urllib.parse
import webbrowser
import base64

import requests

AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
# アプリ自身が作成するフォルダ・ファイルのみにアクセスを限定する安全な非機密スコープ
DEFAULT_SCOPE = "https://www.googleapis.com/auth/drive.file"
FULL_DRIVE_SCOPE = "https://www.googleapis.com/auth/drive"


def load_client_credentials(json_path: pathlib.Path) -> tuple[str, str]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    block = data.get("installed") or data.get("web")
    if not block:
        raise ValueError("JSON内に 'installed' または 'web' クライアント情報が見つかりません。「デスクトップ アプリ」用のJSONを指定してください。")
    client_id = block.get("client_id", "").strip()
    client_secret = block.get("client_secret", "").strip()
    if not (client_id and client_secret):
        raise ValueError("client_id または client_secret が空です。")
    return client_id, client_secret


def run_local_oauth_flow(client_id: str, client_secret: str, scope: str, port: int = 8765) -> str:
    state_token = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
        .decode("ascii")
        .rstrip("=")
    )
    redirect_uri = f"http://127.0.0.1:{port}/"
    captured: dict[str, str] = {}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "error" in qs:
                captured["error"] = qs["error"][0]
            if "code" in qs:
                captured["code"] = qs["code"][0]
            if "state" in qs:
                captured["state"] = qs["state"][0]

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            msg = (
                "<h2>✅ Google ドライブ連携の認証が完了しました！</h2>"
                "<p>このブラウザタブを閉じて、元のターミナル（黒い画面）に戻ってください。</p>"
            )
            self.wfile.write(msg.encode("utf-8"))

        def log_message(self, format, *args):  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", port), _CallbackHandler)
    actual_port = server.server_port
    redirect_uri = f"http://127.0.0.1:{actual_port}/"

    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": scope,
        "access_type": "offline",
        "prompt": "consent",
        "state": state_token,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    auth_url = f"{AUTH_ENDPOINT}?{urllib.parse.urlencode(params)}"

    print("\nブラウザを開いて Google アカウントでの許可画面を表示します...")
    print("もし自動で開かない場合は、以下の URL をブラウザに貼り付けて開いてください:\n")
    print(auth_url)
    print("\n認証完了を待機しています...")
    webbrowser.open(auth_url)

    while "code" not in captured and "error" not in captured:
        server.handle_request()
    server.server_close()

    if "error" in captured:
        raise RuntimeError(f"Google OAuth エラー: {captured['error']}")
    if captured.get("state") != state_token:
        raise RuntimeError("OAuth state が一致しません。")

    resp = requests.post(
        TOKEN_ENDPOINT,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "code": captured["code"],
            "code_verifier": code_verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
        },
        timeout=30,
    )
    resp.raise_for_status()
    token_data = resp.json()
    refresh_token = token_data.get("refresh_token", "").strip()
    if not refresh_token:
        raise RuntimeError("refresh_token が取得できませんでした。再度実行し、すべてのチェックボックスを許可してください。")
    return refresh_token


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Google Drive OAuth 2.0 Refresh Token Setup Tool")
    parser.add_argument(
        "client_secret_json",
        nargs="?",
        default="",
        help="Google Cloud Console からダウンロードした client_secret_*.json のパス",
    )
    parser.add_argument(
        "--full-drive-scope",
        action="store_true",
        help="既存の手動作成フォルダIDを指定する場合のみ drive フルスコープを使用",
    )
    args = parser.parse_args()

    json_path_str = args.client_secret_json.strip()
    if not json_path_str:
        print("Google Cloud Console からダウンロードした OAuth クライアント JSON ファイルのパスを入力してください:")
        json_path_str = input(">> ").strip().strip('"')

    json_path = pathlib.Path(json_path_str).expanduser().resolve()
    if not json_path.is_file():
        raise SystemExit(f"❌ ファイルが見つかりません: {json_path}")

    client_id, client_secret = load_client_credentials(json_path)
    scope = FULL_DRIVE_SCOPE if args.full_drive_scope else DEFAULT_SCOPE
    refresh_token = run_local_oauth_flow(client_id, client_secret, scope=scope)

    # 接続テスト (ルートフォルダ作成・確認)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gdrive_uploader import GoogleDriveUploader

    uploader = GoogleDriveUploader(
        client_id=client_id,
        client_secret=client_secret,
        refresh_token=refresh_token,
        root_folder_name="JMA_GPV_Output",
    )
    folder_id = uploader.get_root_folder_id()

    print("\n" + "=" * 75)
    print("🎉 Google ドライブ接続テスト成功！")
    print(f"📁 マイドライブ内に保存先フォルダを確認/作成しました: JMA_GPV_Output")
    print(f"   URL: https://drive.google.com/drive/folders/{folder_id}")
    print("=" * 75)
    print("\n以下の 3 つの値を GitHub リポジトリの [Settings] -> [Secrets and variables] -> [Actions]")
    print("の [New repository secret] にそれぞれコピー＆ペーストして登録してください:\n")
    print(f"[1] Name : GDRIVE_CLIENT_ID")
    print(f"    Value: {client_id}\n")
    print(f"[2] Name : GDRIVE_CLIENT_SECRET")
    print(f"    Value: {client_secret}\n")
    print(f"[3] Name : GDRIVE_REFRESH_TOKEN")
    print(f"    Value: {refresh_token}\n")
    print("=" * 75)
    print("※ セキュリティのため、ダウンロードした client_secret_*.json はGitにコミットしないでください（.gitignoreで除外済）。")


if __name__ == "__main__":
    main()
