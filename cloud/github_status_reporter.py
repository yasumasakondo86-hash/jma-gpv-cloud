"""
GitHub Actions 実行中のリアルタイム進捗・完了後の Google Drive 直リンクを
専用ブランチ (`gpv-status`) 上の JSON として更新するレポーター。

- `main` ブランチのコミット履歴は一切汚しません。
- Android PWA からは `GET /repos/{owner}/{repo}/contents/index.json?ref=gpv-status` で
  CORS 制約なく即座に進捗および Google ドライブ保存先 URL を取得できます。
"""

from __future__ import annotations

import base64
import json
import os
import time
from typing import Any

import requests

GITHUB_API_BASE = "https://api.github.com"
STATUS_BRANCH = "gpv-status"


class GitHubStatusReporter:
    def __init__(self, repo: str, token: str, run_id: str) -> None:
        self.repo = repo.strip()
        self.token = token.strip()
        self.run_id = str(run_id).strip()
        self._branch_ready = False
        self._last_push_ts = 0.0

    @classmethod
    def from_env(cls) -> GitHubStatusReporter | None:
        repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
        if not (repo and token and run_id):
            return None
        return cls(repo=repo, token=token, run_id=run_id)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _ensure_status_branch(self) -> bool:
        if self._branch_ready:
            return True
        try:
            ref_url = f"{GITHUB_API_BASE}/repos/{self.repo}/git/ref/heads/{STATUS_BRANCH}"
            r = requests.get(ref_url, headers=self._headers(), timeout=15)
            if r.status_code == 200:
                self._branch_ready = True
                return True

            # 空のツリーと孤立コミット (orphan commit) を API だけで作成して main と完全分離
            blob_r = requests.post(
                f"{GITHUB_API_BASE}/repos/{self.repo}/git/blobs",
                headers=self._headers(),
                json={"content": '{"runs": []}\n', "encoding": "utf-8"},
                timeout=15,
            )
            blob_r.raise_for_status()
            blob_sha = blob_r.json()["sha"]

            tree_r = requests.post(
                f"{GITHUB_API_BASE}/repos/{self.repo}/git/trees",
                headers=self._headers(),
                json={
                    "tree": [
                        {
                            "path": "index.json",
                            "mode": "100644",
                            "type": "blob",
                            "sha": blob_sha,
                        }
                    ]
                },
                timeout=15,
            )
            tree_r.raise_for_status()
            tree_sha = tree_r.json()["sha"]

            commit_r = requests.post(
                f"{GITHUB_API_BASE}/repos/{self.repo}/git/commits",
                headers=self._headers(),
                json={
                    "message": "Initialize gpv-status orphan branch",
                    "tree": tree_sha,
                    "parents": [],
                },
                timeout=15,
            )
            commit_r.raise_for_status()
            commit_sha = commit_r.json()["sha"]

            create_ref = requests.post(
                f"{GITHUB_API_BASE}/repos/{self.repo}/git/refs",
                headers=self._headers(),
                json={"ref": f"refs/heads/{STATUS_BRANCH}", "sha": commit_sha},
                timeout=15,
            )
            if create_ref.status_code in (200, 201, 422):
                self._branch_ready = True
                return True
        except Exception as exc:
            print(f"[StatusReporter] Warning: failed to ensure {STATUS_BRANCH} branch: {exc}")
        return False

    def _get_file_json(self, path: str) -> tuple[dict[str, Any] | None, str | None]:
        url = f"{GITHUB_API_BASE}/repos/{self.repo}/contents/{path}"
        r = requests.get(url, headers=self._headers(), params={"ref": STATUS_BRANCH}, timeout=15)
        if r.status_code == 404:
            return None, None
        r.raise_for_status()
        body = r.json()
        raw = base64.b64decode(body.get("content", "")).decode("utf-8", errors="replace")
        return json.loads(raw), body.get("sha")

    def _put_file_json(self, path: str, payload: dict[str, Any], message: str) -> bool:
        if not self._ensure_status_branch():
            return False
        url = f"{GITHUB_API_BASE}/repos/{self.repo}/contents/{path}"
        content_b64 = base64.b64encode(
            (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        ).decode("ascii")

        for _ in range(3):
            _, sha = self._get_file_json(path)
            req_body: dict[str, Any] = {
                "message": message,
                "content": content_b64,
                "branch": STATUS_BRANCH,
            }
            if sha:
                req_body["sha"] = sha
            r = requests.put(url, headers=self._headers(), json=req_body, timeout=20)
            if r.status_code in (200, 201):
                return True
            if r.status_code == 409:
                time.sleep(0.8)
                continue
            print(f"[StatusReporter] Warning: PUT {path} returned HTTP {r.status_code}")
            return False
        return False

    def update_run_progress(self, state: dict[str, Any], *, force: bool = False, min_interval_sec: float = 12.0) -> None:
        now = time.time()
        if not force and (now - self._last_push_ts) < min_interval_sec:
            return
        self._last_push_ts = now
        try:
            self._put_file_json(
                f"runs/{self.run_id}.json",
                state,
                message=f"Update progress for run {self.run_id}",
            )
        except Exception as exc:
            print(f"[StatusReporter] Progress push skipped: {exc}")

    def record_final_summary(self, final_state: dict[str, Any], max_history: int = 35) -> None:
        try:
            self._put_file_json(
                f"runs/{self.run_id}.json",
                final_state,
                message=f"Finalize run {self.run_id}",
            )
            existing, _ = self._get_file_json("index.json")
            runs_list: list[dict[str, Any]] = []
            if isinstance(existing, dict) and isinstance(existing.get("runs"), list):
                runs_list = [r for r in existing["runs"] if str(r.get("run_id")) != self.run_id]

            compact_entry = {
                "run_id": self.run_id,
                "started_at": final_state.get("started_at"),
                "finished_at": final_state.get("finished_at"),
                "status": final_state.get("status"),
                "init_arg": final_state.get("init_arg"),
                "detected_base_times": final_state.get("detected_base_times", []),
                "total_scripts": final_state.get("total_scripts", 0),
                "succeeded_scripts": final_state.get("succeeded_scripts", 0),
                "elapsed_sec": final_state.get("elapsed_sec", 0),
                "drive_run_folder_urls": final_state.get("drive_run_folder_urls", []),
                "results": final_state.get("results", []),
            }
            runs_list.insert(0, compact_entry)
            runs_list = runs_list[:max_history]

            self._put_file_json(
                "index.json",
                {"updated_at": final_state.get("finished_at"), "runs": runs_list},
                message=f"Record run {self.run_id} in index.json",
            )
        except Exception as exc:
            print(f"[StatusReporter] Final summary push warning: {exc}")

    def publish_rish_status(self, rish_payload: dict[str, Any]) -> None:
        try:
            self._put_file_json(
                "rish_latest.json",
                rish_payload,
                message="Update latest RISH availability summary",
            )
        except Exception as exc:
            print(f"[StatusReporter] RISH status push warning: {exc}")
