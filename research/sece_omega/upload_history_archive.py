#!/usr/bin/env python3
"""Upload the SECE-OMEGA-COMPLETE-HISTORY.zip archive to the SECE integration branch.

Requires: Python 3.9+, requests.
Create a fine-grained GitHub token restricted to lion36508/Q-mini-Max_ACG
with Contents: Read and write. Supply it through GITHUB_TOKEN or a hidden prompt.
Never commit or paste the token into source control/chat.
"""
from __future__ import annotations

import base64
import getpass
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

import requests

REPO = "lion36508/Q-mini-Max_ACG"
BRANCH = "integration/sece-omega-apex-import"
DEST = "research/sece_omega/SECE-OMEGA-COMPLETE-HISTORY.zip"
EXPECTED_SHA256 = "30c3a78924864d7d40cb99e35c736b5846d6196d20bda18213b92acb03976cfa"
API = "https://api.github.com"


def main() -> int:
    archive = Path(sys.argv[1] if len(sys.argv) > 1 else "SECE-OMEGA-COMPLETE-HISTORY.zip")
    if not archive.is_file():
        raise SystemExit(f"Archive not found: {archive}")
    data = archive.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 mismatch: expected {EXPECTED_SHA256}, got {digest}")

    token = os.environ.get("GITHUB_TOKEN") or getpass.getpass("GitHub token (hidden): ")
    if not token:
        raise SystemExit("GitHub token is required.")

    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    session = requests.Session()
    session.headers.update(headers)

    repo = session.get(f"{API}/repos/{REPO}", timeout=30)
    repo.raise_for_status()
    ref = quote(BRANCH, safe="")
    branch = session.get(f"{API}/repos/{REPO}/git/ref/heads/{ref}", timeout=30)
    branch.raise_for_status()
    before_sha = branch.json()["object"]["sha"]

    url = f"{API}/repos/{REPO}/contents/{DEST}"
    existing = session.get(url, params={"ref": BRANCH}, timeout=30)
    body = {
        "message": "research(sece): import complete project history archive",
        "content": base64.b64encode(data).decode("ascii"),
        "branch": BRANCH,
    }
    if existing.status_code == 200:
        body["sha"] = existing.json()["sha"]
    elif existing.status_code != 404:
        existing.raise_for_status()

    put = session.put(url, json=body, timeout=120)
    put.raise_for_status()
    commit_sha = put.json()["commit"]["sha"]

    verify = session.get(url, params={"ref": BRANCH}, timeout=30)
    verify.raise_for_status()
    meta = verify.json()
    if meta.get("size") != len(data):
        raise RuntimeError("GitHub returned a size mismatch after upload.")

    print(json.dumps({
        "status": "uploaded_and_verified",
        "repository": REPO,
        "branch": BRANCH,
        "path": DEST,
        "branch_head_before": before_sha,
        "commit": commit_sha,
        "size_bytes": meta["size"],
        "sha256": digest,
        "url": meta.get("html_url"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
