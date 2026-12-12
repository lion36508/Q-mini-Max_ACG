#!/usr/bin/env python3
"""Import every file from the complete SECE-Ω history ZIP into a GitHub branch.

Uploads the original archive plus every source/report/notebook as a browsable
file under research/sece_omega/history/. The target branch is isolated; main is
never modified. Token is read from GITHUB_TOKEN or a hidden prompt.
"""
from __future__ import annotations
import base64, concurrent.futures, getpass, hashlib, io, json, os, sys, time, zipfile
from pathlib import PurePosixPath
import requests

REPO = "lion36508/Q-mini-Max_ACG"
BRANCH = "integration/sece-omega-apex-import"
DEST_ROOT = "research/sece_omega"
ARCHIVE_DEST = f"{DEST_ROOT}/SECE-OMEGA-COMPLETE-HISTORY.zip"
EXPECTED_SHA256 = "30c3a78924864d7d40cb99e35c736b5846d6196d20bda18213b92acb03976cfa"
API = "https://api.github.com"


def api_request(session, method, url, **kwargs):
    for attempt in range(6):
        response = session.request(method, url, timeout=180, **kwargs)
        if response.status_code in (403, 429, 500, 502, 503, 504) and attempt < 5:
            time.sleep(min(2 ** attempt, 20))
            continue
        response.raise_for_status()
        return response
    raise RuntimeError("GitHub API retry limit reached")


def main():
    archive_path = sys.argv[1] if len(sys.argv) > 1 else "SECE-OMEGA-COMPLETE-HISTORY.zip"
    raw = open(archive_path, "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"Archive SHA-256 mismatch: expected {EXPECTED_SHA256}, got {digest}")

    zf = zipfile.ZipFile(io.BytesIO(raw))
    bad_member = zf.testzip()
    if bad_member:
        raise SystemExit(f"ZIP integrity failure at: {bad_member}")

    files = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or not name.startswith("history/"):
            raise ValueError(f"Unsafe or unexpected archive member: {name}")
        files.append((f"{DEST_ROOT}/{name}", zf.read(info)))
    if len(files) != 125:
        raise SystemExit(f"Expected 125 historical files, found {len(files)}")
    files.append((ARCHIVE_DEST, raw))

    token = os.environ.get("GITHUB_TOKEN") or getpass.getpass("GitHub fine-grained token (hidden): ").strip()
    if not token:
        raise SystemExit("GitHub token is required.")
    session = requests.Session()
    session.headers.update({
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    })

    api_request(session, "GET", f"{API}/repos/{REPO}")
    ref_url = f"{API}/repos/{REPO}/git/ref/heads/{BRANCH}"
    branch_ref = api_request(session, "GET", ref_url).json()
    parent_sha = branch_ref["object"]["sha"]
    base_tree_sha = api_request(
        session, "GET", f"{API}/repos/{REPO}/git/commits/{parent_sha}"
    ).json()["tree"]["sha"]

    def create_blob(item):
        path, payload = item
        encoded = base64.b64encode(payload).decode("ascii")
        blob = api_request(
            session, "POST", f"{API}/repos/{REPO}/git/blobs",
            json={"content": encoded, "encoding": "base64"},
        ).json()
        return {"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        tree_entries = list(executor.map(create_blob, files))

    tree_sha = api_request(
        session, "POST", f"{API}/repos/{REPO}/git/trees",
        json={"base_tree": base_tree_sha, "tree": tree_entries},
    ).json()["sha"]

    commit_sha = api_request(
        session, "POST", f"{API}/repos/{REPO}/git/commits",
        json={
            "message": "research(sece): import complete SECE-Ω history and browsable source tree",
            "tree": tree_sha,
            "parents": [parent_sha],
        },
    ).json()["sha"]

    # Fast-forward only: a moved branch causes a safe rejection; no force push.
    api_request(session, "PATCH", ref_url, json={"sha": commit_sha, "force": False})
    verified = api_request(
        session, "GET", f"{API}/repos/{REPO}/git/trees/{tree_sha}?recursive=1"
    ).json()
    prefix = f"{DEST_ROOT}/history/"
    imported = [entry for entry in verified.get("tree", []) if entry.get("path", "").startswith(prefix)]
    if len(imported) != 125:
        raise RuntimeError(f"Post-upload tree verification failed: {len(imported)} of 125 files visible")

    # Confirm the branch points to the just-created commit.
    after = api_request(session, "GET", ref_url).json()["object"]["sha"]
    if after != commit_sha:
        raise RuntimeError("Branch head does not match the imported commit")

    print(json.dumps({
        "status": "all_history_files_uploaded_and_verified",
        "repository": REPO,
        "branch": BRANCH,
        "commit": commit_sha,
        "historical_files_imported": len(imported),
        "archive_also_stored": ARCHIVE_DEST,
        "archive_size_bytes": len(raw),
        "archive_sha256": digest,
        "history_folder_url": f"https://github.com/{REPO}/tree/{BRANCH}/{DEST_ROOT}/history",
        "main_modified": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
