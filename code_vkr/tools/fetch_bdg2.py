"""Fetch official BDG2 LFS objects at a pinned commit and verify every byte.

The shallow pointer-only checkout is used to discover files, NOT as the data.
No Kaggle account or GitHub API token is required. Existing files are rehashed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/buds-lab/building-data-genome-project-2.git"
COMMIT = "9b97ccbe90096aff42ed4fd6493bf7ae692d7118"


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_one(item, destination):
    path = destination / item["path"]
    if path.exists() and path.stat().st_size == item["bytes"] and file_hash(path) == item["sha256"]:
        print("verified", item["path"], flush=True)
        return item
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        try:
            with requests.get(item["url"], stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                h = sha256()
                size = 0
                with partial.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
                        h.update(chunk)
                        size += len(chunk)
            if size != item["bytes"] or h.hexdigest() != item["sha256"]:
                raise ValueError(f"LFS integrity mismatch: {item['path']}")
            partial.replace(path)
            print("downloaded", item["path"], size, flush=True)
            return item
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    checkout = ROOT / "data/bdg2_repository"
    destination = ROOT / "data/bdg2"
    if not checkout.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1", REPO, str(checkout)], check=True)
    if git(checkout, "rev-parse", "HEAD") != COMMIT:
        subprocess.run(["git", "-C", str(checkout), "fetch", "--depth", "1", "origin", COMMIT], check=True)
    files = git(checkout, "ls-tree", "-r", "--name-only", COMMIT, "data").splitlines()
    items = []
    for name in files:
        if "/kaggle/" in name or not name.endswith(".csv"):
            continue
        pointer = git(checkout, "show", f"{COMMIT}:{name}")
        lines = pointer.splitlines()
        if not lines[0].startswith("version https://git-lfs.github.com/spec/"):
            raise ValueError(f"Expected LFS pointer: {name}")
        digest = next(line.split("sha256:", 1)[1] for line in lines if line.startswith("oid "))
        size = int(next(line[5:] for line in lines if line.startswith("size ")))
        items.append(dict(path=name.removeprefix("data/"), sha256=digest, bytes=size,
                          url=f"https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/{COMMIT}/{name}"))
    destination.mkdir(parents=True, exist_ok=True)
    print("planned files", len(items), "bytes", sum(i["bytes"] for i in items), flush=True)
    # Save the plan before network transfer; incomplete downloads have no receipt.
    manifest = dict(repository=REPO, commit=COMMIT, files=items)
    (destination / "download_plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda item: fetch_one(item, destination), items))
    for name in ["README.md", "LICENSE"]:
        (destination / name).write_text(git(checkout, "show", f"{COMMIT}:{name}") + "\n", encoding="utf-8")
    manifest["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["license_note"] = "Preserved verbatim upstream LICENSE (Attribution-ShareAlike 4.0); verify terms for redistribution."
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("all LFS hashes verified", flush=True)


if __name__ == "__main__":
    main()
