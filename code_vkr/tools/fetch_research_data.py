"""Public research-data intake with pinned revisions, hashes and bounded downloads."""
import argparse
from hashlib import sha256, md5
from pathlib import Path, PurePosixPath
import json
import time
import zipfile
import requests

ROOT = Path(__file__).resolve().parents[1] / "data"


def download(url, path, expected_size=None, expected_md5=None, max_bytes=2_000_000_000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_suffix(path.suffix + ".download.json")
    if path.exists() and receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["url"] == url and sha256(path.read_bytes()).hexdigest() == saved["sha256"]:
            return saved
    temporary = path.with_suffix(path.suffix + ".partial")
    h, m, count, last = sha256(), md5(), 0, time.monotonic()
    with requests.get(url, stream=True, timeout=(30, 60)) as response:
        response.raise_for_status()
        if int(response.headers.get("Content-Length", 0)) > max_bytes:
            raise ValueError("Download exceeds declared per-file limit")
        with temporary.open("wb") as output:
            for block in response.iter_content(1024 * 1024):
                if not block:
                    continue
                count += len(block)
                if count > max_bytes:
                    raise ValueError("Download exceeds per-file limit")
                output.write(block)
                h.update(block)
                m.update(block)
                if time.monotonic() - last > 25:
                    print(f"{path.name}: {count / 1e6:.1f} MB", flush=True)
                    last = time.monotonic()
    if expected_size is not None and count != expected_size:
        raise ValueError("Unexpected download size")
    if expected_md5 and m.hexdigest() != expected_md5:
        raise ValueError("Publisher checksum differs")
    temporary.replace(path)
    saved = dict(url=url, bytes=count, sha256=h.hexdigest(), md5=m.hexdigest())
    receipt.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(f"Saved {path}: {count / 1e6:.1f} MB", flush=True)
    return saved


def heew():
    response = requests.get("https://api.figshare.com/v2/articles/28425647", timeout=40)
    response.raise_for_status()
    metadata = response.json()
    root = ROOT / "heew"
    root.mkdir(parents=True, exist_ok=True)
    (root / "publisher_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    file = next(f for f in metadata["files"] if f["name"].endswith(".zip"))
    archive = root / file["name"]
    download(file["download_url"], archive, file["size"], file.get("computed_md5"))
    with zipfile.ZipFile(archive) as z:
        listing = []
        for item in z.infolist():
            parts = PurePosixPath(item.filename).parts
            if item.is_dir() or "__MACOSX" in parts or not item.filename.lower().endswith((".csv", ".txt", ".md", ".json")):
                continue
            destination = (root / "extracted" / Path(*parts)).resolve()
            if not destination.is_relative_to((root / "extracted").resolve()):
                raise ValueError("Unsafe archive path")
            destination.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(item)
            destination.write_bytes(data)
            listing.append(dict(path=str(destination.relative_to(root)), bytes=len(data), sha256=sha256(data).hexdigest()))
        (root / "files.json").write_text(json.dumps(listing, indent=2), encoding="utf-8")
    print(f"HEEW extracted {len(listing)} data/document files", flush=True)


def rescast_metadata():
    root = ROOT / "rescast"
    root.mkdir(parents=True, exist_ok=True)
    repo = "Jainam03/RESCAST-100k"
    path = root / "revision.json"
    if path.exists():
        revision = json.loads(path.read_text())["revision"]
    else:
        r = requests.get("https://huggingface.co/api/datasets/" + repo, timeout=40)
        r.raise_for_status()
        revision = r.json()["sha"]
        path.write_text(json.dumps(dict(repository=repo, revision=revision), indent=2))
    for name in ("README.md", "manifest.parquet", "house_features_rescast-100k.parquet", "resstock_data_metadata.txt"):
        download(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}", root / name)


def heapo_original():
    root = ROOT / "heapo_original"
    root.mkdir(parents=True, exist_ok=True)
    response = requests.get("https://zenodo.org/api/records/15056919", timeout=40)
    response.raise_for_status()
    metadata = response.json()
    (root / "publisher_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    file = next(f for f in metadata["files"] if f["key"] == "heapo_data.zip")
    checksum_type, checksum = file["checksum"].split(":", 1)
    if checksum_type != "md5":
        raise ValueError("Unrecognized publisher checksum")
    download(file["links"]["self"], root / file["key"], file["size"], checksum)
    # Retain the archive; don't automatically expand its >5 GB of observations.
    print("HEAPO original archive verified; extract only the files needed by the registered study.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["heew", "rescast-metadata", "heapo-original"])
    args = parser.parse_args()
    {"heew": heew, "rescast-metadata": rescast_metadata, "heapo-original": heapo_original}[args.dataset]()
