from __future__ import annotations
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

FUNSD_URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[download] exists: {dst}")
        return
    print(f"[download] {url}")
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"[download] {done/1024/1024:.1f}/{total/1024/1024:.1f} MB", end="\r")
    print(f"\n[download] saved: {dst}")


def extract_funsd(zip_path: Path, out_dir: Path) -> None:
    if (out_dir / "training_data" / "annotations").exists() and (out_dir / "testing_data" / "annotations").exists():
        print(f"[extract] FUNSD already extracted: {out_dir}")
        return
    tmp = out_dir.parent / "_funsd_extract_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    print(f"[extract] {zip_path} -> {tmp}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(tmp)
    candidates = [tmp / "dataset", tmp]
    src = None
    for c in candidates:
        if (c / "training_data").exists() and (c / "testing_data").exists():
            src = c
            break
    if src is None:
        matches = list(tmp.rglob("training_data"))
        if matches:
            src = matches[0].parent
    if src is None:
        raise RuntimeError("Could not find FUNSD training_data/testing_data after extraction")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(src, out_dir)
    shutil.rmtree(tmp)
    print(f"[extract] ready: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Download and unpack datasets used by the document extraction project.")
    ap.add_argument("--output", default="data/raw/FUNSD")
    ap.add_argument("--cache", default="data/downloads")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.output)
    cache = Path(args.cache)
    zip_path = cache / "funsd_dataset.zip"
    if args.force and zip_path.exists():
        zip_path.unlink()
    download(FUNSD_URL, zip_path)
    if args.force and out_dir.exists():
        shutil.rmtree(out_dir)
    extract_funsd(zip_path, out_dir)
    print("[done] FUNSD downloaded and unpacked")


if __name__ == "__main__":
    main()
