#!/usr/bin/env python
import argparse
from pathlib import Path
import shutil
import zipfile
import sys

def download_with_gdown(file_id: str, out_zip: Path):
    try:
        import gdown
    except ImportError:
        print("Please `pip install gdown` first.", file=sys.stderr)
        sys.exit(1)
    url = f"https://drive.google.com/uc?id={file_id}"
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(url, str(out_zip), quiet=False)

def extract_zip(zip_path: Path, extract_to: Path):
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gdrive-id", default="1_pRKXtYRjWjY0seYqyx25nOxjtr-mHYg",
                    help="Google Drive file id of dataset.zip")
    ap.add_argument("--zip-path", default="dataset.zip", help="Where to save the downloaded zip")
    ap.add_argument("--extract-to", default=".", help="Where to extract the zip")
    ap.add_argument("--force", action="store_true", help="Redownload even if zip exists")
    args = ap.parse_args()

    zip_path = Path(args.zip_path)
    if zip_path.exists() and not args.force:
        print(f"[Info] {zip_path} already exists. Skipping download.")
    else:
        print("[Info] Downloading dataset.zip from Google Drive…")
        download_with_gdown(args.gdrive_id, zip_path)

    print(f"[Info] Extracting {zip_path} into {args.extract_to} …")
    extract_zip(zip_path, Path(args.extract_to))
    print("[Done] Dataset ready.")

if __name__ == "__main__":
    main()
