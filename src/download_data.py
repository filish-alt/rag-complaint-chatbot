"""
download_data.py
----------------
Downloads the full CFPB Consumer Complaint Database from the official
bulk download endpoint and saves it to data/raw/complaints.csv.

Usage:
    python src/download_data.py
"""

import os
import sys
import urllib.request
import zipfile
import time

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
ZIP_PATH = os.path.join(RAW_DIR, "complaints.csv.zip")
CSV_PATH = os.path.join(RAW_DIR, "complaints.csv")

# ─── Source URL ───────────────────────────────────────────────────────────────
URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"


class ProgressReporter(urllib.request.BaseHandler):
    """Simple progress reporter for downloads."""
    pass


def download_with_progress(url: str, dest: str) -> None:
    """Download a file from url to dest with a progress bar."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    # Get file size
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as r:
        total = int(r.headers.get("Content-Length", 0))

    print(f"Downloading CFPB complaints dataset...")
    print(f"  Source : {url}")
    print(f"  Dest   : {dest}")
    print(f"  Size   : {total / 1e9:.2f} GB")

    start = time.time()
    downloaded = 0
    chunk_size = 1024 * 512  # 512 KB chunks

    with urllib.request.urlopen(url) as response, open(dest, "wb") as f:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            elapsed = time.time() - start
            speed = downloaded / elapsed / 1e6 if elapsed > 0 else 0
            pct = downloaded / total * 100 if total > 0 else 0
            eta = (total - downloaded) / (downloaded / elapsed) if downloaded > 0 else 0
            print(
                f"\r  {pct:5.1f}%  {downloaded/1e6:7.1f} MB / {total/1e6:.1f} MB  "
                f"@ {speed:.2f} MB/s  ETA {eta/60:.1f} min",
                end="",
                flush=True,
            )

    elapsed = time.time() - start
    print(f"\n✓ Download complete in {elapsed/60:.1f} minutes.")


def extract_zip(zip_path: str, extract_to: str) -> str:
    """Extract zip and return path to CSV file."""
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        print(f"  Files in zip: {names}")
        zf.extractall(extract_to)
        # Find the CSV file
        csv_files = [n for n in names if n.endswith(".csv")]
        if csv_files:
            extracted = os.path.join(extract_to, csv_files[0])
            # Rename to standard name if needed
            target = os.path.join(extract_to, "complaints.csv")
            if extracted != target:
                os.rename(extracted, target)
            print(f"✓ Extracted to: {target}")
            return target
    raise FileNotFoundError("No CSV file found in the downloaded zip.")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)

    # Download if not already present
    if os.path.exists(CSV_PATH):
        size_mb = os.path.getsize(CSV_PATH) / 1e6
        print(f"✓ Dataset already exists at {CSV_PATH} ({size_mb:.1f} MB). Skipping download.")
        return

    if not os.path.exists(ZIP_PATH):
        download_with_progress(URL, ZIP_PATH)
    else:
        print(f"✓ Zip already exists at {ZIP_PATH}. Skipping download.")

    # Extract
    extract_zip(ZIP_PATH, RAW_DIR)

    # Clean up zip to save space
    os.remove(ZIP_PATH)
    print(f"✓ Cleaned up zip file. Dataset ready at: {CSV_PATH}")


if __name__ == "__main__":
    main()
