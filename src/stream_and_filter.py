"""
stream_and_filter.py
--------------------
Downloads the CFPB complaint zip via curl (piped to stdin), streams
the CSV through an in-memory zipfile reader, and writes ONLY the
filtered rows to data/processed/filtered_complaints.csv.

Disk requirement: only ~200-400 MB for the output file.
No raw CSV is ever written to disk.

Usage:
    python src/stream_and_filter.py
"""

import io
import os
import sys
import time
import csv
import zipfile
import subprocess
import logging
from src.preprocessing import PRODUCT_MAP, TARGET_CATEGORIES, clean_narrative

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_CSV = os.path.join(ROOT_DIR, "data", "processed", "filtered_complaints.csv")
ZIP_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
CHUNK_SIZE = 1024 * 512  # 512 KB

OUTPUT_COLUMNS = [
    "complaint_id", "product", "sub_product", "issue", "sub_issue",
    "company", "state", "date_received",
    "product_category", "original_narrative", "cleaned_narrative",
]


def stream_download_to_buffer(url: str) -> io.BytesIO:
    """
    Download the zip via curl piped to stdin.
    curl bypasses HTTP 403 issues that urllib hits.
    The entire zip is buffered in RAM (~1.38 GB) before filtering.
    """
    logger.info(f"Starting curl download: {url}")
    logger.info("This will take ~40 minutes at typical speeds. Please wait...")

    cmd = [
        "curl", "-L", "--silent", "--show-error",
        "--user-agent", "Mozilla/5.0 (compatible)",
        url
    ]

    buf = io.BytesIO()
    start = time.time()
    downloaded = 0

    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        while True:
            chunk = proc.stdout.read(CHUNK_SIZE)
            if not chunk:
                break
            buf.write(chunk)
            downloaded += len(chunk)
            elapsed = time.time() - start
            speed = downloaded / elapsed / 1e6 if elapsed > 0 else 0
            print(
                f"\r  Downloaded {downloaded/1e6:7.1f} MB  @ {speed:.2f} MB/s",
                end="", flush=True,
            )

        proc.wait()
        stderr_out = proc.stderr.read().decode(errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"curl failed (code {proc.returncode}):\n{stderr_out}")

    print()
    elapsed = time.time() - start
    logger.info(f"Download complete in {elapsed/60:.1f} min. Buffer: {buf.tell()/1e9:.2f} GB")
    buf.seek(0)
    return buf


def stream_zip_csv_and_filter(buf: io.BytesIO) -> None:
    """Open the zip buffer, stream the inner CSV, filter rows, write output."""
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    logger.info("Opening zip in memory and streaming CSV...")
    with zipfile.ZipFile(buf) as zf:
        # Find the CSV member
        csv_members = [m for m in zf.namelist() if m.endswith(".csv")]
        if not csv_members:
            raise FileNotFoundError("No CSV file found in zip.")
        member = csv_members[0]
        logger.info(f"Reading zip member: {member}")

        with zf.open(member) as raw_csv:
            # Wrap in TextIOWrapper for line-by-line reading
            text_stream = io.TextIOWrapper(raw_csv, encoding="utf-8", errors="replace")
            reader = csv.DictReader(text_stream)

            # Normalise header names
            original_fields = reader.fieldnames
            logger.info(f"CSV columns: {original_fields}")

            with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as out_f:
                writer = csv.DictWriter(out_f, fieldnames=OUTPUT_COLUMNS)
                writer.writeheader()

                total_read = 0
                total_written = 0
                log_every = 50_000

                for row in reader:
                    total_read += 1
                    if total_read % log_every == 0:
                        logger.info(f"  Read {total_read:,} rows | kept {total_written:,}")

                    # Map product
                    product = (row.get("Product") or "").strip()
                    category = PRODUCT_MAP.get(product)
                    if category not in TARGET_CATEGORIES:
                        continue

                    # Check narrative
                    narrative = (row.get("Consumer complaint narrative") or "").strip()
                    if not narrative or narrative.lower() == "nan":
                        continue

                    # Clean narrative
                    cleaned = clean_narrative(narrative)
                    if not cleaned:
                        continue

                    writer.writerow({
                        "complaint_id":      (row.get("Complaint ID") or "").strip(),
                        "product":           product,
                        "sub_product":       (row.get("Sub-product") or "").strip(),
                        "issue":             (row.get("Issue") or "").strip(),
                        "sub_issue":         (row.get("Sub-issue") or "").strip(),
                        "company":           (row.get("Company") or "").strip(),
                        "state":             (row.get("State") or "").strip(),
                        "date_received":     (row.get("Date received") or "").strip(),
                        "product_category":  category,
                        "original_narrative": narrative,
                        "cleaned_narrative": cleaned,
                    })
                    total_written += 1

                logger.info(f"Done. Scanned {total_read:,} rows, wrote {total_written:,} filtered complaints.")
                logger.info(f"Output saved to: {OUTPUT_CSV}")


def main():
    if os.path.exists(OUTPUT_CSV):
        size_mb = os.path.getsize(OUTPUT_CSV) / 1e6
        logger.info(f"filtered_complaints.csv already exists ({size_mb:.1f} MB). Skipping.")
        return

    os.makedirs(os.path.join(ROOT_DIR, "data", "processed"), exist_ok=True)
    buf = stream_download_to_buffer(ZIP_URL)
    stream_zip_csv_and_filter(buf)


if __name__ == "__main__":
    main()
