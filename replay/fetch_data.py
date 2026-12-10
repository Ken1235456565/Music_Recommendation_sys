"""Fetch official Digital Music 2023 inputs into a private local evidence directory."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.request

SOURCES = {
    "Digital_Music.jsonl.gz": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Digital_Music.jsonl.gz",
    "meta_Digital_Music.jsonl.gz": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Digital_Music.jsonl.gz",
}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""): h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    receipts = []
    for name, url in SOURCES.items():
        dest = args.output/name
        if dest.exists(): raise SystemExit(f"Input already exists; refusing overwrite: {dest}")
        req = urllib.request.Request(url, headers={"User-Agent": "AmazonMusicResearchReplay/1.0"})
        with urllib.request.urlopen(req, timeout=60) as response, dest.open("xb") as f:
            headers = {k: response.headers.get(k) for k in ("Content-Length", "ETag", "Last-Modified", "Content-Type")}
            final_url = response.url
            while True:
                block = response.read(1024*1024)
                if not block: break
                f.write(block)
        receipts.append({"filename": name, "source_url":url, "resolved_url":final_url,
                         "headers": headers, "bytes":dest.stat().st_size, "sha256":sha256(dest),
                         "downloaded_at_utc":dt.datetime.now(dt.timezone.utc).isoformat()})
        print(json.dumps(receipts[-1]), flush=True)
        (args.output/"download_manifest.json").write_text(json.dumps({
            "dataset":"McAuley Lab Amazon Reviews 2023, Digital Music", "sources":receipts,
            "authority":"https://amazon-reviews-2023.github.io/",
            "local_use":"Research replay only; raw reviews, reviewer identifiers and metadata are excluded from Git.",
            "historical_correspondence":"Same released dataset family as course sources; byte identity to original course input is not established."
        },indent=2))

if __name__ == "__main__": main()
