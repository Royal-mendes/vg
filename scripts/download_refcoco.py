#!/usr/bin/env python3
"""Download RefCOCO / RefCOCO+ / RefCOCOg and COCO train2014 images.

Standard layout produced under <root>/:
  <root>/images/train2014/        # shared COCO images
  <root>/refcoco/instances.json
  <root>/refcoco/refs(dataset).p
  <root>/refcoco+/...
  <root>/refcocog/...

Sources are best-effort mirrors; if one fails the script reports and you may
place the files manually (see README).
"""
from __future__ import annotations
import argparse
import os
import sys
import urllib.request
import zipfile

REFS_URLS = {
    "refcoco": "http://web.eecs.umich.edu/~pliang/data/processed/refcoco.zip",
    "refcoco+": "http://web.eecs.umich.edu/~pliang/data/processed/refcoco+.zip",
    "refcocog": "http://web.eecs.umich.edu/~pliang/data/processed/refcocog.zip",
}
COCO_IMAGES_URL = "http://images.cocodataset.org/zips/train2014.zip"


def download(url: str, dst: str) -> None:
    if os.path.exists(dst):
        print(f"[skip] {dst} exists")
        return
    print(f"[get] {url} -> {dst}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dst)
    except Exception as e:
        print(f"[fail] {url}: {e}", file=sys.stderr)
        raise


def unzip(zip_path: str, extract_to: str) -> None:
    print(f"[unzip] {zip_path} -> {extract_to}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_to)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root dir")
    ap.add_argument("--datasets", nargs="+",
                    default=["refcoco", "refcoco+", "refcocog"],
                    choices=["refcoco", "refcoco+", "refcocog"])
    ap.add_argument("--images", action="store_true", default=True,
                    help="also download COCO train2014 images (~13 GB)")
    ap.add_argument("--no-images", dest="images", action="store_false")
    args = ap.parse_args()

    os.makedirs(args.root, exist_ok=True)

    for ds in args.datasets:
        zip_dst = os.path.join(args.root, f"{ds}.zip")
        try:
            download(REFS_URLS[ds], zip_dst)
            unzip(zip_dst, args.root)
            os.remove(zip_dst)
        except Exception:
            print(f"[warn] auto-download of {ds} failed. "
                  f"Download manually from {REFS_URLS[ds]} and unzip into {args.root}/{ds}/")

    if args.images:
        img_zip = os.path.join(args.root, "train2014.zip")
        try:
            download(COCO_IMAGES_URL, img_zip)
            os.makedirs(os.path.join(args.root, "images"), exist_ok=True)
            unzip(img_zip, os.path.join(args.root, "images"))
            os.remove(img_zip)
        except Exception:
            print(f"[warn] COCO image download failed. Get train2014.zip from "
                  f"{COCO_IMAGES_URL} and extract to {args.root}/images/train2014/")

    print("[done] layout:")
    print(f"  {args.root}/images/train2014/")
    for ds in args.datasets:
        print(f"  {args.root}/{ds}/instances.json  refs(dataset).p")


if __name__ == "__main__":
    main()
