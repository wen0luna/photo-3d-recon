#!/usr/bin/env python3
"""Build a reconstruction dataset from one Mapillary sequence segment.

Input is raw image metadata saved by the Mapillary coverage helper
(--raw-json). The contiguous segment around the nearest image to the
scene centre is selected, so approach and exit frames stay in capture
order and unrelated passes in the same sequence are excluded.

Example:
  python3 download_mapillary_sequence.py \
      --raw-json mapillary-roundabouts-raw-500m.json \
      --scene Sallins --sequence pi2DgZWsTzXFfA4wVbJEmH \
      --lat 53.2393689 --lon -6.6652176 --radius 200 \
      --out naas-sallins-roundabout-mapillary

Output: <out>/images/*.jpg (original resolution), metadata.csv with
position/heading/creator for every frame, and ATTRIBUTION.md.
Mapillary imagery is contributor content; keep attribution with the
dataset and any derived publication.
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import urllib.request
from datetime import datetime, timezone


def dist_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def coords(img):
    for key in ("computed_geometry", "geometry"):
        geom = img.get(key) or {}
        c = geom.get("coordinates")
        if c and len(c) == 2:
            return c[1], c[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-json", required=True)
    ap.add_argument("--scene", required=True,
                    help="substring of the scene name in the raw JSON")
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--radius", type=float, default=200)
    ap.add_argument("--quality", choices=["original", "2048", "1024"],
                    default="original")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.raw_json, encoding="utf-8") as fh:
        raw = json.load(fh)
    scene_names = [name for name in raw if args.scene in name]
    if len(scene_names) != 1:
        sys.exit(f"--scene {args.scene!r} matched {scene_names}")
    rows = []
    for img in raw[scene_names[0]]:
        if img.get("sequence") != args.sequence:
            continue
        c = coords(img)
        if c is None:
            continue
        rows.append((img.get("captured_at") or 0,
                     dist_m(args.lat, args.lon, c[0], c[1]), img, c))
    if not rows:
        sys.exit("sequence not found in raw metadata")
    rows.sort(key=lambda r: r[0])
    nearest = min(range(len(rows)), key=lambda i: rows[i][1])
    lo = nearest
    while lo > 0 and rows[lo - 1][1] <= args.radius:
        lo -= 1
    hi = nearest
    while hi + 1 < len(rows) and rows[hi + 1][1] <= args.radius:
        hi += 1
    segment = rows[lo:hi + 1]
    if len(segment) < 10:
        sys.exit(f"only {len(segment)} frames within {args.radius} m")

    images_dir = os.path.join(args.out, "images")
    os.makedirs(images_dir, exist_ok=True)
    if os.listdir(images_dir):
        sys.exit(f"{images_dir} is not empty; choose a new --out")
    url_field = {"original": "thumb_original_url",
                 "2048": "thumb_2048_url",
                 "1024": "thumb_1024_url"}[args.quality]
    meta_rows = []
    for i, (captured, distance, img, (lat, lon)) in enumerate(segment):
        url = img.get(url_field) or img.get("thumb_2048_url")
        if not url:
            sys.exit(f"image {img.get('id')} has no download URL")
        filename = f"{i:04d}_{img['id']}.jpg"
        dst = os.path.join(images_dir, filename)
        req = urllib.request.Request(
            url, headers={"User-Agent": "naas-3d-recon Mapillary dataset"})
        with urllib.request.urlopen(req, timeout=120) as src, \
                open(dst + ".part", "wb") as fh:
            shutil.copyfileobj(src, fh)
        os.replace(dst + ".part", dst)
        creator = (img.get("creator") or {}).get("username", "")
        when = datetime.fromtimestamp(
            captured / 1000, tz=timezone.utc).isoformat() if captured else ""
        meta_rows.append([
            filename, img["id"], args.sequence, when, lat, lon,
            round(distance, 1), img.get("compass_angle", ""),
            img.get("computed_compass_angle", ""),
            img.get("camera_type", ""), img.get("width", ""),
            img.get("height", ""), creator,
            f"https://www.mapillary.com/app/?pKey={img['id']}"])
        print(f"{i + 1}/{len(segment)} {filename} "
              f"{os.path.getsize(dst) // 1024} KiB, {distance:.0f} m")
    with open(os.path.join(args.out, "metadata.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "image_id", "sequence", "captured_at",
                         "lat", "lon", "distance_to_centre_m",
                         "compass_angle", "computed_compass_angle",
                         "camera_type", "width", "height", "creator",
                         "mapillary_url"])
        writer.writerows(meta_rows)
    creators = sorted({r[12] for r in meta_rows if r[12]})
    with open(os.path.join(args.out, "ATTRIBUTION.md"), "w",
              encoding="utf-8") as fh:
        fh.write(
            "# Attribution\n\n"
            f"Street-level imagery from Mapillary, sequence "
            f"`{args.sequence}`, contributor(s): "
            f"{', '.join(creators) or 'unknown'}. "
            f"Segment within {args.radius:g} m of "
            f"{args.lat}, {args.lon}, selected {len(segment)} frames "
            f"in capture order. Keep creator attribution and Mapillary "
            f"licence terms with this dataset and any derived "
            f"publication. Per-image links are in metadata.csv.\n")
    print(f"done: {len(segment)} frames in {images_dir}")


if __name__ == "__main__":
    main()
