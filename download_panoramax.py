#!/usr/bin/env python3
"""Download Panoramax 360 photos along a segment and build a facade dataset.

Usage:
  python3 download_panoramax.py --lat 53.2189 --lon -6.6626 --radius 200 \
      --spacing 3 --out naas-dense
Density knobs:
  --spacing   min metres between kept photos (smaller = denser)
  --max       cap on photo count
  --views     perspective views per panorama: front,left,right,back subset
  --size      perspective crop size px (768 default, 1024 sharper)
  --fov       crop field of view degrees
Output: <out>/images/*.jpg ready for worldmirror/i3dgs, plus metadata.csv
"""
import argparse, csv, json, math, os, sys, urllib.request

API = "https://api.panoramax.xyz/api/search"

def fetch(lat, lon, radius):
    url = f"{API}?bbox={lon-0.01},{lat-0.01},{lon+0.01},{lat+0.01}&limit=500"
    with urllib.request.urlopen(url) as r:
        return json.load(r)["features"]

def dist(a, b):
    R = 6371000
    p1, p2 = math.radians(a[1]), math.radians(b[1])
    dp, dl = p2 - p1, math.radians(b[0] - a[0])
    h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(h))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--radius", type=float, default=200)
    ap.add_argument("--spacing", type=float, default=3.0)
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--views", default="front,left,right")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--fov", type=float, default=90)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    feats = [f for f in fetch(a.lat, a.lon, a.radius)
             if dist((a.lon, a.lat), f["geometry"]["coordinates"]) <= a.radius]
    feats.sort(key=lambda f: f["properties"].get("datetime", ""))
    kept, last = [], None
    for f in feats:
        c = f["geometry"]["coordinates"]
        if last is None or dist(last, c) >= a.spacing:
            kept.append(f); last = c
        if len(kept) >= a.max:
            break
    print(f"found {len(feats)} within {a.radius}m, kept {len(kept)} at >={a.spacing}m spacing")
    if not kept:
        sys.exit("no photos; widen --radius")

    os.makedirs(f"{a.out}/images_360", exist_ok=True)
    rows = []
    for i, f in enumerate(kept):
        p = f["properties"]
        url = p["assets"]["sd"]["href"] if "sd" in p.get("assets", {}) else p["assets"]["hd"]["href"]
        dst = f"{a.out}/images_360/{i:04d}.jpg"
        if not os.path.exists(dst):
            urllib.request.urlretrieve(url, dst)
        rows.append([i, f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0],
                     p.get("view:azimuth", ""), p.get("datetime", ""), url])
    with open(f"{a.out}/metadata.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["idx","lat","lon","azimuth","datetime","url"]] + rows)
    print(f"downloaded to {a.out}/images_360; crop with crop_persp.py --views {a.views} --size {a.size}")

if __name__ == "__main__":
    main()
