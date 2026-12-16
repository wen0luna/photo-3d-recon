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
  --quality   sd (2048px, default) or hd (full resolution, much larger)
Output: <out>/images/*.jpg perspective crops ready for worldmirror/i3dgs,
<out>/images_360/*.jpg panoramas, plus metadata.csv.
Photos from different sequences (different drives/dates) are never mixed:
the sequence with the most photos in radius wins unless --collection is given.
"""
import argparse, csv, json, math, os, sys, urllib.parse, urllib.request
from collections import Counter

API = "https://api.panoramax.xyz/api/search"
VIEW_YAW = {"front": 0, "right": 90, "back": 180, "left": -90}

def fetch(lat, lon, radius, timeout=60, max_pages=100):
    dlat = radius / 110540
    dlon = radius / (111320 * math.cos(math.radians(lat)))
    url = f"{API}?bbox={lon-dlon},{lat-dlat},{lon+dlon},{lat+dlat}&limit=1000"
    feats = []
    seen = set()
    while url:
        if url in seen:
            raise ValueError(f"Panoramax pagination repeated a URL: {url}")
        if len(seen) >= max_pages:
            raise ValueError(f"Panoramax pagination exceeded {max_pages} pages")
        seen.add(url)
        with urllib.request.urlopen(url, timeout=timeout) as r:
            page = json.load(r)
        feats += page.get("features", [])
        next_url = next((l["href"] for l in page.get("links", [])
                         if l.get("rel") == "next"), None)
        url = urllib.parse.urljoin(url, next_url) if next_url else None
    return feats

def dist(a, b):
    R = 6371000
    p1, p2 = math.radians(a[1]), math.radians(b[1])
    dp, dl = p2 - p1, math.radians(b[0] - a[0])
    h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(h))

def crop(img, yaw_deg, fov, size):
    """Equirectangular panorama -> perspective crop, yaw relative to centre."""
    import numpy as np
    from PIL import Image
    W, H = img.size
    f = size / (2 * math.tan(math.radians(fov / 2)))
    xs, ys = np.meshgrid(np.arange(size), np.arange(size))
    x = (xs - size/2) / f; y = (ys - size/2) / f; z = np.ones_like(x)
    norm = np.sqrt(x*x + y*y + z*z); x /= norm; y /= norm; z /= norm
    yaw = math.radians(yaw_deg)
    xr = x*math.cos(yaw) + z*math.sin(yaw)
    zr = -x*math.sin(yaw) + z*math.cos(yaw)
    lon = np.arctan2(xr, zr); lat = np.arcsin(np.clip(-y, -1, 1))
    u = ((lon/(2*math.pi)) + 0.5) * W
    v = (0.5 - lat/math.pi) * H
    arr = np.asarray(img)
    ui = np.clip(u.astype(int), 0, W-1); vi = np.clip(v.astype(int), 0, H-1)
    return Image.fromarray(arr[vi, ui])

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
    ap.add_argument("--quality", choices=["sd", "hd"], default="sd")
    ap.add_argument("--collection", default=None,
                    help="sequence id; default: largest sequence in radius")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    views = [v.strip() for v in a.views.split(",") if v.strip() in VIEW_YAW]
    if not views:
        sys.exit(f"--views must be a subset of {list(VIEW_YAW)}")

    feats = [f for f in fetch(a.lat, a.lon, a.radius)
             if f.get("geometry")
             and dist((a.lon, a.lat), f["geometry"]["coordinates"]) <= a.radius]
    if not feats:
        sys.exit("no photos; widen --radius")
    counts = Counter(f.get("collection", "?") for f in feats)
    print("sequences in radius:", dict(counts.most_common()))
    coll = a.collection or counts.most_common(1)[0][0]
    feats = [f for f in feats if f.get("collection", "?") == coll]
    feats.sort(key=lambda f: f["properties"].get("datetime", ""))

    kept, last = [], None
    for f in feats:
        c = f["geometry"]["coordinates"]
        if last is None or dist(last, c) >= a.spacing:
            kept.append(f); last = c
        if len(kept) >= a.max:
            break
    print(f"sequence {coll}: {len(feats)} within {a.radius}m, "
          f"kept {len(kept)} at >={a.spacing}m spacing")
    if not kept:
        sys.exit("no photos kept; widen --radius")

    os.makedirs(f"{a.out}/images_360", exist_ok=True)
    os.makedirs(f"{a.out}/images", exist_ok=True)
    from PIL import Image
    rows = []
    for i, f in enumerate(kept):
        p = f["properties"]
        assets = f.get("assets", {})  # STAC: assets live on the feature
        asset = assets.get(a.quality) or assets.get("sd") or assets.get("hd")
        if not asset:
            print(f"skip {f.get('id')}: no sd/hd asset"); continue
        url = asset["href"]
        dst = f"{a.out}/images_360/{i:04d}.jpg"
        if not os.path.exists(dst):
            urllib.request.urlretrieve(url, dst)
        img = Image.open(dst).convert("RGB")
        for v in views:
            crop(img, VIEW_YAW[v], a.fov, a.size).save(
                f"{a.out}/images/{i:04d}_{v}.jpg", quality=90)
        rows.append([i, f["geometry"]["coordinates"][1],
                     f["geometry"]["coordinates"][0],
                     p.get("view:azimuth", ""), p.get("datetime", ""),
                     f.get("id", ""), coll, url])
    with open(f"{a.out}/metadata.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(
            [["idx", "lat", "lon", "azimuth", "datetime", "id",
              "collection", "url"]] + rows)
    print(f"done: {len(rows)} panoramas, {len(rows)*len(views)} crops "
          f"in {a.out}/images ({a.size}px, views {','.join(views)})")

if __name__ == "__main__":
    main()
