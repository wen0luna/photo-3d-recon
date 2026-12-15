#!/usr/bin/env python3
"""Check Mapillary coverage at the Osprey start and both candidate roundabouts.

Stdlib only. Token comes from MAPILLARY_TOKEN in the environment and is
never printed. When the token is saved through Muse's secure connection
instead, Muse runs the same queries through that connection; this script
is the local/reproducible version of the check.

For each scene it reports, per radius: image count, sequence count,
panorama share, capture-date range, nearest image, compass-angle spread
(octants covered, a proxy for multi-angle coverage) and the largest
sequences. Verdict heuristic for a dense small-scene reconstruction:
>=100 images within 300 m from sequences that actually pass the scene,
with compass spread over >=4 octants (or panoramas, which cover all
directions from one pass).

Usage:
    MAPILLARY_TOKEN=MLY|... python3 mapillary_coverage.py [--json out.json]
    python3 mapillary_coverage.py --self-test
"""
import argparse
import json
import math
import os
import sys
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone

SCENES = [
    ("Osprey Hotel 起点", 53.21326, -6.67139),
    ("Sallins/Millennium 大环岛", 53.2393689, -6.6652176),
    ("Monread Road east 环岛(游戏任务序)", 53.23680, -6.65097),
]
RADII_M = [150, 300, 500, 1000]
FIELDS = "id,captured_at,geometry,computed_geometry,is_pano,sequence,compass_angle,width,height"
API = "https://graph.mapillary.com/images"


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bbox(lat, lon, radius_m):
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * max(math.cos(math.radians(lat)), 0.01))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def tile_bboxes(lat, lon, radius_m, max_deg=0.009):
    """Split the search bbox into tiles under Mapillary's 0.01-degree limit."""
    west, south, east, north = bbox(lat, lon, radius_m)
    nx = max(1, math.ceil((east - west) / max_deg))
    ny = max(1, math.ceil((north - south) / max_deg))
    tiles = []
    for ix in range(nx):
        for iy in range(ny):
            w = west + (east - west) * ix / nx
            e = west + (east - west) * (ix + 1) / nx
            s = south + (north - south) * iy / ny
            n = south + (north - south) * (iy + 1) / ny
            tiles.append(f"{w:.6f},{s:.6f},{e:.6f},{n:.6f}")
    return tiles


def fetch(token, lat, lon, radius_m, limit=2000):
    """All images around the scene, tiled and de-duplicated.

    Mapillary rejects image-search bboxes of 0.01 degrees square or more,
    so a 1 km radius is queried as several smaller tiles. Paging links are
    followed within each tile. The token is never logged.
    """
    by_id = {}
    for tile in tile_bboxes(lat, lon, radius_m):
        params = {"access_token": token, "fields": FIELDS,
                  "bbox": tile, "limit": str(limit)}
        url = API + "?" + urllib.parse.urlencode(params)
        while url:
            req = urllib.request.Request(
                url, headers={"User-Agent": "naas-3d-recon coverage check"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for img in payload.get("data", []):
                by_id[img.get("id") or id(img)] = img
            url = (payload.get("paging") or {}).get("next")
    return list(by_id.values())


def coords(img):
    for key in ("computed_geometry", "geometry"):
        geom = img.get(key) or {}
        c = geom.get("coordinates")
        if c and len(c) == 2:
            return c[1], c[0]  # lat, lon
    return None


def summarise(images, lat, lon):
    """Per-radius stats from one 1 km fetch (cumulative radii)."""
    rows = []
    for img in images:
        c = coords(img)
        if c is None:
            continue
        rows.append((haversine_m(lat, lon, c[0], c[1]), img))
    rows.sort(key=lambda r: r[0])
    out = {}
    for radius in RADII_M:
        near = [img for d, img in rows if d <= radius]
        seqs = Counter(img.get("sequence") for img in near if img.get("sequence"))
        dates = [img["captured_at"] for img in near if img.get("captured_at")]
        octants = {(int(img["compass_angle"]) // 45) % 8
                   for img in near if img.get("compass_angle") is not None}
        out[radius] = {
            "images": len(near),
            "sequences": len(seqs),
            "pano": sum(1 for img in near if img.get("is_pano")),
            "nearest_m": round(rows[0][0]) if rows else None,
            "date_range": [fmt_date(min(dates)), fmt_date(max(dates))] if dates else None,
            "compass_octants": len(octants),
            "top_sequences": seqs.most_common(5),
        }
    return out


def fmt_date(value):
    if isinstance(value, str):
        return value[:10]
    # Mapillary returns captured_at as epoch milliseconds.
    seconds = value / 1000 if value > 10_000_000_000 else value
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%d")


def verdict(stats):
    s300 = stats[300]
    if s300["images"] == 0:
        near = stats[1000]["nearest_m"]
        return f"300m 内 0 张" + (f"，1km 内最近 {near}m" if near is not None else "，1km 内也 0 张") + "，撑不起重建"
    dense = s300["images"] >= 100 and (s300["compass_octants"] >= 4 or s300["pano"] >= 50)
    if dense:
        return "300m 内密度和角度都够，可以选序列下载试重建"
    return "有图但密度/角度不足，先看最大序列是否真正穿过场景，再决定补拍还是换源"


def report(token):
    results = {}
    for name, lat, lon in SCENES:
        images = fetch(token, lat, lon, max(RADII_M))
        stats = summarise(images, lat, lon)
        results[name] = {"lat": lat, "lon": lon, "radii": stats, "verdict": verdict(stats)}
        print(f"\n{name} ({lat}, {lon})")
        for radius in RADII_M:
            s = stats[radius]
            pano_pct = f"{100 * s['pano'] // s['images']}%" if s["images"] else "-"
            dates = " ~ ".join(s["date_range"]) if s["date_range"] else "-"
            print(f"  {radius:>4}m: {s['images']} 张, {s['sequences']} 条序列, "
                  f"全景 {s['pano']} ({pano_pct}), 日期 {dates}, "
                  f"朝向覆盖 {s['compass_octants']}/8 象限, 最近 {s['nearest_m']}m")
        print(f"  判断: {results[name]['verdict']}")
    return results


def self_test():
    base = {"is_pano": True, "sequence": "seq-a", "captured_at": 1751500800000}
    images = []
    for i in range(120):  # dense pano pass within ~150 m of Osprey
        img = dict(base, id=str(i), compass_angle=float((i * 3) % 360),
                   geometry={"type": "Point",
                             "coordinates": [-6.67139 + i * 0.00001, 53.21326 + i * 0.000005]})
        images.append(img)
    stats = summarise(images, 53.21326, -6.67139)
    assert stats[300]["images"] == 120, stats[300]
    assert stats[300]["pano"] == 120 and stats[300]["sequences"] == 1
    assert stats[300]["compass_octants"] == 8
    assert "可以选序列" in verdict(stats)
    empty = summarise([], 53.21326, -6.67139)
    assert empty[300]["images"] == 0 and "0 张" in verdict(empty)
    assert haversine_m(53.21326, -6.67139, 53.21326, -6.67139) == 0
    tiles = tile_bboxes(53.21326, -6.67139, 1000)
    assert len(tiles) > 1
    for tile in tiles:
        w, s, e, n = (float(v) for v in tile.split(","))
        assert e - w < 0.01 and n - s < 0.01, tile
    print("self-test ok: dense/empty verdicts, pano/sequence/octant stats, "
          f"bbox tiling ({len(tiles)} tiles for 1 km)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", help="also write full results to this JSON file")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        print("缺 MAPILLARY_TOKEN。不要把 token 发到聊天或写进文件；"
              "本地跑时用环境变量传入，或在 Muse 安全页面保存后让 Muse 直接查。",
              file=sys.stderr)
        return 2
    if not token.startswith("MLY|"):
        print("提醒: token 不是 MLY| 开头，可能复制了 Client Secret，查不到图片。",
              file=sys.stderr)
    results = report(token)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
        print(f"\n已写 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
