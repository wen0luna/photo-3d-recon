#!/usr/bin/env python3
"""Scene reconstruction pipeline: assess data, then prepare a core set.

Stages handled here (see PIPELINE.md for the full flow):
  assess   metadata.csv files -> coverage/quality report with verdicts
  prepare  dataset dirs -> radius-limited, dashboard-cropped,
           optionally downscaled merged dataset with metadata

Download, pose estimation and training stay in their own scripts:
  mapillary_coverage.py / download_mapillary_sequence.py /
  download_panoramax.py / prepare_video_frames.py   (acquire)
  worldmirror-container.sh                          (poses)
  difix3d-run.sh / splatanything-run.sh / gb200-run.sh (train)

Examples:
  python3 scene_pipeline.py assess \
      --lat 53.2393689 --lon -6.6652176 \
      east-southwest-2025=naas-sallins-roundabout-mapillary \
      east-north-2019=naas-sallins-east-north-mapillary \
      north-east-2022=naas-sallins-north-east-mapillary

  python3 scene_pipeline.py prepare --radius 100 --width 1024 \
      --out naas-sallins-core-5050 \
      east-southwest-2025=naas-sallins-roundabout-mapillary:0.16 \
      east-north-2019=naas-sallins-east-north-mapillary:0.02 \
      north-east-2022=naas-sallins-north-east-mapillary:0.24
"""
import argparse
import csv
import math
import os
import statistics
import sys
from collections import Counter


def parse_dataset(spec, with_crop=False):
    """label=dir[:crop_bottom_fraction] -> (label, dir, crop)."""
    if "=" not in spec:
        sys.exit(f"dataset spec must be label=dir, got {spec!r}")
    label, rest = spec.split("=", 1)
    crop = 0.0
    if with_crop and ":" in rest:
        rest, crop_text = rest.rsplit(":", 1)
        try:
            crop = float(crop_text)
        except ValueError:
            sys.exit(f"bad crop fraction in {spec!r}")
        if not 0.0 <= crop < 0.6:
            sys.exit(f"crop fraction out of range in {spec!r}")
    return label, rest, crop


def read_rows(directory):
    path = os.path.join(directory, "metadata.csv")
    if not os.path.isfile(path):
        sys.exit(f"missing {path}")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def local_xy(lat, lon, lat0, lon0):
    return ((lon - lon0) * 111320 * math.cos(math.radians(lat0)),
            (lat - lat0) * 110540)


def assess(args):
    print(f"scene centre {args.lat}, {args.lon}")
    all_headings = set()
    all_positions = set()
    total = 0
    for spec in args.datasets:
        label, directory, _ = parse_dataset(spec)
        rows = read_rows(directory)
        pts = []
        for r in rows:
            x, y = local_xy(float(r["lat"]), float(r["lon"]),
                            args.lat, args.lon)
            pts.append((x, y, math.hypot(x, y)))
        gaps = [math.hypot(pts[i + 1][0] - pts[i][0],
                           pts[i + 1][1] - pts[i][1])
                for i in range(len(pts) - 1)]
        headings = [float(r["computed_compass_angle"]) for r in rows
                    if r.get("computed_compass_angle")]
        head_oct = {int(h // 45) % 8 for h in headings}
        pos_oct = {int((math.degrees(math.atan2(x, y)) % 360) // 45) % 8
                   for x, y, _ in pts}
        all_headings |= head_oct
        all_positions |= pos_oct
        total += len(rows)
        res = Counter((r.get("width"), r.get("height")) for r in rows)
        creators = Counter(r.get("creator") for r in rows)
        dates = sorted(r.get("captured_at", "")[:10] for r in rows)
        core = sum(1 for _, _, d in pts if d <= args.core_radius)
        print(f"\n[{label}] {directory}")
        print(f"  frames {len(rows)}  core<={args.core_radius:g}m {core}  "
              f"nearest {min(d for _, _, d in pts):.0f}m")
        if gaps:
            print(f"  path {sum(gaps):.0f}m  spacing med "
                  f"{statistics.median(gaps):.1f}m max {max(gaps):.1f}m")
        print(f"  extent x {min(p[0] for p in pts):.0f}.."
              f"{max(p[0] for p in pts):.0f}  y {min(p[1] for p in pts):.0f}"
              f"..{max(p[1] for p in pts):.0f}")
        print(f"  heading octants {sorted(head_oct)}  "
              f"position octants {sorted(pos_oct)}")
        print(f"  resolution {res.most_common(2)}  creator "
              f"{creators.most_common(2)}  dates {dates[0]}..{dates[-1]}")
        verdicts = []
        if len(rows) < 15:
            verdicts.append("too few frames for a coherent pass")
        if gaps and statistics.median(gaps) > 15:
            verdicts.append("sparse spacing; overlap may be weak")
        if gaps and max(gaps) > 30:
            verdicts.append("large gap in sequence; check for a break")
        if len(head_oct) <= 3:
            verdicts.append("single-direction pass; supplement other arms")
        print("  verdict: " + ("; ".join(verdicts) if verdicts
                               else "coherent pass, usable"))
    print(f"\ncombined: {total} frames, heading octants "
          f"{sorted(all_headings)} ({len(all_headings)}/8), position "
          f"octants {sorted(all_positions)} ({len(all_positions)}/8)")
    if len(all_headings) < 6:
        print("combined verdict: direction coverage incomplete; "
              "find passes from the missing arms or capture them")
    else:
        print("combined verdict: heading coverage broad; still check "
              "the trajectory plot arm by arm, because circulation "
              "headings can hide a missing entry direction")


def prepare(args):
    from PIL import Image
    images_out = os.path.join(args.out, "images")
    os.makedirs(images_out, exist_ok=True)
    if os.listdir(images_out):
        sys.exit(f"{images_out} is not empty; choose a new --out")
    meta = []
    for spec in args.datasets:
        label, directory, crop = parse_dataset(spec, with_crop=True)
        rows = read_rows(directory)
        kept = 0
        for r in rows:
            if float(r["distance_to_centre_m"]) > args.radius:
                continue
            src = os.path.join(directory, "images", r["filename"])
            if not os.path.isfile(src):
                sys.exit(f"missing image {src}")
            new_name = f"{label}_{r['filename']}"
            with Image.open(src) as im:
                im = im.convert("RGB")
                w, h = im.size
                keep_h = int(h * (1 - crop))
                im = im.crop((0, 0, w, keep_h))
                if args.width and w > args.width:
                    im = im.resize(
                        (args.width, round(keep_h * args.width / w)),
                        Image.LANCZOS)
                im.save(os.path.join(images_out, new_name), quality=92)
                out_w, out_h = im.size
            row = dict(r)
            row.update(pass_=label, source_filename=r["filename"],
                       filename=new_name, crop_bottom_fraction=crop,
                       prepared_width=out_w, prepared_height=out_h)
            meta.append(row)
            kept += 1
        print(f"{label}: kept {kept}/{len(rows)} within "
              f"{args.radius:g}m, crop bottom {crop:.0%}")
    if not meta:
        sys.exit("no frames kept; widen --radius")
    fields = ["pass_", "filename", "source_filename",
              "crop_bottom_fraction", "prepared_width",
              "prepared_height"] + [k for k in meta[0]
                                    if k not in ("pass_", "filename",
                                                 "source_filename",
                                                 "crop_bottom_fraction",
                                                 "prepared_width",
                                                 "prepared_height")]
    fields = ["pass" if f == "pass_" else f for f in fields]
    with open(os.path.join(args.out, "metadata.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=fields,
            extrasaction="ignore")
        writer.writeheader()
        for row in meta:
            row = dict(row)
            row["pass"] = row.pop("pass_")
            writer.writerow(row)
    print(f"done: {len(meta)} frames in {images_out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("assess", help="coverage/quality report")
    a.add_argument("--lat", type=float, required=True)
    a.add_argument("--lon", type=float, required=True)
    a.add_argument("--core-radius", type=float, default=100)
    a.add_argument("datasets", nargs="+",
                   help="label=dataset-dir (with metadata.csv)")
    a.set_defaults(func=assess)
    p = sub.add_parser("prepare", help="core subset, crop, downscale")
    p.add_argument("--radius", type=float, default=100)
    p.add_argument("--width", type=int, default=0,
                   help="downscale to this width; 0 keeps original")
    p.add_argument("--out", required=True)
    p.add_argument("datasets", nargs="+",
                   help="label=dataset-dir[:crop_bottom_fraction]")
    p.set_defaults(func=prepare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
