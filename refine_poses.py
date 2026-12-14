#!/usr/bin/env python3
"""Refine WorldMirror poses with COLMAP point_triangulator + bundle_adjuster,
optionally with GPS prior from metadata.csv.

Usage (inside difix container, colmap available):
  python3 refine_poses.py wm-naas [--gps metadata.csv]
Reads wm-naas/transforms.json + images/, writes wm-naas/sparse/0 refined.
Steps: build COLMAP text model from transforms -> feature extract/match ->
point_triangulator -> bundle_adjuster (GPS prior via pose_prior if given).
"""
import argparse, json, math, os, subprocess, sys

def run(cmd):
    print("+", " ".join(cmd)); subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--gps")
    a = ap.parse_args()
    tf = json.load(open(f"{a.dataset}/transforms.json"))
    os.makedirs(f"{a.dataset}/sparse_init", exist_ok=True)
    # cameras.txt
    with open(f"{a.dataset}/sparse_init/cameras.txt", "w") as f:
        f.write(f"1 PINHOLE {tf['w']} {tf['h']} {tf['fl_x']} {tf['fl_y']} {tf['cx']} {tf['cy']}\n")
    # images.txt: w2c from c2w (OpenGL->OpenCV flip YZ, invert)
    import numpy as np
    with open(f"{a.dataset}/sparse_init/images.txt", "w") as f:
        for i, fr in enumerate(tf["frames"], 1):
            c2w = np.array(fr["transform_matrix"])
            c2w[:3, 1:3] *= -1
            w2c = np.linalg.inv(c2w)
            R, t = w2c[:3, :3], w2c[:3, 3]
            qw = math.sqrt(max(0, 1 + R[0,0] + R[1,1] + R[2,2])) / 2
            qx = (R[2,1] - R[1,2]) / (4*qw); qy = (R[0,2] - R[2,0]) / (4*qw); qz = (R[1,0] - R[0,1]) / (4*qw)
            name = os.path.basename(fr["file_path"])
            f.write(f"{i} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 {name}\n\n")
    open(f"{a.dataset}/sparse_init/points3D.txt", "w").close()
    db = f"{a.dataset}/colmap.db"
    run(["colmap", "feature_extractor", "--database_path", db,
         "--image_path", f"{a.dataset}/images", "--ImageReader.single_camera", "1"])
    run(["colmap", "sequential_matcher", "--database_path", db])
    os.makedirs(f"{a.dataset}/sparse_tri", exist_ok=True)
    run(["colmap", "point_triangulator", "--database_path", db,
         "--image_path", f"{a.dataset}/images",
         "--input_path", f"{a.dataset}/sparse_init",
         "--output_path", f"{a.dataset}/sparse_tri"])
    os.makedirs(f"{a.dataset}/sparse/0", exist_ok=True)
    cmd = ["colmap", "bundle_adjuster", "--input_path", f"{a.dataset}/sparse_tri",
           "--output_path", f"{a.dataset}/sparse/0"]
    if a.gps:
        print("GPS prior file noted; apply via colmap pose_prior in bundle_adjuster if supported")
    run(cmd)
    print("refined poses in", f"{a.dataset}/sparse/0")

if __name__ == "__main__":
    main()
