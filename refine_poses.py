#!/usr/bin/env python3
"""Refine WorldMirror poses with COLMAP point_triangulator + bundle_adjuster.

Usage (inside difix container, colmap available; see refine-run.sh):
  python3 refine_poses.py wm-junction [--gps naas-junction2/metadata.csv]
Reads <dataset>/transforms.json + images/, writes the refined model to
<dataset>/sparse_refined/0 (binary + text). difix3d-run.sh prefers
sparse_refined/0 over transforms.json, so training actually uses the
refined poses; USE_TRANSFORMS=1 forces the unrefined ones.

Steps: build COLMAP text model from transforms -> feature extract (with
the WorldMirror intrinsics, not COLMAP's EXIF guess) -> sequential match
-> point_triangulator -> bundle_adjuster. Intrinsics stay fixed during BA
(26 front views would let focal length drift); only poses + points move.

GPS: --gps metadata.csv (idx,lat,lon,... from download_panoramax.py) is
currently used as a *diagnostic*, not a BA prior: after refinement the
camera centres are similarity-aligned to the GPS track (local ENU) and
the residual RMS/max are printed, which measures pose drift along the
street. A true prior needs COLMAP's pose_priors database table +
`bundle_adjuster --BundleAdjustment.use_prior_position`, whose
availability depends on the container's COLMAP version; check with
`colmap bundle_adjuster -h | grep prior` before wiring it in.
"""
import argparse, csv, json, math, os, re, shutil, subprocess, sys

import numpy as np


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def rotmat_to_qvec(R):
    """Rotation matrix -> COLMAP quaternion (qw, qx, qy, qz), robust when
    qw is near 0 (the naive trace formula divides by 4*qw)."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s,
                (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return ((R[2, 1] - R[1, 2]) / s, 0.25 * s,
                (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s, 0.25 * s)


def fresh_dir(path):
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)


def gps_residuals(model_txt_dir, gps_csv):
    """Similarity-align refined camera centres to the GPS track; print RMS."""
    centres = {}
    with open(os.path.join(model_txt_dir, "images.txt")) as f:
        raw = [ln for ln in f if not ln.startswith("#")]
    # Alternating image / points2D lines; the points2D line may be blank,
    # so consume pairs instead of filtering blanks first.
    img_lines = []
    i = 0
    while i < len(raw):
        if raw[i].strip():
            img_lines.append(raw[i])
            i += 2
        else:
            i += 1
    for ln in img_lines:
        p = ln.split()
        qw, qx, qy, qz = map(float, p[1:5])
        t = np.array(list(map(float, p[5:8])))
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),
             2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz),
             2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw),
             1 - 2 * (qx * qx + qy * qy)]])
        centres[p[9]] = -R.T @ t
    gps = {}
    with open(gps_csv) as f:
        for row in csv.DictReader(f):
            gps[int(row["idx"])] = (float(row["lat"]), float(row["lon"]))
    pairs = []
    for name, c in centres.items():
        m = re.match(r"(\d+)", name)
        if m and int(m.group(1)) in gps:
            pairs.append((c, gps[int(m.group(1))]))
    if len(pairs) < 3:
        print(f"GPS check: only {len(pairs)} matched cameras, skipped")
        return
    lat0 = math.radians(pairs[0][1][0])
    src = np.array([c for c, _ in pairs])
    dst = np.array([[math.radians(lon - pairs[0][1][1]) * 6371000 *
                     math.cos(lat0),
                     math.radians(lat - pairs[0][1][0]) * 6371000, 0.0]
                    for _, (lat, lon) in pairs])
    # Umeyama similarity transform src -> dst
    ms, md = src.mean(0), dst.mean(0)
    Xs, Xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(Xd.T @ Xs / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = (S @ np.diag(D)) / (np.sum(Xs ** 2) / len(src))
    aligned = scale * (src - ms) @ R.T + md
    resid = np.linalg.norm(aligned[:, :2] - dst[:, :2], axis=1)
    print(f"GPS check: {len(pairs)} cameras, scale {scale:.3f}, "
          f"residual RMS {np.sqrt(np.mean(resid ** 2)):.2f} m, "
          f"max {resid.max():.2f} m (drift diagnostic, not a BA prior)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--gps")
    a = ap.parse_args()
    tf = json.load(open(f"{a.dataset}/transforms.json"))
    init = f"{a.dataset}/sparse_init"
    fresh_dir(init)
    with open(f"{init}/cameras.txt", "w") as f:
        f.write(f"1 PINHOLE {tf['w']} {tf['h']} "
                f"{tf['fl_x']} {tf['fl_y']} {tf['cx']} {tf['cy']}\n")
    # images.txt: w2c from c2w (OpenGL->OpenCV flip YZ, invert)
    with open(f"{init}/images.txt", "w") as f:
        for i, fr in enumerate(tf["frames"], 1):
            c2w = np.array(fr["transform_matrix"], dtype=float)
            c2w[:3, 1:3] *= -1
            w2c = np.linalg.inv(c2w)
            qw, qx, qy, qz = rotmat_to_qvec(w2c[:3, :3])
            t = w2c[:3, 3]
            name = os.path.basename(fr["file_path"])
            f.write(f"{i} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} "
                    f"1 {name}\n\n")
    open(f"{init}/points3D.txt", "w").close()

    # Fresh database every run: reusing an old one silently keeps the old
    # camera model/features when intrinsics or images changed.
    db = f"{a.dataset}/colmap.db"
    if os.path.exists(db):
        os.remove(db)
    run(["colmap", "feature_extractor", "--database_path", db,
         "--image_path", f"{a.dataset}/images",
         "--ImageReader.single_camera", "1",
         "--ImageReader.camera_model", "PINHOLE",
         "--ImageReader.camera_params",
         f"{tf['fl_x']},{tf['fl_y']},{tf['cx']},{tf['cy']}",
         "--SiftExtraction.use_gpu", "0"])
    run(["colmap", "sequential_matcher", "--database_path", db,
         "--SequentialMatching.overlap", "10",
         "--SiftMatching.use_gpu", "0"])
    tri = f"{a.dataset}/sparse_tri"
    fresh_dir(tri)
    run(["colmap", "point_triangulator", "--database_path", db,
         "--image_path", f"{a.dataset}/images",
         "--input_path", init, "--output_path", tri,
         "--Mapper.ba_refine_focal_length", "0",
         "--Mapper.ba_refine_principal_point", "0",
         "--Mapper.ba_refine_extra_params", "0"])
    out = f"{a.dataset}/sparse_refined/0"
    fresh_dir(out)
    run(["colmap", "bundle_adjuster", "--input_path", tri,
         "--output_path", out,
         "--BundleAdjustment.refine_focal_length", "0",
         "--BundleAdjustment.refine_principal_point", "0",
         "--BundleAdjustment.refine_extra_params", "0"])
    # Text copy alongside binary, for the GPS check and eyeballing.
    run(["colmap", "model_converter", "--input_path", out,
         "--output_path", out, "--output_type", "TXT"])
    print("refined poses in", out)
    if a.gps:
        gps_residuals(out, a.gps)
    print("Next: ./difix3d-run.sh", a.dataset,
          "(uses sparse_refined/0; USE_TRANSFORMS=1 for unrefined)")


if __name__ == "__main__":
    main()
