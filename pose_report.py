#!/usr/bin/env python3
"""Judge a COLMAP pose refinement before spending a training run on it.

Usage: python3 pose_report.py <dataset-dir>
  e.g. python3 pose_report.py wm-junction
Reads <dataset>/transforms.json (WorldMirror initial poses, OpenGL c2w)
and <dataset>/sparse_refined/0/{images,points3D}.txt (refined COLMAP
model from refine_poses.py). Stdlib only, runs on the host, no container.

Prints: images kept/dropped, triangulated point count, mean/median
reprojection error, and how far BA actually moved each camera centre
and rotation vs the WorldMirror initial poses. If poses barely moved
or points are few / reprojection error is high, training on the refined
poses is unlikely to beat the unrefined run -- check that first instead
of finding out from a screenshot 25 minutes later.
"""
import json, math, os, statistics, sys


def quat_to_rot(qw, qx, qy, qz):
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),
         2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz),
         2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw),
         1 - 2 * (qx * qx + qy * qy)],
    ]


def transpose(m):
    return [[m[r][c] for r in range(3)] for c in range(3)]


def matvec(m, v):
    return [sum(m[r][c] * v[c] for c in range(3)) for r in range(3)]


def rot_angle_deg(r1, r2):
    """Angle of r1^T r2 in degrees."""
    trace = sum(r1[c][r] * r2[c][r] for r in range(3) for c in range(3))
    cosang = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(cosang))


def read_refined_images(path):
    """images.txt -> {name: (centre, R_c2w_opengl)}."""
    with open(path) as f:
        raw = [ln for ln in f if not ln.startswith("#")]
    out = {}
    i = 0
    while i < len(raw):
        if not raw[i].strip():
            i += 1
            continue
        p = raw[i].split()
        i += 2  # skip the POINTS2D line (may be blank)
        qw, qx, qy, qz = map(float, p[1:5])
        t = list(map(float, p[5:8]))
        r_w2c = quat_to_rot(qw, qx, qy, qz)
        r_c2w = transpose(r_w2c)
        centre = [-x for x in matvec(r_c2w, t)]
        # COLMAP/OpenCV camera axes -> OpenGL, matching transforms.json:
        # flip the y/z columns of the c2w rotation.
        r_gl = [[r_c2w[r][0], -r_c2w[r][1], -r_c2w[r][2]] for r in range(3)]
        out[p[9]] = (centre, r_gl)
    return out


def read_points(path):
    errors = []
    with open(path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split()
            if len(p) >= 8:
                errors.append(float(p[7]))
    return errors


def fmt(vals, unit):
    return (f"median {statistics.median(vals):.3f}{unit}, "
            f"max {max(vals):.3f}{unit}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dataset = sys.argv[1].rstrip("/")
    tf = json.load(open(os.path.join(dataset, "transforms.json")))
    model = os.path.join(dataset, "sparse_refined", "0")
    refined = read_refined_images(os.path.join(model, "images.txt"))
    errors = read_points(os.path.join(model, "points3D.txt"))

    init = {}
    for fr in tf["frames"]:
        m = fr["transform_matrix"]
        init[os.path.basename(fr["file_path"])] = (
            [m[0][3], m[1][3], m[2][3]],
            [row[:3] for row in m[:3]],
        )

    kept = [n for n in init if n in refined]
    dropped = [n for n in init if n not in refined]
    print(f"images: {len(kept)}/{len(init)} kept"
          + (f", dropped {dropped}" if dropped else ""))
    if errors:
        print(f"points: {len(errors)} triangulated, reprojection error "
              f"mean {statistics.mean(errors):.2f}px, "
              f"median {statistics.median(errors):.2f}px")
    else:
        print("points: 0 triangulated -- refinement found no structure, "
              "do not train on these poses")
        return
    if not kept:
        print("no image names match transforms.json; nothing to compare")
        return

    centre_moves, rot_moves = [], []
    for name in kept:
        c0, r0 = init[name]
        c1, r1 = refined[name]
        centre_moves.append(math.dist(c0, c1))
        rot_moves.append(rot_angle_deg(r0, r1))
    print(f"camera centre moved: {fmt(centre_moves, ' (scene units)')}")
    print(f"camera rotation moved: {fmt(rot_moves, ' deg')}")

    # Trajectory extent ratio catches a global scale drift in BA, which
    # would otherwise look like every camera moved a lot.
    def extent(centres):
        mean = [statistics.mean(c[a] for c in centres) for a in range(3)]
        return math.sqrt(sum(math.dist(c, mean) ** 2 for c in centres))
    e0 = extent([init[n][0] for n in kept])
    e1 = extent([refined[n][0] for n in kept])
    if e0 > 0:
        print(f"trajectory scale refined/initial: {e1 / e0:.3f}")


if __name__ == "__main__":
    main()
