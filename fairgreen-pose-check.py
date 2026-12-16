#!/usr/bin/env python3
"""Seconds-long pose/intrinsics check for wm-fairgreen before a long retrain.

Usage: python3 fairgreen-pose-check.py [wm-fairgreen]
Stdlib only, host-side, no container/GPU.

Why: the 2026-12-16 nerfacto base render came out diagonally sheared while
gt-rgb was upright. AUTO_SCALE=True (nerfstudio default: scale poses so max
|translation| = 1 after centering) is now being retried, but scale is only
one of three suspects. This prints the other two from transforms.json alone:
  1. Up vectors: --orientation-method up aligns the AVERAGE camera up with
     world z. If front/right crops disagree on up, the average is weak and
     the oriented scene rolls -- matching a diagonal horizon.
  2. Intrinsics vs image size: fl/w far from ~0.5 for a 90-degree crop means
     focal length is stated at a different resolution than w/h (e.g. 392
     inference size vs 768 images), which shears geometry.
Also prints translation extent, i.e. what auto-scale actually divides by.
"""
import json, math, os, statistics, sys

d = sys.argv[1] if len(sys.argv) > 1 else "wm-fairgreen"
meta = json.load(open(os.path.join(d, "transforms.json")))
frames = meta["frames"]
print(f"{d}: {len(frames)} frames")

centers, ups = [], []
for f in frames:
    m = f["transform_matrix"]  # OpenGL c2w: col0 right, col1 up, col2 back
    centers.append([m[r][3] for r in range(3)])
    up = [m[r][1] for r in range(3)]
    n = math.sqrt(sum(v * v for v in up)) or 1.0
    ups.append([v / n for v in up])

mean_c = [statistics.mean(c[r] for c in centers) for r in range(3)]
extent = [max(c[r] for c in centers) - min(c[r] for c in centers) for r in range(3)]
max_abs = max(abs(c[r] - mean_c[r]) for c in centers for r in range(3))
print(f"camera centres: extent x/y/z = {extent[0]:.3f} / {extent[1]:.3f} / {extent[2]:.3f}")
print(f"max |centre-mean| = {max_abs:.3f}  -> AUTO_SCALE divides translations by this")
if max_abs > 0.5:
    print("  note: poses already near unit scale; auto-scale changes little,")
    print("        so if the render is still sheared, scale was not the cause.")
else:
    print("  note: poses far from unit scale; auto-scale is a real change.")

# Unique centres (front+right pairs share a panorama centre)
uniq = []
for c in centers:
    if not any(math.dist(c, u) < 1e-3 for u in uniq):
        uniq.append(c)
print(f"unique camera centres: {len(uniq)} (expect ~11 for 11 panoramas x front/right)")

mean_up = [statistics.mean(u[r] for u in ups) for r in range(3)]
mean_up_len = math.sqrt(sum(v * v for v in mean_up))
print(f"mean up vector length = {mean_up_len:.3f} (1.0 = all cameras agree on up)")
if mean_up_len > 0:
    mu = [v / mean_up_len for v in mean_up]
    angs = [math.degrees(math.acos(max(-1.0, min(1.0, sum(u[r] * mu[r] for r in range(3))))))
            for u in ups]
    worst = sorted(zip(angs, [f["file_path"] for f in frames]), reverse=True)[:3]
    print(f"up deviation from mean: median {statistics.median(angs):.1f} deg, "
          f"max {max(angs):.1f} deg")
    for a, name in worst:
        print(f"  worst: {name} {a:.1f} deg")
    if statistics.median(angs) > 15 or mean_up_len < 0.9:
        print("  WARNING: cameras disagree on up; --orientation-method up can roll")
        print("           the scene. Try ORIENTATION=none or vertical next.")
    else:
        print("  up vectors consistent; orientation=up is not the likely culprit.")

for f in frames[:1] + frames[-1:]:
    w, h = f.get("w", meta.get("w")), f.get("h", meta.get("h"))
    fl_x, fl_y = f.get("fl_x", meta.get("fl_x")), f.get("fl_y", meta.get("fl_y"))
    cx, cy = f.get("cx", meta.get("cx")), f.get("cy", meta.get("cy"))
    fov = math.degrees(2 * math.atan(w / (2 * fl_x))) if fl_x else float("nan")
    print(f"{f['file_path']}: {w}x{h} fl_x={fl_x:.1f} fl_y={fl_y:.1f} "
          f"cx={cx:.1f} cy={cy:.1f} fl_x/w={fl_x / w:.3f} hFOV={fov:.0f} deg")
    if not (0.35 < fl_x / w < 0.75):
        print("  WARNING: fl_x/w outside 0.35-0.75; focal may be stated at a")
        print("           different resolution than w/h (392 vs 768 would be ~0.26).")
    if abs(cx - w / 2) > 0.1 * w or abs(cy - h / 2) > 0.1 * h:
        print("  WARNING: principal point far from image centre.")
print("done. Paste this output back; it separates scale / up / intrinsics")
print("without waiting for the full 15000+15000-step chain.")
