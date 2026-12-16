#!/usr/bin/env python3
"""Rescale transforms.json intrinsics from inference size to image size.
WorldMirror returns fl/cx at target size (392) while w/h are original (768);
nerfstudio then renders with ~125deg FOV and shears geometry.
Usage: python3 fix-transforms-intrinsics.py wm-fairgreen [inference-size]
"""
import json, os, shutil, sys
d = sys.argv[1] if len(sys.argv) > 1 else "wm-fairgreen"
infer = float(sys.argv[2]) if len(sys.argv) > 2 else 392.0
path = os.path.join(d, "transforms.json")
data = json.load(open(path))
shutil.copy(path, path + ".bak-intrinsics")
def fix(obj):
    w = obj.get("w")
    if not w or "fl_x" not in obj: return
    s = w / infer
    if abs(obj["cx"] * s - w / 2) > abs(obj["cx"] - w / 2):
        print(f"skip: cx={obj['cx']} already near centre {w/2}"); return
    for k in ("fl_x", "fl_y", "cx", "cy"):
        if k in obj: obj[k] *= s
    print(f"scaled intrinsics x{s:.3f}: fl_x={obj['fl_x']:.1f} cx={obj['cx']:.1f} w={w}")
fix(data)
for f in data.get("frames", []): fix(f)
json.dump(data, open(path, "w"), indent=2)
print("done, backup at", path + ".bak-intrinsics")
