#!/usr/bin/env python3
"""WorldMirror 2.0 pose estimation -> Nerfstudio dataset.

Input: folder of images. Output: dataset dir with images/, transforms.json,
sparse_pc.ply / init.ply (init points), plus sparse/0 (COLMAP) when
WorldMirror writes it. Ready for splatfacto / Brush.

Format notes (HY-World-2.0 DOCUMENTATION.md, checked 2026-12-14):
- pipeline(output_path=...) writes <output>/<case>/<timestamp>/ unless
  strict_output_path is set, so we pass strict_output_path=<out>.
- camera_params.json is {"num_cameras": N,
  "extrinsics": [{"camera_id": 0, "matrix": 4x4 c2w, OpenCV convention}],
  "intrinsics": [{"camera_id": 0, "matrix": 3x3}]}.
- Inference resizes longest edge to target_size and center-crops to a
  multiple of 14, so intrinsics are rescaled back to the original image
  size before writing transforms.json.
- Nerfstudio expects OpenGL camera convention: c2w @ diag(1,-1,-1,1).

Needs HY-World-2.0 installed (see README-worldmirror.md), CUDA 12.8,
~5GB weights. 8GB VRAM: keep --target-size <= 518; bf16 is on and the
normal/gs heads are disabled to save memory (we only need poses+points).
"""
import argparse, glob, importlib.util, json, os, shutil, struct, sys

IMG_EXTS = (".jpg", ".jpeg", ".png")


def list_images(folder):
    return sorted(
        f for f in glob.glob(os.path.join(folder, "*"))
        if f.lower().endswith(IMG_EXTS)
    )


def image_size(path):
    """(w, h) for PNG/JPEG without PIL, so this runs anywhere."""
    with open(path, "rb") as fh:
        head = fh.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">II", head[16:24])
        if head[:2] == b"\xff\xd8":  # JPEG: scan for SOF marker
            fh.seek(2)
            while True:
                marker = fh.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    break
                seg_len = struct.unpack(">H", fh.read(2))[0]
                if marker[1] in (0xC0, 0xC1, 0xC2):
                    data = fh.read(5)
                    h, w = struct.unpack(">HH", data[1:5])
                    return w, h
                fh.seek(seg_len - 2, 1)
    raise ValueError(f"cannot read image size: {path}")


def inferred_size(w, h, target_size):
    """Size WorldMirror sees: longest edge -> target_size, center-crop /14."""
    scale = min(1.0, target_size / max(w, h))
    rw, rh = round(w * scale), round(h * scale)
    return max(14, rw // 14 * 14), max(14, rh // 14 * 14)


def opencv_c2w_to_opengl(mat):
    flip = (1.0, -1.0, -1.0, 1.0)
    return [[mat[r][c] * flip[c] for c in range(4)] for r in range(4)]


def convert(camera_params, image_files, target_size):
    """camera_params dict + sorted image paths -> transforms.json dict."""
    extr = sorted(camera_params["extrinsics"], key=lambda e: e["camera_id"])
    intr = {i["camera_id"]: i["matrix"] for i in camera_params["intrinsics"]}
    if len(extr) != len(image_files):
        raise ValueError(
            f"camera count {len(extr)} != image count {len(image_files)}; "
            "refusing to guess the mapping"
        )
    frames = []
    for entry, img in zip(extr, image_files):
        w, h = image_size(img)
        k = intr[entry["camera_id"]]
        # Intrinsics come back at inference resolution (target_size, e.g.
        # 392) while w/h are the original image size (e.g. 768). Rescale
        # fl/cx/cy to image pixels, else nerfstudio assumes ~125deg FOV
        # and shears the scene (Fairgreen 2026-12-16).
        s = w / float(target_size)
        frames.append({
            "file_path": f"images/{os.path.basename(img)}",
            "transform_matrix": opencv_c2w_to_opengl(entry["matrix"]),
            "fl_x": k[0][0] * s, "fl_y": k[1][1] * s,
            "cx": k[0][2] * s, "cy": k[1][2] * s,
            "w": w, "h": h,
        })
    first = frames[0]
    return {
        "camera_model": "OPENCV",
        "ply_file_path": "sparse_pc.ply",
        "fl_x": first["fl_x"], "fl_y": first["fl_y"],
        "cx": first["cx"], "cy": first["cy"],
        "w": first["w"], "h": first["h"],
        "frames": frames,
    }


def flip_ply_yz(src, dst):
    """Negate Y,Z of binary little-endian PLY vertices (OpenCV->OpenGL)."""
    import struct
    data = open(src, "rb").read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode()
    if "binary_little_endian" not in header:
        shutil.copy(src, dst); return
    props, count, in_vertex = [], 0, False
    sizes = {"float":4,"float32":4,"double":8,"uchar":1,"uint8":1,"int":4,"uint":4,"short":2,"ushort":2}
    for line in header.splitlines():
        t = line.split()
        if t[:2] == ["element", "vertex"]:
            count, in_vertex = int(t[2]), True
        elif t and t[0] == "element":
            in_vertex = False
        elif in_vertex and t and t[0] == "property":
            props.append((t[1], t[2]))
    stride = sum(sizes[t] for t, _ in props)
    off, fmt = {}, {}
    pos = 0
    for t, name in props:
        off[name] = pos; fmt[name] = "f" if sizes[t] == 4 and "float" in t else "d"
        pos += sizes[t]
    body = bytearray(data[end:end + count * stride])
    # OpenCV (Y down, Z forward) -> OpenGL (Y up, Z back) is a 180-degree
    # rotation about X. Positions and normals: negate Y,Z. Gaussian
    # rotations (rot_0..3, wxyz): premultiply by q_x180=(0,1,0,0), giving
    # (-x, w, -z, y). SH is degree 0 upstream, so colours need no change.
    has_rot = all(f"rot_{i}" in off for i in range(4))
    for i in range(count):
        base = i * stride
        for axis in ("y", "z", "ny", "nz"):
            if axis not in off:
                continue
            o = base + off[axis]; f = fmt[axis]
            v = struct.unpack_from("<" + f, body, o)[0]
            struct.pack_into("<" + f, body, o, -v)
        if has_rot:
            w, x, y, z = (
                struct.unpack_from("<" + fmt[f"rot_{j}"],
                                   body, base + off[f"rot_{j}"])[0]
                for j in range(4)
            )
            for j, v in enumerate((-x, w, -z, y)):
                struct.pack_into("<" + fmt[f"rot_{j}"],
                                 body, base + off[f"rot_{j}"], v)
    open(dst, "wb").write(data[:end] + bytes(body) + data[end + count * stride:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--target-size", type=int, default=518)
    # Cap init points for splatfacto on 8GB: upstream default is 2,000,000,
    # far more than a 25-view facade needs and heavy to initialise from.
    ap.add_argument("--max-init-points", type=int, default=300_000)
    # Feed-forward Gaussian head: direct gaussians.ply, no splatfacto
    # training. Costs extra VRAM, so pair with fewer frames / smaller
    # target size on the 8 GB card.
    ap.add_argument("--save-gs", action="store_true")
    # Upstream default cap is 5,000,000 Gaussians: at 392px x 19 frames the
    # raw head output is ~1.8M, a >100MB ply that is slow to open in Brush
    # for a feasibility check. Voxel-prune to 600k; raise for final quality.
    ap.add_argument("--max-gs-points", type=int, default=600_000)
    a = ap.parse_args()

    image_files = list_images(a.images)
    if not image_files:
        sys.exit(f"no images found in {a.images}")

    from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

    pipe = WorldMirrorPipeline.from_pretrained(
        "tencent/HY-World-2.0", enable_bf16=True,
        disable_heads=["normal"] if a.save_gs else ["normal", "gs"],
    )
    os.makedirs(a.out, exist_ok=True)
    result = pipe(
        input_path=a.images,
        output_path=a.out,
        strict_output_path=os.path.abspath(a.out),
        target_size=a.target_size,
        save_depth=True, save_normal=False, save_gs=a.save_gs,
        save_camera=True, save_points=True,
        # pycolmap has no linux/aarch64 wheel; COLMAP sparse is optional
        # (splatfacto/Brush use transforms.json + sparse_pc.ply).
        save_colmap=importlib.util.find_spec("pycolmap") is not None,
        # Pruning/compression that actually applies in this pipeline:
        # point-cloud voxel merging (capped), sky+edge masks (upstream
        # defaults, stated explicitly), and dropping the lowest-confidence
        # 10% of points. With --save-gs, Gaussian voxel pruning is capped
        # too (upstream default 5,000,000 is far more than a quick check
        # needs and makes Brush crawl).
        compress_pts=True,
        compress_pts_max_points=a.max_init_points,
        compress_gs_max_points=a.max_gs_points,
        apply_sky_mask=True, apply_edge_mask=True,
        apply_confidence_mask=True, confidence_percentile=10.0,
    )
    print("WorldMirror done:", result)

    cam_path = os.path.join(a.out, "camera_params.json")
    if not os.path.exists(cam_path):
        sys.exit(f"camera_params.json not in {a.out}; "
                 f"contents: {sorted(os.listdir(a.out))}")
    with open(cam_path) as fh:
        camera_params = json.load(fh)
    transforms = convert(camera_params, image_files, a.target_size)
    with open(os.path.join(a.out, "transforms.json"), "w") as fh:
        json.dump(transforms, fh, indent=2)
    print(f"wrote transforms.json with {len(transforms['frames'])} frames")

    for cand in ("points.ply", "point_cloud.ply", "gaussians.ply"):
        src = os.path.join(a.out, cand)
        if os.path.exists(src):
            # Points are in OpenCV world frame; poses were flipped to
            # OpenGL (Y,Z negated). Flip point Y,Z too or init cloud sits
            # mirrored vs cameras and training stretches to reconcile.
            flip_ply_yz(src, os.path.join(a.out, "sparse_pc.ply"))
            shutil.copy(os.path.join(a.out, "sparse_pc.ply"),
                        os.path.join(a.out, "init.ply"))
            print("init points from", cand)
            break
    else:
        print("WARNING: no points.ply; splatfacto will init from scratch")

    if a.save_gs:
        gs_src = os.path.join(a.out, "gaussians.ply")
        if os.path.exists(gs_src):
            # gaussians.ply is in the OpenCV world frame (Y down): opened
            # as-is in Brush the scene is upside down, which reads as a
            # failed reconstruction. Write an OpenGL-frame copy to view.
            gs_dst = os.path.join(a.out, "gaussians-opengl.ply")
            flip_ply_yz(gs_src, gs_dst)
            print(f"feed-forward Gaussians ready: {gs_dst} "
                  f"({os.path.getsize(gs_dst) / 1e6:.0f}MB, OpenGL frame; "
                  "open this one in Brush, not gaussians.ply)")
        else:
            print("WARNING: --save-gs set but no gaussians.ply written; "
                  f"contents: {sorted(os.listdir(a.out))}")

    imgdir = os.path.join(a.out, "images")
    os.makedirs(imgdir, exist_ok=True)
    for f in image_files:
        dst = os.path.join(imgdir, os.path.basename(f))
        if os.path.abspath(f) != os.path.abspath(dst):
            shutil.copy(f, dst)


if __name__ == "__main__":
    main()
