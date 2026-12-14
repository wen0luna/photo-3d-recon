#!/usr/bin/env python3
"""3D reconstruction pipeline: uploaded photos -> COLMAP -> Nerfstudio splatfacto (3DGS).
Runs inside the retained Azure image naas3dgsdeng.azurecr.io/nerfstudio:latest on a GPU VM/container.
Usage: run_recon.py --input /data/input --output /outputs --iterations 15000
Input: one or many photos. >=10 overlapping photos recommended for real 3DGS.
Single photo: cannot do true multi-view 3DGS; job is marked needs_more_photos.
"""
import argparse, json, subprocess, sys
from pathlib import Path

def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--iterations", type=int, default=15000)
    args = ap.parse_args()
    inp, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in inp.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
    status = {"photo_count": len(photos), "stage": "started"}
    (out/"status.json").write_text(json.dumps(status, indent=2))
    if len(photos) < 3:
        status.update(stage="needs_more_photos",
            message="Single/few photos cannot do true multi-view 3DGS. Upload 20-100 overlapping photos around the scene.")
        (out/"status.json").write_text(json.dumps(status, indent=2))
        print(status["message"]); return 2
    processed = out/"processed"
    run(["ns-process-data","images","--data",str(inp),"--output-dir",str(processed)])
    status["stage"]="colmap_done"; (out/"status.json").write_text(json.dumps(status, indent=2))
    run(["ns-train","splatfacto","--data",str(processed),"--output-dir",str(out/"train"),
         "--max-num-iterations",str(args.iterations),"--viewer.quit-on-train-completion","True"])
    config = next((out/"train").rglob("config.yml"))
    run(["ns-export","gaussian-splat","--load-config",str(config),"--output-dir",str(out/"export")])
    status.update(stage="done", config=str(config), export=str(out/"export"))
    (out/"status.json").write_text(json.dumps(status, indent=2))
    print("DONE", out/"export")
    return 0

if __name__ == "__main__":
    sys.exit(main())
