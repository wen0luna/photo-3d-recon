#!/usr/bin/env python3
"""Plot camera trajectory from transforms.json vs GPS from metadata.csv.

Usage: python3 plot_trajectory.py wm-naas/transforms.json naas-dense/metadata.csv
Outputs trajectory.png (top-down XZ) and prints step stats.
Healthy: smooth line along street, even steps, same direction as GPS.
"""
import csv, json, math, sys

def main():
    tf_path = sys.argv[1]
    gps_path = sys.argv[2] if len(sys.argv) > 2 else None
    tf = json.load(open(tf_path))
    cams = []
    for f in tf["frames"]:
        m = f["transform_matrix"]
        cams.append((m[0][3], m[1][3], m[2][3]))
    steps = [math.dist(cams[i], cams[i+1]) for i in range(len(cams)-1)]
    print(f"cameras {len(cams)}  step mean {sum(steps)/len(steps):.3f} "
          f"min {min(steps):.3f} max {max(steps):.3f}")
    print("fl_x", tf.get("fl_x"), "cx", tf.get("cx"), "w", tf.get("w"), "h", tf.get("h"))

    gps = []
    if gps_path:
        for row in csv.DictReader(open(gps_path)):
            gps.append((float(row["lon"]), float(row["lat"])))
        # to local metres
        lat0 = math.radians(gps[0][1])
        gps = [((lon-gps[0][0])*111320*math.cos(lat0), (lat-gps[0][1])*110540)
               for lon, lat in gps]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; install in container or pip install matplotlib")
        return
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([c[0] for c in cams], [c[2] for c in cams], "o-", label="camera XZ")
    for i, c in enumerate(cams):
        ax.annotate(str(i), (c[0], c[2]), fontsize=7)
    if gps:
        # scale GPS to camera span for shape comparison
        span_c = max(max(c[0] for c in cams)-min(c[0] for c in cams),
                     max(c[2] for c in cams)-min(c[2] for c in cams), 1e-6)
        span_g = max(max(g[0] for g in gps)-min(g[0] for g in gps),
                     max(g[1] for g in gps)-min(g[1] for g in gps), 1e-6)
        s = span_c / span_g
        ax.plot([g[0]*s for g in gps], [g[1]*s for g in gps], "x--", label="GPS (scaled)")
    ax.set_aspect("equal"); ax.legend(); ax.grid(True)
    ax.set_title("Camera trajectory (top-down) vs GPS")
    fig.savefig("trajectory.png", dpi=150)
    print("wrote trajectory.png")

if __name__ == "__main__":
    main()
