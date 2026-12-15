#!/bin/bash
# One-command scene run on the RTX 5050:
#   preflight -> WorldMirror poses -> trajectory gate -> splatfacto
#   -> export -> prune -> verify outputs
#
# Usage:
#   ./run-scene-5050.sh <dataset-dir> <scene-name>
#   ./run-scene-5050.sh naas-sallins-2025-5050 sallins-2025
#
# <dataset-dir> must contain images/ and metadata.csv. If
# images_fallback19/ exists and WorldMirror fails (usually OOM on the
# 8 GB card), the script retries once with the fallback set.
#
# Reruns: if wm-<scene>/transforms.json already matches the image count,
# poses are reused (FORCE_WM=1 redoes them). A stale wm-<scene> with a
# mismatched frame count is moved aside, never mixed with new frames.
# DRY_RUN=1 prints the steps without running them.
set -euo pipefail
cd "$(dirname "$0")"

DATASET="${1:?usage: ./run-scene-5050.sh <dataset-dir> <scene-name>}"
SCENE="${2:?usage: ./run-scene-5050.sh <dataset-dir> <scene-name>}"
DATASET="${DATASET#./}"
DATASET="${DATASET%/}"
WM_DIR="wm-$SCENE"
DRY_RUN="${DRY_RUN:-0}"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

count_images() {
  find "$1" -maxdepth 1 -type f \
    \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l
}

# --- Preflight: fail in seconds, not after a container build -----------
for dep in worldmirror-container.sh difix3d-run.sh plot_trajectory.py; do
  if [ ! -f "$dep" ]; then
    echo "Missing $dep in $(pwd). Run 'git pull' first; if it is still" >&2
    echo "missing, stop and send this message back instead of continuing." >&2
    exit 1
  fi
done
for dep in worldmirror-container.sh difix3d-run.sh; do
  if [ ! -x "$dep" ]; then
    echo "$dep is not executable; fixing with chmod +x." >&2
    chmod +x "$dep"
  fi
done
if ! command -v podman >/dev/null 2>&1; then
  echo "podman not found on PATH; cannot run the containers." >&2
  exit 1
fi
if ! python3 -c 'import matplotlib' >/dev/null 2>&1; then
  echo "WARNING: host python3 has no matplotlib, so trajectory.png" >&2
  echo "will not be drawn. The numeric trajectory gate still runs;" >&2
  echo "send its printed stats back instead of the plot." >&2
fi

if [ ! -d "$DATASET/images" ]; then
  echo "Missing $DATASET/images" >&2
  echo "Unzip the dataset package into this directory first." >&2
  exit 1
fi
COUNT=$(count_images "$DATASET/images")
echo "Dataset $DATASET: $COUNT images, scene $SCENE"
if [ "$COUNT" -lt 10 ]; then
  echo "Too few images ($COUNT); check the unzip step." >&2
  exit 1
fi
EXPECTED="$COUNT"

# Frame count of an existing transforms.json, or empty if unreadable.
wm_frames() {
  python3 - "$WM_DIR/transforms.json" <<'PY' 2>/dev/null || true
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["frames"]))
except Exception:
    pass
PY
}

echo "=== Stage 1: WorldMirror poses (WM_TARGET_SIZE=392) ==="
REUSE=0
if [ -f "$WM_DIR/transforms.json" ] && [ "${FORCE_WM:-0}" != "1" ]; then
  EXISTING=$(wm_frames)
  if [ "$EXISTING" = "$COUNT" ]; then
    echo "Reusing existing $WM_DIR ($EXISTING frames match $COUNT images)."
    echo "Set FORCE_WM=1 to redo pose estimation."
    REUSE=1
  elif [ -n "$EXISTING" ]; then
    BACKUP="$WM_DIR-stale-$(date +%Y%m%d-%H%M%S)"
    echo "Existing $WM_DIR has $EXISTING frames, dataset has $COUNT;" >&2
    echo "moving it to $BACKUP so old frames cannot mix in." >&2
    run mv "$WM_DIR" "$BACKUP"
  fi
fi

if [ "$REUSE" != "1" ]; then
  if [ "$DRY_RUN" = "1" ]; then
    echo "+ WM_TARGET_SIZE=392 ./worldmirror-container.sh $DATASET/images $WM_DIR"
  elif ! WM_TARGET_SIZE=392 ./worldmirror-container.sh \
      "$DATASET/images" "$WM_DIR"; then
    if [ -d "$DATASET/images_fallback19" ]; then
      EXPECTED=$(count_images "$DATASET/images_fallback19")
      echo "WorldMirror failed; retrying with images_fallback19" >&2
      echo "($EXPECTED images). Note: this also triggers on non-OOM" >&2
      echo "failures, so keep the error above if the retry fails too." >&2
      rm -rf "$WM_DIR"
      WM_TARGET_SIZE=392 ./worldmirror-container.sh \
        "$DATASET/images_fallback19" "$WM_DIR"
    else
      echo "WorldMirror failed and no fallback set exists." >&2
      exit 1
    fi
  fi
fi

echo "=== Stage 2: trajectory gate ==="
if [ "$DRY_RUN" = "1" ]; then
  echo "+ python3 plot_trajectory.py $WM_DIR/transforms.json $DATASET/metadata.csv"
  echo "+ numeric gate: frame count, finite poses, step-size sanity"
else
  # Numeric gate first: a twisted/jumping trajectory must stop the run
  # BEFORE 15000 training steps, since nobody can eyeball the plot
  # mid-script. Thresholds are deliberately loose (only gross failures
  # abort): frame count must match, poses finite, no zero steps, and
  # the largest step at most 8x the median step.
  python3 - "$WM_DIR/transforms.json" "$EXPECTED" <<'PY'
import json, math, statistics, sys
tf = json.load(open(sys.argv[1]))
expected = int(sys.argv[2])
cams = []
for f in tf["frames"]:
    m = f["transform_matrix"]
    cams.append((m[0][3], m[1][3], m[2][3]))
print(f"trajectory gate: {len(cams)} cameras, expected {expected}")
if len(cams) != expected:
    sys.exit(f"ABORT: frame count {len(cams)} != image count {expected}")
if not all(math.isfinite(v) for c in cams for v in c):
    sys.exit("ABORT: non-finite camera position in transforms.json")
steps = [math.dist(cams[i], cams[i + 1]) for i in range(len(cams) - 1)]
med = statistics.median(steps)
print(f"step median {med:.4f} min {min(steps):.4f} max {max(steps):.4f}")
if med <= 0 or min(steps) <= 0:
    sys.exit("ABORT: duplicate/zero camera steps; poses look broken")
if max(steps) > 8 * med:
    sys.exit("ABORT: largest step >8x median; trajectory jumps. "
             "Send transforms.json back, do not train.")
print("trajectory gate: PASS")
PY
  if [ -f "$DATASET/metadata.csv" ]; then
    run python3 plot_trajectory.py "$WM_DIR/transforms.json" \
      "$DATASET/metadata.csv"
  else
    echo "No metadata.csv; plotting without GPS comparison."
    run python3 plot_trajectory.py "$WM_DIR/transforms.json"
  fi
  if [ ! -f trajectory.png ]; then
    echo "WARNING: trajectory.png was not produced (matplotlib?)." >&2
    echo "The numeric gate above passed; send its stats back." >&2
  fi
fi

echo "=== Stage 3: splatfacto training + export + prune ==="
if [ -d outputs ]; then
  BACKUP="outputs-before-$SCENE-$(date +%Y%m%d-%H%M%S)"
  run mv outputs "$BACKUP"
  echo "Old outputs moved to $BACKUP"
fi
run ./difix3d-run.sh "$WM_DIR"

if [ "$DRY_RUN" != "1" ]; then
  for out in outputs/export/splat.ply outputs/export/splat-clean.ply; do
    if [ ! -s "$out" ]; then
      echo "ERROR: expected output missing or empty: $out" >&2
      exit 1
    fi
  done
fi

echo "=== Done ==="
echo "Raw model:    outputs/export/splat.ply"
echo "Pruned model: outputs/export/splat-clean.ply"
echo "Trajectory:   trajectory.png"
echo "View with brush_app, or ./viewer-run.sh then http://127.0.0.1:7007"
