#!/usr/bin/env bash
set -euo pipefail
python_path=${VP5_PYTHON:-python3}
run_suffix=${1:?Pass a fresh date-and-run suffix such as 20261127-001}
fixed() {
    local label=$1 patch=$2 path=$3 point=$4
    shift 4
    "$python_path" -m experiments.VP5_gaussian_render.render_gaussians \
        --patches "$patch" --path "$path"/camera_path.json --point-render "$point" \
        --out "results/VP5_${label}-fixed-${run_suffix}" "$@"
}
fixed corridor results/VP1_corridor-20261127-001 results/VP0_corridor-20261127-001 results/VP2_corridor-distance-20261127-001
fixed corridor-holdout results/VP1_corridor-holdout-20261127-001 results/VP0_corridor-holdout-aligned-20261127-001 results/VP2_corridor-holdout-B3B4-20261127-001
for scene in angled duplicate; do
    ref="results/VP0_synthetic-${scene}-20261127-001"
    fixed "synthetic-${scene}" "results/VP1_synthetic-${scene}-20261127-001" "$ref" \
          "results/VP2_synthetic-${scene}-20261127-001" --evaluation-reference "$ref"/manifest.json
done
