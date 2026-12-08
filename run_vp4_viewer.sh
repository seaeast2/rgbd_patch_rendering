#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
renderer="$repo_dir/results/build/vp4_renderer/vp4_renderer"
scene_dir="$repo_dir/results/VP4_parity-replay-20261127-001"
output_dir="$repo_dir/results/VP4_viewer"

if [[ ! -x "$renderer" ]]; then
    printf 'Renderer is missing or not executable: %s\n' "$renderer" >&2
    exit 1
fi
for scene in "$scene_dir/B4.scene" "$scene_dir/B0.scene"; do
    if [[ ! -f "$scene" || ! -r "$scene" ]]; then
        printf 'Cannot read scene: %s\n' "$scene" >&2
        exit 1
    fi
done

mkdir -p -- "$output_dir"
exec "$renderer" "$scene_dir/B4.scene" view "$output_dir/camera.json" \
    --compare "$scene_dir/B0.scene"
