"""Compare source confidence at the two-camera endpoint using a saved B4 selection."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render.render import raster_footprint


def describe(first, second):
    return {"first_higher": int((first > second).sum()), "second_higher": int((first < second).sum()),
            "ties": int((first == second).sum()), "first_median": float(np.median(first)),
            "second_median": float(np.median(second))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("patches", "rendered", "path", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.rendered / "manifest.json").read_text())
    assert meta["patch_manifest_sha256"] == vp0.sha256(args.patches / "manifest.json")
    assert meta["camera_path_sha256"] == vp0.sha256(args.path)
    path = json.loads(args.path.read_text())
    views = json.loads((args.patches / "views.json").read_text())
    frame = path["frames"][-1]
    assert len(views) == 2 and np.allclose(frame["world_to_camera"], views[-1]["world_to_camera"])
    shape = tuple(path["grid_hw"])
    obs = np.load(args.patches / "observations.npz")
    points = np.load(args.patches / "points.npz")
    buffer_path = args.rendered / f"VP2_B4/VP2_buffers/{frame['index']:03}.npz"
    chosen = np.load(buffer_path)["selected_observation"]
    point_obs = np.repeat(np.arange(len(obs["count"])), obs["count"])
    selected = np.isin(point_obs, chosen[chosen >= 0])
    winners, depths, projected = [], [], []
    label = points["local_patch_id"]
    source, pixel = points["source_frame"], points["source_pixel"]
    raw = np.full(len(pixel), np.nan)
    rank = raw.copy()
    scores = {}
    for view, metadata in enumerate(views):
        at = np.flatnonzero(source == view)
        with np.load(metadata["prediction"]) as pred:
            q = pred["confidence_raw"].ravel()
        finite = np.isfinite(q)
        percentile = np.full(len(q), np.nan)
        percentile[finite] = (rankdata(q[finite]) - .5) / finite.sum()
        raw[at], rank[at] = q[pixel[at]], percentile[pixel[at]]
        for patch in np.unique(label[at]):
            members = at[label[at] == patch]
            scores[view, int(patch)] = (np.nanmedian(raw[members]), np.nanmedian(rank[members]))
        ids = at[selected[at]]
        uv, z, front = vp0.project(points["world_xyz"][ids].astype(float), np.array(frame["K"]),
                                   np.array(frame["world_to_camera"]))
        hit, screen = raster_footprint(uv, shape, "nearest")
        ids, z = ids[front][hit], z[hit]
        projected.append((ids, screen))
        order = np.lexsort((pixel[ids], z, screen))
        first = order[np.r_[True, np.diff(screen[order]) != 0]]
        winner = np.full(np.prod(shape), -1, dtype=int)
        depth = np.full(np.prod(shape), np.nan)
        winner[screen[first]], depth[screen[first]] = ids[first], z[first]
        winners.append(winner)
        depths.append(depth)
    common = (winners[0] >= 0) & (winners[1] >= 0)
    paired = [w[common] for w in winners]
    comparisons = {}
    for name, values in (("raw", raw), ("within_view_percentile", rank)):
        medians = np.array([np.nanmedian(g) for g in np.split(values, np.cumsum(obs["count"])[:-1])])
        comparisons[name] = {"point": describe(*(values[i] for i in paired)),
                             "observation_median": describe(*(medians[point_obs[i]] for i in paired))}
    native = np.full(np.prod(shape), -1, int)
    native[pixel[source == 1]] = label[source == 1]
    ids, screen = projected[0]
    supported = native[screen] >= 0
    # Count each projected screen pixel once for each source patch.
    triplets = np.unique(np.column_stack((label[ids][supported], native[screen[supported]], screen[supported])), axis=0)
    pairs, count = np.unique(triplets[:, :2], axis=0, return_counts=True)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "patch_pairs.csv").open("w") as output:
        writer = csv.writer(output)
        writer.writerow(("first_patch", "second_patch", "overlap_pixels", "raw_first", "raw_second", "rank_first", "rank_second"))
        for (a, b), n in zip(pairs, count):
            x, y = scores[0, a], scores[1, b]
            writer.writerow((a, b, n, x[0], y[0], x[1], y[1]))
    relative = np.abs(depths[0][common] - depths[1][common]) / np.minimum(depths[0][common], depths[1][common])
    vp0.write_json(args.out / "manifest.json", {"target": views[-1]["id"], "status": "passed",
        "render_sha256": vp0.sha256(buffer_path), "patch_manifest_sha256": meta["patch_manifest_sha256"],
        "code_sha256": vp0.sha256(__file__), "selected_points_per_view": [len(p[0]) for p in projected],
        "competing_pixels": int(common.sum()), "relative_depth_denominator": "minimum camera Z",
        "near_ties_percent": {p: int((relative <= p / 100).sum()) for p in (1, 3, 5, 10)},
        "confidence_comparison": comparisons, "distinct_original_patch_pairs": len(pairs),
        "original_patch_confidence": {key: describe(np.array([scores[0, a][k] for a, b in pairs]),
                                                   np.array([scores[1, b][k] for a, b in pairs]))
                                      for k, key in enumerate(("raw", "within_view_percentile"))}})


if __name__ == "__main__":
    main()
