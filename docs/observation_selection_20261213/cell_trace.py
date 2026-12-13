"""Trace one changed point-rendering selection back to the original VP1 input pixels."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _panel(rgb, mask, size):
    """Leave sampled colors intact and draw the contour *outside* the selected pixels."""
    native = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    alpha = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
    if native.size != size:
        native = native.resize(size, Image.Resampling.NEAREST)
        alpha = alpha.resize(size, Image.Resampling.NEAREST)
    backdrop = Image.blend(Image.new("RGB", size, "#050A10"), native, 0.42)
    backdrop.paste("#FFCE45", (0, 0, *size), alpha.filter(ImageFilter.MaxFilter(5)))
    backdrop.paste(native, (0, 0), alpha)
    return backdrop


def _sheet(path, title, panels):
    h, w = panels[0][2].shape
    scale = max(1, (360 + w - 1) // w)
    w, h = w * scale, h * scale
    paper = Image.new("RGB", (3 * w + 72, h + 182), "#F6F9FA")
    draw = ImageDraw.Draw(paper)
    draw.text((20, 16), title, font=_font(22, True), fill="#142E43")
    for i, (heading, rgb, mask, caption) in enumerate(panels):
        x = 20 + i * (w + 16)
        draw.text((x, 62), heading, font=_font(17, True), fill="#214962")
        paper.paste(_panel(rgb, mask, (w, h)), (x, 91))
        draw.text((x, 100 + h), caption, font=_font(15), fill="#172F41")
    draw.text((20, 143 + h), "Gold outlines the cell. Inputs show stored samples. The target shows only pixels remaining after the depth test.",
              font=_font(15), fill="#476070")
    paper.save(path)


def _visible_cells(result, obs):
    valid = np.asarray(result["valid"], dtype=bool)
    winners = np.asarray(result["winner"])[valid]
    first = np.asarray(obs["first"])
    # VP1 stores points contiguously by observation. Skip invalid pixel IDs before lookup.
    idx = np.searchsorted(first, winners, side="right") - 1
    if (idx < 0).any() or (winners >= first[idx] + obs["count"][idx]).any():
        raise ValueError("Winning point lies outside observation ranges")
    cells = np.full(valid.shape, -1, dtype=np.int32)
    cells[valid] = obs["piece_id"][idx]
    return cells


def export(out: Path, scene: str, frame: dict, outputs: dict, points: dict,
           obs: dict, pieces: dict):
    """Compare static ranking with per-cell camera distance for a single target frame."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    methods = ("static", "distance")
    a, b = [np.asarray(outputs[name]["choice"]) for name in methods]
    changed = np.flatnonzero((a >= 0) & (b >= 0) & (a != b))
    record = dict(scene=str(scene), frame=str(frame["name"]), eligible_cells=int(len(changed)),
                  rule="Different nonempty static and distance choices. Most final distance pixels, then smallest cell ID.")
    path = out / "trace.json"
    if not len(changed):
        record.update(cell_id=None, note="No cell has different nonempty selections for both methods.")
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return

    visible = {m: _visible_cells(outputs[m], obs) for m in methods}
    distance = visible["distance"]
    area = np.bincount(distance[distance >= 0], minlength=len(b))
    cell = int(changed[np.argmax(area[changed])])
    chosen = {m: int(outputs[m]["choice"][cell]) for m in methods}
    count = {m: int((visible[m] == cell).sum()) for m in methods}
    record.update(cell_id=cell, parent_id=int(pieces["parent_id"][cell]),
                  chosen_observation_id=chosen, final_visible_pixels=count,
                  source_frame_definition="Zero-based local input index",
                  observations=[])
    h, w = distance.shape
    record["shape_hw"] = [h, w]
    sources = np.asarray(points["source_frame"])
    pixels = np.asarray(points["source_pixel"])
    for index in np.flatnonzero(obs["piece_id"] == cell):
        i = int(index)
        start, n = int(obs["first"][i]), int(obs["count"][i])
        selected = [m for m in methods if chosen[m] == i]
        record["observations"].append(dict(
            observation_id=i, source_frame=int(sources[start]),
            local_patch_id=int(obs["local_patch_id"][i]), first=start, source_sample_count=n,
            selected_by=selected, final_visible_pixels={m: count[m] if m in selected else 0 for m in methods}
        ))

    panels = []
    for method, label in (("static", "Static rank"), ("distance", "Distance")):
        i = chosen[method]
        start, n = int(obs["first"][i]), int(obs["count"][i])
        source = int(sources[start])
        if int(obs["piece_id"][i]) != cell or not np.all(sources[start:start + n] == source):
            raise ValueError("Selected observation has inconsistent source or cell")
        # Invert source_pixel within one input. Unstored source pixels remain black.
        use = sources == source
        rgb = np.zeros((h * w, 3), np.uint8)
        rgb[pixels[use]] = points["rgb"][use]
        mask = np.zeros(h * w, bool)
        mask[pixels[start:start + n]] = True
        panels.append((f"{label}  /  input {source}", rgb.reshape(h, w, 3), mask.reshape(h, w),
                       f"Observation {i}   /   {n:,} input samples"))
    rgb = np.where(outputs["distance"]["valid"][..., None], outputs["distance"]["rgb"], 0)
    panels.append(("Distance  /  target rendering", rgb, distance == cell,
                   f"{count['distance']:,} final pixels in this cell"))
    title = f"{scene}   /   {frame['name']}      Cell {cell}   /   parent {record['parent_id']}"
    _sheet(out / "trace.png", title, panels)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
