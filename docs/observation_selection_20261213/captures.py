"""Lossless point-render comparisons for one camera pose. No metric calculations are pooled."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_METHODS = {
    "fixed": "Fixed / strict",
    "static": "Static rank",
    "parent": "Parent patch",
    "distance": "Cell / distance",
    "angle": "Cell / angle",
}
# Local VP1 source_frame indices, starting at zero. Black is reserved for missing data.
_PALETTE = (
    "#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#F0E442",
    "#0072B2", "#D55E00", "#C1A7F7", "#ADDE78", "#F7F8FA",
)
_PLUS, _MINUS, _ZERO = "#20B486", "#E47B2B", "#394655"
_LIMIT = 32
_INK, _GRAY = "#172F41", "#486070"


def _rgb(code):
    return tuple(bytes.fromhex(code[1:]))


def _font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow before 10.1
            return ImageFont.load_default()


def _sheet(path, title, columns, rows, key, note):
    """Keep source pixels intact. Only tiny test fixtures need nearest-neighbor enlargement."""
    width, height = rows[0][1][0].size
    factor = max(1, (340 + width - 1) // width)
    width *= factor
    height *= factor
    gap, left, top = 12, 164, 95
    stride = width + gap
    bottom = top + len(rows) * (height + gap)
    sheet = Image.new("RGB", (left + len(columns) * stride + 12, bottom + 79), "#F7F9FB")
    draw = ImageDraw.Draw(sheet)
    draw.text((22, 17), title, fill=_INK, font=_font(23, True))
    for col, name in enumerate(columns):
        draw.text((left + col * stride, 63), name, fill=_GRAY, font=_font(17, True))
    for i, (label, panels) in enumerate(rows):
        y = top + i * (height + gap)
        draw.text((18, y + 5), label, fill=_INK, font=_font(15, True))
        for j, panel in enumerate(panels):
            if factor != 1:
                panel = panel.resize((width, height), Image.Resampling.NEAREST)
            sheet.paste(panel, (left + j * stride, y))
    x = 20
    legend_font = _font(15)
    for color, text in key:
        draw.rectangle((x, bottom + 10, x + 16, bottom + 26), fill=color)
        draw.text((x + 23, bottom + 8), text, fill=_INK, font=legend_font)
        x += int(draw.textlength(text, font=legend_font)) + 50
    draw.text((20, bottom + 43), note, fill=_GRAY, font=_font(14))
    sheet.save(path)


def _advantage(other, distance, reference, common):
    # Sum in signed integers before dividing, so exact ties cannot acquire a tint.
    def error_sum(im):
        return np.abs(im.astype(np.int16) - reference).sum(axis=-1, dtype=np.int16)

    delta = (error_sum(other) - error_sum(distance)) / 3.0
    intensity = np.minimum(np.abs(delta) / _LIMIT, 1)[..., None]
    end = np.where((delta > 0)[..., None], _rgb(_PLUS), _rgb(_MINUS))
    result = np.rint((1 - intensity) * _rgb(_ZERO) + intensity * end).astype(np.uint8)
    result[~common] = 0
    return Image.fromarray(result)


def export(out: Path, scene: str, frame: dict, outputs: dict, points: dict,
           obs: dict, pieces: dict):
    """Write native-resolution PNGs, a method comparison, and optional reference comparisons."""
    # The displayed camera is the source of the final depth winner, not just the cell choice.
    del obs, pieces
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = np.asarray(points["source_frame"])
    ids = [int(i) for i in np.unique(source)]
    if not ids or ids[0] < 0 or ids[-1] >= len(_PALETTE):
        raise ValueError("Expected local camera IDs in the range 0 to 9")
    palette = np.array([_rgb(c) for c in _PALETTE], dtype=np.uint8)
    rows = []
    colors, masks = {}, {}
    shape = outputs["distance"]["valid"].shape
    for method, label in _METHODS.items():
        item = outputs[method]
        valid = np.asarray(item["valid"], dtype=bool)
        winner = np.asarray(item["winner"])
        rgb = np.asarray(item["rgb"])
        if valid.shape != shape or winner.shape != shape or rgb.shape != (*shape, 3):
            raise ValueError(f"Inconsistent dimensions for {method}")
        if np.any(valid & ((winner < 0) | (winner >= len(source)))):
            raise ValueError(f"Invalid point index in covered pixels for {method}")
        masks[method] = valid
        colors[method] = np.where(valid[..., None], rgb, 0).astype(np.uint8)
        cameras = np.zeros((*shape, 3), dtype=np.uint8)
        cameras[valid] = palette[source[winner[valid]]]
        maps = {
            "rgb": Image.fromarray(colors[method]),
            "source": Image.fromarray(cameras),
            "coverage": Image.fromarray(valid.astype(np.uint8) * 255),
        }
        for kind, image in maps.items():
            image.save(out / f"{method}_{kind}.png")
        rows.append((label, list(maps.values())))

    title = f"{scene}   /   {frame['name']}"
    key = [(_PALETTE[i], f"Camera {i}") for i in ids]
    _sheet(out / "overview.png", title + "     Point rendering",
           ["Rendered RGB", "Source camera", "Coverage"], rows, key,
           "Camera IDs are local to the input set. Black in the source map means no point. White in the coverage mask means covered.")
    legend = [
        title,
        "fixed = strict prior selection, no fallback.",
        "static = fixed ranking by within-cell point count, first visible candidate.",
        "parent = parent patch. Distance and angle choose per cell.",
        "*_rgb.png: unchanged RGB at covered pixels, black at uncovered pixels.",
        "*_coverage.png: white = covered, black = uncovered.",
        "*_source.png: source_frame of the final winning point. Black = uncovered.",
        *[f"Camera {i} = {_PALETTE[i]} (zero-based input index)" for i in ids],
    ]
    if frame.get("rgb") is not None:
        gt = np.asarray(frame["rgb"])
        if gt.shape != (*shape, 3):
            raise ValueError("Reference dimensions differ from the rendered images")
        reference = Image.fromarray(gt)
        reference.save(out / "reference.png")
        panels = [reference]
        for other in ("fixed", "static", "parent", "angle"):
            common = masks[other] & masks["distance"]
            panel = _advantage(colors[other], colors["distance"], gt.astype(np.int16), common)
            panel.save(out / f"distance_vs_{other}.png")
            panels.append(panel)
        _sheet(out / "error_overview.png", title + "     Color error relative to the reference",
               ["Reference RGB", "Distance vs. fixed", "Distance vs. static rank",
                "Distance vs. parent patch", "Distance vs. angle"],
               [("Pixel error", panels)],
               [(_PLUS, "Distance better"), (_MINUS, "Other better"),
                (_ZERO, "Tie"), ("#000000", "Outside common coverage")],
               "Difference in per-pixel RGB MAE (other minus distance). Each pair uses its own common coverage. Full color at 32 or more.")
        legend += [
            "reference.png: target image. Error maps use only the two methods' joint coverage.",
            "distance_vs_*.png: delta = MAE(other) - MAE(distance).",
            "MAE(image) = mean over R, G, B of |image - reference| at this pixel (0 to 255).",
            f"Positive = distance better ({_PLUS}), negative = other better ({_MINUS}).",
            f"Tie = {_ZERO}. Black = outside joint coverage.",
            f"Colors interpolate from tie to the endpoint by min(abs(delta) / {_LIMIT}, 1).",
        ]
    (out / "legend.txt").write_text("\n".join(legend) + "\n", encoding="utf-8")
