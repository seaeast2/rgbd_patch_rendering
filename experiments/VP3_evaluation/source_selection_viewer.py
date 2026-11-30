"""Show the B4 viewport and the observations selected on its five native depth maps."""

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render.render_patches import checked_tables
from experiments.VP4_cpp_renderer.verify import export_scene

STORE = Path("results/VP1_corridor-holdout-replay-20261127-001")
COLORS = np.array([(29, 181, 222), (255, 157, 55), (69, 215, 140),
                   (206, 137, 243), (247, 105, 121)], dtype=np.uint8)
SIZE = (1280, 772)
THUMB = (240, 160)
FPS = 12
STEPS = 24  # Poses per segment between two original cameras.


class Sample:
    def __init__(self, folder):
        self.folder = folder
        meta = json.loads((folder / "manifest.json").read_text())
        self.views = json.loads((folder / "views.json").read_text())
        if meta["status"] != "passed" or meta["intersection"] != "footprint":
            raise ValueError("Expected a verified footprint-intersection store")
        frozen = Path(meta["vp0_manifest"])
        if vp0.sha256(frozen) != meta["vp0_manifest_sha256"] or self.views != json.loads(frozen.read_text())["views"]:
            raise ValueError("Source cameras differ from the frozen manifest")
        self.points, self.obs, self.pieces = checked_tables(folder, meta)
        self.ids = [v["id"].rsplit("_", 1)[-1] for v in self.views]
        self.shape = tuple(self.views[0]["grid_hw"])
        if len(self.views) != len(COLORS) or any(tuple(v["grid_hw"]) != self.shape for v in self.views):
            raise ValueError("This sample layout needs five equally sized source depth maps")
        self.centers = np.array([v["center"] for v in self.views])
        matrices = np.array([v["world_to_camera"] for v in self.views])
        self.rotations = Slerp(np.arange(len(self.views)), Rotation.from_matrix(matrices[:, :, :3]))
        self.intrinsics = np.array([v["K"] for v in self.views])
        self.point_obs = np.repeat(np.arange(len(self.obs["count"]), dtype=np.int32), self.obs["count"])
        self.source = self.points["source_frame"]
        if not np.array_equal(self.obs["view_id"][self.point_obs], self.source):
            raise ValueError("Observation and point source cameras disagree")
        index = np.full((len(self.views), *self.shape), -1, np.int32)
        flat_index = index.reshape(len(self.views), -1)
        flat_index[self.source, self.points["source_pixel"]] = self.point_obs
        if np.count_nonzero(index >= 0) != len(self.point_obs):
            raise ValueError("A source pixel has ambiguous observation ownership")

        depths = []
        for view in self.views:
            if vp0.sha256(view["prediction"]) != view["prediction_sha256"]:
                raise ValueError(f"Source depth map changed: {view['id']}")
            depths.append(vp0.load_prediction(view["prediction"])[1])
        depths = np.stack(depths)
        valid = np.isfinite(depths) & (depths > vp0.NEAR)
        if np.any((index >= 0) & ~valid):
            raise ValueError("A patch contains an invalid original depth pixel")
        # One shared logarithmic depth scale for all sources and every viewport.
        lo, hi = np.percentile(np.log(depths[valid]), (2, 98))
        gray = np.zeros(depths.shape, np.uint8)
        gray[valid] = 42 + 162 * (1 - np.clip((np.log(depths[valid])-lo)/(hi-lo), 0, 1))
        self.background = np.repeat(gray[..., None], 3, axis=-1)
        # Keep the native pixel support, with darker edges between adjacent observations.
        edge = np.zeros(index.shape, bool)
        edge[:, 1:, :] = index[:, 1:, :] != index[:, :-1, :]
        edge[:, :, 1:] |= index[:, :, 1:] != index[:, :, :-1]
        gain = (.65 + gray.astype(np.float32) / 440) * np.where(edge, .65, 1)
        self.tint = np.clip(gain[..., None] * COLORS[:, None, None, :], 0, 255).astype(np.uint8)
        self.index = index  # -1 indexes the extra False sentinel in active.
        self.npieces = len(self.pieces["piece_id"])

    def pose(self, position, offset=(0., 0., 0.), yaw=0.):
        i = min(int(position), len(self.views)-2)
        t = position - i
        r = Rotation.from_euler("y", -yaw, degrees=True).as_matrix() @ self.rotations(position).as_matrix()
        center = (1-t)*self.centers[i] + t*self.centers[i+1] + offset
        k = (1-t)*self.intrinsics[i] + t*self.intrinsics[i+1]
        return dict(center=center.tolist(), K=k.tolist(),
                    world_to_camera=np.column_stack((r, -r@center)).tolist())

    @contextmanager
    def renderer(self, binary):
        with TemporaryDirectory() as temp:
            scene = Path(temp) / "patches.scene"
            path = dict(grid_hw=self.shape, frames=[self.pose(0)])
            export_scene(scene, path, self.points, self.obs, self.npieces, self.centers, False)
            process = subprocess.Popen([str(binary.resolve()), str(scene), "stream_selection", "-"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                yield process
            finally:
                process.stdin.close()
                process.stdout.close()
                if process.wait():
                    raise RuntimeError("Native selection renderer failed")

    def render(self, process, pose):
        e = np.asarray(pose["world_to_camera"])
        request = np.concatenate([pose["center"], np.ravel(pose["K"]), e[:, :3].ravel(), e[:, 3]])
        process.stdin.write(request.astype("<f8").tobytes())
        process.stdin.flush()
        n = self.npieces + int(np.prod(self.shape))
        data = process.stdout.read(4*n)
        if len(data) != 4*n:
            raise RuntimeError("Incomplete selection renderer response")
        buffer = np.frombuffer(data, "<i4")
        chosen = buffer[:self.npieces]
        winner = buffer[self.npieces:].reshape(self.shape)
        valid = winner >= 0
        points = winner[valid]
        selected = chosen[chosen >= 0]
        active = np.zeros(len(self.obs["count"])+1, bool)
        active[selected] = True
        if (not np.array_equal(self.obs["piece_id"][selected], np.flatnonzero(chosen >= 0))
                or not np.all(active[self.point_obs[points]])):
            raise ValueError("Viewport point is inconsistent with the selected observation")
        rgb = np.zeros((*self.shape, 3), np.uint8)
        rgb[valid] = self.points["rgb"][points]
        provenance = np.zeros_like(rgb)
        source = self.source[points]
        provenance[valid] = COLORS[source]
        counts = np.bincount(self.obs["view_id"][selected], minlength=len(COLORS))
        pixels = np.bincount(source, minlength=len(COLORS))
        return chosen, active, rgb, provenance, counts, pixels


class Board:
    def __init__(self, sample, font):
        self.sample = sample
        self.fonts = {size: ImageFont.truetype(str(font), size) for size in (16, 18, 22, 30)}
        self.base = Image.new("RGB", SIZE, "#111922")
        draw = ImageDraw.Draw(self.base)
        self.text(draw, (24, 12), "복도에서 시점을 옮기면 어느 원본이 선택될까?", 30)
        self.text(draw, (24, 66), "렌더링 영상", 22)
        self.text(draw, (648, 66), "같은 화면에서 픽셀을 그린 원본", 22)
        self.text(draw, (24, 474), "원본 깊이맵에서 선택된 분할셀", 22)
        self.text(draw, (390, 479), "색은 선택된 영역, 회색은 나머지 깊이입니다. 가까운 표면일수록 밝습니다.", 16)
        for i, label in enumerate(sample.ids):
            x = 24 + i*248
            color = tuple(map(int, COLORS[i]))
            draw.rounded_rectangle((x, 517, x+15, 532), radius=3, fill=color)
            self.text(draw, (x+24, 512), f"DSC {label}", 18)
        self.text(draw, (24, 740), "분할셀 수는 가림 검사 전의 선택 개수입니다. 화면 비율은 가림 검사 후 전체 뷰포트에서 차지한 면적입니다.", 16)

    def text(self, draw, xy, text, size):
        draw.text(xy, text, font=self.fonts[size], fill="#edf2f6")

    def frame(self, position, result):
        _, active, rgb, provenance, counts, pixels = result
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        i = min(int(position), len(self.sample.views)-2)
        self.text(draw, (885, 24), f"경로  {self.sample.ids[i]} → {self.sample.ids[i+1]}     구간 {(position-i)*100:.0f}%", 18)
        for x, array in ((24, rgb), (648, provenance)):
            # Preserve the camera aspect ratio and give both panels identical scaling.
            pane = Image.fromarray(array).resize((552, 368), Image.Resampling.NEAREST)
            image.paste(pane, (x+32, 98))
        total = np.prod(self.sample.shape)
        for i in range(len(COLORS)):
            x = 24 + i*248
            mask = active[self.sample.index[i]]
            panel = np.where(mask[..., None], self.sample.tint[i], self.sample.background[i])
            image.paste(Image.fromarray(panel).resize(THUMB, Image.Resampling.BOX), (x, 540))
            self.text(draw, (x, 706), f"{counts[i]:,}개  ·  화면 {pixels[i]/total:.1%}", 16)
        return image


def export(sample, process, board, out):
    out.mkdir(parents=True, exist_ok=False)
    encoder = subprocess.Popen([
        "gst-launch-1.0", "-q", "fdsrc", "!", "rawvideoparse", "format=rgb",
        f"width={SIZE[0]}", f"height={SIZE[1]}", f"framerate={FPS}/1", "!", "videoconvert",
        "!", "video/x-raw,format=I420", "!", "vp8enc", "target-bitrate=5500000", "threads=4",
        "deadline=100000", "!", "webmmux", "!", "filesink", f"location={out/'selection.webm'}"
    ], stdin=subprocess.PIPE)
    path, choices, rows = [], [], []
    try:
        for j in range((len(sample.views)-1)*STEPS+1):
            position = j/STEPS
            pose = sample.pose(position)
            result = sample.render(process, pose)
            chosen, _, _, _, counts, pixels = result
            frame = board.frame(position, result)
            encoder.stdin.write(frame.tobytes())
            if j == STEPS*2 + STEPS//2:
                frame.save(out/"preview.png")
            path.append(dict(index=j, position=position, **pose))
            row = dict(frame=j, time_s=j/FPS, selected=int(counts.sum()), visible_pixels=int(pixels.sum()))
            for i, label in enumerate(sample.ids):
                row[f"selected_{label}"] = counts[i]
                row[f"pixels_{label}"] = pixels[i]
            rows.append(row)
            choices.append(chosen.copy())
    finally:
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("WebM encoding failed")
    with (out/"per_frame.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/"choices.npz", selected_observation=np.stack(choices))
    vp0.write_json(out/"camera_path.json", dict(grid_hw=sample.shape, frames=path))
    vp0.write_json(out/"manifest.json", dict(
        input_manifest=str(sample.folder/"manifest.json"), input_sha256=vp0.sha256(sample.folder/"manifest.json"),
        source_ids=sample.ids, source_colors=COLORS.tolist(), method="B4 distance, surface normals, nearest point",
        frames=len(path), playback_fps=FPS, path="linear centers and intrinsics, SLERP rotations",
        depth_scale="global log-depth percentiles 2 and 98; nearer is brighter",
        selected_counts="one selected observation per eligible piece before the z-buffer",
        screen_fraction="winning pixels divided by all viewport pixels",
        code_sha256={p.name:vp0.sha256(p) for p in (Path(__file__), Path("experiments/VP4_cpp_renderer/main.cpp"))}))


def live(sample, process, board):
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("분할셀 선택 · 복도")
    label = tk.Label(root)
    label.pack()
    offset = np.zeros(3)
    yaw = 0.
    pending = None

    def refresh():
        nonlocal pending
        pending = None
        position = slider.get()
        result = sample.render(process, sample.pose(position, offset, yaw))
        image = board.frame(position, result)
        image.thumbnail((root.winfo_screenwidth()-40, root.winfo_screenheight()-140))
        preview = ImageTk.PhotoImage(image)
        label.configure(image=preview)
        label.image = preview

    def schedule(*_):
        nonlocal pending
        if pending is None:
            pending = root.after_idle(refresh)

    slider = tk.Scale(root, from_=0, to=len(sample.views)-1, resolution=.01, orient="horizontal",
                      label="촬영 경로", command=schedule)
    slider.pack(fill="x")
    step = np.median(np.linalg.norm(np.diff(sample.centers, axis=0), axis=1))/8
    moves = dict(w=(0,0,1), s=(0,0,-1), a=(-1,0,0), d=(1,0,0))
    def key(event):
        nonlocal yaw
        char = event.keysym.lower()
        if char in moves:
            camera = sample.pose(slider.get(), offset, yaw)
            rotation = np.array(camera["world_to_camera"])[:, :3]
            offset[:] += step * (rotation.T @ moves[char])
        elif char in ("q", "e"):
            yaw += 2 if char == "e" else -2
        elif char == "r":
            offset[:] = 0
            yaw = 0.
        else:
            return
        schedule()
    root.bind("<KeyPress>", key)
    tk.Label(root, text="경로 슬라이더 · W/S 전후 · A/D 좌우 · Q/E 회전 · R 경로 복귀").pack()
    schedule()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, default=STORE)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--font", default="NanumGothic.ttf")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--live", action="store_true")
    args = parser.parse_args()
    sample = Sample(args.patches)
    board = Board(sample, args.font)
    with sample.renderer(args.binary) as process:
        if args.live:
            live(sample, process, board)
        else:
            export(sample, process, board, args.out)


if __name__ == "__main__":
    main()
