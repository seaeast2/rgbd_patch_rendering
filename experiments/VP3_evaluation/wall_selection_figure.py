"""Illustrate native patch labels and actual point selections in the two-camera wall example."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import numpy as np
from PIL import Image


def draw_wall_example(inputs, rendered, output, font_path, split="horizontal"):
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font_path).get_name(),
                         "axes.unicode_minus": False})
    frame = json.loads((inputs / "camera_path.json").read_text())["frames"][30]
    vertical = split == "vertical"
    # For the vertical illustration rotate the common crop counterclockwise,
    # choosing its aspect ratio so display pixels keep their original proportions.
    cols = np.arange(54, 106) if vertical else np.arange(17, 143)
    rows = np.arange(6, 114) if vertical else np.arange(30, 90)
    mid = len(rows) // 2
    # Display corresponding wall locations in all four panels.
    with np.load(inputs / "VP0_gt/030.npz") as target:
        world = target["world_xyz"][np.ix_(rows, cols)]
    panels = []
    for i in range(2):
        with np.load(inputs / f"input_{i:02}.npz") as view:
            e = view["extrinsics"]
            camera = world @ e[:, :3].T + e[:, 3]
            q = camera @ view["intrinsics"].T
            x, y = np.rint(q[..., :2] / q[..., 2:]).astype(int).transpose(2, 0, 1)
            assert np.all((x >= 0) & (x < view["depth_raw"].shape[1]))
            assert np.all((y >= 0) & (y < view["depth_raw"].shape[0]))
            labels = view["local_patch_id"][y, x]
            assert (labels[:mid] == 1).all() and (labels[mid:] == (1 if i == 0 else 4)).all()
            panels.append(view["rgb_processed"][y, x])
    for method, lower in (("B3", 0), ("B4", 1)):
        folder = rendered / f"VP2_{method}"
        with np.load(folder / "VP2_buffers/030.npz") as buf:
            assert buf["valid"][np.ix_(rows, cols)].all()
            source = buf["source_id"][np.ix_(rows, cols)]
            assert (source[:mid-1] == 1).all() and (source[mid:] == lower).all()
        with Image.open(folder / "VP2_rgb/030.png") as rgb:
            panels.append(np.array(rgb.convert("RGB"))[np.ix_(rows, cols)])

    ink, a_color, b_color = "#20333d", "#713956", "#125956"
    fig = plt.figure(figsize=(7.15, 5.5), facecolor="white")
    plan = fig.add_axes([.09, .787, .82, .19])
    plan.set(xlim=(-.04, 1.04), ylim=(-.08, 1.09)); plan.axis("off")
    plan.plot([.15, .85], [.96, .96], color=ink, lw=4, solid_capstyle="butt")
    plan.text(.5, .95, "같은 벽", ha="center", va="top", fontsize=11,
              color=ink, bbox=dict(facecolor="white", edgecolor="none", pad=2))
    for x, target_x, source, color in [(0, .31, "A", a_color), (1, .69, "B", b_color)]:
        plan.plot([x, target_x], [.29, .93], lw=1.05, color=color, ls="--")
        plan.add_patch(Polygon([(x-.017,.22),(x+.017,.22),(x+.026,.30),(x-.026,.30)],
                               color=color))
        plan.text(x, .16, "카메라 "+source, va="top", ha="center", color=color, fontsize=10)
    plan.plot([.03,.97],[.24,.24],color="#879297",lw=.9,zorder=0)
    position = frame["alpha"]
    plan.scatter([position], [.24], marker="D", color=ink, s=29)
    plan.text(position,.12,"가상 카메라 · B에 조금 더 가까운 시점",ha="center",va="top",fontsize=9,color=ink)

    halves = "좌우로 나눈 두 패치" if vertical else "위·아래가 두 패치"
    affected = "오른쪽" if vertical else "아래쪽"
    titles = ["입력 A  ·  벽 전체가 한 패치", f"입력 B  ·  {halves}",
              "B3  ·  부모 패치 단위 선택", "B4  ·  분할셀 단위 선택"]
    labels = [[(.50,"A · 패치 1",a_color)],
              [(.75,"B · 패치 1",b_color),(.25,"B · 패치 4",b_color)],
              [(.75,"B · 패치 1",b_color),(.25,"A · 패치 1",a_color)],
              [(.75,"B · 패치 1",b_color),(.25,"B · 패치 4",b_color)]]
    notes = [f"{affected} RGB에만 색 편차를 추가", "원래 벽 색을 유지",
             f"{affected}에서 A로 돌아감", f"{affected}도 B에서 가져옴"]
    for i, (left, bottom) in enumerate([(.065,.457),(.532,.457),(.065,.064),(.532,.064)]):
        ax = fig.add_axes([left, bottom, .401, .248])
        panel = np.rot90(panels[i]) if vertical else panels[i]
        ax.imshow(panel, aspect="auto", interpolation="nearest", extent=(0,1,0,1))
        ax.axis("off")
        ax.set_title(titles[i],fontsize=11,loc="left",pad=5,color=ink,weight="bold")
        ax.add_patch(Rectangle((0,0),1,1,fill=False,edgecolor=ink,lw=1.6))
        if i:
            boundary = ([.5,.5], [0,1]) if vertical else ([0,1], [.5,.5])
            ax.plot(*boundary,color="white",lw=2.5)
            ax.plot(*boundary,color=ink,lw=.9)
        for position, label, color in labels[i]:
            x, y = (1-position,.5) if vertical else (.5,position)
            ax.text(x,y,label,ha="center",va="center",fontsize=10,color="white",
                    bbox=dict(boxstyle="round,pad=.26",facecolor=color,edgecolor="white",linewidth=.6))
        ax.text(0,-.085,notes[i],ha="left",va="top",transform=ax.transAxes,fontsize=9.5,color=ink)
    fig.savefig(output,dpi=240,facecolor="white",bbox_inches="tight",pad_inches=.07)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","rendered","output","font"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--split", choices=("horizontal","vertical"), default="horizontal",
                        help="Orientation of the patch boundary in the illustration")
    args = parser.parse_args()
    draw_wall_example(args.inputs,args.rendered,args.output,args.font,args.split)
