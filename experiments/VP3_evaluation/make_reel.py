"""Build aligned, lossless animated comparisons from already rendered frames."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path",required=True,type=Path)
    parser.add_argument("--render",action="append",required=True,
                        help="LABEL=path to a VP2_rgb or VP5_rgb folder")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--stage",choices=("VP3","VP5"),default="VP3")
    args=parser.parse_args()
    path=json.loads(args.path.read_text())
    sources=[(item.split("=",1)[0],Path(item.split("=",1)[1])) for item in args.render]
    tiles=len(sources)
    if tiles<2 or len({label for label,_ in sources})!=tiles:
        raise ValueError("At least two distinctly labelled renders are needed")
    for _,directory in sources:
        if not directory.is_dir():
            raise ValueError(f"Missing RGB output: {directory}")
    h,w=path["grid_hw"]
    width=312
    height=round(width*h/w)
    count=min(tiles,3)
    rows=(tiles+count-1)//count
    sheet_size=(count*width,rows*(height+24))
    montage=[]
    hashes={label:{} for label,_ in sources}
    for frame in path["frames"]:
        index=frame["index"]
        sheet=Image.new("RGB",sheet_size,"white")
        draw=ImageDraw.Draw(sheet)
        for i,(label,directory) in enumerate(sources):
            tile=directory/f"{index:03d}.png"
            hashes[label][tile.name]=vp0.sha256(tile)
            with Image.open(tile) as image:
                if image.size!=(w,h):
                    raise ValueError(f"Wrong raster size: {tile}")
                point=(i%count*width,i//count*(height+24))
                draw.text((point[0]+6,point[1]+4),f"{label} | {index:02d}",fill="black")
                sheet.paste(image.resize((width,height),Image.Resampling.LANCZOS),
                            (point[0],point[1]+24))
        montage.append(sheet)
    args.out.mkdir(parents=True,exist_ok=False)
    movie=args.out/"path_replay.apng"
    montage[0].save(movie,format="PNG",save_all=True,append_images=montage[1:],
                    duration=67,loop=0,disposal=0,blend=0)
    with Image.open(movie) as check:
        if check.n_frames!=len(path["frames"]):
            raise RuntimeError("APNG is missing path frames")
    montage[len(montage)//2].save(args.out/"midpoint.png")
    vp0.write_json(args.out/"manifest.json",{"stage":args.stage,"status":"passed",
        "frames":len(montage),"frame_duration_ms":67,"camera_path_sha256":vp0.sha256(args.path),
        "full_frame_png_sha256":hashes,"source_directories":{label:str(d) for label,d in sources},
        "movie_sha256":vp0.sha256(movie),"code_sha256":vp0.sha256(__file__)})


if __name__=="__main__":
    main()
