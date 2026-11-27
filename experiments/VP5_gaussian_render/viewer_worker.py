"""Persistent CUDA viewport rasterizer; reads camera and selected observation IDs."""

import argparse
import os
from pathlib import Path
import struct
import sys


def read_exact(stream,n):
    data=stream.read(n)
    if not data:
        return None
    if len(data)!=n:
        raise EOFError("Truncated viewport request")
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",type=Path)
    parser.add_argument("bundle",type=Path)
    args=parser.parse_args()

    # CUDA initialization and optional compiler messages must never enter the socket protocol.
    with os.fdopen(os.dup(sys.stdout.fileno()),"wb") as output:
        os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
        import numpy as np
        import torch
        from experiments.VP0_data.freeze_manifest import sha256
        from experiments.VP5_gaussian_render import render_gaussians as gs

        if not torch.cuda.is_available():
            raise RuntimeError("3DGS needs the host CUDA GPU")
        with np.load(args.bundle,allow_pickle=False) as data:
            if str(data["scene_sha256"].item())!=sha256(args.scene):
                raise ValueError("3DGS bundle and native point scene do not match")
            counts=data["observation_counts"]
            piece_id=data["piece_id"]
            shape=(int(data["height"]),int(data["width"]))
            num_pieces=int(data["piece_count"])
            params=tuple(gs.tensor(data[k]) for k in ("means","quats","scales","opacity"))
            colors=gs.tensor(data["rgb"])
        if len(counts)!=len(piece_id) or counts.sum()!=len(colors) or (counts<1).any():
            raise ValueError("Invalid observation ranges in 3DGS bundle")
        obs_at_point=torch.as_tensor(np.repeat(np.arange(len(counts)),counts),device="cuda")
        pixels=int(np.prod(shape))
        inp=sys.stdin.buffer
        with torch.inference_mode():
            gs.witness()
            output.write(b"VP5GPU01")
            output.flush()
            while (camera_bytes:=read_exact(inp,21*8)) is not None:
                camera_values=np.frombuffer(camera_bytes,dtype="<f8")
                frame={"K":camera_values[:9].reshape(3,3),"world_to_camera":camera_values[9:].reshape(3,4)}
                chosen_bytes=read_exact(inp,4*num_pieces)
                if chosen_bytes is None:
                    raise EOFError("Missing viewport selection")
                chosen=np.frombuffer(chosen_bytes,dtype="<i4")
                use=chosen>=0
                obs=chosen[use]
                if (chosen<-1).any() or (obs>=len(counts)).any() or not np.array_equal(piece_id[obs],np.flatnonzero(use)):
                    raise ValueError("Selection does not match bundle pieces")
                if len(obs):
                    active=np.zeros(len(counts),bool)
                    active[obs]=True
                    ids=torch.as_tensor(active,device="cuda")[obs_at_point].nonzero().flatten()
                    rgbd,alpha,_=gs.rasterize(tuple(v[ids] for v in params),colors[ids],frame,shape)
                    rgb=(rgbd[0,:,:,:3].clamp(0,1)*255).round().to(torch.uint8).cpu().numpy()
                    covered=int((alpha>=.5).sum().item())
                else:
                    rgb=np.zeros((*shape,3),np.uint8)
                    covered=0
                assert 0<=covered<=pixels
                output.write(struct.pack("<I",covered))
                output.write(rgb.tobytes())
                output.flush()


if __name__=="__main__":
    main()
