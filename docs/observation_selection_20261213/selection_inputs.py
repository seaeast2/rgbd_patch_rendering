"""Check each original confidence sample against the frozen VP0 and VP1 inputs."""
import json
from pathlib import Path
import numpy as np
from run_study import freeze_manifest
from scene_io import _paths,_digest

# infer.py lines 81-96, dense_head.py 145-153, visual_util.py 36-55.
EVIDENCE=dict(workspace_commit='c8ba93fe82a7ab66f143f9db5134537eb292d5e5',
              inference_code_sha256='6169c491164c4075f0fa0da99fd05e53ef29f100a7c62890100196a5ff7ac9dd',
              model_commit='48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6',
              checkpoint_sha256='c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934',
              preprocess='balanced/bicubic',resolution=512,one_image_per_forward=False)


def connect(pred,v,pts,i):
    rgb,z,q,k,e=[pred[key] for key in ('rgb_processed','depth_raw','confidence_raw','intrinsics','extrinsics')]
    if q.shape!=z.shape or list(q.shape)!=v['grid_hw'] or not np.array_equal(k,v['K']) or not np.array_equal(e,v['world_to_camera']):
        raise ValueError('camera or grid mismatch')
    world,pixels,_=freeze_manifest.unproject(z.astype(float),k.astype(float),e.astype(float))
    idx=np.flatnonzero(pts['source_frame']==i)
    idx=idx[np.argsort(pts['source_pixel'][idx])]
    if not (np.array_equal(pts['source_pixel'][idx],pixels) and
            np.array_equal(world.astype(pts['world_xyz'].dtype),pts['world_xyz'][idx]) and
            np.array_equal(rgb.reshape(-1,3)[pixels],pts['rgb'][idx])):
        raise ValueError('source pixel, depth or RGB mismatch')
    return idx,q.ravel()[pixels]


def load_q(results,scene,data):
    vp0,vp1,_=_paths(Path(results),scene)
    manifest=json.loads((vp0/'manifest.json').read_text())
    info=dict(ids=data['source_ids'],files={},cache={})
    for folder,names in [(vp0,['manifest.json','camera_path.json']),(vp1,['manifest.json','views.json','points.npz','observations.npz','pieces.npz'])]:
        for name in names:
            info['files'][folder.name+'/'+name]=_digest(folder/name)
    pred=vp0.with_name(vp0.name.replace('-aligned-','-inference-'))
    try:
        meta=json.loads((pred/'inference.json').read_text())
        assert all(meta[key]==v for key,v in EVIDENCE.items()),'unverified model or inference settings'
        assert [x['id'] for x in json.loads((pred/'frames.json').read_text())]==info['ids'],'input order'
        pts=data['points']
        q=np.full(len(pts['source_frame']),np.nan)
        for i,v in enumerate(manifest['views']):
            folder=pred/'cache'/v['id']
            f=folder/'prediction.npz'
            frame=folder/'frame.json'
            assert _digest(f)==v['prediction_sha256'] and _digest(frame)==v['frame_metadata_sha256'],'cache SHA256'
            metadata=json.loads(frame.read_text())
            assert all(metadata[key]==v[key] for key in ('id','crop_xyxy','grid_hw','original_wh','rgb_sha256')),'crop or image mismatch'
            with np.load(f,allow_pickle=False) as arrays:
                idx,val=connect(arrays,v,pts,i)
            q[idx]=val
            info['cache'][v['id']]=dict(prediction=v['prediction_sha256'],frame=v['frame_metadata_sha256'],
                                       pixels=len(idx),finite=int(np.isfinite(val).sum()),crop=v['crop_xyxy'],grid=v['grid_hw'])
        info['Q']='verified'
        return q,info
    except (KeyError,OSError,AssertionError,ValueError) as exc:
        info['Q']='not run: '+(type(exc).__name__ if isinstance(exc,OSError) else str(exc))
        return None,info
