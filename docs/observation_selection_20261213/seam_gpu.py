"""VP5 adapter extended from gaussian_pass.render_selected to retain source contributions."""
import numpy as np
from gaussian_pass import _image, _active, _backend

def render_selected(scene_data, frame, choices):
    """Return {method: {'rgb': uint8 H×W×3, 'valid': bool H×W}} for one pose."""
    points, obs, cells = (scene_data[k] for k in ("points", "obs", "pieces"))
    views = scene_data.get("view_data")
    if not views:
        raise ValueError("Missing scene_data['view_data'] from VP1 views.json")
    centers = np.asarray([v["center"] for v in views])
    if centers.shape != (len(views), 3) or not np.allclose(centers, scene_data["centers"]):
        raise ValueError("VP1 views.json and source camera centers disagree")
    if any(np.shape(v["K"]) != (3, 3) or np.shape(v["world_to_camera"]) != (3, 4)
           for v in views):
        raise ValueError("Invalid VP1 input intrinsics or camera pose")
    source = points["source_frame"]
    if (len(source) != len(points["world_xyz"]) or int(np.sum(obs["count"])) != len(source)
            or np.any(source < 0) or np.any(source >= len(views))
            or not np.array_equal(source, np.repeat(obs["view_id"], obs["count"]))):
        raise ValueError("VP1 points and observation ranges disagree")
    shape = tuple(frame["shape"])
    target = {"K": frame["k"], "world_to_camera": frame["e"]}
    if (len(shape) != 2 or min(shape) <= 0 or np.shape(target["K"]) != (3, 3)
            or np.shape(target["world_to_camera"]) != (3, 4)):
        raise ValueError("Expected the VP0 target camera and (height, width)")
    if not choices:
        raise ValueError("No methods supplied")
    torch, vp5 = _backend()
    results = {}
    with torch.no_grad():
        # Same initialization and auxiliary source channels as the real-image
        # VP5 run. The shared camera helper applies the +0.5 principal-point shift.
        world, quats, scales, opacity, rgb = vp5.gaussian_arrays(
            points, obs, views, scale=1.5, source_footprint=True)
        params = tuple(map(vp5.tensor, (world, quats, scales, opacity)))
        labels = np.eye(len(views), dtype=np.float32)[source]
        features = vp5.tensor(np.column_stack([rgb, labels]))
        for name, selection in choices.items():
            indices = _active(obs, len(cells["piece_id"]), selection)
            rgbd, alpha, _ = vp5.render_active(params, features, target, shape, indices)
            results[name] = _image(rgbd, alpha, shape)
            channels=rgbd[:,:,3:3+len(views)]
            err=float(np.max(np.abs(channels.sum(2)-alpha)))
            if not np.isfinite(channels).all() or err>1e-4 or channels.min() < -1e-6:
                raise ValueError(f"Invalid contribution channels {err}")
            mix=channels/np.maximum(channels.sum(2,keepdims=True),1e-20)
            results[name].update(mix=mix,src=np.where(alpha>=.5,mix.argmax(2),-1),alpha=alpha,alpha_error=err)
    return results
