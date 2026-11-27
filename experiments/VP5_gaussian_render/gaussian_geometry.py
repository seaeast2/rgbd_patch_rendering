"""CPU initialization of patch Gaussians shared by offline and viewport rendering."""

import numpy as np
from scipy.spatial.transform import Rotation


def source_pixel_footprints(points, views, k, frame_rot, orientation):
    """Estimate a source pixel's footprint on the patch tangent plane."""
    source = points["source_frame"]
    centers = np.array([view["center"] for view in views])
    rays = points["world_xyz"] - centers[source]
    rays /= np.linalg.norm(rays,axis=1)[:,None]
    normal = orientation[:,:,2]
    basis = orientation[:,:,:2]
    cosine = np.einsum("ni,ni->n",rays,normal)
    denominator = np.copysign(np.maximum(abs(cosine),1/6),cosine)
    # Differentiate the source camera ray with respect to its two pixel axes.
    pixel_axes = (frame_rot @ np.linalg.inv(k))[:,:,:2][source]
    normal_delta = np.einsum("ni,nij->nj",normal,pixel_axes)
    tangent_delta = np.einsum("nik,nij->nkj",basis,pixel_axes)
    tangent_ray = np.einsum("nik,ni->nk",basis,rays)
    jacobian = tangent_delta - tangent_ray[:,:,None]*normal_delta[:,None,:]/denominator[:,None,None]
    directions,stretch,_ = np.linalg.svd(jacobian)
    focal = np.sqrt(k[:,0,0]*k[:,1,1])
    tangent = basis @ directions
    # SVD axis signs are free. Preserve a right-handed rotation for the quaternion.
    tangent[:,:,1] = np.cross(normal,tangent[:,:,0])
    return np.concatenate((tangent,normal[:,:,None]),axis=2), np.clip(stretch*focal[source,None],1,6)


def gaussian_arrays(points, observations, views, scale=1., source_footprint=False):
    source = points["source_frame"]
    k = np.array([view["K"] for view in views])
    focal = np.sqrt(k[:,0,0]*k[:,1,1])
    spacing = points["source_depth"]/focal[source]
    scales = spacing[:,None]*np.array([.55*scale,.55*scale,.18])
    frame_rot = np.array([np.array(view["world_to_camera"])[:,:3].T for view in views])
    orientation = frame_rot[observations["view_id"]].copy()
    valid = observations["normal_valid"]
    normal = observations["normal"][valid]
    if len(normal):
        helper = np.eye(3)[np.argmin(abs(normal),axis=1)]
        tangent = np.cross(helper,normal)
        tangent /= np.linalg.norm(tangent,axis=1)[:,None]
        orientation[valid] = np.stack((tangent,np.cross(normal,tangent),normal),axis=2)
    if source_footprint:
        orientation,stretch = source_pixel_footprints(
            points,views,k,frame_rot,np.repeat(orientation,observations["count"],axis=0))
        scales[:,:2] *= stretch
    wxyz = Rotation.from_matrix(orientation).as_quat()[:,[3,0,1,2]]
    if not source_footprint:
        wxyz = np.repeat(wxyz,observations["count"],axis=0)
    return points["world_xyz"], wxyz, scales, np.full(len(spacing),.90), points["rgb"]/255.

