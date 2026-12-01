"""Rectify images whose COLMAP camera model is not a pure pinhole.

Unconditional standard step (same idea as `colmap image_undistorter`): if the model is
PINHOLE / SIMPLE_PINHOLE there is nothing to do, otherwise the stored distortion
coefficients are applied with OpenCV.

The SAM label map is warped with the SAME table (nearest neighbour) so masks stay aligned
with pixels.  The rectified image keeps the original intrinsics (no crop), therefore the
COLMAP poses and every camera FoV stay valid.
"""

import os

import cv2
import numpy as np

_SCENES = {}        # scene key -> (intrinsics, distortion coefficients)
_MAPS = {}          # (scene key, out_w, out_h) -> (mapx, mapy)
_ANNOUNCED = set()

_PINHOLE = ("PINHOLE", "SIMPLE_PINHOLE")


def distortion_of(intr):
    """Distortion coefficients in OpenCV order, per COLMAP model."""
    p = [float(v) for v in intr.params]
    if intr.model == "SIMPLE_RADIAL":
        return np.array([p[3], 0.0, 0.0, 0.0])
    if intr.model == "RADIAL":
        return np.array([p[3], p[4], 0.0, 0.0])
    if intr.model == "OPENCV":
        return np.array([p[4], p[5], p[6], p[7]])
    if intr.model == "FULL_OPENCV":
        return np.array([p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]])
    raise ValueError(f"unsupported COLMAP camera model {intr.model}")


def register(scene_path, intr):
    """Enable rectification for this scene unless the model is already a pinhole."""
    if intr is None or intr.model in _PINHOLE:
        return False
    key = os.path.normcase(os.path.abspath(scene_path))
    D = distortion_of(intr)
    _SCENES[key] = (intr, D)
    if key not in _ANNOUNCED:
        _ANNOUNCED.add(key)
        print(f"[UNDISTORT] {intr.model} cameras ({intr.width}x{intr.height}), "
              f"coefficients {np.round(D, 4).tolist()}: rectifying images and mask labels",
              flush=True)
    return True


def has_map(scene_path):
    return os.path.normcase(os.path.abspath(scene_path)) in _SCENES


def _maps_for(scene_path, out_w, out_h):
    key = (os.path.normcase(os.path.abspath(scene_path)), int(out_w), int(out_h))
    if key in _MAPS:
        return _MAPS[key]
    intr, D = _SCENES[key[0]]
    s = out_w / float(intr.width)
    K = np.array([[intr.params[0] * s, 0.0, intr.params[2] * s],
                  [0.0, intr.params[1] * s, intr.params[3] * s],
                  [0.0, 0.0, 1.0]], np.float64)
    m = cv2.initUndistortRectifyMap(K, D, None, K, (int(out_w), int(out_h)), cv2.CV_32FC1)
    _MAPS[key] = m
    return m


def warp_image(image, scene_path):
    if not has_map(scene_path):
        return image
    h, w = image.shape[:2]
    mapx, mapy = _maps_for(scene_path, w, h)
    return cv2.remap(image, mapx, mapy, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def warp_labels(labels, scene_path):
    if not has_map(scene_path):
        return labels
    h, w = labels.shape[:2]
    mapx, mapy = _maps_for(scene_path, w, h)
    out = cv2.remap(labels.astype(np.int32), mapx, mapy, interpolation=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    return out.astype(labels.dtype)
