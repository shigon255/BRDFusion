"""Predict CamPose 9D deltas (translation + 6D rotation offset from identity) of frames never trained, from the train frames of the same camera.
numpy / scipy only, shared by CameraOptModule.interpolate_untrained and scripts/eval/campose_interp_loo.py."""
import warnings

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.spatial.transform import Rotation

IDENTITY_6D = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
S_GRID = np.logspace(-5, 0, 11)  # spline smoothing candidates, as a fraction of the total squared variation
END_DAMPING = 0.5  # extrapolation beyond the train frames: spline end slope x this


def delta_to_matrix(w):
    """Rotation part of [...,9] deltas -> [...,3,3], as utils.geometry.rotation_6d_to_matrix (the 6D are the first two rows)."""
    d6 = np.asarray(w, np.float64)[..., 3:] + IDENTITY_6D
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack((b1, b2, np.cross(b1, b2)), axis=-2)


def to_tangent(w):
    """[N,9] deltas -> [N,6]: translation + axis-angle (log map)."""
    return np.concatenate((np.asarray(w, np.float64)[:, :3], Rotation.from_matrix(delta_to_matrix(w)).as_rotvec()), axis=1)


def from_tangent(v):
    """[N,6] translation + axis-angle -> [N,9] deltas."""
    R = Rotation.from_rotvec(v[:, 3:]).as_matrix()
    return np.concatenate((v[:, :3], R[:, :2, :].reshape(-1, 6) - IDENTITY_6D), axis=1)


def fit_spline(x, y):
    """Cubic smoothing spline; s minimises the leave-one-out error on the interior frames (ends would measure extrapolation)."""
    total = ((y - y.mean()) ** 2).sum()
    if total == 0:
        return UnivariateSpline(x, y, k=3, s=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best, best_err = None, np.inf
        for s in S_GRID * total:
            err = sum((y[i] - UnivariateSpline(np.delete(x, i), np.delete(y, i), k=3, s=s)(x[i])) ** 2 for i in range(1, len(x) - 1))
            if err < best_err:
                best, best_err = s, err
        return UnivariateSpline(x, y, k=3, s=best)


def eval_spline(spl, x_first, x_last, q):
    """Spline inside [x_first, x_last]; beyond it, linear continuation of the end slope x END_DAMPING."""
    y = spl(np.clip(q, x_first, x_last))
    d = spl.derivative()
    return y + END_DAMPING * (d(x_first) * np.minimum(q - x_first, 0) + d(x_last) * np.maximum(q - x_last, 0))


def predict_deltas(mode, train_frames, train_deltas, query_frames, extrapolate=False):
    """Deltas [len(query_frames),9] at query_frames. mode: hold (nearest train frame), interp (per-element linear on the 9D, ends held),
    interp_so3 (linear on translation + axis-angle, ends held), spline (cubic smoothing spline on translation + axis-angle; ends held, or damped linear with extrapolate=True)."""
    x, w, q = np.asarray(train_frames, np.float64), np.asarray(train_deltas, np.float64), np.asarray(query_frames, np.float64)
    if mode == "hold":
        return w[np.abs(q[:, None] - x[None]).argmin(1)]
    if mode == "interp":
        return np.stack([np.interp(q, x, w[:, d]) for d in range(9)], axis=1)
    v = to_tangent(w)
    if mode == "interp_so3" or len(x) < 4:  # a cubic needs 4 points
        return from_tangent(np.stack([np.interp(q, x, v[:, d]) for d in range(6)], axis=1))
    if mode == "spline":
        q = q if extrapolate else np.clip(q, x[0], x[-1])
        return from_tangent(np.stack([eval_spline(fit_spline(x, v[:, d]), x[0], x[-1], q) for d in range(6)], axis=1))
    raise ValueError(mode)
