"""Line segments, vanishing directions, and the focal length.

Segments come from OpenCV's LSD. Vanishing directions are found by RANSAC on
the Gaussian sphere: each segment defines a great circle (the normal of the
plane through the camera centre and the segment), and a vanishing direction is
a point that many great circles pass through. Doing it on the sphere rather
than in the image keeps vanishing points at infinity -- the common case for a
camera looking square at a wall -- as well-behaved as any other.

That needs a focal length, and video carries no EXIF. Two independent
estimates, from different evidence:

* :func:`focal_from_rotations` -- a pure rotation maps one frame onto another
  by ``H = K R K^-1``, and only the right ``K`` makes ``K^-1 H K`` a rotation.
  Handheld pans supply this constantly. It is where the rotation that is
  useless for depth pays its way.
* :func:`focal_from_vps` -- two orthogonal finite vanishing points fix ``f``.

Neither sees the other's evidence, so their agreement is worth reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .track import PIXEL_OFFSET


def K_matrix(f: float, width: int, height: int) -> np.ndarray:
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


def detect_segments(gray: np.ndarray, min_len: float) -> np.ndarray:
    """LSD segments as ``(N, 4)`` ``[x0, y0, x1, y1]`` in MultiSpy pixels."""
    lsd = cv2.createLineSegmentDetector()
    found = lsd.detect(gray)[0]
    if found is None:
        return np.zeros((0, 4))
    s = found.reshape(-1, 4).astype(float) + PIXEL_OFFSET
    L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    return s[L >= min_len]


def segment_normals(segs: np.ndarray, K: np.ndarray) -> np.ndarray:
    Ki = np.linalg.inv(K)
    p0 = np.c_[segs[:, 0], segs[:, 1], np.ones(len(segs))] @ Ki.T
    p1 = np.c_[segs[:, 2], segs[:, 3], np.ones(len(segs))] @ Ki.T
    n = np.cross(p0, p1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


@dataclass
class VanishingDirection:
    d: np.ndarray
    """Unit direction in camera coordinates, sign arbitrary."""
    inliers: np.ndarray
    """Indices into the frame's segment array."""
    weight: float
    """Summed inlier length, px."""


def find_directions(segs: np.ndarray, K: np.ndarray, tol_deg: float = 1.5, min_inliers: int = 5,
                    max_dirs: int = 4, iters: int = 600, seed: int = 0) -> list[VanishingDirection]:
    """Sequential RANSAC for vanishing directions, strongest first."""
    if len(segs) < min_inliers:
        return []
    N = segment_normals(segs, K)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    tol = np.sin(np.radians(tol_deg))
    rng = np.random.default_rng(seed)
    used = np.zeros(len(segs), bool)
    out: list[VanishingDirection] = []
    for _ in range(max_dirs):
        idx = np.where(~used)[0]
        if len(idx) < min_inliers:
            break
        pairs = rng.integers(0, len(idx), size=(iters, 2))
        a, b = N[idx[pairs[:, 0]]], N[idx[pairs[:, 1]]]
        cand = np.cross(a, b)
        nn = np.linalg.norm(cand, axis=1)
        ok = nn > 1e-6
        cand = cand[ok] / nn[ok, None]
        if not len(cand):
            break
        # score every candidate at once: (iters, n_free) agreement matrix
        agree = np.abs(N[idx] @ cand.T) < tol
        score = (agree * L[idx, None]).sum(0)
        best = int(np.argmax(score))
        inl = idx[agree[:, best]]
        if len(inl) < min_inliers:
            break
        # refine: the direction least out-of-plane to every inlier great circle
        _, V = np.linalg.eigh((N[inl] * L[inl, None]).T @ N[inl])
        d = V[:, 0]
        inl = idx[np.abs(N[idx] @ d) < tol]
        if len(inl) < min_inliers:
            break
        out.append(VanishingDirection(d=d, inliers=inl, weight=float(L[inl].sum())))
        used[inl] = True
    return out


def orthogonal_subset(dirs: list[VanishingDirection], min_angle_deg: float = 70.0) -> list[VanishingDirection]:
    """Strongest directions that are mutually close to perpendicular, at most three."""
    keep: list[VanishingDirection] = []
    c = np.cos(np.radians(min_angle_deg))
    for v in sorted(dirs, key=lambda v: -v.weight):
        if all(abs(float(v.d @ k.d)) < c for k in keep):
            keep.append(v)
    return keep[:3]


def vp_image_point(segs: np.ndarray) -> np.ndarray:
    """Least-squares intersection of segments, homogeneous, in pixels."""
    p0 = np.c_[segs[:, 0], segs[:, 1], np.ones(len(segs))]
    p1 = np.c_[segs[:, 2], segs[:, 3], np.ones(len(segs))]
    lines = np.cross(p0, p1)
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    _, _, Vt = np.linalg.svd(lines)
    return Vt[-1]


def focal_from_vps(v1: np.ndarray, v2: np.ndarray, cx: float, cy: float,
                   max_px: float = 1e5) -> float | None:
    """``f`` from two orthogonal finite vanishing points, or ``None``."""
    if abs(v1[2]) < 1e-9 or abs(v2[2]) < 1e-9:
        return None
    a, b = v1[:2] / v1[2], v2[:2] / v2[2]
    if np.abs(a).max() > max_px or np.abs(b).max() > max_px:
        return None
    f2 = -((a[0] - cx) * (b[0] - cx) + (a[1] - cy) * (b[1] - cy))
    return float(np.sqrt(f2)) if f2 > 0 else None


def rotation_from_homography(H: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, float]:
    """Nearest rotation to ``K^-1 H K`` and how far from a rotation it was.

    ``H`` maps OpenCV pixel coordinates; it is moved into MultiSpy's continuous
    convention first so the principal point at ``(w/2, h/2)`` means the same
    thing on both sides.
    """
    T = np.array([[1, 0, PIXEL_OFFSET], [0, 1, PIXEL_OFFSET], [0, 0, 1.0]])
    Hc = T @ H @ np.linalg.inv(T)
    M = np.linalg.inv(K) @ Hc @ K
    det = np.linalg.det(M)
    if det <= 0:
        return np.eye(3), np.inf
    M = M / np.cbrt(det)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R, float(np.linalg.norm(M @ M.T - np.eye(3)))


def rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def focal_from_rotations(Hs: list[np.ndarray], width: int, height: int,
                         min_rot_deg: float = 4.0, max_rot_deg: float = 35.0) -> tuple[float | None, int]:
    """Median over homographies of the ``f`` that makes each one a rotation.

    Each ``H`` should span a few degrees at least: below that every focal turns
    it into a near-identity rotation and the cost is flat. Roll about the
    optical axis carries no focal information either, which is why the angle
    gate uses pan and tilt only.
    """
    grid = np.geomspace(0.3, 3.0, 241) * max(width, height)
    picks = []
    for H in Hs:
        mid = grid[len(grid) // 2]
        R, _ = rotation_from_homography(H, K_matrix(mid, width, height))
        pan_tilt = np.degrees(np.hypot(*_axis_angle(R)[:2]))
        if not (min_rot_deg <= pan_tilt <= max_rot_deg):
            continue
        cost = [rotation_from_homography(H, K_matrix(f, width, height))[1] for f in grid]
        j = int(np.argmin(cost))
        if 0 < j < len(grid) - 1:
            picks.append(grid[j])
    if len(picks) < 3:
        return None, len(picks)
    return float(np.median(picks)), len(picks)


def _axis_angle(R: np.ndarray) -> np.ndarray:
    """Rotation vector (radians)."""
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if angle < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2 * np.sin(angle)) * angle
