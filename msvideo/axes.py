"""Which vanishing direction is X, Y or Z, and which way each one points.

The 2026-11-24 reconstruction of an inspection-cell video detected clean vanishing
directions automatically but took these labels from COLMAP. This module gets
them from the video itself, by propagation:

1. One *reference* frame is labelled from the image alone. The direction
   closest to image-up is the project's up axis, pointing up. The strongest
   remaining direction is the first horizontal axis; its sign is arbitrary,
   and the last axis completes a right-handed frame.
2. Every other frame is reached through the chain of inter-frame rotations
   that tracking already measured (``K^-1 H K``). The predicted rotation
   labels each detected direction by nearest axis; the labelled directions
   then *re-anchor* the rotation, so error in the chain never accumulates past
   one frame.

Within one video that leaves a single global choice -- which way the first
horizontal axis points -- and that choice only rotates the whole world about
vertical. It changes nothing in the solve. It matters only when this project
is aligned to a part's own axes or joined to another video; both are later.

A frame whose detected directions disagree with the prediction is not
anchored, and is not eligible as a keyframe. That is the guard against a
wrong label: MultiSpy cannot pose a frame without lines, and a frame with
wrongly labelled lines poses confidently and wrongly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lines import VanishingDirection, rotation_angle_deg, rotation_from_homography

UP_CAMERA = np.array([0.0, -1.0, 0.0])
"""Image-up in camera coordinates (x right, y down, z forward)."""


@dataclass
class FrameAxes:
    k: int
    R: np.ndarray | None = None
    """World-to-camera rotation for this frame: anchored if ``anchored``, else
    the chained prediction (or ``None`` once the chain is broken)."""
    anchored: bool = False
    labels: dict[int, tuple[int, float]] = field(default_factory=dict)
    """Index into the frame's direction list -> ``(axis, sign)``."""
    residual_deg: float = 0.0
    """Worst disagreement between a labelled direction and the fitted rotation."""
    jump_deg: float = 0.0
    """Rotation between the prediction and the anchored fit."""
    note: str = ""


def procrustes(dirs: list[np.ndarray], axes: list[int], weights: list[float]) -> np.ndarray:
    """Rotation ``R`` (world to camera) best taking each world axis onto its
    observed camera direction: maximises ``sum w * d . (R e_axis)``."""
    A = np.zeros((3, 3))
    for d, a, w in zip(dirs, axes, weights):
        e = np.zeros(3)
        e[a] = 1.0
        A += w * np.outer(d, e)
    U, _, Vt = np.linalg.svd(A)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def reference_rotation(dirs: list[VanishingDirection], up_axis: int,
                       max_tilt_deg: float = 30.0) -> tuple[np.ndarray, dict[int, tuple[int, float]]] | None:
    """Label one frame from the image alone. ``None`` if nothing is near vertical."""
    if len(dirs) < 2:
        return None
    ups = [abs(float(v.d @ UP_CAMERA)) for v in dirs]
    iu = int(np.argmax(ups))
    if ups[iu] < np.cos(np.radians(max_tilt_deg)):
        return None
    d_up = dirs[iu].d * np.sign(dirs[iu].d @ UP_CAMERA)
    rest = sorted((i for i in range(len(dirs)) if i != iu), key=lambda i: -dirs[i].weight)
    ih = rest[0]
    h_axis = (up_axis + 1) % 3
    d_h = dirs[ih].d
    # Arbitrary but reproducible: the first horizontal axis points into the
    # scene rather than back at the camera, or to the right if it lies flat.
    ref = d_h[2] if abs(d_h[2]) > 0.2 else d_h[0]
    d_h = d_h * (1.0 if ref >= 0 else -1.0)
    R = procrustes([d_up, d_h], [up_axis, h_axis], [dirs[iu].weight, dirs[ih].weight])
    labels = {iu: (up_axis, 1.0), ih: (h_axis, float(np.sign(d_h @ dirs[ih].d)))}
    return R, labels


def label_with(R_pred: np.ndarray, dirs: list[VanishingDirection], tol_deg: float
               ) -> dict[int, tuple[int, float]]:
    """Nearest world axis for each direction, within ``tol_deg``; one direction per axis."""
    best: dict[int, tuple[float, int, float]] = {}
    for i, v in enumerate(dirs):
        c = R_pred.T @ v.d  # the direction in world coordinates
        a = int(np.argmax(np.abs(c)))
        err = float(np.degrees(np.arccos(min(1.0, abs(c[a])))))
        if err > tol_deg:
            continue
        if a not in best or v.weight > dirs[best[a][1]].weight:
            best[a] = (err, i, float(np.sign(c[a])))
    return {i: (a, s) for a, (_, i, s) in best.items()}


def anchor(R_pred: np.ndarray, dirs: list[VanishingDirection], tol_deg: float, fit_tol_deg: float,
           max_jump_deg: float) -> FrameAxes:
    fa = FrameAxes(k=-1, R=R_pred)
    labels = label_with(R_pred, dirs, tol_deg)
    if len({a for a, _ in labels.values()}) < 2:
        fa.note = f"{len(labels)} direction(s) matched the predicted axes"
        return fa
    idx = list(labels)
    R = procrustes([labels[i][1] * dirs[i].d for i in idx], [labels[i][0] for i in idx],
                   [dirs[i].weight for i in idx])
    res = max(
        float(np.degrees(np.arccos(min(1.0, labels[i][1] * float(dirs[i].d @ R[:, labels[i][0]])))))
        for i in idx
    )
    jump = rotation_angle_deg(R @ R_pred.T)
    fa.residual_deg, fa.jump_deg = res, jump
    if res > fit_tol_deg:
        fa.note = f"labelled directions disagree with each other by {res:.1f} deg"
        return fa
    if jump > max_jump_deg:
        fa.note = f"anchored rotation is {jump:.1f} deg from the tracked prediction"
        return fa
    fa.R, fa.anchored, fa.labels = R, True, labels
    return fa


@dataclass
class AxisSettings:
    up_axis: int = 2
    predict_tol_deg: float = 8.0
    """How far a detected direction may sit from a predicted axis and still be
    labelled by it."""
    fit_tol_deg: float = 1.2
    """Worst allowed disagreement inside one frame's labelled set after the fit.
    The detected triads were orthogonal to 0.1-0.6 deg on one real video."""
    max_jump_deg: float = 2.5
    """Anchored rotation versus the tracked prediction. Larger is either a bad
    homography or a wrong label; either way the frame is not trusted.

    Both limits were 2.5 and 6.0 deg until the synthetic hall measured what got
    through: keyframes 2-5 deg off the truth, every one with a jump of 3.2-6.0
    deg or a disagreement of 1.2-2.3 deg, against 0.1-1.3 for good frames. One
    such frame with the focal free dragged a two-clip solve to f = 888 px
    against 1000. A frame refused here costs nothing: keyframe selection takes
    a neighbour."""


def propagate(dirs: list[list[VanishingDirection]], Hs: list[np.ndarray | None], K: np.ndarray,
              ref_k: int, s: AxisSettings) -> tuple[list[FrameAxes], str | None]:
    """Label every frame reachable from ``ref_k`` through tracked homographies.

    ``Hs[k]`` maps frame ``k-1`` to frame ``k``. Returns the per-frame result and
    an error if the reference frame itself cannot be labelled.
    """
    n = len(dirs)
    out = [FrameAxes(k=k) for k in range(n)]
    ref = reference_rotation(dirs[ref_k], s.up_axis)
    if ref is None:
        return out, f"reference frame {ref_k} has no near-vertical direction"
    R0, labels0 = ref
    out[ref_k] = FrameAxes(k=ref_k, R=R0, anchored=True, labels=labels0, note="reference")
    # A reference frame with a third direction should carry it too.
    extra = anchor(R0, dirs[ref_k], s.predict_tol_deg, s.fit_tol_deg, s.max_jump_deg)
    if extra.anchored:
        out[ref_k] = FrameAxes(k=ref_k, R=extra.R, anchored=True, labels=extra.labels, note="reference")

    for direction in (+1, -1):
        R_prev = out[ref_k].R
        k = ref_k + direction
        while 0 <= k < n and R_prev is not None:
            H = Hs[k] if direction > 0 else Hs[k + 1]
            if H is None:
                out[k].note = "tracking lost; labels cannot be carried past here"
                R_prev = None
                break
            R_rel, _ = rotation_from_homography(H, K)
            # Hs[k] takes frame k-1 to frame k, so going backwards uses its inverse.
            R_pred = (R_rel if direction > 0 else R_rel.T) @ R_prev
            fa = anchor(R_pred, dirs[k], s.predict_tol_deg, s.fit_tol_deg, s.max_jump_deg)
            fa.k = k
            out[k] = fa
            R_prev = fa.R
            k += direction
    return out, None


def choose_reference(dirs: list[list[VanishingDirection]], sharp_rel: np.ndarray) -> int | None:
    """The frame with the strongest near-orthogonal triad that includes a vertical."""
    best, best_k = 0.0, None
    for k, ds in enumerate(dirs):
        if len(ds) < 2 or sharp_rel[k] < 0.8:
            continue
        if max(abs(float(v.d @ UP_CAMERA)) for v in ds) < np.cos(np.radians(15)):
            continue
        score = sum(np.sqrt(v.weight) for v in ds[:3]) * (1.5 if len(ds) >= 3 else 1.0)
        if score > best:
            best, best_k = score, k
    return best_k


def oriented_lines(segs: np.ndarray, d_cam: np.ndarray, K: np.ndarray, max_lines: int = 4,
                   min_sep_px: float = 60.0, min_align: float = 0.95) -> list[tuple[list[float], list[float]]]:
    """Pick the longest, well-spread segments and orient each ``p0 -> p1`` along +axis.

    At a segment's midpoint ``m`` (normalised coordinates), a world line along
    ``d`` projects in the image direction ``(d_x - m_x d_z, d_y - m_y d_z)``.
    That is the ``AxisLine`` convention and the formula ``build_lines2.py`` used;
    it is valid whether the vanishing point is in front of the camera or behind.
    """
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    chosen: list[tuple[list[float], list[float]]] = []
    mids: list[np.ndarray] = []
    for i in np.argsort(-L):
        x0, y0, x1, y1 = segs[i]
        mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        if any(np.linalg.norm(mid - m) < min_sep_px for m in mids):
            continue
        mx, my = (mid[0] - cx) / f, (mid[1] - cy) / f
        g = np.array([d_cam[0] - mx * d_cam[2], d_cam[1] - my * d_cam[2]])
        v = np.array([x1 - x0, y1 - y0])
        nn = np.linalg.norm(g) * np.linalg.norm(v)
        if nn < 1e-9 or abs(g @ v) / nn < min_align:
            continue
        p0, p1 = [float(x0), float(y0)], [float(x1), float(y1)]
        if g @ v < 0:
            p0, p1 = p1, p0
        chosen.append((p0, p1))
        mids.append(mid)
        if len(chosen) >= max_lines:
            break
    return chosen
