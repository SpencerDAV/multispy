"""Keyframes, and which tracks become tie points.

Only keyframes enter the project. The track stream between them exists to
carry correspondence and rotation across the gap, never as evidence in the
bundle: a thousand frames of one slow pan are a thousand near-duplicate
observations with almost no parallax, and they would outvote everything that
does carry depth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .axes import FrameAxes
from .lines import rotation_angle_deg
from .track import TrackSet


def relative_sharpness(sharp: np.ndarray, half_window: int = 10) -> np.ndarray:
    """Sharpness over the rolling median of its neighbours. Absolute Laplacian
    variance follows exposure and scene content; only the ratio says "blurred"."""
    out = np.ones(len(sharp))
    for k in range(len(sharp)):
        lo, hi = max(0, k - half_window), min(len(sharp), k + half_window + 1)
        med = float(np.median(sharp[lo:hi]))
        out[k] = sharp[k] / med if med > 0 else 1.0
    return out


@dataclass
class KeyframeSettings:
    rot_step_deg: float = 6.0
    min_overlap: float = 0.6
    """Fraction of the last keyframe's tracks still alive. Below this, a new
    keyframe -- whatever the rotation says -- so a walk with no turning still
    gets keyframes."""
    max_gap: int = 30
    """Stream frames between keyframes, at most."""
    min_sharp: float = 0.7
    lookback: int = 3
    """When a keyframe is due, the sharpest eligible frame among the last few is
    taken rather than the one that happened to trip the threshold."""


def select_keyframes(ts: TrackSet, axes: list[FrameAxes], eligible: np.ndarray, sharp_rel: np.ndarray,
                     s: KeyframeSettings) -> list[int]:
    keys: list[int] = []
    n = len(ts.frames)
    for k in range(n):
        if not eligible[k] or sharp_rel[k] < s.min_sharp:
            continue
        if not keys:
            keys.append(k)
            continue
        last = keys[-1]
        rot = rotation_angle_deg(axes[k].R @ axes[last].R.T)
        alive_last = ts.alive[last]
        overlap = len(np.intersect1d(alive_last, ts.alive[k], assume_unique=True)) / max(1, len(alive_last))
        if rot < s.rot_step_deg and overlap >= s.min_overlap and k - last < s.max_gap:
            continue
        window = [j for j in range(max(last + 1, k - s.lookback), k + 1)
                  if eligible[j] and sharp_rel[j] >= s.min_sharp]
        keys.append(max(window, key=lambda j: sharp_rel[j]))
    return keys


@dataclass
class TieSettings:
    min_keyframes: int = 2
    max_obs_per_keyframe: int = 120
    grid: tuple[int, int] = (6, 10)
    max_per_cell: int = 3
    f_ransac_px: float = 2.0
    min_ray_angle_deg: float = 2.0
    """A track whose rays never open wider than this carries no depth: only
    rotation, which the control lines already measure. Worse than useless --
    on one real video the pure-rotation stretches (3800-3870, and around
    2700 and 3300-3460) left MultiSpy's linear initialisation ill-conditioned,
    a few hundred observations started behind their camera, and the bundle
    settled with cameras flipped 180 deg. The vanishing-point rotations that
    measure the angle are good to ~0.4 deg per frame, so 2 deg clears their
    noise. ``harvest.py`` refuses below 5 deg for the same reason."""


@dataclass
class Tie:
    tid: int
    obs: dict[int, tuple[float, float]]
    """Keyframe stream position -> pixel."""
    ray_angle_deg: float
    """Largest rotation-compensated angle between this track's rays, from the
    vanishing-point rotations. A pre-solve parallax figure: with those rotations
    good to a few tenths of a degree, values below ~0.5 deg are noise."""


@dataclass
class TieReport:
    candidates: int = 0
    failed_verification: int = 0
    low_parallax: int = 0
    kept: int = 0
    per_keyframe: dict[int, int] = field(default_factory=dict)


def _bearing(K_inv: np.ndarray, xy: tuple[float, float]) -> np.ndarray:
    b = K_inv @ np.array([xy[0], xy[1], 1.0])
    return b / np.linalg.norm(b)


def ray_angle(K: np.ndarray, axes: list[FrameAxes], obs: dict[int, tuple[float, float]]) -> float:
    Ki = np.linalg.inv(K)
    ks = sorted(obs)
    best = 0.0
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = ks[i], ks[j]
            pred = axes[b].R @ axes[a].R.T @ _bearing(Ki, obs[a])
            ang = float(np.degrees(np.arccos(np.clip(pred @ _bearing(Ki, obs[b]), -1, 1))))
            best = max(best, ang)
    return best


def select_ties(ts: TrackSet, keys: list[int], axes: list[FrameAxes], K: np.ndarray, s: TieSettings
                ) -> tuple[list[Tie], TieReport]:
    rep = TieReport()
    keyset = set(keys)
    cands: dict[int, dict[int, tuple[float, float]]] = {}
    for tid, track in ts.obs.items():
        o = {k: (x, y) for k, x, y in track if k in keyset}
        if len(o) >= s.min_keyframes:
            cands[tid] = o
    rep.candidates = len(cands)

    # Verify every consecutive keyframe pair on the tracks they share. A track
    # failing any pair is dropped whole: it is cheaper to lose it than to let a
    # drifted track through to the bundle.
    bad: set[int] = set()
    for a, b in zip(keys, keys[1:]):
        shared = [t for t, o in cands.items() if a in o and b in o]
        if len(shared) < 15:
            continue
        pa = np.array([cands[t][a] for t in shared], np.float32)
        pb = np.array([cands[t][b] for t in shared], np.float32)
        _, m = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, s.f_ransac_px, 0.999)
        if m is not None:
            bad.update(t for t, ok in zip(shared, m.ravel()) if not ok)
    rep.failed_verification = len(bad)

    ties = [Tie(tid=t, obs=o, ray_angle_deg=ray_angle(K, axes, o)) for t, o in cands.items() if t not in bad]
    rep.low_parallax = sum(t.ray_angle_deg < s.min_ray_angle_deg for t in ties)
    ties = [t for t in ties if t.ray_angle_deg >= s.min_ray_angle_deg]
    ties.sort(key=lambda t: (-len(t.obs), -t.ray_angle_deg))

    gx, gy = s.grid
    per_kf = {k: 0 for k in keys}
    cells: dict[tuple[int, int, int], int] = {}
    kept: list[Tie] = []
    for t in ties:
        if any(per_kf[k] >= s.max_obs_per_keyframe for k in t.obs):
            continue
        tcells = [(k, min(gx - 1, int(x * gx / ts.width)), min(gy - 1, int(y * gy / ts.height)))
                  for k, (x, y) in t.obs.items()]
        free = sum(cells.get(c, 0) < s.max_per_cell for c in tcells)
        if free * 2 < len(tcells):
            continue
        kept.append(t)
        for k in t.obs:
            per_kf[k] += 1
        for c in tcells:
            cells[c] = cells.get(c, 0) + 1
    rep.kept = len(kept)
    rep.per_keyframe = per_kf
    return kept, rep
