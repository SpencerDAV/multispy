"""Decode a video and track corners through it.

Within one video, correspondence comes from tracking, not matching. Between
consecutive decoded frames a corner moves a few pixels, so a track cannot jump
to an identical copy of the same hardware elsewhere in the scene -- the failure
that put seven false tie points into a hand-marked inspection-cell
project. A descriptor matcher has no defence against repeated structure; a
tracker never has to face it.

Coordinates are written in MultiSpy's convention: continuous pixels, origin at
the top-left *corner* of the image, so the centre of pixel (0, 0) is (0.5, 0.5).
OpenCV puts it at (0, 0); :data:`PIXEL_OFFSET` is added once, here and in
``lines.py``, and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

PIXEL_OFFSET = 0.5


def iter_frames(path: str | Path, step: int, start: int = 0, end: int | None = None,
                only: set[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, bgr)`` for every ``step``-th frame in ``[start, end]``.

    Frames are counted in decode order, which is how the COLMAP ground truth for
    one real project was named. OpenCV applies the container's rotation tag
    by default; that is asserted rather than assumed, because a portrait phone
    video read sideways solves perfectly well into a scene lying on its side.
    ``only`` restricts the yield to those indices (the second, saving pass).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    idx = -1
    try:
        while True:
            idx += 1
            if end is not None and idx > end:
                return
            want = idx >= start and (idx - start) % step == 0
            if only is not None:
                want = idx in only
            if not want:
                if not cap.grab():
                    return
                continue
            ok, frame = cap.read()
            if not ok:
                return
            yield idx, frame
    finally:
        cap.release()


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian at half resolution. Only meaningful relative to
    neighbouring frames of the same video -- see ``keyframes.relative_sharpness``."""
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


@dataclass
class StreamFrame:
    """One decoded frame of the track stream."""

    k: int
    """Position in the stream (0, 1, 2, ...)."""
    idx: int
    """Frame index in the video."""
    sharp: float
    H: np.ndarray | None = None
    """Homography from the previous stream frame to this one, from the tracks
    that survived the step. ``None`` at the first frame and wherever tracking
    lost hold (a fast pan, a blurred frame)."""
    n_tracked: int = 0
    """Tracks carried in from the previous frame and verified."""
    n_h_inliers: int = 0


@dataclass
class TrackSet:
    """Every track, as stream positions and pixel coordinates."""

    frames: list[StreamFrame] = field(default_factory=list)
    obs: dict[int, list[tuple[int, float, float]]] = field(default_factory=dict)
    """``track id -> [(k, x, y), ...]`` in MultiSpy pixel coordinates."""
    alive: list[np.ndarray] = field(default_factory=list)
    """``alive[k]`` holds the ids of the tracks present in stream frame ``k``."""
    width: int = 0
    height: int = 0

    def positions_at(self, tid: int) -> dict[int, tuple[float, float]]:
        return {k: (x, y) for k, x, y in self.obs[tid]}


@dataclass
class TrackSettings:
    max_points: int = 1600
    grid: tuple[int, int] = (8, 14)
    """Cells across and down. Detection is balanced over the grid so the tracks
    do not all pile onto the one high-contrast decal."""
    min_distance: int = 10
    quality: float = 0.01
    win: int = 21
    levels: int = 4
    fb_max_px: float = 0.7
    """Forward-backward disagreement above this drops the track."""
    f_ransac_px: float = 1.5
    h_ransac_px: float = 3.0
    min_tracked: int = 30
    """Fewer verified tracks than this across a step and the homography is not
    trusted: the step is reported as a break in tracking."""


def _detect(gray: np.ndarray, existing: np.ndarray, s: TrackSettings) -> np.ndarray:
    h, w = gray.shape
    gx, gy = s.grid
    per_cell = max(1, s.max_points // (gx * gy))
    mask = np.full(gray.shape, 255, np.uint8)
    for x, y in existing:
        cv2.circle(mask, (int(x), int(y)), s.min_distance, 0, -1)
    counts = np.zeros((gy, gx), int)
    if len(existing):
        cx = np.clip((existing[:, 0] * gx / w).astype(int), 0, gx - 1)
        cy = np.clip((existing[:, 1] * gy / h).astype(int), 0, gy - 1)
        np.add.at(counts, (cy, cx), 1)
    out = []
    for j in range(gy):
        y0, y1 = j * h // gy, (j + 1) * h // gy
        for i in range(gx):
            need = per_cell - counts[j, i]
            if need <= 0:
                continue
            x0, x1 = i * w // gx, (i + 1) * w // gx
            c = cv2.goodFeaturesToTrack(
                gray[y0:y1, x0:x1], maxCorners=int(need), qualityLevel=s.quality,
                minDistance=s.min_distance, mask=mask[y0:y1, x0:x1], blockSize=7,
            )
            if c is not None:
                out.append(c.reshape(-1, 2) + [x0, y0])
    if not out:
        return np.zeros((0, 2), np.float32)
    return np.concatenate(out).astype(np.float32)


def track_video(path: str | Path, step: int, start: int = 0, end: int | None = None,
                settings: TrackSettings | None = None, progress=None, per_frame=None) -> TrackSet:
    """Track corners through every ``step``-th frame of ``[start, end]``.

    ``per_frame(k, gray)`` is called on each decoded frame, so other per-frame
    work (line detection) shares this one decode pass.
    """
    s = settings or TrackSettings()
    lk = dict(winSize=(s.win, s.win), maxLevel=s.levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    ts = TrackSet()
    prev = None
    pts = np.zeros((0, 2), np.float32)
    ids = np.zeros(0, int)
    next_id = 0
    for k, (idx, bgr) in enumerate(iter_frames(path, step, start, end)):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if k == 0:
            ts.height, ts.width = gray.shape
        sf = StreamFrame(k=k, idx=idx, sharp=sharpness(gray))
        if per_frame is not None:
            per_frame(k, gray)
        if prev is not None and len(pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **lk)
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **lk)
            fb = np.linalg.norm(p0b - pts, axis=1)
            h, w = gray.shape
            good = (
                (st.ravel() == 1) & (st2.ravel() == 1) & (fb < s.fb_max_px)
                & (p1[:, 0] >= 0) & (p1[:, 0] < w - 1) & (p1[:, 1] >= 0) & (p1[:, 1] < h - 1)
            )
            if good.sum() >= 15:
                _, fm = cv2.findFundamentalMat(pts[good], p1[good], cv2.FM_RANSAC, s.f_ransac_px, 0.999)
                if fm is not None:
                    gi = np.where(good)[0]
                    good[gi[fm.ravel() == 0]] = False
            sf.n_tracked = int(good.sum())
            if sf.n_tracked >= s.min_tracked:
                H, hm = cv2.findHomography(pts[good], p1[good], cv2.RANSAC, s.h_ransac_px)
                if H is not None:
                    sf.H = H
                    sf.n_h_inliers = int(hm.sum())
            pts, ids = p1[good], ids[good]
        new = _detect(gray, pts, s)
        if len(new):
            pts = np.concatenate([pts, new]).astype(np.float32)
            ids = np.concatenate([ids, np.arange(next_id, next_id + len(new))])
            next_id += len(new)
        for tid, (x, y) in zip(ids.tolist(), pts.tolist()):
            ts.obs.setdefault(tid, []).append((k, x + PIXEL_OFFSET, y + PIXEL_OFFSET))
        ts.alive.append(ids.copy())
        ts.frames.append(sf)
        prev = gray
        if progress and k % 50 == 0:
            progress(f"tracked frame {idx} ({len(ids)} live tracks)")
    return ts
