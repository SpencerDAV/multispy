"""Everything that happens inside one video.

Tracking, the focal estimates, vanishing directions, label propagation,
keyframes and the within-video tie points -- phase 1, per video. Several videos
each go through this first; ``cross.py`` then joins them.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from multispy.project import AxisLine

from . import axes as ax
from . import lines as ln
from .select import (KeyframeSettings, Tie, TieReport, TieSettings, relative_sharpness,
                     select_keyframes, select_ties)
from .track import PIXEL_OFFSET, TrackSet, TrackSettings, iter_frames, track_video


@dataclass
class VideoSpec:
    path: Path
    start: int = 0
    end: int | None = None
    label: str = "v0"

    @classmethod
    def parse(cls, text: str, label: str) -> "VideoSpec":
        """``clip.mp4`` or ``clip.mp4@START:END`` (either bound may be empty)."""
        path, _, rng = text.partition("@")
        start, end = 0, None
        if rng:
            a, _, b = rng.partition(":")
            start = int(a) if a else 0
            end = int(b) if b else None
        return cls(path=Path(path), start=start, end=end, label=label)


@dataclass
class VideoSettings:
    step: int = 5
    focal: float | None = None
    k1: float = 0.0
    lock_k1: bool = True
    min_seg_frac: float = 0.065
    """Shortest segment kept, as a fraction of the shorter image side (70 px on
    a 1080-wide frame, the length that run used)."""
    lines_per_axis: int = 12
    """Control lines written per labelled axis. MultiSpy re-derives each image's
    vanishing point from these alone, so four lines threw away most of what
    LSD found: stage-1 rotations came out at 1.07 deg median, 4.9 max, against
    0.4 deg for the same directions fitted to every inlier."""
    line_sep_px: float = 30.0
    sift_features: int = 3000
    track: TrackSettings = field(default_factory=TrackSettings)
    axis: ax.AxisSettings = field(default_factory=ax.AxisSettings)
    keyframes: KeyframeSettings = field(default_factory=KeyframeSettings)
    ties: TieSettings = field(default_factory=TieSettings)


@dataclass
class VideoResult:
    spec: VideoSpec
    ts: TrackSet
    segments: dict[int, np.ndarray]
    K: np.ndarray
    focal: float
    lock_focal: bool
    focal_info: dict
    dirs: list[list[ln.VanishingDirection]]
    frame_axes: list[ax.FrameAxes]
    ref_k: int
    sharp_rel: np.ndarray
    eligible: np.ndarray
    keys: list[int]
    ties: list[Tie]
    tie_rep: TieReport
    features: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    """Keyframe -> (SIFT keypoints in MultiSpy pixels, descriptors), for joining
    this video to the others."""
    yaw_quarters: int | None = 0
    """Quarter turns about up that took this video's labels into the project's
    frame; ``None`` if no other video could fix it."""
    up_info: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.spec.label

    def frame_idx(self, k: int) -> int:
        return self.ts.frames[k].idx

    def image_id(self, k: int) -> str:
        return f"{self.label}_f{self.frame_idx(k):06d}"

    def photo_name(self, k: int) -> str:
        return f"{self.label}_{self.frame_idx(k):06d}.png"

    def lines_for(self, k: int, s: VideoSettings) -> list[AxisLine]:
        fa = self.frame_axes[k]
        out: list[AxisLine] = []
        for i, (a, _sign) in fa.labels.items():
            for p0, p1 in ax.oriented_lines(self.segments[k][self.dirs[k][i].inliers], fa.R[:, a], self.K,
                                            max_lines=s.lines_per_axis, min_sep_px=s.line_sep_px):
                out.append(AxisLine(axis=a, p0=p0, p1=p1))
        return out

    def rotate_world(self, M: np.ndarray, s: VideoSettings) -> None:
        """Re-express this video in another world frame: ``x_this = M x_new``.

        Every rotation becomes ``R M`` and every label is re-read from the new
        rotation, so the lines written afterwards name the new frame's axes.
        Relative rotations, and so keyframes and parallax, are untouched.
        """
        for k, fa in enumerate(self.frame_axes):
            if fa.R is None:
                continue
            fa.R = fa.R @ M
            if fa.anchored:
                fa.labels = ax.label_with(fa.R, self.dirs[k], s.axis.predict_tol_deg)


def settle_up(frame_axes: list[ax.FrameAxes], up_axis: int) -> dict:
    """Make ``up_axis`` the world axis that is nearest image-up over the whole video.

    The reference frame picks up from one image. A frame pitched steeply enough
    (looking at a ceiling, or down into a cell) makes a horizontal axis the
    nearest to image-up, and then that whole video is labelled lying on its
    side. Within the video nothing notices -- the labels are consistent -- but
    two videos labelled that way differ by a turn about a *horizontal* axis,
    which the four quarter-turn hypotheses in ``cross.py`` cannot express.
    Measured on two clips of a real video: the true relation was a 90 deg
    turn about X, and the matcher was left choosing between four wrong answers.

    Returns ``M`` (``x_old = M x_new``) when the video needs re-expressing, plus
    how decisive the vote was.
    """
    Rs = [fa.R for fa in frame_axes if fa.anchored]
    if not Rs:
        return {"M": None, "axis": up_axis, "mean_cos": 0.0, "note": "no anchored frames"}
    score = np.mean([R.T @ ax.UP_CAMERA for R in Rs], axis=0)  # mean image-up, world coords
    a = int(np.argmax(np.abs(score)))
    sign = float(np.sign(score[a]))
    info = {"axis": a, "sign": sign, "mean_cos": round(float(abs(score[a])), 3),
            "runner_up_cos": round(float(np.sort(np.abs(score))[-2]), 3)}
    if a == up_axis and sign > 0:
        info.update(M=None, note=f"axis {a} confirmed (mean cos {info['mean_cos']})")
        return info
    M = np.zeros((3, 3))
    u = up_axis
    M[:, u] = sign * np.eye(3)[a]
    b = next(i for i in range(3) if i != a)
    M[:, (u + 1) % 3] = np.eye(3)[b]
    M[:, (u + 2) % 3] = np.cross(M[:, u], M[:, (u + 1) % 3])
    info.update(M=M, note=f"was axis {a} ({'+' if sign > 0 else '-'}), relabelled to axis {u} "
                          f"(mean cos {info['mean_cos']}, runner-up {info['runner_up_cos']})")
    return info


def _log(msg: str) -> None:
    print(f"[msvideo] {msg}", flush=True)


def _composed_homographies(Hs: list[np.ndarray | None], window: int) -> list[np.ndarray]:
    out = []
    for k0 in range(1, len(Hs) - window + 1, max(1, window // 2)):
        chain = Hs[k0:k0 + window]
        if any(H is None for H in chain):
            continue
        M = np.eye(3)
        for H in chain:
            M = H @ M
        out.append(M)
    return out


def _track_cached(spec: VideoSpec, s: VideoSettings, cache: Path) -> tuple[TrackSet, dict[int, np.ndarray]]:
    """The decode-and-track pass is most of the run time and depends on nothing
    downstream, so it is cached beside the project, keyed by what it read."""
    key = (str(spec.path.resolve()), spec.path.stat().st_size, s.step, spec.start, spec.end,
           repr(s.track), s.min_seg_frac)
    if cache.exists():
        try:
            with cache.open("rb") as fh:
                ckey, ts, segments = pickle.load(fh)
            if ckey == key:
                _log(f"{spec.label}: reusing the tracking pass from {cache.name}")
                return ts, segments
        except Exception:  # noqa: BLE001 - a stale or partial cache is just a miss
            pass
    segments: dict[int, np.ndarray] = {}
    min_len = [0.0]

    def per_frame(k: int, gray: np.ndarray) -> None:
        if not min_len[0]:
            min_len[0] = s.min_seg_frac * min(gray.shape)
        segments[k] = ln.detect_segments(gray, min_len[0])

    _log(f"{spec.label}: tracking {spec.path.name} frames {spec.start}..{spec.end or 'end'} every {s.step}")
    ts = track_video(spec.path, s.step, spec.start, spec.end, s.track,
                     progress=lambda m: _log(f"{spec.label}: {m}"), per_frame=per_frame)
    with cache.open("wb") as fh:
        pickle.dump((key, ts, segments), fh)
    return ts, segments


def process_video(spec: VideoSpec, s: VideoSettings, project_dir: Path) -> VideoResult:
    cache = project_dir / f"track-cache-{spec.label}.pkl"
    ts, segments = _track_cached(spec, s, cache)
    n = len(ts.frames)
    W, Hh = ts.width, ts.height
    Hs = [f.H for f in ts.frames]
    breaks = [ts.frames[k].idx for k in range(1, n) if Hs[k] is None]
    _log(f"{spec.label}: {n} frames, {len(ts.obs)} tracks, {len(breaks)} step(s) without a homography")

    # ---- focal: two independent estimates
    f_rot, n_rot = ln.focal_from_rotations(_composed_homographies(Hs, 6), W, Hh)
    f_work = s.focal or f_rot or 0.9 * max(W, Hh)
    K_work = ln.K_matrix(f_work, W, Hh)
    dirs_work = [ln.orthogonal_subset(ln.find_directions(segments[k], K_work)) for k in range(n)]
    vp_focals = []
    for k in range(n):
        ds = dirs_work[k]
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                f = ln.focal_from_vps(ln.vp_image_point(segments[k][ds[i].inliers]),
                                      ln.vp_image_point(segments[k][ds[j].inliers]), W / 2, Hh / 2)
                if f and 0.3 * max(W, Hh) < f < 3 * max(W, Hh):
                    vp_focals.append(f)
    f_vp = float(np.median(vp_focals)) if len(vp_focals) >= 5 else None
    if s.focal:
        focal, lock, note = s.focal, True, "given on the command line, locked"
    else:
        lock = False
        ests = [f for f in (f_vp, f_rot) if f]
        if not ests:
            focal, note = f_work, "no estimate succeeded; a default was written, unlocked"
        elif len(ests) == 2 and abs(f_vp - f_rot) / f_vp > 0.05:
            focal = f_vp
            note = (f"the two estimates disagree by {100 * abs(f_vp - f_rot) / f_vp:.1f}%; "
                    "wrote the vanishing-point one, unlocked")
        else:
            focal, note = float(np.mean(ests)), "mean of the available estimates, unlocked so the bundle refines it"
    _log(f"{spec.label}: focal: rotations {f_rot and round(f_rot, 1)} ({n_rot} windows), vanishing points "
         f"{f_vp and round(f_vp, 1)} ({len(vp_focals)} pairs) -> {focal:.1f} ({note})")
    focal_info = {"written": focal, "locked": lock, "from_rotations": f_rot, "rotation_windows": n_rot,
                  "from_vanishing_points": f_vp, "vp_pairs": len(vp_focals), "note": note,
                  "tracking_breaks_at_frame": breaks}

    K = ln.K_matrix(focal, W, Hh)
    dirs = dirs_work if abs(focal - f_work) < 1e-6 else \
        [ln.orthogonal_subset(ln.find_directions(segments[k], K)) for k in range(n)]

    # ---- labels
    sharp_rel = relative_sharpness(np.array([f.sharp for f in ts.frames]))
    ref = ax.choose_reference(dirs, sharp_rel)
    if ref is None:
        raise SystemExit(f"{spec.label}: no frame has a near-vertical vanishing direction to label from")
    frame_axes, err = ax.propagate(dirs, Hs, K, ref, s.axis)
    if err:
        raise SystemExit(f"{spec.label}: {err}")
    up_fix = settle_up(frame_axes, s.axis.up_axis)
    _log(f"{spec.label}: reference frame {ts.frames[ref].idx}; {sum(fa.anchored for fa in frame_axes)} of {n} "
         f"frames anchored; up {up_fix['note']}")

    vr = VideoResult(spec=spec, ts=ts, segments=segments, K=K, focal=focal, lock_focal=lock,
                     focal_info=focal_info, dirs=dirs, frame_axes=frame_axes, ref_k=ref, sharp_rel=sharp_rel,
                     eligible=np.zeros(n, bool), keys=[], ties=[], tie_rep=TieReport())
    vr.up_info = up_fix
    if up_fix["M"] is not None:
        vr.rotate_world(up_fix["M"], s)

    # ---- keyframes: eligible frames carry 2+ lines on 2+ axes
    for k, fa in enumerate(frame_axes):
        if not fa.anchored:
            continue
        counts: dict[int, int] = {}
        for line in vr.lines_for(k, s):
            counts[line.axis] = counts.get(line.axis, 0) + 1
        vr.eligible[k] = sum(c >= 2 for c in counts.values()) >= 2
    vr.keys = select_keyframes(ts, frame_axes, vr.eligible, sharp_rel, s.keyframes)
    vr.ties, vr.tie_rep = select_ties(ts, vr.keys, frame_axes, K, s.ties)
    no_ties = [ts.frames[k].idx for k in vr.keys if vr.tie_rep.per_keyframe.get(k, 0) < 2]
    _log(f"{spec.label}: {int(vr.eligible.sum())} frames eligible, {len(vr.keys)} keyframes; ties: "
         f"{vr.tie_rep.candidates} candidates, {vr.tie_rep.failed_verification} failed verification, "
         f"{vr.tie_rep.low_parallax} below {s.ties.min_ray_angle_deg} deg, {vr.tie_rep.kept} kept; "
         f"{len(no_ties)} keyframe(s) without ties")
    return vr


def save_keyframes(vr: VideoResult, photos: Path, s: VideoSettings) -> None:
    """Second decode pass: write the keyframes, and take SIFT features from them
    while they are in memory."""
    sift = cv2.SIFT_create(nfeatures=s.sift_features)
    want = {vr.frame_idx(k): k for k in vr.keys}
    for idx, bgr in iter_frames(vr.spec.path, s.step, vr.spec.start, vr.spec.end, only=set(want)):
        k = want[idx]
        cv2.imwrite(str(photos / vr.photo_name(k)), bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = sift.detectAndCompute(gray, None)
        pts = np.array([kp.pt for kp in kps], float).reshape(-1, 2) + PIXEL_OFFSET
        vr.features[k] = (pts, desc if desc is not None else np.zeros((0, 128), np.float32))
