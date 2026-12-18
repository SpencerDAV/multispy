"""Joining videos: one world frame, and tie points that cross between them.

Each video arrives labelled in its own frame. Up agrees between videos -- it was
read from image-up in every one -- but the first horizontal axis was an
arbitrary choice per video, so two videos differ by one of four quarter turns
about vertical. That turn is settled here by evidence, not asked for.

**Matching.** SIFT between keyframes of different videos, ratio test, mutual
best. This is the one place in the front end that matches by appearance, so it
is the one place repeated hardware can lie; everything below is about not
believing it too easily.

**Rotation-constrained RANSAC.** Every keyframe's rotation is known from its
vanishing points, so under each quarter-turn hypothesis the relative rotation
between two keyframes is known too, and only the translation direction is free:
two matches fix it (``t = n1 x n2``, with ``n = (R x_a) x x_b``). A match is an
inlier when its ray lies on the epipolar great circle that ``t`` defines.
Under a wrong quarter turn the rotation is off by 90 degrees or more and
almost nothing fits. Under the right one, correct matches fit whether the
baseline is long or nearly zero -- for a pure rotation ``n`` itself vanishes.

**Acceptance.** A quarter turn is adopted only with a clear margin over the
runner-up. A cross-video tie point must be seen in three or more keyframes, and
a pair of videos is joined in *position* only when twenty or more such points
carry parallax. Joining in orientation needs only the matches; joining in
position needs depth. The report keeps the two apart.

**What this cannot catch.** Two bays of identical hardware, parallel to each
other, differ by a pure translation. Matches from one bay to the other then
satisfy the right rotation and *some* translation exactly, and look like a
genuine link with the camera displaced by the bay spacing. Only evidence
outside the repeated hardware contradicts it. Read the solve's culled marks and
the per-pair counts in the report with that in mind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from .single import VideoResult


@dataclass
class CrossSettings:
    ratio: float = 0.8
    min_matches: int = 20
    """Mutual ratio-test matches a keyframe pair needs before RANSAC is tried."""
    ransac_px: float = 2.5
    iters: int = 300
    min_pair_inliers: int = 15
    """Inliers a keyframe pair needs to count towards a quarter-turn hypothesis."""
    pair_margin: float = 1.5
    """A keyframe pair is *decided* if its best hypothesis beats its own
    runner-up by this factor. With the rotation fixed, the free translation
    direction lets 20-50 of a few hundred wrong matches fit any hypothesis, so
    every unrelated pair votes a little for all four."""
    accept_ambiguous: bool = False
    """Join two clips the vote calls ambiguous, if every decided pair agrees.

    Two long clips that share one corner look exactly like two clips of two
    identical bays: on one real video a true link scored 2113 against 874
    with its 46 decided pairs unanimous, and the synthetic bays, which share
    nothing, scored 2547 against 1017 with theirs unanimous too. Nothing in the
    matches tells them apart. Letting the decided pairs settle it joined the
    bays 10 m wrong, so it is a person's call: somebody has to have looked at
    the footage and seen the same thing in both."""
    min_yaw_support: int = 60
    yaw_margin: float = 3.0
    """Best hypothesis must beat the runner-up by this factor."""
    min_confirmations: int = 2
    conflict_px: float = 3.0
    min_views: int = 3
    min_ray_angle_deg: float = 2.0
    min_links: int = 20
    """Cross-video tie points with parallax a pair of videos needs to be joined
    in position."""
    max_links_per_pair: int = 400
    within_gate_when_joined_deg: float = 4.0
    """Parallax a clip's own tie points need once it is joined to another clip
    in position (see ``build.build``); a clip on its own keeps the 2 deg gate."""
    post_solve_max_px: float = 8.0
    post_solve_factor: float = 4.0
    """After the solve, a cross tie whose worst residual exceeds both
    ``post_solve_max_px`` and this many times the median cross tie is removed
    and the project re-solved (see ``build.reject_cross_outliers``)."""
    min_links_after_solve: int = 10
    """A clip left with fewer cross-video tie points than this after the
    post-solve rejection is detached rather than hung on them. Two points are
    the solver's technical minimum for a connection, and on the overnight worst
    case two were all a close-range clip kept: the solve placed it 1000x too
    far out, and a similarity fit over the whole set inherited that."""
    screen_max_iterations: int = 25
    """Solver iterations per call of a short solve run before the real one,
    only to find the false cross ties (the same rejection as after the solve);
    0 turns the screen off. A solve still carrying false cross ties used to
    grind: on three standing clips with the intrinsics locked it took 1490 s,
    against 39 s for the same solve without its 10 false ties. See
    ``BuildSettings.max_iterations`` for the other half of that."""


@dataclass
class PairResult:
    a: str
    b: str
    keyframe_pairs: int = 0
    matched_pairs: int = 0
    support: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    """Summed inliers per quarter-turn hypothesis (0, 90, 180, 270 deg)."""
    decided: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    """Keyframe pairs that clearly favour each one (``CrossSettings.pair_margin``)."""
    quarters: int | None = None
    margin: float = 0.0
    links: int = 0
    joined_position: bool = False
    note: str = ""
    pair_counts: list = field(default_factory=list)
    """``[frame_a, frame_b, [inliers per hypothesis]]`` for every keyframe pair
    that had enough matches to try -- kept so a refused or doubtful join can be
    looked into without re-running the matching."""


def _bearings(K: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(K).T
    return h / np.linalg.norm(h, axis=1, keepdims=True)


def yaw(up_axis: int, quarters: int) -> np.ndarray:
    """Rotation by ``quarters`` x 90 deg about world axis ``up_axis``."""
    Q = np.eye(3)
    a, b = (up_axis + 1) % 3, (up_axis + 2) % 3
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarters % 4]
    Q[a, a], Q[a, b], Q[b, a], Q[b, b] = c, -s, s, c
    return Q


def mutual_matches(da: np.ndarray, db: np.ndarray, ratio: float) -> np.ndarray:
    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2)
    ba = bf.knnMatch(db, da, k=2)
    best_ba = {m[0].queryIdx: m[0].trainIdx for m in ba if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    out = [(m[0].queryIdx, m[0].trainIdx) for m in ab
           if len(m) == 2 and m[0].distance < ratio * m[1].distance and best_ba.get(m[0].trainIdx) == m[0].queryIdx]
    return np.array(out, int).reshape(-1, 2)


def rotation_constrained_inliers(xa: np.ndarray, xb: np.ndarray, R: np.ndarray, thr: float, iters: int,
                                 rng: np.random.Generator) -> np.ndarray:
    """Inlier mask for the best translation direction, rotation ``R`` (cam a -> cam b) fixed.

    The epipolar test alone is not enough to tell quarter turns apart. A wrong
    rotation about vertical can be partly *explained* by a translation along
    vertical -- exactly so at 180 deg, where every ``n`` falls perpendicular to
    up and ``t = up`` fits all of them. Measured on one real video: wrong
    hypotheses collected 500-700 inliers against 1816 for the right one, and a
    pair of clips sharing no scene at all was joined at 624. So an inlier must
    also triangulate in front of both cameras: ``lambda_b x_b = lambda_a R x_a + t``
    with both depths positive. A degenerate explanation puts points behind.
    """
    y = xa @ R.T
    n = np.cross(y, xb)
    # zero baseline: the rays coincide (and are not antipodal)
    best = (np.linalg.norm(n, axis=1) < thr) & (np.einsum("ij,ij->i", y, xb) > 0)
    if len(n) < 2:
        return best
    i = rng.integers(0, len(n), iters)
    j = rng.integers(0, len(n), iters)
    T = np.cross(n[i], n[j])
    nt = np.linalg.norm(T, axis=1)
    ok = nt > 1e-12
    if not ok.any():
        return best
    T = T[ok] / nt[ok, None]
    # Depths for every match under every candidate t, by least squares on
    # [y, -x_b] [la, lb]^T = -t. pinv per match is 2x3; depths are linear in t.
    A = np.stack([y, -xb], axis=2)  # (N, 3, 2)
    P = np.linalg.pinv(A)  # (N, 2, 3)
    lam = -np.einsum("nkj,tj->nkt", P, T)  # (N, 2, n_t)
    epi = np.abs(n @ T.T) < thr  # (N, n_t)
    front = (lam[:, 0] > 0) & (lam[:, 1] > 0)
    back = (lam[:, 0] < 0) & (lam[:, 1] < 0)  # in front for -t
    plus, minus = epi & front, epi & back
    sp, sm = plus.sum(0), minus.sum(0)
    k = int(np.argmax(np.maximum(sp, sm)))
    cand = plus[:, k] if sp[k] >= sm[k] else minus[:, k]
    return cand if cand.sum() > best.sum() else best


def match_videos(A: VideoResult, B: VideoResult, up_axis: int, s: CrossSettings, seed: int = 0
                 ) -> tuple[PairResult, list[tuple[int, int, np.ndarray, np.ndarray]]]:
    """Match every keyframe of ``A`` against every keyframe of ``B``.

    Returns the pair summary and, for the winning hypothesis, the inlier matches
    as ``(k_a, k_b, keypoint_indices_a, keypoint_indices_b)``.
    """
    rng = np.random.default_rng(seed)
    pr = PairResult(a=A.label, b=B.label)
    thr = s.ransac_px / min(A.focal, B.focal)
    per_pair: list[tuple[int, int, np.ndarray, np.ndarray, list[np.ndarray]]] = []
    Qs = [yaw(up_axis, q) for q in range(4)]
    for ka in A.keys:
        pa, da = A.features.get(ka, (np.zeros((0, 2)), np.zeros((0, 128), np.float32)))
        Ra = A.frame_axes[ka].R
        for kb in B.keys:
            pr.keyframe_pairs += 1
            pb, db = B.features.get(kb, (np.zeros((0, 2)), np.zeros((0, 128), np.float32)))
            m = mutual_matches(da, db, s.ratio)
            if len(m) < s.min_matches:
                continue
            pr.matched_pairs += 1
            xa, xb = _bearings(A.K, pa[m[:, 0]]), _bearings(B.K, pb[m[:, 1]])
            Rb = B.frame_axes[kb].R
            masks = [rotation_constrained_inliers(xa, xb, Rb @ Q @ Ra.T, thr, s.iters, rng) for Q in Qs]
            n = np.array([int(mk.sum()) for mk in masks])
            for q in range(4):
                if n[q] >= s.min_pair_inliers:
                    pr.support[q] += int(n[q])
            q, second = np.argsort(n)[::-1][:2]
            decided = bool(n[q] >= s.min_pair_inliers and n[q] >= s.pair_margin * n[second])
            if decided:
                pr.decided[q] += 1
            pr.pair_counts.append([A.frame_idx(ka), B.frame_idx(kb), len(m), [int(mk.sum()) for mk in masks]])
            per_pair.append((ka, kb, m[:, 0], m[:, 1], masks, decided))
    order = np.argsort(pr.support)[::-1]
    best, second = int(order[0]), int(order[1])
    pr.margin = pr.support[best] / max(1, pr.support[second])
    if pr.support[best] < s.min_yaw_support:
        pr.note = f"only {pr.support[best]} consistent matches; no shared view found"
        return pr, []
    only_decided = False
    if pr.margin < s.yaw_margin:
        unanimous = pr.decided[best] >= 5 and sum(pr.decided) == pr.decided[best]
        if not (unanimous and s.accept_ambiguous):
            pr.note = f"quarter turn ambiguous ({pr.support}); not joined" + (
                f". All {pr.decided[best]} clear keyframe pairs agree, so these may well share a view -- or "
                "show two identical bays. If you can see the same thing in both, build again with "
                "--accept-ambiguous" if unanimous else "")
            return pr, []
        only_decided = True
        pr.note = "ambiguous, joined because --accept-ambiguous was given"
    pr.quarters = best
    kept = []
    for ka, kb, pa, pb, masks, decided in per_pair:
        mk = masks[best]
        if mk.sum() >= s.min_pair_inliers and (decided or not only_decided):
            kept.append((ka, kb, pa[mk], pb[mk]))
    return pr, kept


def resolve_yaws(videos: list[VideoResult], pairs: dict[tuple[int, int], PairResult], up_axis: int
                 ) -> dict[int, np.ndarray]:
    """``M_v`` taking the reference video's world frame to video ``v``'s, for every
    video reachable through pairs with a settled quarter turn. Strongest links
    first (a maximum spanning tree over summed support)."""
    ref = 0
    M = {ref: np.eye(3)}
    edges = sorted(((p.support[p.quarters], i, j, p.quarters) for (i, j), p in pairs.items()
                    if p.quarters is not None), reverse=True)
    changed = True
    while changed:
        changed = False
        for _, i, j, q in edges:
            Q = yaw(up_axis, q)  # x_j = Q x_i
            if i in M and j not in M:
                M[j] = Q @ M[i]
                changed = True
            elif j in M and i not in M:
                M[i] = Q.T @ M[j]
                changed = True
    return M


class _UF:
    def __init__(self):
        self.p: dict = {}
        self.clips: dict = {}
        """Root -> the clips its members come from (see build_cross_ties)."""

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


@dataclass
class CrossTie:
    obs: dict[tuple[int, int], tuple[float, float]]
    """``(video index, keyframe) -> pixel``."""
    tracks: list[tuple[int, object]]
    """``(video index, keypoint-track id)`` merged into this point. These are
    SIFT keypoint tracks (see ``keypoint_tracks``), not the clip's tracked
    corners, so they say nothing about which within-clip tie points overlap."""
    ray_angle_deg: float


@dataclass
class KeypointTracks:
    """SIFT keypoints of one clip, chained across its keyframes."""

    of: dict[tuple[int, int], int]
    """``(keyframe, keypoint index) -> track id``."""
    obs: dict[int, dict[int, tuple[float, float]]]
    """``track id -> {keyframe: pixel}``."""


def keypoint_tracks(vr: VideoResult, s: CrossSettings, window: int = 3, seed: int = 0) -> KeypointTracks:
    """Chain each clip's SIFT keypoints into tracks by matching every keyframe to
    the next ``window`` keyframes, verified against the known rotations.

    Cross-video matches are made between SIFT keypoints, so the tracks they are
    confirmed against have to be made of SIFT keypoints too. An earlier version
    snapped keypoints onto the clip's tracked corners instead: on the synthetic
    hall's dense texture that worked, and on real footage only 50 of 5151
    matches landed within 1.5 px of a corner on both sides -- SIFT finds blob
    centres, the tracker finds corners -- so one real join lost every tie.
    """
    rng = np.random.default_rng(seed)
    uf = _UF()
    thr = s.ransac_px / vr.focal
    for i, ka in enumerate(vr.keys):
        pa, da = vr.features.get(ka, (np.zeros((0, 2)), np.zeros((0, 128), np.float32)))
        for kb in vr.keys[i + 1:i + 1 + window]:
            pb, db = vr.features.get(kb, (np.zeros((0, 2)), np.zeros((0, 128), np.float32)))
            m = mutual_matches(da, db, s.ratio)
            if len(m) < 8:
                continue
            R = vr.frame_axes[kb].R @ vr.frame_axes[ka].R.T
            mk = rotation_constrained_inliers(_bearings(vr.K, pa[m[:, 0]]), _bearings(vr.K, pb[m[:, 1]]),
                                              R, thr, s.iters, rng)
            for a, b in m[mk]:
                uf.union((ka, int(a)), (kb, int(b)))
    of: dict[tuple[int, int], int] = {}
    obs: dict[int, dict[int, tuple[float, float]]] = {}
    roots: dict = {}
    for node in list(uf.p):
        tid = roots.setdefault(uf.find(node), len(roots))
        k, idx = node
        xy = tuple(vr.features[k][0][idx])
        track = obs.setdefault(tid, {})
        if k not in track:
            track[k] = xy
        elif track[k] is not None and np.hypot(*np.subtract(track[k], xy)) > s.conflict_px:
            track[k] = None  # two different keypoints in one keyframe: chained wrongly
        of[node] = tid
    bad = {tid for tid, t in obs.items() if any(v is None for v in t.values())}
    return KeypointTracks(of={n: t for n, t in of.items() if t not in bad},
                          obs={t: o for t, o in obs.items() if t not in bad})


def build_cross_ties(videos: list[VideoResult], matches: dict[tuple[int, int], list], s: CrossSettings
                     ) -> tuple[list[CrossTie], dict[tuple[int, int], int]]:
    """Union cross-video keypoint matches, over each clip's keypoint tracks, into
    multi-view tie points.

    Call after ``rotate_world`` has put every video in the shared frame: the
    parallax figure compares rays across videos.
    """
    kt = [keypoint_tracks(v, s, seed=i) for i, v in enumerate(videos)]
    track_obs = [t.obs for t in kt]
    singles = [len(t.obs) for t in kt]

    def node(vi: int, k: int, idx: int):
        tid = kt[vi].of.get((k, int(idx)))
        if tid is None:  # a keypoint matched in no neighbouring keyframe: a track of one
            tid = (k, int(idx))
            track_obs[vi].setdefault(tid, {k: tuple(videos[vi].features[k][0][idx])})
        return ("t", vi, tid)

    # A link is only believed when the same two tracks are matched in at least
    # `min_confirmations` different keyframe pairs. A real correspondence spans
    # several keyframes on both sides and is matched again and again; a stray
    # match almost never repeats. Measured on the synthetic hall before this
    # rule: 21 of 400 cross ties false, about half of them single matches
    # joining unrelated tracks.
    edges: dict[tuple, int] = {}
    stats = {"matches": 0, "keypoint_tracks": singles}
    for (i, j), lst in matches.items():
        for ka, kb, ia, ib in lst:
            for a, b in zip(ia, ib):
                stats["matches"] += 1
                na, nb = node(i, ka, a), node(j, kb, b)
                edges[(na, nb)] = edges.get((na, nb), 0) + 1
    stats["track_links"] = len(edges)
    stats["confirmed_links"] = sum(c >= s.min_confirmations for c in edges.values())
    uf = _UF()
    for (na, nb), c in sorted(edges.items(), key=lambda e: -e[1]):
        if c < s.min_confirmations:
            continue
        # One track per clip per point. Union-find is transitive, so a single
        # stray match would otherwise chain two different corners of the same
        # clip together through the other clip -- the other half of the false
        # ties measured above. Strongest links are merged first, so the stray
        # is the one refused.
        ra, rb = uf.find(na), uf.find(nb)
        if ra == rb:
            continue
        if uf.clips.get(ra, {na[1]}) & uf.clips.get(rb, {nb[1]}):
            continue
        uf.union(na, nb)
        uf.clips[uf.find(na)] = uf.clips.pop(ra, {na[1]}) | uf.clips.pop(rb, {nb[1]})

    comps: dict = {}
    for x in list(uf.p):
        comps.setdefault(uf.find(x), []).append(x)

    ties: list[CrossTie] = []
    for members in comps.values():
        if len({m[1] for m in members}) < 2:
            continue
        gathered: dict[tuple[int, int], list[tuple[float, float]]] = {}
        tracks = []
        for m in members:
            if m[0] == "t":
                tracks.append((m[1], m[2]))
                for k, xy in track_obs[m[1]].get(m[2], {}).items():
                    gathered.setdefault((m[1], k), []).append(xy)
            else:
                gathered.setdefault((m[1], m[2]), []).append((m[3], m[4]))
        stats["components"] = stats.get("components", 0) + 1
        obs, conflict = {}, False
        for key, pts in gathered.items():
            P = np.array(pts)
            if np.ptp(P, axis=0).max() > s.conflict_px:
                conflict = True
                break
            obs[key] = tuple(P.mean(0))
        if conflict:
            stats["conflicting"] = stats.get("conflicting", 0) + 1
            continue
        if len(obs) < s.min_views:
            continue
        ties.append(CrossTie(obs=obs, tracks=tracks, ray_angle_deg=_ray_angle(videos, obs)))
    stats["with_views"] = len(ties)

    ties = [t for t in ties if t.ray_angle_deg >= s.min_ray_angle_deg]
    stats["with_parallax"] = len(ties)
    build_cross_ties.last_stats = stats
    links: dict[tuple[int, int], int] = {}
    for t in ties:
        vs = sorted({vi for vi, _ in t.obs})
        for p in combinations(vs, 2):
            links[p] = links.get(p, 0) + 1
    ok_pairs = {p for p, c in links.items() if c >= s.min_links}
    kept = []
    per_pair: dict[tuple[int, int], int] = {}
    for t in sorted(ties, key=lambda t: -len(t.obs)):
        vs = sorted({vi for vi, _ in t.obs})
        ps = list(combinations(vs, 2))
        if not all(p in ok_pairs for p in ps):
            continue
        if any(per_pair.get(p, 0) >= s.max_links_per_pair for p in ps):
            continue
        kept.append(t)
        for p in ps:
            per_pair[p] = per_pair.get(p, 0) + 1
    return kept, links


def _ray_angle(videos: list[VideoResult], obs: dict[tuple[int, int], tuple[float, float]]) -> float:
    rays = []
    for (vi, k), (x, y) in obs.items():
        v = videos[vi]
        b = np.linalg.inv(v.K) @ np.array([x, y, 1.0])
        rays.append(v.frame_axes[k].R.T @ (b / np.linalg.norm(b)))  # world direction
    # Rotation removed by expressing every ray in the world frame; what is left
    # is the angle between rays to the same point from different centres.
    R = np.array(rays)
    c = np.clip(R @ R.T, -1, 1)
    return float(np.degrees(np.arccos(c.min())))
