"""An outlier-resistant start, used to judge cross-video tie points before the
real solve.

MultiSpy's own start (``multispy.solve.initialize_structure``) is a linear
null-space solve with every observation weighted alike, so a handful of false
cross ties -- some 1500 px out -- move it. On the overnight 9-clip case the
first joint solve then never got near the answer (7.8 deg median, centres
metres out), and the post-solve rejection, judging every tie against that
wrong state, threw out about 560 true cross ties to catch about 65 false ones.

This is the same linear problem -- rotations fixed from the vanishing points,
camera centres and points free -- solved by iteratively reweighted least
squares instead:

- each observation says its point lies on a ray from its camera, so two rows
  per observation constrain ``X - C`` to be parallel to the ray;
- the rows are divided by the point's current depth, so a residual is an
  angle, not a distance that grows with range;
- a Cauchy weight, on a scale that tightens round by round, takes the pull
  out of observations that do not fit;
- the scale is fixed by the mean depth, not by an eigenvector, which keeps it
  one sparse linear solve per round and keeps every depth positive.

It only scores ties; the real solve still starts from MultiSpy's own
initialisation, once the ties this flags are gone.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from multispy.project import Project


@dataclass
class RobustStart:
    """Per tie point, its worst residual in pixels against the robust solution
    (``inf`` if any of its observations ends up behind its camera)."""

    tie_px: dict[str, float] = field(default_factory=dict)
    n_obs: dict[str, int] = field(default_factory=dict)
    images: list[str] = field(default_factory=list)
    rounds: list[float] = field(default_factory=list)
    """Median observation residual (px) after each round."""
    centres: dict[str, np.ndarray] = field(default_factory=dict)
    rotations: dict[str, np.ndarray] = field(default_factory=dict)
    image_px: dict[str, float] = field(default_factory=dict)
    """Median residual of each image's observations, for diagnosis."""
    points: dict[str, np.ndarray] = field(default_factory=dict)
    trial: Project | None = None
    """The working copy, with ``calibrate_all``'s rotations and focals."""


SIGMA_PX = (np.inf, 50.0, 20.0, 10.0, 5.0, 3.0, 3.0, 3.0, 3.0, 3.0)


def _undistort(xn: float, yn: float, k1: float) -> tuple[float, float]:
    """Invert MultiSpy's SIMPLE_RADIAL ``x_d = x_u (1 + k1 r_u^2)``."""
    if k1 == 0.0:
        return xn, yn
    xu, yu = xn, yn
    for _ in range(8):
        s = 1.0 + k1 * (xu * xu + yu * yu)
        xu, yu = xn / s, yn / s
    return xu, yu


def _basis(d: np.ndarray) -> np.ndarray:
    """Two unit rows orthogonal to each row of ``d`` (n, 3) -> (n, 2, 3)."""
    d = np.atleast_2d(d)
    a = np.where((np.abs(d[:, 0]) < 0.9)[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return np.stack([e1, np.cross(d, e1)], axis=1)


def robust_start(project: Project, sigmas=SIGMA_PX, refine_rotations: bool = True) -> RobustStart | None:
    """Score every tie point against an outlier-resistant start, for diagnosis.
    Works on a copy: ``calibrate_all`` writes rotations and unlocked focals."""
    from multispy.solve import (
        SolveReport,
        _largest_connected_component,
        _observation_tables,
        _prune_to_solvable,
        calibrate_all,
    )

    trial = copy.deepcopy(project)
    rep = SolveReport()
    intr = calibrate_all(trial, rep)
    if len(intr) < 2:
        return None
    anchors = set(trial.solving_anchor_points())
    tables = _observation_tables(trial, set(intr), anchors)
    tracks = ({p.id for p in trial.points} - trial.plane_corner_points()) | anchors
    keep_images, keep_tracks = _prune_to_solvable(tables, tracks)
    if len(keep_images) < 2:
        return None
    main, keep_tracks, _orphans = _largest_connected_component(tables, keep_images, keep_tracks)
    out = _irls(trial, intr, list(main), sorted(t for t in keep_tracks if t not in anchors), tables,
                sigmas, refine_rotations)
    if out is not None:
        out.trial = trial
    return out


def robust_initialize(project, intrinsics, image_ids, track_ids, tables, report,
                      sigmas=SIGMA_PX, refine_rotations: bool = True):
    """Drop-in for ``multispy.solve.initialize_structure``, for
    ``solve(start=robust_initialize)``: sets ``R`` and ``t`` on every image in
    ``image_ids`` and returns a position for every tie point in ``track_ids``."""
    out = _irls(project, intrinsics, list(image_ids), list(track_ids), tables, sigmas, refine_rotations)
    if out is None:
        return None
    pts = np.array(list(out.points.values()))
    spread = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).mean()) or 1.0
    for iid in out.images:
        im = project.image(iid)
        im.R = out.rotations[iid]
        im.t = -im.R @ (out.centres[iid] / spread)
    behind = sum(1 for v in out.tie_px.values() if not np.isfinite(v))
    report.messages.append(
        f"robust start: median residual {out.rounds[-1]:.2f} px after {len(out.rounds)} reweighted rounds"
        + (f"; {behind} tie point(s) still behind a camera" if behind else ""))
    return {pid: X / spread for pid, X in out.points.items()}


def _irls(trial: Project, intr, main: list[str], pids: list[str], tables, sigmas, refine_rotations) -> RobustStart | None:
    if len(main) < 2 or len(pids) < 2:
        return None

    ci = {iid: k for k, iid in enumerate(main)}          # camera 0 pinned at the origin
    pi = {pid: k for k, pid in enumerate(pids)}
    n_c = 3 * (len(main) - 1)
    n = n_c + 3 * len(pids)

    # one entry per observation: camera, point, camera-frame bearing, focal
    cam_i, pt_j, bcam, focal = [], [], [], []
    for iid in main:
        cam = intr[iid]
        for pid, uv in tables[iid].items():
            if pid not in pi:
                continue
            xu, yu = _undistort((uv[0] - cam.cx) / cam.f, (uv[1] - cam.cy) / cam.f, cam.k1)
            bv = np.array([xu, yu, 1.0])
            cam_i.append(ci[iid]); pt_j.append(pi[pid]); bcam.append(bv / np.linalg.norm(bv)); focal.append(cam.f)
    cam_i = np.array(cam_i); pt_j = np.array(pt_j); bcam = np.array(bcam); focal = np.array(focal)
    m = len(cam_i)
    Rs = np.array([trial.image(iid).R for iid in main])
    by_cam = [np.flatnonzero(cam_i == k) for k in range(len(main))]

    # Fixed sparsity: obs k gives rows 2k and 2k+1, over its point's three
    # columns and, unless it is camera 0, its camera centre's (negated).
    pt_cols = n_c + 3 * pt_j[:, None] + np.arange(3)                  # (m, 3)
    cm_cols = 3 * (cam_i[:, None] - 1) + np.arange(3)
    has_c = cam_i > 0
    r_pt = np.repeat(np.arange(2 * m), 3)
    c_pt = np.repeat(pt_cols, 2, axis=0).ravel()
    r_cm = np.repeat(np.flatnonzero(np.repeat(has_c, 2)), 3)
    c_cm = np.repeat(cm_cols[has_c], 2, axis=0).ravel()
    rows = np.concatenate([r_pt, r_cm]); cols = np.concatenate([c_pt, c_cm])

    depth = np.ones(m)
    w = np.ones(m)
    out = RobustStart(images=list(main))
    for rnd, sigma in enumerate(sigmas):
        dirs = np.einsum("kji,kj->ki", Rs[cam_i], bcam)                # R^T b, world frame
        bases = _basis(dirs)                     # (m, 2, 3)
        vals_pt = bases.reshape(-1)                                     # rows 2k+r, cols a
        vals_cm = -bases[has_c].reshape(-1)
        row_w = np.repeat(np.sqrt(w) / np.maximum(depth, 1e-6), 2)
        vals = np.concatenate([vals_pt * np.repeat(row_w, 3), vals_cm * np.repeat(row_w[np.repeat(has_c, 2)], 3)])
        A = sp.csr_matrix((vals, (rows, cols)), shape=(2 * m, n))
        c = np.zeros(n)                                                 # mean-depth row
        np.add.at(c, pt_cols.ravel(), dirs.ravel())
        np.add.at(c, cm_cols[has_c].ravel(), -dirs[has_c].ravel())
        M = (A.T @ A).tocsc()
        ridge = 1e-9 * M.diagonal().mean()
        x = spsolve(M + ridge * sp.identity(n, format="csc"), c)
        x *= m / max(float(c @ x), 1e-12)                               # mean depth 1
        C = np.vstack([np.zeros(3), x[:n_c].reshape(-1, 3)])
        X = x[n_c:].reshape(-1, 3)
        v = X[pt_j] - C[cam_i]

        def residuals():
            dep = np.einsum("ij,ij->i", v, dirs)
            perp = np.linalg.norm(np.einsum("kij,kj->ki", bases, v), axis=1)
            return dep, np.where(dep > 0, np.arctan2(perp, np.maximum(dep, 1e-12)) * focal, np.inf)

        def cauchy(px):
            if not np.isfinite(sigma):
                return np.where(np.isfinite(px), 1.0, 1e-6)
            return np.where(np.isfinite(px), 1.0 / (1.0 + (px / sigma) ** 2), 1e-6)

        depth, px = residuals()
        w = cauchy(px)
        if refine_rotations and sigma <= 20.0:
            # Each camera's rotation, refitted to where its points now are:
            # weighted Procrustes between its bearings and the unit vectors to
            # its points, with this round's robust weights -- with uniform ones
            # a few false ties dragged exact rotations 2 deg off. Vanishing
            # points leave a tele or a close ultrawide several degrees out, and
            # a fixed rotation that far off makes its true ties look false.
            u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            for k, sel in enumerate(by_cam):
                if len(sel) < 3:
                    continue
                Hm = (bcam[sel] * w[sel, None]).T @ u[sel]             # sum w b u^T
                U, _S, Vt = np.linalg.svd(Hm)
                D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
                Rs[k] = U @ D @ Vt
            dirs = np.einsum("kji,kj->ki", Rs[cam_i], bcam)
            bases = _basis(dirs)
            depth, px = residuals()
            w = cauchy(px)
        out.rounds.append(float(np.median(px[np.isfinite(px)])))
        depth = np.where(depth > 0, depth, np.median(depth[depth > 0]))

    for pid, j in pi.items():
        out.points[pid] = X[j]
    for iid, k in ci.items():
        out.centres[iid] = C[k]
        out.rotations[iid] = Rs[k]
        sel = px[cam_i == k]
        out.image_px[iid] = float(np.median(sel)) if len(sel) else float("nan")
    for pid in pids:
        out.n_obs[pid] = 0
        out.tie_px[pid] = 0.0
    for k in range(m):
        pid = pids[pt_j[k]]
        out.n_obs[pid] += 1
        out.tie_px[pid] = max(out.tie_px[pid], float(px[k]))
    return out



def snapshot_solution(project: Project, report) -> tuple[dict, dict]:
    """The poses and points a finished solve left, for :func:`warm_start`.

    Only what the report says was solved: a camera ``multispy.solve`` did not
    place keeps whatever pose it had before, and a point it did not triangulate
    keeps a stale position, and neither is a start for anything."""
    cams = {iid: (project.image(iid).R.copy(), project.image(iid).t.copy())
            for iid, r in report.images.items()
            if r.positioned and project.image(iid).t is not None}
    have = {p.id: p for p in project.points}
    pts = {pid: np.array(have[pid].xyz, float) for pid, r in report.points.items()
           if r.triangulated and pid in have and have[pid].xyz is not None}
    return cams, pts


def warm_start(snapshot: tuple[dict, dict], fallback):
    """A ``solve(start=...)`` that resumes from an earlier answer.

    After the cross-tie rejection drops a few ties, the re-solve used to begin
    again from the linear start and spend its whole iteration budget walking
    back to an answer it already had -- on the overnight C1, three re-solves of
    about 6 minutes each to remove 54, then 1, then 1 tie. This hands the bundle
    the previous cameras and points instead; ``solve`` still does all of its
    pruning and connectivity checks first, so a clip the rejection detached is
    dropped exactly as before.

    It falls back to ``fallback`` (the cold start) whenever the earlier answer
    does not cover the problem: a camera in the solving group that was not
    placed last time, or a point with no position that cannot be triangulated
    from the warm cameras."""
    cams, pts = snapshot

    def start(project, intrinsics, image_ids, track_ids, tables, report):
        image_ids = list(image_ids)
        if any(iid not in cams for iid in image_ids):
            report.messages.append("warm start: a camera was not placed last time; starting cold")
            return fallback(project, intrinsics, image_ids, track_ids, tables, report)
        out, missing = {}, []
        for pid in track_ids:
            if pid in pts:
                out[pid] = pts[pid].copy()
            else:
                missing.append(pid)
        for pid in missing:
            X = _triangulate(pid, image_ids, cams, intrinsics, tables)
            if X is None:
                report.messages.append(f"warm start: point {pid} cannot be triangulated; starting cold")
                return fallback(project, intrinsics, image_ids, track_ids, tables, report)
            out[pid] = X
        for iid in image_ids:
            R, t = cams[iid]
            im = project.image(iid)
            im.R, im.t = R.copy(), t.copy()
        report.messages.append(
            f"warm start: resumed {len(image_ids)} camera(s) and {len(out) - len(missing)} point(s) "
            f"from the previous solve, triangulated {len(missing)}")
        return out

    return start


def _triangulate(pid, image_ids, cams, intrinsics, tables):
    """Least-squares ray intersection of one point from fixed cameras."""
    A = np.zeros((3, 3)); b = np.zeros(3); n = 0
    for iid in image_ids:
        uv = tables[iid].get(pid)
        if uv is None:
            continue
        cam = intrinsics[iid]
        R, t = cams[iid]
        xu, yu = _undistort((uv[0] - cam.cx) / cam.f, (uv[1] - cam.cy) / cam.f, cam.k1)
        d = R.T @ np.array([xu, yu, 1.0]); d /= np.linalg.norm(d)
        C = -R.T @ t
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ C; n += 1
    if n < 2 or np.linalg.cond(A) > 1e8:
        return None
    return np.linalg.solve(A, b)
