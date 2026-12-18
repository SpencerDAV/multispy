"""The video front end's geometry, on synthetic cameras where the answer is known.

``msvideo`` needs OpenCV, which ``multispy`` deliberately does not, so CI (which
installs only ``requirements.txt``) has no ``cv2``. This file then reports a
skip and exits 0: the front end is optional, and its absence is not a failure
of the core. Run it with the video venv to actually exercise it::

    .venv-video\\Scripts\\python.exe tests\\test_msvideo.py

What is pinned here, each a place where a quiet error would cost a solve:

* **Homography -> rotation**, including the half-pixel move from OpenCV's
  pixel centres to MultiSpy's. Every predicted label rests on it.
* **Focal from pure rotations**, the estimate video makes possible.
* **Vanishing directions from segments**, recovered to well under a tenth of a
  degree when the segments are exact.
* **Line orientation** ``p0 -> p1`` along +axis, including the case where the
  axis points back past the camera -- the half of the sphere where pointing
  "towards the vanishing point" is the wrong rule.
* **Label propagation**: directions arriving shuffled, with random signs and a
  non-Manhattan distractor, still come out labelled consistently with the
  reference frame, and the anchored rotations equal the truth.
* **Parallax**: a track seen under pure rotation has zero ray angle, which is
  what lets the parallax gate keep it out of the bundle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import cv2  # noqa: F401
except ImportError:  # pragma: no cover - the CI path
    print("skip: OpenCV is not installed; msvideo is optional (see .venv-video)")
    raise SystemExit(0)

from msvideo import axes as ax  # noqa: E402
from msvideo import cross as xv  # noqa: E402
from msvideo import lines as ln  # noqa: E402
from msvideo.select import ray_angle  # noqa: E402
from msvideo.track import PIXEL_OFFSET  # noqa: E402

W, H, F = 1080, 1920, 988.7
K = ln.K_matrix(F, W, H)
T_CV = np.array([[1, 0, PIXEL_OFFSET], [0, 1, PIXEL_OFFSET], [0, 0, 1.0]])
"""OpenCV pixels -> MultiSpy pixels."""


def rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def base_camera() -> np.ndarray:
    """World Z up, camera looking roughly along world +X, slightly down."""
    # camera axes in world: x_cam = -Y_w, y_cam = -Z_w (down), z_cam = +X_w
    R0 = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
    return rot("x", -8) @ rot("y", 25) @ R0


def homography_cv(R_rel: np.ndarray) -> np.ndarray:
    """The homography OpenCV tracking would measure for a pure rotation."""
    return np.linalg.inv(T_CV) @ K @ R_rel @ np.linalg.inv(K) @ T_CV


def ang(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return ln.rotation_angle_deg(Ra @ Rb.T)


def test_rotation_from_homography_recovers_the_rotation():
    R_rel = rot("y", 12) @ rot("x", -4) @ rot("z", 2)
    R, err = ln.rotation_from_homography(homography_cv(R_rel), K)
    assert ang(R, R_rel) < 1e-6, ang(R, R_rel)
    assert err < 1e-9, err


def test_focal_from_rotations():
    Hs = [homography_cv(rot("y", a) @ rot("x", b)) for a, b in [(6, 1), (9, -2), (14, 3), (-11, 2), (7, -5)]]
    f, n = ln.focal_from_rotations(Hs, W, H)
    assert n == 5, n
    assert abs(f - F) / F < 0.01, f


def project(R: np.ndarray, t: np.ndarray, X: np.ndarray) -> np.ndarray:
    c = R @ X + t
    return (K @ (c / c[2]))[:2]


def test_vanishing_directions_from_exact_segments():
    R = base_camera()
    t = np.zeros(3)
    rng = np.random.default_rng(1)
    segs = []
    for a in range(3):
        e = np.eye(3)[a]
        for _ in range(12):
            X0 = np.array([6.0, 0, 0]) + rng.uniform(-3, 3, 3)
            p, q = project(R, t, X0), project(R, t, X0 + 1.2 * e)
            segs.append([*p, *q])
    found = ln.orthogonal_subset(ln.find_directions(np.array(segs), K))
    assert len(found) == 3, len(found)
    for v in found:
        err = min(np.degrees(np.arccos(min(1, abs(float(v.d @ R[:, a]))))) for a in range(3))
        assert err < 0.05, err


def test_lines_point_along_the_positive_axis_on_both_halves_of_the_sphere():
    R = base_camera()
    t = np.zeros(3)
    behind = 0
    # Both signs of every axis, so whichever half of the sphere the camera's
    # axes fall in, an axis pointing back past the camera is exercised.
    for a in range(3):
        for sign in (1.0, -1.0):
            e = sign * np.eye(3)[a]
            d_cam = R @ e
            behind += d_cam[2] < 0
            segs = []
            for X0 in (np.array([5.0, 1.0, 0.5]), np.array([7.0, -1.5, 1.0]), np.array([6.0, 0.5, -1.0])):
                p, q = project(R, t, X0), project(R, t, X0 + 0.8 * e)
                segs.append([*q, *p])  # deliberately reversed
            out = ax.oriented_lines(np.array(segs), d_cam, K, max_lines=3, min_sep_px=1.0)
            assert len(out) == 3, (a, sign, len(out))
            want = sorted((list(s[2:]), list(s[:2])) for s in segs)
            for (p0, p1), (w0, w1) in zip(sorted(out), want):
                # each must come back as projected X0 -> X0 + e
                assert np.allclose(p0, w0, atol=1e-6) and np.allclose(p1, w1, atol=1e-6), (a, sign, p0, p1)
    assert behind >= 1, "no axis pointed behind the camera; the test lost its point"


def synthetic_directions(R: np.ndarray, rng) -> list[ln.VanishingDirection]:
    ds = [ln.VanishingDirection(d=rng.choice([-1, 1]) * R[:, a], inliers=np.arange(8),
                                weight=float(rng.uniform(300, 900))) for a in range(3)]
    # a non-Manhattan distractor: a cable tray at 37 degrees
    tray = R @ (rot("z", 37) @ np.array([1.0, 0, 0]))
    ds.append(ln.VanishingDirection(d=tray, inliers=np.arange(5), weight=150.0))
    rng.shuffle(ds)
    return ds


def test_labels_propagate_consistently_from_the_reference():
    rng = np.random.default_rng(7)
    Rs = [base_camera()]
    for k in range(1, 40):
        Rs.append(rot("y", 2.5 * np.sin(k / 6)) @ rot("x", 0.6 * np.cos(k / 4)) @ Rs[-1])
    dirs = [synthetic_directions(R, rng) for R in Rs]
    Hs = [None] + [homography_cv(Rs[k] @ Rs[k - 1].T) for k in range(1, len(Rs))]
    ref = 17
    out, err = ax.propagate(dirs, Hs, K, ref, ax.AxisSettings(up_axis=2))
    assert err is None, err
    assert all(fa.anchored for fa in out), [fa.note for fa in out if not fa.anchored]
    # one global choice remains (which way the first horizontal axis points),
    # so compare relative rotations, and the up axis absolutely
    for k in range(len(Rs)):
        e = ang(out[k].R @ out[ref].R.T, Rs[k] @ Rs[ref].T)
        assert e < 1e-6, (k, e)
    up_cam = out[ref].R[:, 2]
    assert float(up_cam @ ax.UP_CAMERA) > 0.9, up_cam
    # the distractor is never labelled
    for k, fa in enumerate(out):
        for i in fa.labels:
            assert dirs[k][i].weight != 150.0, k


def test_pure_rotation_has_no_parallax():
    Rs = [base_camera(), rot("y", 9) @ base_camera(), rot("y", 18) @ base_camera()]
    axes = [ax.FrameAxes(k=k, R=R, anchored=True) for k, R in enumerate(Rs)]
    X = np.array([4.0, 0.7, 0.3])
    still = {k: tuple(project(R, np.zeros(3), X)) for k, R in enumerate(Rs)}
    assert ray_angle(K, axes, still) < 1e-6
    moved = {k: tuple(project(R, -R @ np.array([0, 0.25 * k, 0]), X)) for k, R in enumerate(Rs)}
    assert ray_angle(K, axes, moved) > 2.0


def test_quarter_turns_are_proper_rotations_about_up():
    from msvideo.cross import yaw
    for up in range(3):
        for q in range(4):
            Q = yaw(up, q)
            assert abs(np.linalg.det(Q) - 1) < 1e-12 and np.allclose(Q @ Q.T, np.eye(3))
            assert np.allclose(Q[:, up], np.eye(3)[up])
    assert np.allclose(yaw(2, 1) @ [1, 0, 0], [0, 1, 0])


def _two_views(baseline: float):
    rng = np.random.default_rng(3)
    Ra = base_camera()
    Rb = rot("y", 20) @ base_camera()
    Cb = np.array([0.0, baseline, 0.1 * baseline])  # camera b centre, world
    X = np.c_[rng.uniform(4, 9, 300), rng.uniform(-3, 3, 300), rng.uniform(-1, 2, 300)]
    xa, xb = X @ Ra.T, (X - Cb) @ Rb.T
    keep = (xa[:, 2] > 0.5) & (xb[:, 2] > 0.5)
    xa, xb = xa[keep], xb[keep]
    return (Ra, Rb, xa / np.linalg.norm(xa, axis=1, keepdims=True),
            xb / np.linalg.norm(xb, axis=1, keepdims=True))


def test_cheirality_rejects_the_degenerate_half_turn():
    """Between two views from the same spot, a wrong 180 deg turn about up puts
    every epipolar normal perpendicular to up, so ``t = up`` passes the epipolar
    test for every single match -- measured: 300 of 300. Only the
    in-front-of-both-cameras test throws that explanation out (0 of 300). On
    one real video this was the 180 deg hypothesis winning with 1816
    inliers before the check, 503 after."""
    from msvideo.cross import rotation_constrained_inliers, yaw
    Ra, Rb, xa, xb = _two_views(0.0)
    R_half = Rb @ yaw(2, 2) @ Ra.T
    t_up = Rb @ np.eye(3)[2]
    assert (np.abs(np.cross(xa @ R_half.T, xb) @ t_up) < 1e-3).mean() > 0.99  # the trap is real
    rng = np.random.default_rng(1)
    counts = [int(rotation_constrained_inliers(xa, xb, Rb @ yaw(2, q) @ Ra.T, 1e-3, 400, rng).sum())
              for q in range(4)]
    assert counts[0] > 0.95 * len(xa), counts
    assert max(counts[1:]) < 0.1 * len(xa), counts


def test_the_right_quarter_turn_wins_with_a_real_baseline():
    from msvideo.cross import rotation_constrained_inliers, yaw
    Ra, Rb, xa, xb = _two_views(1.2)
    rng = np.random.default_rng(1)
    counts = [int(rotation_constrained_inliers(xa, xb, Rb @ yaw(2, q) @ Ra.T, 1e-3, 400, rng).sum())
              for q in range(4)]
    assert counts[0] > 0.95 * len(xa), counts
    assert max(counts[1:]) < 0.1 * len(xa), counts


def test_a_sideways_video_is_stood_up():
    from msvideo.single import settle_up
    side = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # labels with up on axis 1
    frames = [ax.FrameAxes(k=k, R=(rot("y", 3 * k) @ base_camera()) @ side, anchored=True) for k in range(10)]
    info = settle_up(frames, 2)
    assert info["M"] is not None and info["axis"] == 1, info
    for fa in frames:
        R = fa.R @ info["M"]
        assert float(R[:, 2] @ ax.UP_CAMERA) > 0.9
        assert abs(np.linalg.det(info["M"]) - 1) < 1e-12
    upright = [ax.FrameAxes(k=0, R=base_camera(), anchored=True)]
    assert settle_up(upright, 2)["M"] is None


def test_quarter_turns_compose_along_a_chain_of_videos():
    from msvideo.cross import PairResult, resolve_yaws, yaw
    pairs = {(0, 1): PairResult(a="v0", b="v1", support=[0, 500, 0, 0], quarters=1),
             (1, 2): PairResult(a="v1", b="v2", support=[0, 0, 0, 400], quarters=3)}
    M = resolve_yaws([None, None, None], pairs, 2)
    assert np.allclose(M[1], yaw(2, 1)) and np.allclose(M[2], np.eye(3)), M


def test_post_solve_rejection_catches_culled_and_badly_fitted_cross_ties():
    """A false cross tie whose marks the solve already culled still has to go:
    its residual looks fine afterwards, but the bundle was dragged before the
    cull. One that fits far worse than its peers goes too; the rest stay."""
    from types import SimpleNamespace
    from multispy.project import ImageView, Project, TiePoint
    from msvideo.build import reject_cross_outliers
    from msvideo.cross import CrossSettings
    p = Project()
    for i in range(6):
        im = ImageView(id=f"v{i % 2}_f{i:06d}", path="x.png", width=W, height=H)
        im.R, im.t = np.eye(3), np.zeros(3)
        p.images.append(im)
    pts = {}
    for n in range(20):
        pid = f"x{n}"
        p.points.append(TiePoint(id=pid))
        for im in p.images:
            im.observations[pid] = [1.0, 2.0]
        pts[pid] = SimpleNamespace(triangulated=True, n_observations=6, max_px=1.0 + 0.05 * n)
    pts["x3"].n_observations = 2       # four of six marks culled
    pts["x7"].max_px = 40.0            # fits far worse than the others
    pts["x9"].n_observations = 5       # one culled mark: noise, kept
    bad = reject_cross_outliers(p, SimpleNamespace(points=pts), CrossSettings())[0]
    assert bad == ["x3", "x7"], bad
    assert all("x3" not in im.observations and "x7" not in im.observations for im in p.images)
    assert {q.id for q in p.points} == {f"x{n}" for n in range(20)} - {"x3", "x7"}


def test_staged_locks_at_the_clips_own_solves_and_restores_the_users_flags():
    """Groups lock at the median of their clips' own solves; a clip that could
    not solve alone does not vote; a focal the user locked is never moved; and
    unlocking hands back exactly the flags the user set."""
    from multispy.project import CameraGroup, Project
    from msvideo.staged import ClipCalibration, lock_groups, unlock_groups
    p = Project()
    p.groups["cam"] = CameraGroup(id="cam", f=1000.0, k1=0.0, lock_focal=False, lock_k1=False)
    p.groups["v2"] = CameraGroup(id="v2", f=700.0, k1=0.0, lock_focal=True, lock_k1=False)
    cals = [ClipCalibration("v0", "cam", 1010.0, 0.010, "own solve"),
            ClipCalibration("v1", "cam", 1030.0, 0.014, "own solve"),
            ClipCalibration("v3", "cam", 1500.0, 0.300, "front end"),
            ClipCalibration("v2", "v2", 650.0, -0.04, "own solve")]
    locked, flags = lock_groups(p, cals)
    assert abs(p.groups["cam"].f - 1020.0) < 1e-9 and abs(p.groups["cam"].k1 - 0.012) < 1e-9, locked
    assert p.groups["v2"].f == 700.0 and abs(p.groups["v2"].k1 + 0.04) < 1e-12, locked
    assert all(g.lock_focal and g.lock_k1 for g in p.groups.values())
    assert unlock_groups(p, flags)
    assert (p.groups["cam"].lock_focal, p.groups["cam"].lock_k1) == (False, False)
    assert (p.groups["v2"].lock_focal, p.groups["v2"].lock_k1) == (True, False)


def test_a_clip_left_hanging_by_a_few_cross_ties_is_detached():
    """After rejection, a clip keeping fewer than min_links_after_solve cross
    ties loses them all (it is refused, not hung on two points); a clip with
    plenty keeps its ties."""
    from types import SimpleNamespace
    from multispy.project import ImageView, Project, TiePoint
    from msvideo.build import reject_cross_outliers
    from msvideo.cross import CrossSettings
    p = Project()
    for c in ("v0", "v1", "v2"):
        for k in range(2):
            im = ImageView(id=f"{c}_f{k:06d}", path="x.png", width=W, height=H)
            im.R, im.t = np.eye(3), np.zeros(3)
            p.images.append(im)
    pts = {}
    for n in range(23):
        pid = f"x{n}"
        p.points.append(TiePoint(id=pid))
        clips = ("v0", "v1") if n < 20 else ("v1", "v2")   # v2 holds on by three
        for im in p.images:
            if im.id[:2] in clips:
                im.observations[pid] = [1.0, 2.0]
        pts[pid] = SimpleNamespace(triangulated=True, n_observations=4, max_px=1.0)
    bad = reject_cross_outliers(p, SimpleNamespace(points=pts), CrossSettings())[0]
    assert bad == ["x20", "x21", "x22"], bad


def test_screen_drops_false_cross_ties_without_touching_the_real_project():
    """The screen solves a copy on a short budget, drops what the post-solve
    rejection would flag there from the real project, and leaves the real
    project's state alone; a budget of 0 turns it off."""
    from types import SimpleNamespace
    import multispy.solve as ms
    from multispy.project import ImageView, Project, TiePoint
    from msvideo.build import screen_cross_ties
    from msvideo.cross import CrossSettings

    def make():
        p = Project()
        for c in ("v0", "v1"):
            for k in range(2):
                p.images.append(ImageView(id=f"{c}_f{k:06d}", path="x.png", width=W, height=H))
        for n in range(15):
            p.points.append(TiePoint(id=f"x{n}"))
            for im in p.images:
                im.observations[f"x{n}"] = [1.0, 2.0]
        return p

    seen = {}

    def fake_solve(project, run_bundle=True, max_iterations=None, **_kw):
        seen["iterations"] = max_iterations
        for im in project.images:
            im.R, im.t = np.eye(3), np.ones(3)
        pts = {f"x{n}": SimpleNamespace(triangulated=True, n_observations=4,
                                        max_px=500.0 if n == 3 else 1.0) for n in range(15)}
        return SimpleNamespace(points=pts)

    real = ms.solve
    ms.solve = fake_solve
    try:
        p = make()
        bad = screen_cross_ties(p, CrossSettings())
        assert bad == ["x3"], bad
        assert "x3" not in {pt.id for pt in p.points} and len(p.points) == 14
        assert all("x3" not in im.observations for im in p.images)
        assert all(im.R is None and im.t is None for im in p.images), "the screen must solve a copy"
        assert seen["iterations"] == CrossSettings().screen_max_iterations
        off = CrossSettings(screen_max_iterations=0)
        p = make()
        assert screen_cross_ties(p, off) == [] and len(p.points) == 15
    finally:
        ms.solve = real


def test_the_robust_start_places_cameras_through_false_ties():
    """Six cameras on an arc around 80 points, rotations each 1 deg off, and 8
    false ties (half their marks on one point, half on another 3 m away). The
    robust start must still place the cameras and leave every false tie far
    out, while the true ones fit; the rotations come back closer than they went in.
    The cameras land within a few percent, not exactly: alternating between
    rotations and structure converges slowly (1.08 -> 0.87 deg here), and the
    bundle that starts from it refines both jointly."""
    from types import SimpleNamespace
    from multispy.geometry import Intrinsics
    from msvideo.robust_start import _irls

    rng = np.random.default_rng(3)
    pts = rng.uniform([-2, -2, -1], [2, 2, 1], size=(80, 3)) + [8.0, 0, 0]
    cams, true_R = {}, {}
    for k in range(6):
        yaw = -20 + 8 * k
        R = rot("x", -2) @ base_camera() @ rot("z", -yaw)
        C = np.array([0.0, 0.6 * k - 1.5, 0.2 * (k % 2)])
        true_R[f"c{k}"] = R
        cams[f"c{k}"] = (R, -R @ C, C)
    tables = {iid: {} for iid in cams}
    for j, X in enumerate(pts):
        for iid, (R, t, _C) in cams.items():
            tables[iid][f"p{j}"] = project(R, t, X) + rng.normal(0, 0.3, 2)
    for j in range(8):
        A, B = pts[j], pts[j] + [0.0, 3.0, 0.0]
        for n, (iid, (R, t, _C)) in enumerate(cams.items()):
            tables[iid][f"x{j}"] = project(R, t, A if n < 3 else B)
    images = {}
    for iid, (R, _t, _C) in cams.items():
        noisy = rot("x", rng.normal(0, 0.6)) @ rot("y", rng.normal(0, 0.6)) @ R
        images[iid] = SimpleNamespace(R=noisy)
    proj = SimpleNamespace(image=lambda iid: images[iid])
    intr = {iid: Intrinsics(f=F, cx=W / 2, cy=H / 2) for iid in cams}
    ids = list(cams)
    pids = sorted(tables["c0"])
    out = _irls(proj, intr, ids, pids, tables, (np.inf, 50.0, 20.0, 10.0, 5.0, 3.0, 3.0, 3.0), True)
    true_px = [out.tie_px[p] for p in pids if p.startswith("p")]
    false_px = [out.tie_px[p] for p in pids if p.startswith("x")]
    assert np.median(true_px) < 2.5, np.median(true_px)
    assert min(false_px) > 20 * np.median(true_px), (min(false_px), np.median(true_px))
    # centres, up to a similarity
    a = np.array([out.centres[i] for i in ids]); b = np.array([cams[i][2] for i in ids])
    a0, b0 = a - a.mean(0), b - b.mean(0)
    U, S, Vt = np.linalg.svd(b0.T @ a0)
    Rf = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    sc = S.sum() / (a0 ** 2).sum()
    err = np.linalg.norm(sc * a0 @ Rf.T - b0, axis=1).max()
    assert err < 0.06 * np.ptp(b, axis=0).max(), err
    before = max(ang(images[i].R, true_R[i]) for i in ids)
    after = max(ang(out.rotations[i], true_R[i]) for i in ids)
    assert after < before, (after, before)


def test_an_uncalibrated_group_is_freed_only_beside_a_calibrated_one():
    """With free_uncalibrated, a group none of whose clips calibrated itself is
    left free -- but only if some other group did calibrate; with none (the
    overnight B4) everything locks at the front end's values, as before."""
    from multispy.project import CameraGroup, Project
    from msvideo.staged import ClipCalibration, lock_groups

    def make():
        p = Project()
        p.groups["main"] = CameraGroup(id="main", f=1300.0, k1=0.0, lock_focal=False, lock_k1=False)
        p.groups["tele"] = CameraGroup(id="tele", f=3310.0, k1=0.0, lock_focal=False, lock_k1=False)
        return p
    p = make()
    cals = [ClipCalibration("v0", "main", 1320.0, 0.011, "own solve"),
            ClipCalibration("v1", "tele", 3310.0, 0.0, "front end")]
    locked, _ = lock_groups(p, cals, free_uncalibrated=True)
    assert p.groups["main"].lock_focal and not p.groups["tele"].lock_focal, locked
    assert not p.groups["tele"].lock_k1 and p.groups["tele"].f == 3310.0
    p = make()
    cals = [ClipCalibration("v0", "main", 1300.0, 0.0, "front end"),
            ClipCalibration("v1", "tele", 3310.0, 0.0, "front end")]
    lock_groups(p, cals, free_uncalibrated=True)
    assert all(g.lock_focal and g.lock_k1 for g in p.groups.values())
    p = make()
    cals = [ClipCalibration("v0", "main", 1320.0, 0.011, "own solve"),
            ClipCalibration("v1", "tele", 3310.0, 0.0, "front end")]
    lock_groups(p, cals)                     # default: lock everything
    assert all(g.lock_focal and g.lock_k1 for g in p.groups.values())


def test_the_warm_start_resumes_and_falls_back_cold():
    """A re-solve resumes from the previous cameras and points; a point the
    previous solve did not have is triangulated from the warm cameras; and a
    camera it did not place sends the whole start back to the cold one."""
    from types import SimpleNamespace
    from multispy.geometry import Intrinsics
    from msvideo.robust_start import warm_start

    rng = np.random.default_rng(5)
    pts = {f"p{j}": X for j, X in enumerate(rng.uniform([-2, -2, -1], [2, 2, 1], size=(20, 3)) + [8.0, 0, 0])}
    cams = {}
    for k in range(4):
        R = base_camera() @ rot("z", -10 + 7 * k)
        C = np.array([0.0, 0.5 * k, 0.0])
        cams[f"c{k}"] = (R, -R @ C)
    tables = {iid: {pid: project(R, t, X) for pid, X in pts.items()} for iid, (R, t) in cams.items()}
    intr = {iid: Intrinsics(f=F, cx=W / 2, cy=H / 2) for iid in cams}
    images = {iid: SimpleNamespace(R=np.eye(3), t=np.zeros(3)) for iid in cams}
    proj = SimpleNamespace(image=lambda iid: images[iid])
    cold = []

    def fallback(*a):
        cold.append(True)
        return {}

    known = {pid: X for pid, X in pts.items() if pid != "p7"}
    rep = SimpleNamespace(messages=[])
    out = warm_start((cams, known), fallback)(proj, intr, list(cams), list(pts), tables, rep)
    assert not cold and set(out) == set(pts)
    assert np.linalg.norm(out["p7"] - pts["p7"]) < 1e-6, out["p7"]
    assert all(np.allclose(images[i].R, cams[i][0]) and np.allclose(images[i].t, cams[i][1]) for i in cams)
    partial = {i: c for i, c in cams.items() if i != "c3"}
    warm_start((partial, known), fallback)(proj, intr, list(cams), list(pts), tables, rep)
    assert cold == [True]


def test_an_ambiguous_join_is_refused_until_a_person_vouches_for_it():
    """Two clips sharing one corner and two identical bays score alike, so the
    vote must not settle it alone -- see ``CrossSettings.accept_ambiguous``."""
    from types import SimpleNamespace

    def clip(label):
        ax = SimpleNamespace(R=np.eye(3))
        return SimpleNamespace(label=label, keys=list(range(4)), focal=1000.0, K=np.diag([1000.0, 1000.0, 1.0]),
                               features={k: (np.zeros((100, 2)), np.zeros((100, 128), np.float32)) for k in range(4)},
                               frame_axes=[ax] * 4, frame_idx=lambda k: k)

    counts = [[60, 20, 18, 21]] * 6 + [[30, 28, 25, 29]] * 10  # six clear pairs, ten that fit anything
    real = xv.mutual_matches, xv.rotation_constrained_inliers
    try:
        def run(s, per_pair):
            feed = iter([c for pair in per_pair for c in pair])
            xv.mutual_matches = lambda *a: np.repeat(np.arange(100)[:, None], 2, 1)
            xv.rotation_constrained_inliers = lambda *a: np.arange(100) < next(feed)
            return xv.match_videos(clip("a"), clip("b"), 2, s)

        pr, kept = run(xv.CrossSettings(), counts)
        assert pr.quarters is None and not kept and "--accept-ambiguous" in pr.note, pr.note
        assert pr.decided == [6, 0, 0, 0]
        pr, kept = run(xv.CrossSettings(accept_ambiguous=True), counts)
        assert pr.quarters == 0 and len(kept) == 6, "only the clear pairs should be believed"
        # vouching does not help when the clear pairs disagree
        split = [[60, 20, 18, 21]] * 4 + [[20, 60, 18, 21]] * 3 + [[30, 28, 25, 29]] * 9
        pr, kept = run(xv.CrossSettings(accept_ambiguous=True), split)
        assert pr.quarters is None and not kept
    finally:
        xv.mutual_matches, xv.rotation_constrained_inliers = real


def main() -> int:
    tests = [
        test_the_warm_start_resumes_and_falls_back_cold,
        test_an_ambiguous_join_is_refused_until_a_person_vouches_for_it,
        test_an_uncalibrated_group_is_freed_only_beside_a_calibrated_one,
        test_the_robust_start_places_cameras_through_false_ties,
        test_screen_drops_false_cross_ties_without_touching_the_real_project,
        test_a_clip_left_hanging_by_a_few_cross_ties_is_detached,
        test_staged_locks_at_the_clips_own_solves_and_restores_the_users_flags,
        test_post_solve_rejection_catches_culled_and_badly_fitted_cross_ties,
        test_quarter_turns_are_proper_rotations_about_up,
        test_cheirality_rejects_the_degenerate_half_turn,
        test_the_right_quarter_turn_wins_with_a_real_baseline,
        test_a_sideways_video_is_stood_up,
        test_quarter_turns_compose_along_a_chain_of_videos,
        test_rotation_from_homography_recovers_the_rotation,
        test_focal_from_rotations,
        test_vanishing_directions_from_exact_segments,
        test_lines_point_along_the_positive_axis_on_both_halves_of_the_sphere,
        test_labels_propagate_consistently_from_the_reference,
        test_pure_rotation_has_no_parallax,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok    {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {t.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
