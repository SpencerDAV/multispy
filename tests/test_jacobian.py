"""The analytic Jacobian (multispy/jacobian.py) against central differences.

The analytic Jacobian replaces scipy's finite differences for projects made of
tie points and control lines; a wrong sign or a missed term there would not
crash anything, it would just make the bundle converge somewhere slightly
wrong or slowly. So every entry is checked against central differences with a
fine step, at a state chosen to exercise every branch: free focal, principal
point and k1, rotations far from identity, one point pushed behind its camera
(the depth barrier), marks far past the Huber knee, and a focal outside its
window (the barrier, and the clamp that zeroes the projections' focal slope).

scipy's default finite-difference step is not fine enough to be the
reference: near a camera the projection curves so sharply that it was 5% out
on a real video project, where shrinking the step converged on the analytic
value to eight figures.

Run directly: ``python tests/test_jacobian.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import multispy.solve as ms  # noqa: E402
from multispy.jacobian import jacobian, supported  # noqa: E402
from multispy.project import AxisLockConstraint, DistanceConstraint  # noqa: E402
from test_synthetic import build_project  # noqa: E402


class _Captured(Exception):
    pass


def captured_problem(project):
    """The bundle's problem and start vector, without running the bundle."""
    got = {}
    real = ms._solve_once

    def grab(problem, x0, iterations, exact=False):
        got["problem"], got["x"] = problem, x0.copy()
        raise _Captured

    ms._solve_once = grab
    try:
        ms.solve(project)
    except _Captured:
        pass
    finally:
        ms._solve_once = real
    return got["problem"], got["x"]


def central_differences(f, x, h=1e-7):
    r0 = f(x)
    J = np.zeros((len(r0), len(x)))
    for c in range(len(x)):
        step = h * max(abs(x[c]), 1.0)
        e = np.zeros_like(x)
        e[c] = step
        J[:, c] = (f(x + e) - f(x - e)) / (2 * step)
    return J


def free_everything(project):
    for g in project.groups.values():
        g.lock_focal = False
        g.lock_k1 = False
        if hasattr(g, "lock_principal_point"):
            g.lock_principal_point = False
        g.k1 = 0.02


def compare(problem, x) -> float:
    Ja = jacobian(problem, x).toarray()
    Jf = central_differences(problem.residuals, x)
    scale = np.maximum(np.abs(Jf).max(axis=0), 1e-9)
    return float((np.abs(Ja - Jf) / scale).max())


def test_matches_central_differences_at_an_ordinary_state():
    project, _truth = build_project()
    free_everything(project)
    problem, x = captured_problem(project)
    assert supported(problem)
    assert any("k1" in s for s in problem.group_slots.values()), "k1 must be free to be tested"
    x = x + np.random.default_rng(1).normal(0, 1e-3, x.shape) * np.maximum(np.abs(x), 1e-2)
    err = compare(problem, x)
    assert err < 1e-5, err


def test_matches_through_the_depth_barrier_huber_and_focal_window():
    project, _truth = build_project()
    free_everything(project)
    problem, x = captured_problem(project)
    x = x.copy()
    # one point behind its first camera: depth barrier live, projection clamped
    iid, idx, _uv = problem.obs[0]
    k = problem.img_index[iid]
    R, t = ms.so3_exp(x[6 * k: 6 * k + 3]), x[6 * k + 3: 6 * k + 6]
    C = -R.T @ t
    j = problem.off_points + 3 * idx[0]
    x[j: j + 3] = C - 2.0 * R[2]
    # a few points far off, so their marks sit well past the Huber knee
    for m in idx[1:4]:
        jj = problem.off_points + 3 * m
        x[jj: jj + 3] += np.array([0.7, -0.4, 0.3])
    # a focal outside its window
    gid = next(g for g in problem.group_ids if "f" in problem.group_slots[g])
    lo, hi = problem.focal_bounds.get(gid, (None, None))
    if hi is not None:
        x[problem.group_slots[gid]["f"]] = hi * 1.05
    r = problem.residuals(x)
    assert np.any(r[problem.o_depth: problem.o_depth + problem.r_depth] > 0), "depth barrier not exercised"
    assert np.any(np.abs(r[: problem.o_lines]) > problem.huber_scale * 3), "Huber knee not exercised"
    err = compare(problem, x)
    assert err < 1e-5, err


def test_matches_with_stated_distances_and_axis_locks():
    project, _truth = build_project()
    free_everything(project)
    project.constraints.append(DistanceConstraint(point_a="p0", point_b="p1", value=100.0, sigma=0.02))
    project.constraints.append(AxisLockConstraint(point="p2", axis=1, value=0.5, sigma=0.01))
    project.constraints.append(DistanceConstraint(point_a="p3", point_b="p1", value=2.0, sigma=0.5))
    problem, x = captured_problem(project)
    assert supported(problem) and problem.r_constraints == 3, "the constraints did not reach the solve"
    err = compare(problem, x)
    assert err < 1e-5, err


def test_the_solve_lands_in_the_same_place():
    """Same answer either way, to well inside what anyone could measure."""
    a, _truth = build_project()
    b, _truth = build_project()
    for p in (a, b):
        free_everything(p)
    ra = ms.solve(a)
    rb = ms.solve(b, analytic_jac=True)
    assert ra.ok and rb.ok
    fa = next(iter(a.groups.values())).f
    fb = next(iter(b.groups.values())).f
    assert abs(fa - fb) / fa < 1e-4, (fa, fb)
    ca = np.array([-im.R.T @ im.t for im in a.images if im.t is not None])
    cb = np.array([-im.R.T @ im.t for im in b.images if im.t is not None])
    spread = np.linalg.norm(ca - ca.mean(0), axis=1).mean()
    assert np.abs(ca - cb).max() / spread < 1e-4, np.abs(ca - cb).max() / spread


def main() -> int:
    tests = [
        test_matches_central_differences_at_an_ordinary_state,
        test_matches_through_the_depth_barrier_huber_and_focal_window,
        test_matches_with_stated_distances_and_axis_locks,
        test_the_solve_lands_in_the_same_place,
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
