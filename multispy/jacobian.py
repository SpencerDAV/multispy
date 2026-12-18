"""Analytic Jacobian of the bundle adjustment's residuals.

Without it scipy estimates the Jacobian by finite differences: one full pass
over the residuals per group of columns that share no row, 15 to 25 passes per
iteration on the video projects this was written for, about two thirds of each
iteration's time. Every derivative here has a closed form, so one vectorised
pass per image replaces all of them, and the answer is the same up to the
finite differences' own error.

It covers the residual blocks a project of tie points and control lines has:

- reprojections, through the Huber fold and the per-mark weights;
- the depth barrier that keeps points in front of their cameras;
- control lines against their axis;
- stated distances and axis locks;
- the gauge prior and the focal window's barrier.

Anchors on known objects and grouped (free-direction) lines are not covered:
:func:`supported` says so, and the bundle then keeps finite differences for the
whole problem rather than mixing the two.

Checked entry by entry against scipy's finite differences in
``tests/test_jacobian.py``.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .geometry import so3_exp
from .project import AxisLockConstraint


def supported(problem) -> bool:
    return not (problem.anchor_blocks or problem.dir_lines
                or problem.instance_ids or problem.dir_group_ids)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _left_jacobian(w: np.ndarray) -> np.ndarray:
    """``J_l`` of SO(3): ``exp(w + d) ~ exp(J_l(w) d) exp(w)``, so the
    derivative of ``exp(w) p`` with respect to ``w`` is ``-[exp(w) p]x J_l(w)``."""
    th = float(np.linalg.norm(w))
    W = _skew(w)
    if th < 1e-6:
        return np.eye(3) + 0.5 * W + (W @ W) / 6.0
    return (np.eye(3) + (1.0 - np.cos(th)) / th ** 2 * W
            + (th - np.sin(th)) / th ** 3 * (W @ W))


def _huber_slope(r: np.ndarray, k: float) -> np.ndarray:
    """Derivative of ``_huberize``: 1 inside the knee, ``k / sqrt(k (2|r| - k))`` past it."""
    a = np.abs(r)
    out = np.ones_like(r)
    past = a > k
    out[past] = k / np.sqrt(np.maximum(k * (2.0 * a[past] - k), 1e-300))
    return out


def _line_cache(p) -> dict:
    """The control lines as arrays, built once per problem: they never change."""
    cache = getattr(p, "_jac_line_cache", None)
    if cache is None:
        ids = sorted({iid for iid, *_ in p.lines}, key=lambda i: p.img_index[i])
        pos = {iid: k for k, iid in enumerate(ids)}
        cache = {
            "ids": ids,
            "img": np.array([pos[iid] for iid, *_ in p.lines]),
            "axis": np.array([axis for _iid, axis, *_ in p.lines]),
            "line": np.array([line for _iid, _axis, line, *_ in p.lines], dtype=float),
            "c": np.array([L / 2.0 / p.s.sigma_line_px for _iid, _axis, _line, L, _ln in p.lines]),
        }
        p._jac_line_cache = cache
    return cache


def jacobian(problem, x: np.ndarray) -> sparse.csr_matrix:
    p = problem
    poses, cams, X, _objects = p.unpack(x)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    def add(r, c, v):
        rows.append(np.asarray(r, dtype=np.int64).ravel())
        cols.append(np.asarray(c, dtype=np.int64).ravel())
        vals.append(np.asarray(v, dtype=float).ravel())

    def focal_live(gid) -> bool:
        """The focal's derivative is zero outside its window, where it is clamped."""
        slots = p.group_slots[gid]
        if "f" not in slots:
            return False
        b = p.focal_bounds.get(gid)
        f = x[slots["f"]]
        return b is None or b[0] <= f <= b[1]

    k_hub = p.huber_scale
    sp = p.sigma_point

    # ---- reprojections and the depth barrier, one image at a time
    cursor = p.o_reproj
    dcur = p.o_depth
    for (iid, idx, uv), w in zip(p.obs, p.obs_weight):
        n = len(idx)
        k = p.img_index[iid]
        om = x[6 * k: 6 * k + 3]
        R, t = poses[iid]
        Jl = _left_jacobian(om)
        cam = p.cam_for(cams, iid)
        gid = p.group_of_image[iid]
        slots = p.group_slots[gid]
        P = X[idx]
        RP = P @ R.T
        Xc = RP + t
        z = Xc[:, 2]
        clamped = z < p.z_min
        z_eff = np.maximum(z, p.z_min)
        xn, yn = Xc[:, 0] / z_eff, Xc[:, 1] / z_eff
        r2 = xn * xn + yn * yn
        s = 1.0 + cam.k1 * r2
        u = cam.f * xn * s + cam.cx
        v = cam.f * yn * s + cam.cy
        ru = w * (u - uv[:, 0]) / sp
        rv = w * (v - uv[:, 1]) / sp
        hu = _huber_slope(ru, k_hub) * w / sp           # d(row)/d(pixel)
        hv = _huber_slope(rv, k_hub) * w / sp

        # pixel <- normalised: [[du/dxn, du/dyn], [dv/dxn, dv/dyn]]
        a11 = cam.f * (s + 2.0 * cam.k1 * xn * xn)
        a12 = cam.f * (2.0 * cam.k1 * xn * yn)
        a22 = cam.f * (s + 2.0 * cam.k1 * yn * yn)
        # normalised <- camera point; z does not move a clamped projection
        iz = 1.0 / z_eff
        dxn = np.stack([iz, np.zeros(n), np.where(clamped, 0.0, -xn * iz)], axis=1)
        dyn = np.stack([np.zeros(n), iz, np.where(clamped, 0.0, -yn * iz)], axis=1)
        du = a11[:, None] * dxn + a12[:, None] * dyn    # (n, 3): du/dXc
        dv = a12[:, None] * dxn + a22[:, None] * dyn
        Gu = hu[:, None] * du                           # row derivative wrt Xc
        Gv = hv[:, None] * dv
        ru_rows = cursor + 2 * np.arange(n)
        rv_rows = ru_rows + 1

        # Xc = exp(om) P + t:  dXc/dom = -[RP]x Jl,  dXc/dt = I,  dXc/dP = R
        # g . (-[RP]x Jl) = (RP x g) . Jl  ->  row vector (RP x g)^T Jl
        dom_u = np.cross(RP, Gu) @ Jl
        dom_v = np.cross(RP, Gv) @ Jl
        cpose = 6 * k + np.arange(3)
        ct = 6 * k + 3 + np.arange(3)
        cpt = p.off_points + 3 * idx[:, None] + np.arange(3)
        for rr, G, dom in ((ru_rows, Gu, dom_u), (rv_rows, Gv, dom_v)):
            add(np.repeat(rr, 3), np.tile(cpose, n), dom)
            add(np.repeat(rr, 3), np.tile(ct, n), G)
            add(np.repeat(rr, 3), cpt, G @ R)

        # intrinsics
        if focal_live(gid):
            add(ru_rows, np.full(n, slots["f"]), hu * xn * s)
            add(rv_rows, np.full(n, slots["f"]), hv * yn * s)
        if "cx" in slots:
            add(ru_rows, np.full(n, slots["cx"]), hu)
            add(rv_rows, np.full(n, slots["cy"]), hv)
        if "k1" in slots:
            add(ru_rows, np.full(n, slots["k1"]), hu * cam.f * xn * r2)
            add(rv_rows, np.full(n, slots["k1"]), hv * cam.f * yn * r2)
        cursor += 2 * n

        # depth barrier: w * max(0, z_min - z) * depth_weight, not huberized
        live = np.flatnonzero(clamped)
        if len(live):
            g = -(w[live] * p.depth_weight)[:, None] * np.array([0.0, 0.0, 1.0])  # wrt Xc
            drows = dcur + live
            add(np.repeat(drows, 3), np.tile(cpose, len(live)), np.cross(RP[live], g) @ Jl)
            add(np.repeat(drows, 3), np.tile(ct, len(live)), g)
            add(np.repeat(drows, 3), cpt[live], g @ R)
        dcur += n

    # ---- control lines: w (L/2) sin / sigma_l, sin = unit(K^T l) . R e_axis
    # Vectorised over every line at once: one rotation Jacobian per image, not
    # per line -- per-line numpy calls were 470 of 870 s on a 1200-line project.
    if p.lines:
        cache = _line_cache(p)
        li, axis, lv, c0 = cache["img"], cache["axis"], cache["line"], cache["c"]
        ids = cache["ids"]
        Rs = np.array([poses[iid][0] for iid in ids])                      # (n_img_l, 3, 3)
        Jls = np.array([_left_jacobian(x[6 * p.img_index[iid]: 6 * p.img_index[iid] + 3]) for iid in ids])
        cam_f = np.empty(len(ids)); cam_cx = np.empty(len(ids)); cam_cy = np.empty(len(ids))
        for k, iid in enumerate(ids):
            cam = p.cam_for(cams, iid)
            cam_f[k], cam_cx[k], cam_cy[k] = cam.f, cam.cx, cam.cy
        f, cx, cy = cam_f[li], cam_cx[li], cam_cy[li]
        nrm = np.stack([f * lv[:, 0], f * lv[:, 1], cx * lv[:, 0] + cy * lv[:, 1] + lv[:, 2]], axis=1)
        nn = np.linalg.norm(nrm, axis=1)
        ok = nn >= 1e-12
        nhat = nrm / np.where(ok, nn, 1.0)[:, None]
        Ra = Rs[li, :, axis]                                                # (nl, 3): R[:, axis]
        sin = np.einsum("ij,ij->i", nhat, Ra)
        c = c0 * p.line_weight
        h = _huber_slope(c * sin, k_hub) * c * ok
        lrows = p.o_lines + np.arange(len(li))
        cr = np.cross(Ra, nhat)                                             # d sin / d om = (Ra x nhat)^T Jl
        dom = np.einsum("ij,ijk->ik", cr, Jls[li]) * h[:, None]
        cpose = 6 * np.array([p.img_index[iid] for iid in ids])[li]
        add(np.repeat(lrows, 3), (cpose[:, None] + np.arange(3)).ravel(), dom)
        # d unit(n) = (I - nhat nhat^T) / |n| dn;  n = (f l0, f l1, cx l0 + cy l1 + l2)
        proj = (Ra - nhat * sin[:, None]) / np.where(ok, nn, 1.0)[:, None]
        for k, iid in enumerate(ids):
            gid = p.group_of_image[iid]
            slots = p.group_slots[gid]
            sel = np.flatnonzero(li == k)
            if not len(sel):
                continue
            if focal_live(gid):
                add(lrows[sel], np.full(len(sel), slots["f"]),
                    h[sel] * (proj[sel, 0] * lv[sel, 0] + proj[sel, 1] * lv[sel, 1]))
            if "cx" in slots:
                add(lrows[sel], np.full(len(sel), slots["cx"]), h[sel] * proj[sel, 2] * lv[sel, 0])
                add(lrows[sel], np.full(len(sel), slots["cy"]), h[sel] * proj[sel, 2] * lv[sel, 1])

    # ---- stated distances and axis locks, in the order residuals() writes them
    for k, c in enumerate(p.constraints):
        if isinstance(c, AxisLockConstraint):
            add([p.o_cons + k], [p.off_points + 3 * p.pt_index[c.point] + c.axis], [1.0 / c.sigma])
            continue
        ia, ib = p.pt_index[c.point_a], p.pt_index[c.point_b]
        d = X[ia] - X[ib]
        g = d / max(float(np.linalg.norm(d)), 1e-12) / c.sigma
        add([p.o_cons + k] * 6, np.r_[p.off_points + 3 * ia + np.arange(3), p.off_points + 3 * ib + np.arange(3)],
            np.r_[g, -g])

    # ---- gauge prior: linear in the parameters
    wg = p.s.gauge_weight
    n_pose = 6 * p.n_img
    add(p.o_gauge + np.arange(n_pose), np.arange(n_pose), np.full(n_pose, wg))
    cursor = p.o_gauge + n_pose
    for gid in p.group_ids:
        slots = p.group_slots[gid]
        if "f" in slots:
            add([cursor], [slots["f"]], [wg / max(p.fixed[gid].f, 1.0)])
        cursor += 1

    # ---- focal window barrier
    cursor = p.o_focal
    for gid in p.group_ids:
        bounds = p.focal_bounds.get(gid)
        slots = p.group_slots[gid]
        if bounds is not None and "f" in slots:
            lo, hi = bounds
            f = x[slots["f"]]
            slope = (-1.0 if f < lo else 1.0 if f > hi else 0.0) * p.focal_barrier_weight / max(hi, 1.0)
            if slope:
                add([cursor], [slots["f"]], [slope])
        cursor += 1

    J = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(p.n_residuals, p.n_params))
    return J.tocsr()
