"""Placing a CAD body from two clicks, by fitting it to the edges in every photo.

:mod:`multispy.edgefit` holds the object still and moves the *camera*, one photo
at a time. This is the reverse, and it needs the opposite thing to be true: the
cameras are already trusted, they are never touched, and the body's pose is
fitted to the image edges of every photo that can see it **at once**. One photo
leaves depth and tilt almost free; twenty from different places do not.

What the person supplies is the one thing that did not automate: which object
is meant. Two rough clicks on the ends of the body, in one photo. Everything
else is searched for:

1. The clicks give a line of sight to each end. Every tilt, roll and end-for-end
   flip consistent with them is a hypothesis, over a thousand of them.
2. Each is scored in many photos against orientation-binned distance fields --
   how far is each projected CAD edge from an image edge *running the same way*.
3. The best are refined, all at once, and then again at full resolution.
4. The answer is judged. See below, because that is the part that matters.

**Edges alone cannot say which way round a box is.** A square-section body has
eight poses with the same silhouette (four rolls, two flips), and on the footage
this was developed on the outline picked the wrong one for four bodies of seven.
What tells them apart is a small feature on one face: a window, a plate. So the
second half of the score (:func:`_patch_score`) asks whether the CAD's inset
patches land on image patches whose colour differs from the face around them,
*consistently, in every view*. It learns the colour difference from the photos
and is told nothing about what colour anything should be.

**It answers with a verdict, not just a pose.** The same data fitted twice, from
alternate photos, should land in the same place; a lookalike orientation should
score clearly worse; a fit allowed to change the model's size should not want
to. A placement that fails any of those is returned as ``weak`` with the reason
in words, and the caller is expected to ask before keeping it. The edge score
itself is not evidence -- it is the thing being minimised, so it always looks
respectable.

**Scale.** A video reconstruction has no units. The first body placed in such a
scene is fitted with its scale free, and :func:`keep_placement` then resizes the
*scene* to the model's real size. Every later body is fitted at that scale,
which is a much stronger constraint -- left free, size and distance trade off
against each other and the orientation goes wrong with them.

Numpy, scipy and pillow only, like everything else here, so the browser build
has it too.
"""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from .geometry import Intrinsics, so3_exp
from .mesh import Mesh
from .part import intrinsics_for
from .project import ObjectInstance, ObjectTemplate, Project

BINS = 12
"""Edge directions are sorted into this many distance fields."""
TRUNCATE = 40.0
"""Distances are clipped here, in working pixels: an edge with no support stops
voting instead of dragging the body towards the nearest clutter."""
COARSE_PX, FINE_PX = 170.0, 480.0
"""Working size of the body's long side, for the search and for the answer. The
photo is shrunk until the body is this long, never enlarged."""
SOFT = 6.0
"""Where the score's robust distance saturates, in working pixels."""
PATCH_WEIGHT = 3.0
"""How many pixels of edge score a perfect patch match is worth."""
SEARCH_VIEWS, MAX_VIEWS = 14, 40
MIN_VIEWS = 3

WEAK_SHIFT = 0.04
"""Two fits from alternate photos may differ by this fraction of the body's
length before the placement is called weak..."""
WEAK_TURN_DEG = 4.0
"""...or by this angle."""
WEAK_SIZE = 0.05
"""How far from the model's own size a fit that is free to resize may go."""
LENGTHS = (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.16, 1.22, 1.3)
WEAK_LENGTH_GAIN = 0.1
CLICK_SLACK, CLICK_COST = 0.15, 20.0
"""How far an end of the body may be from its click, as a fraction of the
clicked length, before it counts against a pose; and how much it counts."""
WEAK_CLICK, WEAK_CLICK_PX = 0.12, 36.0
"""How far the model's drawn length may differ from the distance between the
clicks: a fraction of it, and original pixels, both."""
WEAK_MARGIN = 0.25
"""How much worse the runner-up orientation must score."""
WEAK_MEDIAN_PX = 4.0
WEAK_SPREAD_DEG = 4.0


# --------------------------------------------------------------------------
# the model: which of its edges are worth looking for
# --------------------------------------------------------------------------


@dataclass
class Body:
    """A CAD model boiled down to edge samples and surface patches, in model
    units, relative to the centre of its main block."""

    centre: np.ndarray
    axes: np.ndarray
    """``(3, 3)``, rows: the block's long, middle and short axes."""
    dims: np.ndarray
    P: np.ndarray
    """Edge sample points."""
    T: np.ndarray
    """...the direction each one's edge runs in..."""
    N: np.ndarray
    """...and the two face normals meeting there, ``(n, 2, 3)``."""
    face_pts: list[np.ndarray] = field(default_factory=list)
    """Grids of surface points, one array per flat face carrying a patch."""
    face_lab: list[np.ndarray] = field(default_factory=list)
    """Which of those points are inside a patch."""
    face_n: list[np.ndarray] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(self.dims[0])


def _inside(poly: list[np.ndarray], q: np.ndarray) -> np.ndarray:
    """Which 2-D points are inside any of these triangles."""
    out = np.zeros(len(q), bool)
    for a, b, c in poly:
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-12:
            continue
        u = ((q[:, 0] - a[0]) * (c[1] - a[1]) - (q[:, 1] - a[1]) * (c[0] - a[0])) / d
        v = ((b[0] - a[0]) * (q[:, 1] - a[1]) - (b[1] - a[1]) * (q[:, 0] - a[0])) / d
        out |= (u >= 0) & (v >= 0) & (u + v <= 1)
    return out


def body_from_mesh(mesh: Mesh, crease_angle: float = 18.0) -> Body:
    """The rigid block of a model, and the edges of it a photo can show.

    The block is found from the model's large flat faces, not its bounding box:
    a sensor's cables are part of its CAD file, they are drawn bent some way the
    installed ones are not, and they would both stretch the box the two clicks
    are measured against and vote for edges that are not there.
    """
    V, F = mesh.vertices, mesh.faces
    if not len(F):
        raise ValueError("this model has no faces, so there is nothing to fit to a photo")
    tri = V[F]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    normals = mesh.face_normals()
    regions = mesh.planar_regions(crease_angle)
    r_area = np.array([area[r].sum() for r in regions])
    r_norm = np.array([(normals[r] * area[r, None]).sum(0) for r in regions])
    r_norm /= np.maximum(np.linalg.norm(r_norm, axis=1, keepdims=True), 1e-18)
    total = float(area.sum())
    major = [i for i in np.argsort(-r_area) if r_area[i] >= 0.02 * total]

    if major and r_area[major].sum() >= 0.35 * total:
        a = r_norm[major[0]]
        b = next((r_norm[i] for i in major[1:] if abs(r_norm[i] @ a) < 0.2), None)
        pts = V[np.unique(F[np.concatenate([regions[i] for i in major])])]
        if b is None:  # a plate: let its own outline give the second axis
            q = pts - pts.mean(0)
            q = q - np.outer(q @ a, a)
            b = np.linalg.svd(q, full_matrices=False)[2][0]
        b = b - a * (a @ b)
        b /= np.linalg.norm(b)
        frame = np.stack([a, b, np.cross(a, b)])
    else:  # no large flats: a turned or cast part
        major = []
        pts = V[np.unique(F)]
        frame = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2]
    q = pts @ frame.T
    lo, hi = q.min(0), q.max(0)
    order = np.argsort(-(hi - lo), kind="stable")
    axes = frame[order]
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    q = pts @ axes.T
    lo, hi = q.min(0), q.max(0)
    centre, dims = (lo + hi) / 2 @ axes, hi - lo
    L = float(dims[0])
    if L <= 0:
        raise ValueError("this model has no size")

    # ---- edges: on the block, and long enough to have a direction in a photo
    E = mesh.feature_edges(crease_angle)
    ends = (V[E] - centre) @ axes.T
    on = (np.abs(ends) <= dims / 2 + 0.015 * L).all((1, 2))
    length = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    keep = on & (length >= 0.02 * L)
    if length[keep].sum() < 2 * L:  # curves only: take what there is
        keep = on
    by: dict[tuple[int, int], list[int]] = {}
    for fi, (i, j, k) in enumerate(F):
        for u, v in ((i, j), (j, k), (k, i)):
            by.setdefault((min(u, v), max(u, v)), []).append(fi)
    P, T, N = [], [], []
    step = L / 40
    for (i, j), l in zip(E[keep], length[keep]):
        fs = by[(min(i, j), max(i, j))]
        n = max(1 if l < step else 2, int(l / step))
        for u in (np.arange(n) + 0.5) / n:
            P.append(V[i] * (1 - u) + V[j] * u - centre)
            T.append((V[j] - V[i]) / max(l, 1e-18))
            N.append([normals[fs[0]], normals[fs[-1]]])
    if len(P) < 12:
        raise ValueError("this model has too few sharp edges to line up with a photo")
    body = Body(centre, axes, dims, np.array(P), np.array(T), np.array(N))

    # ---- patches: small flats lying on a large one
    for i in major:
        n = r_norm[i]
        d0 = float(V[F[regions[i][0], 0]] @ n)
        small = [
            j for j in range(len(regions))
            if j != i and 0.001 * total <= r_area[j] < 0.5 * r_area[i]
            and r_norm[j] @ n > 0.995
            and abs(float(V[F[regions[j][0], 0]] @ n) - d0) < 0.02 * L
        ]
        if not small:
            continue
        e1 = axes[0] if abs(axes[0] @ n) < 0.5 else axes[1]
        e1 = e1 - n * (e1 @ n)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        flat = np.stack([e1, e2])
        big = [tri[f] @ flat.T for f in regions[i]]
        patches = [tri[f] @ flat.T for j in small for f in regions[j]]
        allp = np.concatenate(big)
        a0, a1 = allp.min(0), allp.max(0)
        s = min((a1 - a0).min() / 11, L / 55)
        gx, gy = (np.arange(a0[k] + s / 2, a1[k], s) for k in (0, 1))
        g = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        lab = _inside(patches, g)
        ok = _inside(big, g) | lab
        g, lab = g[ok], lab[ok]
        if lab.sum() < 2 or (~lab).sum() < 10:
            continue
        body.face_pts.append(g @ flat + n * d0 - centre)
        body.face_lab.append(lab.astype(float))
        body.face_n.append(n)
    return body


# --------------------------------------------------------------------------
# the photos
# --------------------------------------------------------------------------


@dataclass
class View:
    """One solved photo, and its edge and colour fields over a region."""

    id: str
    width: int
    height: int
    cam: Intrinsics
    R: np.ndarray
    t: np.ndarray
    C: np.ndarray
    path: Path | None = None
    scale: float = 1.0
    """Working pixels per original pixel."""
    origin: np.ndarray = field(default_factory=lambda: np.zeros(2))
    dist: np.ndarray | None = None
    lab: np.ndarray | None = None


def _load_rgb(path: Path, width: int, height: int) -> np.ndarray:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(Path(path).read_bytes())) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.size != (width, height):
            im = im.resize((width, height), Image.BILINEAR)
        return np.asarray(im)


def _views(project: Project) -> list[View]:
    out = []
    for im in project.active_images():
        if im.R is None or im.t is None:
            continue
        R, t = np.asarray(im.R, float), np.asarray(im.t, float)
        out.append(View(im.id, im.width, im.height, intrinsics_for(project, im), R, t, -R.T @ t,
                        project.resolve_path(im)))
    return out


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab from sRGB in 0..1, float32."""
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ (M / np.array([[0.9505], [1.0], [1.089]])).T
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1).astype(np.float32)


def _prepare(view: View, lo: np.ndarray, hi: np.ndarray, scale: float) -> None:
    """Build the fields over ``lo..hi`` (original pixels) at ``scale``."""
    from PIL import Image

    x0, y0 = (int(v) for v in np.clip(np.floor(lo), 0, [view.width - 2, view.height - 2]))
    x1, y1 = (int(v) for v in np.clip(np.ceil(hi), [x0 + 2, y0 + 2], [view.width, view.height]))
    # read here and dropped here: forty 24-megapixel photos are 3 GB decoded,
    # and the second look at each costs one more read
    crop = _load_rgb(view.path, view.width, view.height)[y0:y1, x0:x1].copy()
    scale = min(scale, 1.0)
    if scale < 1.0:
        size = (max(8, round((x1 - x0) * scale)), max(8, round((y1 - y0) * scale)))
        crop = np.asarray(Image.fromarray(crop).resize(size, Image.BOX))
    h, w = crop.shape[:2]
    # the resize rounds to whole pixels, so one number per photo is a hair off
    # in one axis; over a body-sized crop that is far under a working pixel
    # Marks and projections are measured from a pixel's corner and array indices
    # from its centre, hence the half -- which is several original pixels once
    # the photo has been shrunk.
    view.scale, view.origin = scale, np.array([x0, y0]) + 0.5 / scale

    img = crop.astype(np.float32)
    sharp = 1.6 if scale >= 1.0 else 1.0
    edge = np.zeros((h, w), bool)
    best = np.zeros((h, w), np.float32)
    theta = np.zeros((h, w), np.float32)
    rows, cols = np.indices((h, w), dtype=np.float32)
    for ch in range(3):
        g = ndimage.gaussian_filter(img[..., ch], sharp)
        gx, gy = ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0)
        mag = np.hypot(gx, gy)
        n = np.maximum(mag, 1e-6)
        ux, uy = gx / n, gy / n
        fwd = ndimage.map_coordinates(mag, [rows + uy, cols + ux], order=1, mode="nearest")
        back = ndimage.map_coordinates(mag, [rows - uy, cols - ux], order=1, mode="nearest")
        ridge = (mag >= fwd) & (mag >= back) & (mag > 18.0)
        # hysteresis: a faint stretch counts only if it continues a strong one
        lab, k = ndimage.label(ridge, np.ones((3, 3)))
        strong = np.zeros(k + 1, bool)
        strong[lab[ridge & (mag > 45.0)]] = True
        strong[0] = False
        edge |= strong[lab]
        take = mag > best
        theta[take] = np.arctan2(gy, gx)[take]
        best = np.maximum(best, mag)
    b = np.floor(np.mod(theta + np.pi / 2, np.pi) / np.pi * BINS).astype(int) % BINS
    dist = np.empty((BINS, h, w), np.float32)
    for q in range(BINS):
        d = (b - q) % BINS
        on = edge & ((d <= 1) | (d == BINS - 1))  # a bin and its neighbours
        dist[q] = (np.minimum(ndimage.distance_transform_edt(~on), TRUNCATE)
                   if on.any() else TRUNCATE)
    view.dist = dist
    soft = np.stack([ndimage.gaussian_filter(img[..., c], 1.0) for c in range(3)], -1)
    view.lab = _lab(soft / 255.0)


def _prepare_all(views: list[View], boxes: list[tuple], scales: list[float]) -> None:
    jobs = list(zip(views, boxes, scales))
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda j: _prepare(j[0], *j[1], j[2]), jobs))
    except RuntimeError:  # the browser build cannot start threads
        for v, box, s in jobs:
            _prepare(v, *box, s)


# --------------------------------------------------------------------------
# scoring and refining many poses at once
# --------------------------------------------------------------------------
#
# A pose batch is (R, t, s): (H,3,3), (H,3), (H,). ``t`` is where the *centre*
# of the body sits and ``s`` is scene units per model unit.


def _project(view: View, X: np.ndarray, jac: bool = False):
    """World points ``(H, n, 3)`` to working pixels, with d(uv)/dX if asked."""
    Q = X @ view.R.T + view.t
    z = np.where(Q[..., 2] > 1e-9, Q[..., 2], 1e-9)
    x, y = Q[..., 0] / z, Q[..., 1] / z
    r2, k1, f = x * x + y * y, view.cam.k1, view.cam.f * view.scale
    g = 1 + k1 * r2
    uv = np.stack([(view.cam.f * x * g + view.cam.cx - view.origin[0]) * view.scale,
                   (view.cam.f * y * g + view.cam.cy - view.origin[1]) * view.scale], -1)
    if not jac:
        return uv, Q[..., 2]
    xx, xy, yy = g + 2 * k1 * x * x, 2 * k1 * x * y, g + 2 * k1 * y * y
    # d(distorted)/d(x,y) times d(x,y)/dQ
    J = np.empty(x.shape + (2, 3))
    J[..., 0, 0], J[..., 0, 1], J[..., 0, 2] = xx / z, xy / z, -(xx * x + xy * y) / z
    J[..., 1, 0], J[..., 1, 1], J[..., 1, 2] = xy / z, yy / z, -(xy * x + yy * y) / z
    return uv, Q[..., 2], f * (J @ view.R)


def _lookup(view: View, uv: np.ndarray, along: np.ndarray, grad: bool = False):
    """Distance to the nearest image edge running the same way as ``along``."""
    b = np.floor(np.mod(np.arctan2(along[..., 1], along[..., 0]), np.pi) / np.pi * BINS)
    b = b.astype(int) % BINS
    _, h, w = view.dist.shape
    x = np.clip(uv[..., 0], 0, w - 1.001)
    y = np.clip(uv[..., 1], 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    a, e = x - i, y - j
    d00, d10 = view.dist[b, j, i], view.dist[b, j, i + 1]
    d01, d11 = view.dist[b, j + 1, i], view.dist[b, j + 1, i + 1]
    d = d00 * (1 - a) * (1 - e) + d10 * a * (1 - e) + d01 * (1 - a) * e + d11 * a * e
    if not grad:
        return d
    return d, np.stack([(d10 - d00) * (1 - e) + (d11 - d01) * e,
                        (d01 - d00) * (1 - a) + (d11 - d10) * a], -1)


def _in_frame(view: View, uv: np.ndarray, z: np.ndarray, margin: float = 3.0) -> np.ndarray:
    _, h, w = view.dist.shape
    return ((z > 0) & (uv[..., 0] > margin) & (uv[..., 0] < w - 1 - margin)
            & (uv[..., 1] > margin) & (uv[..., 1] < h - 1 - margin))


def _samples(body: Body, view: View, R, t, s):
    X = s[:, None, None] * (body.P @ R.transpose(0, 2, 1)) + t[:, None]
    N = np.einsum("hij,nkj->hnki", R, body.N)
    facing = (np.einsum("hnki,hni->hnk", N, view.C - X) > 0).any(-1)
    uv, z = _project(view, X)
    # a tenth of a sample spacing further along the edge: only its direction
    # on the photo is wanted
    tip, _ = _project(view, X + (s[:, None, None] * body.length / 400)
                      * (body.T @ R.transpose(0, 2, 1)))
    return X, uv, tip - uv, facing & _in_frame(view, uv, z)


def _edge_score(body: Body, views: list[View], R, t, s, soft: float = SOFT) -> np.ndarray:
    """Robust RMS edge distance for every pose in the batch, in working pixels."""
    top, n = np.zeros(len(R)), np.zeros(len(R))
    for v in views:
        _, uv, along, ok = _samples(body, v, R, t, s)
        ok &= (ok.mean(1) > 0.2)[:, None]
        d2 = _lookup(v, uv, along) ** 2
        top += (ok * d2 / (1 + d2 / soft ** 2)).sum(1)
        n += ok.sum(1)
    return np.where(n > 0, np.sqrt(top / np.maximum(n, 1)), soft)


def _patch_score(body: Body, views: list[View], R, t, s) -> tuple[np.ndarray, np.ndarray]:
    """Do the CAD's patches sit on patches of a different colour? 0..1 each.

    One linear colour rule is fitted per pose across all views together -- the
    multiple correlation of "this point is inside a patch" with the photo's Lab
    values, each view standardised on its own. Sharing the rule is what makes it
    evidence: a patch that lands on a sticker in one photo and a shadow in the
    next has no rule that explains both, and a real window has the same one
    everywhere. Returns the score and how many views it rests on.
    """
    H = len(R)
    Sxx, Sxy = np.zeros((H, 3, 3)), np.zeros((H, 3))
    Sww, n = np.zeros(H), np.zeros(H)
    for pts, lab, normal in zip(body.face_pts, body.face_lab, body.face_n):
        X = s[:, None, None] * (pts @ R.transpose(0, 2, 1)) + t[:, None]
        nw = R @ normal
        w = lab - lab.mean()
        for v in views:
            ray = v.C - X.mean(1)
            cos = (nw * ray).sum(1) / np.maximum(np.linalg.norm(ray, axis=1), 1e-12)
            uv, z = _project(v, X)
            use = (cos > 0.35) & (_in_frame(v, uv, z, 1.0).mean(1) > 0.95)
            if not use.any():
                continue
            h, wd = v.lab.shape[:2]
            q = np.round(uv[use]).astype(int)
            c = v.lab[np.clip(q[..., 1], 0, h - 1), np.clip(q[..., 0], 0, wd - 1)].astype(float)
            c -= c.mean(1, keepdims=True)
            # the floor keeps sensor noise on a plain face from being stretched
            # into a signal
            c /= np.sqrt((c ** 2).mean(1, keepdims=True) + 2.0 ** 2)
            k = len(w)
            Sxx[use] += c.transpose(0, 2, 1) @ c / k
            Sxy[use] += np.einsum("hni,n->hi", c, w) / k
            Sww[use] += (w ** 2).mean()
            n[use] += 1
    a = np.linalg.solve(Sxx + 1e-2 * np.maximum(n, 1)[:, None, None] * np.eye(3), Sxy[..., None])
    r2 = (Sxy * a[..., 0]).sum(1) / np.maximum(Sww, 1e-12)
    return np.where(n >= MIN_VIEWS, np.sqrt(np.clip(r2, 0, 1)), 0.0), n


def _total(body, views, R, t, s, floor: float | None = None) -> np.ndarray:
    """Edge score less what the patches earn; lower is better.

    With a ``floor``, the best edge score anything has managed here, a pose is
    charged double for edges clearly worse than that. The right pose and its
    lookalikes share an outline, so the patches are for choosing *between* poses
    whose edges fit and not for buying one whose edges do not -- which is what a
    sticker does, when the real patch is round the back.
    """
    e = _edge_score(body, views, R, t, s)
    if floor is not None:
        e = e + 2 * np.maximum(0, e - floor - 0.3)
    return e - PATCH_WEIGHT * _patch_score(body, views, R, t, s)[0] if body.face_pts else e


def _refine(body: Body, views: list[View], R, t, s, softs, free_scale: bool, rounds: int = 2):
    """Levenberg-Marquardt on every pose in the batch at once.

    Which samples are visible is fixed within a round and re-read between them,
    so a step cannot lower the cost by turning edges away from the camera.
    """
    R, t, s = R.copy(), t.copy(), s.copy()
    H = len(R)
    size = s * body.length  # makes the translation step unitless

    def system(R, t, s, masks, soft, jac):
        cost = np.zeros(H)
        A, g = np.zeros((H, 7, 7)), np.zeros((H, 7))
        for v, ok in zip(views, masks):
            if not ok.any():
                continue
            arm = s[:, None, None] * (body.P @ R.transpose(0, 2, 1))
            X = arm + t[:, None]
            tip, _ = _project(v, X + (s[:, None, None] * body.length / 400)
                              * (body.T @ R.transpose(0, 2, 1)))
            if not jac:
                uv, _ = _project(v, X)
                d2 = _lookup(v, uv, tip - uv) ** 2
                cost += (ok * d2 / (1 + d2 / soft ** 2)).sum(1)
                continue
            uv, _, J = _project(v, X, jac=True)
            d, gd = _lookup(v, uv, tip - uv, grad=True)
            u = 1 + (d / soft) ** 2
            r = d / np.sqrt(u)
            cost += (ok * r * r).sum(1)
            gx = np.einsum("hni,hnij->hnj", gd, J) * (ok / u ** 1.5)[..., None]
            D = np.concatenate([np.cross(arm, gx), gx * size[:, None, None],
                                (gx * arm).sum(-1, keepdims=True)], -1)
            A += D.transpose(0, 2, 1) @ D
            g += np.einsum("hni,hn->hi", D, r)
        return (cost, A, g) if jac else cost

    for soft in softs:
        for _ in range(rounds):
            masks = []
            for v in views:
                ok = _samples(body, v, R, t, s)[3]
                masks.append(ok & (ok.mean(1) > 0.2)[:, None])
            lam = np.full(H, 1e-2)
            cost, A, g = system(R, t, s, masks, soft, True)
            for _ in range(8):
                if not free_scale:
                    A[:, 6, :] = A[:, :, 6] = 0
                    g[:, 6] = 0
                diag = np.einsum("hii->hi", A)
                damp = lam[:, None] * np.maximum(diag, 1e-3) + 1e-6
                step = -np.linalg.solve(A + damp[:, :, None] * np.eye(7), g[..., None])[..., 0]
                # no step longer than a correction should be
                big = np.max(np.abs(step) / np.array([0.25] * 3 + [0.1] * 3 + [0.08]), axis=1)
                step /= np.maximum(big, 1.0)[:, None]
                R1 = np.stack([so3_exp(w) for w in step[:, :3]]) @ R
                t1, s1 = t + step[:, 3:6] * size[:, None], s * np.exp(step[:, 6])
                better = system(R1, t1, s1, masks, soft, False) < cost
                R[better], t[better], s[better] = R1[better], t1[better], s1[better]
                lam = np.where(better, lam * 0.3, lam * 6)
                if not better.any() or np.abs(step[better]).max() < 2e-5:
                    break
                cost, A, g = system(R, t, s, masks, soft, True)
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt, t, s


# --------------------------------------------------------------------------
# the search
# --------------------------------------------------------------------------


def _ray(view: View, px) -> np.ndarray:
    """Direction in the world, with camera depth 1, through an original pixel."""
    x0, y0 = (px[0] - view.cam.cx) / view.cam.f, (px[1] - view.cam.cy) / view.cam.f
    x, y = x0, y0
    for _ in range(10):
        g = 1 + view.cam.k1 * (x * x + y * y)
        x, y = x0 / g, y0 / g
    return view.R.T @ np.array([x, y, 1.0])


def _corners(body: Body, R, t, s) -> np.ndarray:
    c = np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1]), -1).reshape(-1, 3) / 2 * body.dims
    return s[:, None, None] * ((c @ body.axes) @ R.transpose(0, 2, 1)) + t[:, None]


def _full_px(view: View, X: np.ndarray):
    """Original pixels, whatever region the view is currently prepared for."""
    keep = view.scale, view.origin
    view.scale, view.origin = 1.0, np.zeros(2)
    try:
        return _project(view, X)
    finally:
        view.scale, view.origin = keep


def _off_clicks(body: Body, view: View, clicks, R, t, s) -> np.ndarray:
    """What a pose owes for not ending where the person clicked, in the same
    units as the edge score.

    Nothing inside ``CLICK_SLACK`` of the clicked length, because clicks are
    rough; then steeply more. Without it a pose can turn nearly end-on, lay its
    few remaining edges along something straight, and win on an outline that
    covers half of what was pointed at.
    """
    ends = t[:, None] + s[:, None, None] * (
        (np.array([[-0.5], [0.5]]) * body.length * body.axes[0]) @ R.transpose(0, 2, 1))
    uv, _ = _full_px(view, ends)
    c = np.asarray(clicks, float)
    L = np.linalg.norm(c[1] - c[0])
    d = [np.linalg.norm(uv - q, axis=-1).max(1) for q in (c, c[::-1])]
    return CLICK_COST * np.maximum(0, np.minimum(*d) / L - CLICK_SLACK)


def _regions(body: Body, views: list[View], R, t, s, target: float, pad: float):
    """Where to look in each photo, for a set of poses: views, boxes, scales.

    A view is used only if most of the poses in it land inside the frame.
    """
    X = _corners(body, R, t, s)
    out = [], [], []
    for v in views:
        uv, z = _full_px(v, X)
        inside = ((z > 0) & (uv[..., 0] > 0) & (uv[..., 0] < v.width)
                  & (uv[..., 1] > 0) & (uv[..., 1] < v.height)).mean(1)
        good = inside >= 0.75
        if good.mean() < 0.5:
            continue
        uv = uv[good]
        long = float(np.median(np.linalg.norm(np.ptp(uv, axis=1), axis=1)))
        if long < 40:  # a speck: too few pixels to say anything
            continue
        out[0].append(v)
        out[1].append((uv.min((0, 1)) - pad * long, uv.max((0, 1)) + pad * long))
        out[2].append(min(1.0, target / long))
    return out


def _spread(views: list[View], at: np.ndarray, n: int, first: str) -> list[View]:
    """``n`` views seeing ``at`` from directions as different as possible."""
    if len(views) <= n:
        return list(views)
    D = np.array([(v.C - at) / np.linalg.norm(v.C - at) for v in views])
    pick = [next((i for i, v in enumerate(views) if v.id == first), 0)]
    far = np.linalg.norm(D - D[pick[0]], axis=1)
    while len(pick) < n:
        pick.append(int(np.argmax(far)))
        far = np.minimum(far, np.linalg.norm(D - D[pick[-1]], axis=1))
        far[pick] = -1
    return [views[i] for i in sorted(pick)]


def _turn(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    tr = np.einsum("...ij,...ij->...", Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def _hypotheses(body: Body, view: View, clicks, near: list[float], scale: float | None):
    """Every pose the two clicks allow. With the scale known the depth follows
    from the body's own length; without it the tie points have to supply it."""
    d0, d1 = _ray(view, clicks[0]), _ray(view, clicks[1])
    out_R, out_t, out_s = [], [], []
    for tilt in np.radians([-66, -56, -46, -36, -26, -16, -6, 0, 6, 16, 26, 36, 46, 56, 66]):
        # unit depth at the middle, the ends nearer and further by the tilt
        half = math.tan(tilt) * np.linalg.norm(d1 - d0) / 2
        if abs(half) > 0.6:
            continue
        span = np.linalg.norm(d1 * (1 + half) - d0 * (1 - half))
        if scale is None:
            depths = [z * k for z in near for k in (0.88, 0.94, 1.0, 1.06, 1.12)]
        else:
            depths = [scale * body.length / span * k for k in (0.95, 1.0, 1.05)]
        for z in depths:
            P0, P1 = view.C + d0 * z * (1 - half), view.C + d1 * z * (1 + half)
            u = (P1 - P0) / np.linalg.norm(P1 - P0)
            mid = (P0 + P1) / 2
            w = np.cross(u, view.C - mid)
            w /= np.linalg.norm(w)
            n0 = np.cross(w, u)
            for end in (1.0, -1.0):
                for roll in np.radians(np.arange(0, 360, 15)):
                    n = math.cos(roll) * n0 + math.sin(roll) * w
                    x = end * u
                    out_R.append(np.stack([x, np.cross(n, x), n], 1) @ body.axes)
                    out_t.append(mid)
                    out_s.append(scale if scale is not None
                                 else np.linalg.norm(P1 - P0) / body.length)
    return np.array(out_R).reshape(-1, 3, 3), np.array(out_t).reshape(-1, 3), np.array(out_s)


def _tie_depths(project: Project, view: View, clicks) -> tuple[list[float], int]:
    """How far away the tie points along the clicked line are, nearest first.

    Several answers, not one: a body is thin and points on the wall behind it
    crowd its outline, often outnumbering its own. Each distinct distance with
    two points at it is offered and the search decides.
    """
    X = np.array([p.xyz for p in project.points if p.xyz is not None], float).reshape(-1, 3)
    if not len(X):
        return [], 0
    uv, z = _full_px(view, X[None])
    a, b = np.asarray(clicks[0], float), np.asarray(clicks[1], float)
    L = np.linalg.norm(b - a)
    ax = (b - a) / L
    rel = uv[0] - a
    along, off = rel @ ax, np.abs(rel @ np.array([-ax[1], ax[0]]))
    near = (z[0] > 0) & (along > -0.05 * L) & (along < 1.05 * L) & (off < 0.1 * L)
    left, out = np.sort(z[0][near]), []
    while len(left) and len(out) < 4:
        group = left[left <= left[0] * 1.2]
        if len(group) >= 2:
            out.append(float(np.median(group)))
        left = left[len(group):]
    return out, int(near.sum())


def scene_scale(project: Project) -> str:
    """What gives this scene its units, or ``""`` if nothing does."""
    from .solve import constraints_imply_scale

    if project.in_part_space():
        return "the drawing's nominals"
    if constraints_imply_scale(project.all_constraints()):
        return "stated distances"
    for inst in project.placed_object_instances():
        if inst.R is None:
            continue
        if inst.fit:
            return f"{inst.label or inst.id}, placed earlier"
        if not inst.manual and project.anchors_are_evidence(inst):
            return f"the anchors on {inst.label or inst.id}"
    return ""


@dataclass
class Placement:
    """A fitted pose and what can honestly be said about it.

    ``R``, ``t`` are in the scene *as it stands*, for a model drawn at ``scale``
    scene units per model unit. When ``resize`` is not 1 the scene has no units
    of its own and is to be multiplied by it, which :func:`keep_placement` does.
    """

    verdict: str
    """``good``, ``weak`` or ``failed``."""
    reasons: list[str]
    template: str
    image: str
    clicks: list
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    scale: float = 0.0
    resize: float = 1.0
    scale_source: str = ""
    views: list[str] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)
    others: list[dict] = field(default_factory=list)
    """The lookalike orientations, best first, for when the choice was wrong."""
    camera: list = field(default_factory=list)
    """The clicked photo's pose, so a fit to since-moved cameras is refused."""

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["R"] = None if self.R is None else np.asarray(self.R).tolist()
        d["t"] = None if self.t is None else np.asarray(self.t).tolist()
        d["clicks"] = [[float(v) for v in c] for c in self.clicks]
        return d


def place_body(
    project: Project,
    template: ObjectTemplate,
    mesh: Mesh,
    image_id: str,
    clicks,
) -> Placement:
    """Fit ``template`` to every photo that can see it, from two clicks in one.

    Reads the project and changes nothing. ``clicks`` are the two ends of the
    body's long side, in original pixels of ``image_id``, in either order.
    """
    image = project.image(image_id)
    if image is None:
        raise KeyError(f"unknown image {image_id!r}")
    if image.R is None or image.t is None:
        raise ValueError("this photo has no solved camera -- solve first, then place the model")
    clicks = [np.asarray(c, float).reshape(2) for c in clicks]
    if len(clicks) != 2 or np.linalg.norm(clicks[1] - clicks[0]) < 30:
        raise ValueError("click the two ends of the body: those are too close together to fit")
    out = Placement("failed", [], template.id, image_id, clicks,
                    camera=np.c_[image.R, image.t].tolist())
    body = body_from_mesh(mesh, template.crease_angle)
    views = _views(project)
    home = next((v for v in views if v.id == image_id), None)
    if home is None:
        raise ValueError("this photo is left out of the solve, so nothing can be placed from it")

    out.scale_source = scene_scale(project)
    known = float(template.unit_scale) if out.scale_source else None
    depths, n_ties = _tie_depths(project, home, clicks)
    if not depths and known is None:
        out.reasons.append(
            f"only {n_ties} tie point(s) lie on the body here and this scene has no scale yet, so "
            "there is nothing to say how far away it is. Place a body with more tie points on it "
            "first, or state one distance")
        return out
    R, t, s = _hypotheses(body, home, clicks, depths, known)
    if not len(R):
        out.reasons.append("no pose of this model spans those two clicks")
        return out

    # ---- coarse: every hypothesis, in views spread around the body
    seen, boxes, scales = _regions(body, views, R, t, s, COARSE_PX, 0.15)
    if home not in seen or len(seen) < MIN_VIEWS:
        out.reasons.append(
            f"only {len(seen)} photo(s) show the whole body; it takes {MIN_VIEWS} to fit one")
        return out
    pick = _spread(seen, np.median(t, 0), SEARCH_VIEWS, image_id)
    index = [seen.index(v) for v in pick]
    _prepare_all(pick, [boxes[i] for i in index], [scales[i] for i in index])
    total = np.concatenate([
        _total(body, pick, R[i:i + 256], t[i:i + 256], s[i:i + 256]) for i in range(0, len(R), 256)])

    def owed(R, t, s):
        return _off_clicks(body, home, clicks, R, t, s)

    top = np.argsort(total)[:96]
    free = known is None
    R, t, s = _refine(body, pick, R[top], t[top], s[top], (25, 12, 6), free)
    total = _total(body, pick, R, t, s) + owed(R, t, s)
    order = np.argsort(total)
    R, t, s = R[order], t[order], s[order]

    # ---- keep one of each distinct pose
    keep: list[int] = []
    for i in range(len(R)):
        if all(_turn(R[i], R[j]) > 12 or np.linalg.norm(t[i] - t[j]) > 0.15 * s[j] * body.length
               for j in keep):
            keep.append(i)
        if len(keep) == 6:
            break
    R, t, s = R[keep], t[keep], s[keep]

    # ---- fine: all the views, close up
    views, boxes, scales = _regions(body, views, R[:1], t[:1], s[:1], FINE_PX, 0.35)
    if len(views) < MIN_VIEWS:
        out.reasons.append(f"only {len(views)} photo(s) show the whole body")
        return out
    pick = _spread(views, t[0], MAX_VIEWS, image_id)
    index = [views.index(v) for v in pick]
    views = pick
    _prepare_all(views, [boxes[i] for i in index], [scales[i] for i in index])
    R, t, s = _refine(body, views, R, t, s, (15, 6, 4), free)
    floor = float((_edge_score(body, views, R, t, s) + owed(R, t, s)).min())
    total = _total(body, views, R, t, s, floor) + owed(R, t, s)
    # Then the winner's own lookalikes: turned over, end for end, and slid along
    # its length. A long box has all of those as resting places -- sliding keeps
    # its two longest edges on real ones -- and a search can find the right line
    # the wrong way round, or a tenth of a length along, without ever having
    # tried the right pose there. If one of them wins it is asked the same
    # again, since it may have moved.
    turns = [so3_exp(body.axes[0] * k * math.pi / 2) for k in range(4)]
    turns = np.array(turns + [q @ so3_exp(body.axes[2] * math.pi) for q in turns])
    slides = np.array([0.0, -0.06, 0.06, -0.12, 0.12, -0.2, 0.2])
    for _ in range(4):
        b = int(np.argmin(total))
        was = total[b]
        R1 = np.repeat(R[b] @ turns, len(slides), 0)[1:]
        t1 = t[b] + np.tile(slides, 8)[1:, None] * s[b] * body.length * (R[b] @ body.axes[0])
        s1 = np.repeat(s[b], len(R1))
        near = np.argsort(_total(body, views, R1, t1, s1) + owed(R1, t1, s1))[:24]
        more = _refine(body, views, R1[near], t1[near], s1[near], (12, 5), free, rounds=1)
        low = float((_edge_score(body, views, *more) + owed(*more)).min())
        if low < floor:
            floor = low
            total = _total(body, views, R, t, s, floor) + owed(R, t, s)
            b = int(np.argmin(total))
        score = _total(body, views, *more, floor) + owed(*more)
        # every orientation is kept, best slide of each, to compare against
        for i in np.argsort(score):
            if all(_turn(more[0][i], q) > 12 for q in R[len(R) - 8:]) or score[i] < total.min():
                R, t, s = (np.concatenate([x, y[i:i + 1]]) for x, y in zip((R, t, s), more))
                total = np.append(total, score[i])
        if _turn(R[int(np.argmin(total))], R[b]) < 1 and total.min() > was - 0.05:
            break
    best = int(np.argmin(total))
    rest = [i for i in np.argsort(total) if _turn(R[i], R[best]) > 35]
    others: list[int] = []
    for i in rest:
        if all(_turn(R[i], R[j]) > 35 for j in others):
            others.append(int(i))
    R0, t0, s0 = _refine(body, views, R[best:best + 1], t[best:best + 1], s[best:best + 1], (4, 3), free)

    _judge(out, body, views, R0, t0, s0, total, best, others, free)
    unit = float(template.unit_scale)

    def pose(R, t, s) -> dict:
        # from "where the block's centre is" to "where the model's origin is"
        return {"R": R.tolist(), "t": (t - s * R @ body.centre).tolist()}

    first = pose(R0[0], t0[0], s0[0])
    out.R, out.t = np.array(first["R"]), np.array(first["t"])
    out.scale, out.resize = float(s0[0]), (unit / float(s0[0]) if free else 1.0)
    out.others = [{**pose(R[i], t[i], s0[0]), "worse_by": float(total[i] - total[best])}
                  for i in others[:7]]
    out.views = [v.id for v in views]
    out.stats["ties"] = n_ties
    return out


def _length_wanted(body: Body, views: list[View], R, t, s) -> tuple[float, float]:
    """The same body made longer or shorter: which length do the photos prefer?

    ``(factor, gain)``, the gain in working pixels of edge score. Sizes of one
    product are usually the same section cut to different lengths, and the wrong
    one slides along the body until most of its edges sit on real ones -- every
    other check here passes it. This is the one that does not. Only the long
    axis is stretched, so it is not the same question as the overall size, which
    moving nearer the camera can always answer. It has to be asked twice, though:
    the first body in a scene sets the scale, so a model 15% too long makes the
    scene 15% too big and fits end to end, and only its proportions are wrong.
    """
    ax = body.axes[0]
    score = {}
    for k in LENGTHS:
        P = body.P + np.outer(body.P @ ax, ax) * (k - 1)
        longer = Body(body.centre, body.axes, body.dims, P, body.T, body.N)
        # one end may already be right, so start with either end held too
        slide = np.array([0.0, 0.5, -0.5]) * (k - 1) * body.length * s[0]
        start = t + slide[:, None] * (R[0] @ ax)
        got = _refine(longer, views, np.repeat(R, 3, 0), start, np.repeat(s, 3), (10, 5), False)
        score[k] = float(_edge_score(longer, views, *got, soft=4.0).min())
        # the other way to be the wrong length: the scale made up for it, the
        # ends are where they should be, and it is the thickness that is off
        got = _refine(longer, views, R, t, s / k, (10, 5), True)
        score[k] = min(score[k], float(_edge_score(longer, views, *got, soft=4.0)[0]))
    k = min(score, key=score.get)
    return k, score[1.0] - score[k]


def _judge(out: Placement, body: Body, views: list[View], R, t, s, total, best, others,
           free: bool) -> None:
    """Fill in the verdict. Everything here is in world metres or degrees, and
    nothing here uses the edge score as evidence of itself."""
    L = body.length
    d, n = [], 0
    for v in views:
        _, uv, along, ok = _samples(body, v, R, t, s)
        if ok[0].mean() > 0.2:
            d.append(_lookup(v, uv, along)[0][ok[0]] / v.scale)
            n += 1
    d = np.concatenate(d) if d else np.array([TRUNCATE])
    patch, patch_views = _patch_score(body, views, R, t, s)
    st = out.stats
    st.update(views=n, edge_px=float(_edge_score(body, views, R, t, s)[0]), median_px=float(np.median(d)), within_3px=float((d < 3).mean()),
              patch=float(patch[0]), patch_views=int(patch_views[0]),
              margin=float(total[others[0]] - total[best]) if others else 9.0)
    why = out.reasons

    D = np.array([(v.C - t[0]) / np.linalg.norm(v.C - t[0]) for v in views])
    st["spread_deg"] = float(np.degrees(np.arccos(np.clip((D @ D.T).min(), -1, 1))))
    if st["spread_deg"] < WEAK_SPREAD_DEG:
        why.append(f"every photo sees it from nearly the same direction "
                   f"({st['spread_deg']:.1f} deg apart at most), so its distance is a guess")

    # two independent answers, from alternate photos, started away from this one
    halves = views[::2], views[1::2]
    if min(map(len, halves)) >= MIN_VIEWS:
        rng = np.random.default_rng(3)
        got = []
        for h in halves:
            w, k = rng.normal(size=3), rng.normal(size=3)
            w *= math.radians(3) / np.linalg.norm(w)
            k *= 0.04 * L * s[0] / np.linalg.norm(k)
            got.append(_refine(body, h, so3_exp(w)[None] @ R, t + k, s, (15, 6, 4, 3), False))
        shift = float(np.linalg.norm(got[0][1][0] - got[1][1][0]) / (s[0] * L))
        turn = float(_turn(got[0][0][0], got[1][0][0]))
        st.update(repeat=shift, repeat_deg=turn)
        if shift > WEAK_SHIFT or turn > WEAK_TURN_DEG:
            why.append(f"two fits from alternate photos disagree by {shift * 100:.0f}% of the "
                       f"body's length and {turn:.0f} deg")
    else:
        why.append(f"only {n} photos show it, too few to check the fit against itself")

    # a wrong model, or a wrong scale, shows as a fit that wants a different size
    if not free:
        s1 = _refine(body, views, R, t, s, (6, 4), True)[2]
        st["wants_size"] = float(s1[0] / s[0])
        if abs(math.log(st["wants_size"])) > math.log(1 + WEAK_SIZE):
            why.append(f"the photos want it {abs(st['wants_size'] - 1) * 100:.0f}% "
                       f"{'larger' if st['wants_size'] > 1 else 'smaller'} than this model is, so "
                       "this may be the wrong model")
    st["wants_length"], st["length_gain"] = _length_wanted(body, views, R, t, s)
    if abs(st["wants_length"] - 1) > 0.06 and st["length_gain"] > WEAK_LENGTH_GAIN:
        why.append(f"the one in the photos looks about {abs(st['wants_length'] - 1) * 100:.0f}% "
                   f"{'longer' if st['wants_length'] > 1 else 'shorter'} than this model, so this "
                   "may be the wrong model")
    home = next(v for v in views if v.id == out.image)
    ends = t + s * (np.array([[-0.5], [0.5]]) * L * body.axes[0] @ R[0].T)
    uv = _full_px(home, ends[None])[0][0]
    st["of_click"] = float(np.linalg.norm(uv[1] - uv[0])
                           / np.linalg.norm(out.clicks[1] - out.clicks[0]))
    missed = abs(st["of_click"] - 1)
    if missed > WEAK_CLICK and missed * np.linalg.norm(out.clicks[1] - out.clicks[0]) > WEAK_CLICK_PX:
        why.append(f"it spans {st['of_click'] * 100:.0f}% of the distance between your clicks, so "
                   "either the clicks missed the ends or this is the wrong model")
    if st["margin"] < WEAK_MARGIN:
        why.append("another way round fits almost as well, so check which end and which face")
    if st["median_px"] > WEAK_MEDIAN_PX:
        why.append(f"its edges sit {st['median_px']:.1f} px from the nearest edge in the photos")
    out.verdict = "weak" if why else "good"


# --------------------------------------------------------------------------
# keeping one
# --------------------------------------------------------------------------


def keep_placement(project: Project, placement: dict, label: str = "",
                   instance: str | None = None) -> ObjectInstance:
    """Put a :class:`Placement` (as a dict) into the project.

    In a scene with no units this also resizes the scene to the model: cameras,
    tie points and every body already in it.
    """
    tid = placement["template"]
    if tid not in project.templates:
        raise KeyError(f"unknown template {tid!r}")
    if placement.get("R") is None:
        raise ValueError("there is no pose here to keep")
    im = project.image(placement["image"])
    if im is None or im.R is None or not np.allclose(
            np.c_[im.R, im.t], np.array(placement["camera"]), atol=1e-6):
        raise ValueError("the cameras have moved since this was fitted -- place it again")
    k = float(placement.get("resize") or 1.0)
    resized = abs(k - 1) > 1e-12
    if resized:
        if scene_scale(project):
            raise ValueError("this scene has been given a scale since this was fitted -- "
                             "place it again")
        rescale_scene(project, k)
    inst = next((o for o in project.instances if o.id == instance), None) if instance else None
    if inst is None or inst.template != tid:
        taken = {o.id for o in project.instances}
        inst = ObjectInstance(id=next(f"obj{i}" for i in range(1, 10 ** 6)
                                      if f"obj{i}" not in taken), template=tid)
        same = sum(o.template == tid for o in project.instances)
        inst.label = label or f"{project.templates[tid].name or tid} {same + 1}"
        project.instances.append(inst)
    inst.R, inst.t = np.array(placement["R"], float), k * np.array(placement["t"], float)
    inst.manual, inst.locked = True, False
    inst.pose_in_part_space = project.in_part_space()
    inst.fit = {
        "verdict": placement["verdict"], "reasons": list(placement["reasons"]),
        "image": placement["image"], "clicks": placement["clicks"],
        "stats": dict(placement["stats"]), "set_scale": resized,
        "views": list(placement.get("views") or []),
        "others": [{"R": o["R"], "t": (k * np.array(o["t"])).tolist(), "worse_by": o["worse_by"]}
                   for o in placement["others"]],
    }
    return inst


def rescale_scene(project: Project, k: float) -> None:
    """Multiply every length in a scene that has no units of its own."""
    for im in project.images:
        if im.t is not None:
            im.t = k * np.asarray(im.t, float)
        if getattr(im, "t_unrefined", None) is not None:
            im.t_unrefined = k * np.asarray(im.t_unrefined, float)
    for p in project.points:
        if p.xyz is not None:
            p.xyz = (k * np.asarray(p.xyz, float)).tolist() if isinstance(p.xyz, list) \
                else k * np.asarray(p.xyz, float)
    for inst in project.placed_object_instances():
        if inst.t is not None:
            inst.t = k * np.asarray(inst.t, float)


# --------------------------------------------------------------------------
# surviving a re-solve
# --------------------------------------------------------------------------


def snapshot(project: Project) -> dict | None:
    """What a solve needs to put edge-placed bodies back where the photos had
    them. None when there are none, which is every project until one is made."""
    placed = [o for o in project.placed_object_instances()
              if o.manual and o.R is not None and o.t is not None]
    if not any(o.fit for o in placed):
        return None
    return {"bodies": {o.id: (np.array(o.R, float), np.array(o.t, float)) for o in placed},
            "views": {o.id: list(o.fit.get("views") or []) for o in placed},
            "cams": {im.id: (np.array(im.R, float), np.array(im.t, float))
                     for im in project.images if im.R is not None and im.t is not None}}


def carry(project: Project, before: dict, scale_is_metric: bool) -> tuple[float, int] | None:
    """After a solve, bring the bodies in ``before`` to the cameras' new places.

    A re-solve re-chooses everything the photos leave open -- the origin, and
    with no stated distance the scale too -- and nothing in it knows that a body
    was fitted to the old answer. Left alone the model would sit metres from the
    thing it was placed on, at the wrong size, with no residual to say so.

    A solve can also bend the scene: one end of a long capture shifts against the
    other. So each body follows the cameras it was *fitted from*, not all of
    them. Judging the size change by every camera once resized a scene by 10%
    because a distant section had moved 0.6 m, while the cameras under the
    bodies had not moved 3 mm.

    Where nothing else sets the scale, the scene is resized back to the one the
    bodies set. Returns the size change that could *not* be undone, because
    something else now sets the scale, and how many bodies moved.
    """
    whole = camera_similarity(before["cams"], project)
    if whole is None:
        return None
    sims = {}
    for iid in before["bodies"]:
        near = {v: before["cams"][v] for v in before["views"].get(iid, []) if v in before["cams"]}
        sims[iid] = (camera_similarity(near, project) if len(near) >= MIN_VIEWS else None) or whole
    k = float(np.median([s[0] for s in sims.values()]))
    undo = 1.0
    if not scale_is_metric:
        undo, k = 1 / k, 1.0
        rescale_scene(project, undo)
        for plane in project.reference_planes:
            if plane.is_drawn:
                plane.offset *= undo
                if plane.flatness is not None:
                    plane.flatness *= undo
    n = 0
    for inst in project.placed_object_instances():
        if not inst.manual:
            inst.fit = {}  # measured from anchors now, which is better evidence
        elif inst.id in before["bodies"]:
            R, t = before["bodies"][inst.id]
            ks, Rg, tg = sims[inst.id]
            inst.R, inst.t = Rg @ R, undo * (ks * Rg @ t + tg)
            inst.pose_in_part_space = project.in_part_space()
            n += 1
    return k, n


def camera_similarity(before: dict, project: Project):
    """``(scale, R, t)`` taking the old scene onto the new one, from the cameras
    present in both. Rotation comes from the cameras' rotations and not their
    centres: a line of centres says nothing about the turn around itself."""
    pairs = [(before[im.id], (np.asarray(im.R, float), np.asarray(im.t, float)))
             for im in project.images
             if im.id in before and im.R is not None and im.t is not None]
    if len(pairs) < 2:
        return None
    U, _, Vt = np.linalg.svd(sum(b[0].T @ a[0] for a, b in pairs))
    Rg = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    A = np.array([-(a[0].T @ a[1]) for a, _ in pairs]) @ Rg.T
    B = np.array([-(b[0].T @ b[1]) for _, b in pairs])
    a, b = A - A.mean(0), B - B.mean(0)
    if (a ** 2).sum() < 1e-18:
        return None
    k = float((a * b).sum() / (a ** 2).sum())
    if k <= 0:
        return None
    return k, Rg, B.mean(0) - k * A.mean(0)
