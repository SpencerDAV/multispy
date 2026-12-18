"""Two-click CAD placement, against a scene drawn by this file.

Run: python tests/test_bodyfit.py

The photos are flat-shaded polygons, which is kinder than any real photo. That
is deliberate: these check the geometry, the bookkeeping and the verdict, and
``tools/synth/place.py`` is where accuracy is measured, on rendered footage.
"""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multispy import bodyfit, webapp  # noqa: E402
from multispy.geometry import project as project_px  # noqa: E402
from multispy.geometry import so3_exp  # noqa: E402
from multispy.mesh import load_mesh  # noqa: E402
from multispy.part import intrinsics_for  # noqa: E402
from multispy.project import (  # noqa: E402
    CameraGroup,
    DistanceConstraint,
    ImageView,
    ObjectTemplate,
    Project,
    TiePoint,
)

L, W = 500.0, 80.0
X0, TOP = -60.0, 300.0  # the model's own origin is nowhere near it, as in real CAD
F, WIDTH, HEIGHT = 900.0, 900, 700


def box(lo, hi):
    v = np.array([(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    return v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def parts(length=L):
    """A block with two windows on top, off-centre origin, and a cable."""
    return [((190, 60, 45), *box((X0, -W / 2, TOP - W), (X0 + length, W / 2, TOP))),
            ((25, 25, 30), *box((X0 + 25, -30, TOP - 2), (X0 + 95, 30, TOP + 0.2))),
            ((25, 25, 30), *box((X0 + 300, -15, TOP - 2), (X0 + 340, 15, TOP + 0.2)))]


CABLE = box((380, -10, TOP - W - 90), (400, 10, TOP - W))


def write_stl(path: Path, length=L):
    tri = []
    for _, v, f in [*parts(length), (None, *CABLE)]:
        for q in f:
            tri += [[v[q[0]], v[q[i]], v[q[i + 1]]] for i in (1, 2)]
    tri = np.array(tri)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    path.write_bytes(b"box".ljust(80) + struct.pack("<I", len(tri)) + b"".join(
        struct.pack("<12fH", *n[i], *tri[i].ravel(), 0) for i in range(len(tri))))


def scene(tmp: Path, scale=1.0, cams=9):
    """A project whose units are ``scale`` per metre, and the body's true pose in it."""
    R = so3_exp(np.array([0.3, -0.4, 0.5])) @ so3_exp(np.array([np.pi * 0.95, 0, 0])).T
    centre = np.array([X0 + L / 2, 0, TOP - W / 2]) / 1000
    t = np.array([0.05, 0.02, 0.0]) - R @ centre
    up = R @ [0, 0, 1.0]  # the windowed face; the cameras stand on that side
    p = Project(name="t", path=tmp / "project.multispy")
    p.groups["cam0"] = CameraGroup(id="cam0", f=F)
    (tmp / "photos").mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    side = np.cross(up, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    other = np.cross(up, side)
    for i in range(cams):
        a = np.linspace(-0.45, 0.45, cams)[i]
        C = 1.25 * (up * np.cos(a) + side * np.sin(a)) + other * (0.25 * np.sin(3 * a) + 0.35)
        z = -C / np.linalg.norm(C)
        x = np.cross(z, other)
        x /= np.linalg.norm(x)
        Rc = np.stack([x, np.cross(z, x), z])
        tc = -Rc @ C
        im = ImageView(id=f"img{i}", path=f"photos/{i}.png", width=WIDTH, height=HEIGHT, group="cam0")
        im.R, im.t = Rc, tc * scale
        p.images.append(im)
        pic = Image.new("RGB", (WIDTH, HEIGHT), (120, 125, 120))
        d = ImageDraw.Draw(pic)
        for k in range(14):  # clutter that does not move with the body
            q = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0]) - up * 0.9
            uv = project_px(Rc, tc, intrinsics_for(p, im), q[None])[0]
            if np.isfinite(uv).all():
                r = 12 + 3 * k
                d.rectangle([*(uv - r), *(uv + r)], fill=tuple(int(c) for c in rng.integers(60, 200, 3)))
        for colour, v, faces in parts():
            X = v / 1000 @ R.T + t
            uv = project_px(Rc, tc, intrinsics_for(p, im), X)
            for k, q in enumerate(faces):
                n = np.cross(X[q[1]] - X[q[0]], X[q[2]] - X[q[0]])
                if n @ (C - X[q[0]]) > 0:
                    shade = 0.7 + 0.1 * (k % 4)
                    d.polygon([tuple(uv[j]) for j in q], fill=tuple(int(c * shade) for c in colour))
        a = np.asarray(pic, float) + rng.normal(0, 2, (HEIGHT, WIDTH, 3))
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(tmp / im.path)
    surface = np.array([[0, 0, TOP], [200, 30, TOP], [420, -30, TOP], [100, W / 2, TOP - 30]]) / 1000
    for i, X in enumerate((surface @ R.T + t) * scale):
        p.points.append(TiePoint(id=f"p{i}", xyz=X))
    write_stl(tmp / "body.stl")
    p.templates["cad"] = ObjectTemplate(id="cad", name="cad", mesh_path="body.stl", unit_scale=0.001)
    ends = np.array([[X0, 0, TOP - W / 2], [X0 + L, 0, TOP - W / 2]]) / 1000 @ R.T + t
    im = p.images[cams // 2]
    clicks = project_px(im.R, im.t / scale, intrinsics_for(p, im), ends) + [[6, -5], [-4, 7]]
    return p, R, t, im.id, clicks, centre


def errors(inst, R, t, centre):
    return (float(bodyfit._turn(inst.R, R)),
            1000 * float(np.linalg.norm(inst.R @ centre + inst.t - (R @ centre + t))))


def test_a_cable_is_not_part_of_the_block():
    with tempfile.TemporaryDirectory() as d:
        write_stl(Path(d) / "b.stl")
        b = bodyfit.body_from_mesh(load_mesh(Path(d) / "b.stl"))
    assert np.allclose(b.dims, [L, W, W], atol=0.5), b.dims
    assert np.allclose(b.centre, [X0 + L / 2, 0, TOP - W / 2], atol=0.5), b.centre
    assert len(b.face_pts) == 1 and 0 < b.face_lab[0].mean() < 0.3


def test_two_clicks_place_it_and_give_the_scene_its_scale():
    with tempfile.TemporaryDirectory() as d:
        p, R, t, iid, clicks, centre = scene(Path(d), scale=2.7)
        before = {im.id: im.t.copy() for im in p.images}
        m = load_mesh(Path(d) / "body.stl")
        # the ends in either order, since nobody can be asked to remember one
        r = bodyfit.place_body(p, p.templates["cad"], m, iid, clicks[::-1])
        assert r.verdict == "good", r.reasons
        assert all((im.t == before[im.id]).all() for im in p.images), "looking changed the project"
        inst = bodyfit.keep_placement(p, r.to_dict())
        assert abs(r.resize * 2.7 - 1) < 0.02, r.resize
        turn, off = errors(inst, R, t, centre)
        assert turn < 1.0 and off < 12, (turn, off)
        assert inst.manual and inst.fit["set_scale"] and inst.fit["others"]

        # a second one now has a scale to be fitted at, and must not touch it
        assert bodyfit.scene_scale(p)
        r2 = bodyfit.place_body(p, p.templates["cad"], m, iid, clicks)
        assert r2.resize == 1.0 and r2.verdict == "good", r2.reasons

        # and it survives the file
        back = Project.from_dict(p.to_dict(), path=p.path).instances[0]
        assert back.fit["verdict"] == "good" and np.allclose(back.t, inst.t)


def test_the_wrong_length_is_not_called_good():
    with tempfile.TemporaryDirectory() as d:
        p, _, _, iid, clicks, _ = scene(Path(d))
        for length in (L * 0.85, L * 1.16):
            write_stl(Path(d) / "other.stl", length)
            r = bodyfit.place_body(p, p.templates["cad"], load_mesh(Path(d) / "other.stl"), iid, clicks)
            assert r.verdict != "good", (length, r.stats)


def test_it_says_why_rather_than_guessing():
    with tempfile.TemporaryDirectory() as d:
        p, _, _, iid, clicks, _ = scene(Path(d), cams=5)
        m = load_mesh(Path(d) / "body.stl")
        p.points.clear()
        r = bodyfit.place_body(p, p.templates["cad"], m, iid, clicks)
        assert r.verdict == "failed" and r.R is None and "scale" in r.reasons[0]
        for im in p.images[2:]:
            im.enabled = im.id == iid
        p.points.append(TiePoint(id="a", xyz=np.zeros(3)))
        p.points.append(TiePoint(id="b", xyz=np.array([0, 0, 1.0])))
        p.constraints.append(DistanceConstraint(point_a="a", point_b="b", value=1.0))
        assert bodyfit.scene_scale(p) == "stated distances"
        for im in p.images:
            im.enabled = im.id in (iid, "img0")
        r = bodyfit.place_body(p, p.templates["cad"], m, iid, clicks)
        assert r.verdict == "failed" and "photo(s)" in r.reasons[0], r.reasons
        try:
            bodyfit.place_body(p, p.templates["cad"], m, iid, [clicks[0], clicks[0] + 3])
        except ValueError:
            pass
        else:
            raise AssertionError("accepted two clicks in one place")


def test_bodies_follow_the_cameras_through_a_resolve():
    with tempfile.TemporaryDirectory() as d:
        p, R, t, _, _, centre = scene(Path(d), cams=4)
        inst = bodyfit.keep_placement(p, {
            "template": "cad", "image": "img0", "clicks": [], "verdict": "good", "reasons": [],
            "stats": {}, "others": [], "R": R.tolist(), "t": t.tolist(), "resize": 1.0,
            "camera": np.c_[p.images[0].R, p.images[0].t].tolist()})

        def seen():
            return [project_px(im.R, im.t, intrinsics_for(p, im), (R0 @ centre + t0)[None])[0]
                    for im in p.images for R0, t0 in [(inst.R, inst.t)]]

        want, snap = seen(), bodyfit.snapshot(p)
        # what an unconstrained solve does: the same scene, some other gauge
        k, Rg, tg = 0.31, so3_exp(np.array([0.2, 1.1, -0.4])), np.array([3.0, -1, 2])
        for im in p.images:
            im.R = im.R @ Rg.T
            im.t = k * im.t - im.R @ tg
        # NaN where it has ended up behind a camera, which is also not in place
        assert not np.abs(np.array(seen()) - want).max() < 50, "the test moved nothing"
        size, n = bodyfit.carry(p, snap, scale_is_metric=False)
        assert n == 1 and size == 1.0
        assert np.abs(np.array(seen()) - want).max() < 1e-6
        C = np.array([-im.R.T @ im.t for im in p.images])
        C0 = np.array([-a.T @ b for a, b in snap["cams"].values()])
        assert np.allclose(np.linalg.norm(C - C[0], axis=1), np.linalg.norm(C0 - C0[0], axis=1)), "scale lost"
        # A far end of the scene bending must not resize the body or drag it: it
        # goes with the cameras it was fitted from.
        snap = bodyfit.snapshot(p)
        snap["views"][inst.id] = [im.id for im in p.images[:3]]
        want, t_was = seen()[:3], inst.t.copy()
        p.images[3].t = p.images[3].t + np.array([0.7, -0.4, 0.9])
        bodyfit.carry(p, snap, scale_is_metric=False)
        assert np.abs(np.array(seen()[:3]) - want).max() < 1e-6 and np.allclose(inst.t, t_was, atol=1e-9)
        # nothing else in a project changes a solve
        inst.fit = {}
        assert bodyfit.snapshot(p) is None


def test_the_routes_look_then_keep():
    with tempfile.TemporaryDirectory() as d:
        p, _, _, iid, clicks, _ = scene(Path(d), scale=0.4)
        ws = webapp.Workspace(p, autosave=False)
        body = {"project": webapp.project_payload(p), "template": "cad", "image": iid,
                "clicks": clicks.tolist()}
        got = ws.handle("/api/place_body", body)["placement"]
        assert got["verdict"] == "good" and not ws.project.instances
        kept = ws.handle("/api/keep_body", {"project": body["project"], "placement": got})
        assert kept["project"]["instances"][0]["fit"]["verdict"] == "good"
        # the cameras it was fitted to are no longer these ones
        try:
            ws.handle("/api/keep_body", {"project": kept["project"], "placement": got})
        except ValueError as exc:
            assert "again" in str(exc)
        else:
            raise AssertionError("kept a pose for cameras that have moved")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
