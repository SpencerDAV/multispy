"""A synthetic factory hall, filmed handheld, with exact camera truth.

Run inside Blender, headless::

    blender -b --factory-startup -P tools/synth/scene.py -- OUT_DIR [--clips a,b] [--stills]
        [--bodies N] [--body-seed S] [--only walk_a:4,32 walk_b:71]

Writes ``OUT_DIR/<clip>/NNNNNN.png`` (an ideal pinhole, no distortion) and
``OUT_DIR/<clip>.json`` with every frame's world-to-camera pose in OpenCV
convention. ``encode.py`` then adds distortion and noise and makes the videos.

Why synthetic at all: the one real video with a reference has a COLMAP model as
its truth, and that truth was itself warped in places. Here the pose, focal and
distortion are known exactly, and captures can be built to fail on purpose.

The hall, in metres, Z up, cameras on the -Y side looking roughly +Y:

* ``x 0..14``  the *cell*: equipment that occurs nowhere else.
* ``x 20, 28, 36``  three *bays*: identical equipment, surface texture
  included. Only the hall around them (floor, walls, posters) differs. Clips
  ``bay_1`` and ``bay_3`` look alike but share essentially nothing: each
  glimpses a *different* corner of bay 2 at its far end, and both see the
  same roof, far overhead.

``--bodies N`` hangs N copies of one CAD model about the cell, for testing
``multispy.bodyfit``, and writes the model as ``body.stl`` (millimetres) beside
their exact poses in ``bodies.json``. ``--only`` renders just the named frames,
which is how a finished solve of the bare scene gets photos with the bodies in.

Texture is 3D noise read in each group's own coordinates: the hall's and the
cell's never repeat, and the bays' repeats exactly.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

W, H, F = 1080, 1920, 1000.0
FPS = 12
BAYS = (20.0, 28.0, 36.0)


# ---------------------------------------------------------------- materials

def noise_material(name, dark, light, scale=2.2, speck=22.0, metallic=0.0, rough=0.6):
    """Two-tone blotches plus fine speckle, in object (= group) coordinates."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    n, l = nt.nodes, nt.links
    bsdf = n["Principled BSDF"]
    co = n.new("ShaderNodeTexCoord")
    a = n.new("ShaderNodeTexNoise")
    a.inputs["Scale"].default_value = scale
    a.inputs["Detail"].default_value = 9.0
    a.inputs["Roughness"].default_value = 0.68
    r = n.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.38, 0.62
    r.color_ramp.elements[0].color = (*dark, 1)
    r.color_ramp.elements[1].color = (*light, 1)
    b = n.new("ShaderNodeTexNoise")
    b.inputs["Scale"].default_value = speck
    b.inputs["Detail"].default_value = 3.0
    sr = n.new("ShaderNodeValToRGB")
    sr.color_ramp.elements[0].position, sr.color_ramp.elements[1].position = 0.34, 0.42
    sr.color_ramp.elements[0].color = (0.35, 0.33, 0.3, 1)
    sr.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix = n.new("ShaderNodeVectorMath")
    mix.operation = "MULTIPLY"
    l.new(co.outputs["Object"], a.inputs["Vector"])
    l.new(co.outputs["Object"], b.inputs["Vector"])
    l.new(a.outputs[0], r.inputs["Fac"])
    l.new(b.outputs[0], sr.inputs["Fac"])
    l.new(r.outputs["Color"], mix.inputs[0])
    l.new(sr.outputs["Color"], mix.inputs[1])
    l.new(mix.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    return m


def emission_material(name, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Emission Color"].default_value = (1, 0.97, 0.9, 1)
    b.inputs["Emission Strength"].default_value = strength
    return m


def poster_material(name, seed):
    """A sign: random blocks and bars on a light card. Unique per seed."""
    rng = np.random.default_rng(seed)
    h, w = 384, 288
    img = np.ones((h, w, 4), np.float32)
    img[..., :3] = rng.uniform(0.65, 0.95, 3)
    img[: int(rng.integers(40, 90)), :, :3] = rng.uniform(0.02, 0.8, 3)
    for _ in range(26):
        y, x = int(rng.integers(50, h - 20)), int(rng.integers(8, w - 30))
        dy, dx = int(rng.integers(6, 46)), int(rng.integers(8, 120))
        img[y:y + dy, x:min(w - 8, x + dx), :3] = rng.uniform(0.0, 0.9, 3)
    im = bpy.data.images.new(name, w, h)
    im.pixels.foreach_set(img[::-1].ravel())
    im.pack()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree.nodes.new("ShaderNodeTexImage")
    t.image = im
    m.node_tree.links.new(t.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m


# ---------------------------------------------------------------- geometry

class Group:
    """Primitives gathered into one mesh per material, vertices in group space.

    The object sits at the group's origin, so object texture coordinates are
    group coordinates: that is what makes two bays identical to the pixel.
    """

    def __init__(self, name, origin=(0, 0, 0)):
        self.name, self.origin = name, origin
        self.v, self.f = {}, {}
        self.posters = []

    def _add(self, mat, verts, faces):
        v = self.v.setdefault(mat, [])
        base = len(v)
        v.extend(tuple(p) for p in verts)
        self.f.setdefault(mat, []).extend(tuple(base + i for i in q) for q in faces)

    def box(self, mat, lo, hi, rot_z=0.0):
        lo, hi = np.array(lo, float), np.array(hi, float)
        c, s = (lo + hi) / 2, (hi - lo) / 2
        R = Matrix.Rotation(math.radians(rot_z), 3, "Z")
        P = [Vector(c) + R @ Vector((sx * s[0], sy * s[1], sz * s[2]))
             for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        self._add(mat, P, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])

    def cyl(self, mat, a, b, r, n=20):
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        u = d.orthogonal().normalized()
        w = d.cross(u)
        ring = [u * math.cos(2 * math.pi * i / n) * r + w * math.sin(2 * math.pi * i / n) * r for i in range(n)]
        P = [a + q for q in ring] + [b + q for q in ring]
        F_ = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        self._add(mat, P, F_ + [tuple(range(n))[::-1], tuple(range(n, 2 * n))])

    def poster(self, seed, x, z, y, w=0.7, h=0.95):
        """A sign facing -Y."""
        self.posters.append((seed, x, z, y, w, h))

    def build(self, mats):
        for mat, verts in self.v.items():
            me = bpy.data.meshes.new(f"{self.name}_{mat}")
            me.from_pydata(verts, [], self.f[mat])
            me.validate()
            me.materials.append(mats[mat])
            ob = bpy.data.objects.new(me.name, me)
            ob.location = self.origin
            bpy.context.scene.collection.objects.link(ob)
        for seed, x, z, y, w, h in self.posters:
            me = bpy.data.meshes.new(f"{self.name}_sign{seed}")
            me.from_pydata([(x, y, z), (x + w, y, z), (x + w, y, z + h), (x, y, z + h)], [], [(0, 1, 2, 3)])
            uv = me.uv_layers.new()
            for i, c in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
                uv.data[i].uv = c
            key = f"sign{seed}"
            me.materials.append(bpy.data.materials.get(key) or poster_material(key, seed))
            ob = bpy.data.objects.new(me.name, me)
            ob.location = self.origin
            bpy.context.scene.collection.objects.link(ob)


def machine(g, rng, x, y, w, d, h, body="green"):
    """A cabinet with doors, vents, a control panel and a pipe run."""
    g.box(body, (x, y, 0.12), (x + w, y + d, h))
    g.box("dark", (x + 0.05, y + 0.05, 0), (x + w - 0.05, y + d - 0.05, 0.12))
    n = max(1, int(w / 0.8))
    for i in range(n):
        x0 = x + 0.06 + i * (w - 0.06) / n
        x1 = x0 + (w - 0.06) / n - 0.06
        z0, z1 = 0.25, h * rng.uniform(0.55, 0.8)
        g.box("steel", (x0, y - 0.03, z0), (x1, y, z1))
        g.box("dark", (x1 - 0.1, y - 0.07, z1 * 0.6), (x1 - 0.06, y - 0.03, z1 * 0.6 + 0.18))
        for k in range(int(rng.integers(2, 7))):
            g.box("dark", (x0 + 0.08, y - 0.045, z0 + 0.1 + 0.07 * k), (x1 - 0.18, y - 0.03, z0 + 0.13 + 0.07 * k))
    px = x + rng.uniform(0.1, 0.5) * w
    g.box("dark", (px, y - 0.12, h * 0.82), (px + 0.45, y, h * 0.98))
    for k in range(5):
        g.box(["red", "yellow", "steel"][int(rng.integers(0, 3))],
              (px + 0.05 + 0.08 * k, y - 0.14, h * 0.88), (px + 0.1 + 0.08 * k, y - 0.12, h * 0.91))
    for k in range(int(rng.integers(1, 4))):
        cx = x + rng.uniform(0.15, 0.85) * w
        g.cyl("steel", (cx, y + d * 0.5, h), (cx, y + d * 0.5, h + rng.uniform(0.4, 1.6)), rng.uniform(0.05, 0.14))


def robot(g, rng, x, y, s=1.0):
    """A yellow arm on a plinth: the non-Manhattan clutter."""
    g.box("dark", (x - 0.4 * s, y - 0.4 * s, 0), (x + 0.4 * s, y + 0.4 * s, 0.35 * s))
    p = [Vector((x, y, 0.35 * s)), Vector((x, y, 0.9 * s))]
    a = rng.uniform(0, 2 * math.pi)
    q1 = p[1] + Vector((math.cos(a) * 0.45, math.sin(a) * 0.45, 0.95)) * s
    q2 = q1 + Vector((math.cos(a + 0.6) * 0.9, math.sin(a + 0.6) * 0.9, 0.1)) * s
    q3 = q2 + Vector((0.05, 0.0, -0.45)) * s
    for u, v, r, m in [(p[0], p[1], 0.24, "yellow"), (p[1], q1, 0.15, "yellow"), (q1, q2, 0.12, "yellow"),
                       (q2, q3, 0.06, "steel")]:
        g.cyl(m, u, v, r * s)
    for j in (p[1], q1, q2):
        g.cyl("dark", j - Vector((0.0, 0.2 * s, 0)), j + Vector((0.0, 0.2 * s, 0)), 0.16 * s)


def rack(g, rng, x, y, w, d, h, levels=4):
    for px in (x, x + w - 0.07):
        for py in (y, y + d - 0.07):
            g.box("blue", (px, py, 0), (px + 0.07, py + 0.07, h))
    for i in range(levels):
        z = 0.25 + i * (h - 0.35) / levels
        g.box("orange", (x, y, z), (x + w, y + 0.06, z + 0.1))
        g.box("orange", (x, y + d - 0.06, z), (x + w, y + d, z + 0.1))
        g.box("wood", (x, y, z + 0.1), (x + w, y + d, z + 0.13))
        cx = x + 0.1
        while cx < x + w - 0.35:
            bw, bh = rng.uniform(0.22, 0.6), rng.uniform(0.2, (h - 0.35) / levels - 0.22)
            if cx + bw > x + w - 0.08:
                break
            by = y + rng.uniform(0.03, 0.2)
            g.box(["card", "green", "red", "steel", "blue"][int(rng.integers(0, 5))],
                  (cx, by, z + 0.13), (cx + bw, by + 0.45, z + 0.13 + bh), rng.uniform(-4, 4))
            cx += bw + rng.uniform(0.04, 0.25)


def conveyor(g, rng, x, y, w, z=0.85):
    g.box("steel", (x, y, z - 0.12), (x + w, y + 0.06, z + 0.05))
    g.box("steel", (x, y + 0.74, z - 0.12), (x + w, y + 0.8, z + 0.05))
    for i in range(int(w / 0.16)):
        g.cyl("dark", (x + 0.08 + 0.16 * i, y + 0.05, z), (x + 0.08 + 0.16 * i, y + 0.75, z), 0.045, 10)
    for i in range(int(w / 1.2) + 1):
        for py in (y, y + 0.74):
            g.box("steel", (x + min(i * 1.2, w - 0.06), py, 0), (x + min(i * 1.2, w - 0.06) + 0.06, py + 0.06, z - 0.12))
    cx = x + 0.2
    while cx < x + w - 0.5:
        bw, bh = rng.uniform(0.25, 0.5), rng.uniform(0.15, 0.4)
        g.box(["card", "red", "wood"][int(rng.integers(0, 3))], (cx, y + 0.18, z + 0.05),
              (cx + bw, y + 0.6, z + 0.05 + bh), rng.uniform(-12, 12))
        cx += bw + rng.uniform(0.3, 0.9)


def fence(g, x, y, w, h=1.5):
    for i in range(int(w / 1.0) + 1):
        g.box("yellow", (x + i * 1.0, y, 0), (x + i * 1.0 + 0.05, y + 0.05, h))
    for z in (0.15, h * 0.5, h - 0.05):
        g.box("yellow", (x, y, z), (x + w, y + 0.04, z + 0.04))


def build_hall():
    g = Group("hall")
    x0, x1, y0, y1, z1 = -5, 46, -9, 6.2, 6.5
    g.box("concrete", (x0, y0, -0.2), (x1, y1, 0))
    g.box("wall", (x0, y1, 0), (x1, y1 + 0.2, z1))
    g.box("wall", (x0, y0 - 0.2, 0), (x1, y0, z1))
    g.box("wall", (x0 - 0.2, y0, 0), (x0, y1, z1))
    g.box("wall", (x1, y0, 0), (x1 + 0.2, y1, z1))
    g.box("roof", (x0, y0, z1), (x1, y1, z1 + 0.2))
    rng = np.random.default_rng(11)
    for i, x in enumerate(np.arange(-3, 46, 4.0)):  # trusses and columns
        g.box("beam", (x, y0, 5.7), (x + 0.22, y1, 5.95))
        g.box("beam", (x, y0, 6.3), (x + 0.22, y1, 6.45))
        for y in np.arange(y0, y1 - 1, 1.5):
            g.cyl("beam", (x + 0.11, y, 5.95), (x + 0.11, y + 0.75, 6.35), 0.035, 8)
        g.box("beam", (x, y1 - 0.35, 0), (x + 0.3, y1 - 0.05, 5.7))
    for y, z, w in [(-5.5, 5.2, 0.5), (1.2, 5.0, 0.35), (4.6, 4.7, 0.6)]:  # cable trays and a duct
        g.box("steel", (x0, y, z), (x1, y + w, z + 0.08))
        g.box("steel", (x0, y, z), (x1, y + 0.03, z + 0.18))
    g.cyl("steel", (x0, 5.4, 5.3), (x1, 5.4, 5.3), 0.28)
    for z, r, m in [(3.6, 0.05, "red"), (3.85, 0.035, "blue"), (4.05, 0.05, "green")]:
        g.cyl(m, (x0, y1 - 0.1, z), (x1, y1 - 0.1, z), r, 12)
    for y in (-1.1, -1.25):
        g.box("yellow", (x0, y, 0), (x1, y + 0.08, 0.004))
    for k in range(16):  # signs on the back wall: unique, so they tell the bays apart
        g.poster(100 + k, -3.5 + 3.05 * k + rng.uniform(-0.3, 0.3), rng.uniform(2.1, 2.5), y1 - 0.02)
    return g


def build_cell():
    g, rng = Group("cell"), np.random.default_rng(5)
    machine(g, rng, 0.3, 3.6, 2.6, 1.3, 2.1, "green")
    machine(g, rng, 3.6, 4.0, 1.5, 1.2, 2.6, "blue")
    rack(g, rng, 5.7, 4.4, 2.9, 0.9, 3.0)
    machine(g, rng, 9.2, 3.5, 3.2, 1.5, 1.9, "orange")
    rack(g, rng, 12.8, 4.3, 1.9, 0.9, 2.6)
    conveyor(g, rng, 2.0, 1.4, 5.6)
    robot(g, rng, 1.2, 2.1, 1.0)
    robot(g, rng, 8.6, 2.0, 1.15)
    fence(g, 9.8, 0.8, 4.0)
    machine(g, rng, 11.3, 1.6, 1.0, 0.8, 1.2, "green")
    g.box("wood", (3.2, 0.1, 0), (4.3, 0.95, 0.15))
    g.box("card", (3.3, 0.2, 0.15), (3.95, 0.8, 0.75), 8)
    g.box("red", (6.4, 0.2, 0), (6.9, 0.7, 0.95))
    for k, (x, z, y) in enumerate([(0.6, 0.8, 3.56), (10.2, 0.6, 3.46), (11.45, 0.2, 1.56)]):
        g.poster(200 + k, x, z, y, 0.4, 0.5)
    return g


def build_bay(i, x):
    g, rng = Group(f"bay{i}", (x, 0, 0)), np.random.default_rng(77)  # same seed: identical
    machine(g, rng, 0.2, 3.4, 2.4, 1.3, 2.2, "blue")
    robot(g, rng, 3.5, 2.6, 1.1)
    rack(g, rng, 4.5, 4.2, 2.3, 0.9, 2.8)
    conveyor(g, rng, 0.6, 1.2, 4.0)
    fence(g, 5.0, 0.9, 2.0)
    g.poster(300, 0.5, 0.9, 3.36, 0.45, 0.6)
    return g


# ------------------------------------------------------- known CAD bodies

BODY = (1440.0, 210.0, 210.0)
"""Millimetres. Seven times as long as thick, like the sensors this stands in
for, and as many pixels long from the aisle as those are from beside them."""


def _block(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, f


def _pipe(a, b, r, n=10):
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    u = d.orthogonal().normalized()
    w = d.cross(u)
    ring = [u * math.cos(2 * math.pi * i / n) * r + w * math.sin(2 * math.pi * i / n) * r for i in range(n)]
    v = [tuple(a + q) for q in ring] + [tuple(b + q) for q in ring]
    return v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]


def cad_parts(bent):
    """``(material, verts, faces)`` in model millimetres: a block, two windows on
    its top face, and a cable -- straight in the CAD, bent in the hall."""
    L, W_, H_ = BODY
    top = -800.0  # off-centre origin, as real CAD has
    x0 = -150.0
    w = [_block((x0 + 60, -84, top - 6), (x0 + 228, 84, top + 0.5)),
         _block((x0 + 975, -37, top - 6), (x0 + 1050, 37, top + 0.5))]
    cable = ([_pipe((x0 + L - 130, 0, top - H_), (x0 + L - 130, 0, top - H_ - 400), 28)] if not bent else
             [_pipe((x0 + L - 130, 0, top - H_), (x0 + L - 130, 0, top - H_ - 120), 28),
              _pipe((x0 + L - 130, 0, top - H_ - 120), (x0 + L + 260, 90, top - H_ - 200), 28)])
    return [("body", *_block((x0, -W_ / 2, top - H_), (x0 + L, W_ / 2, top)))] \
        + [("glass", *p) for p in w] + [("dark", *p) for p in cable]


def write_stl(path):
    tri = []
    for _, v, f in cad_parts(False):
        for q in f:
            tri += [[v[q[0]], v[q[i]], v[q[i + 1]]] for i in range(1, len(q) - 1)]
    tri = np.array(tri, np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    rec = np.zeros(len(tri), np.dtype([("n", "<3f4"), ("v", "<(3,3)f4"), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tri
    path.write_bytes(b"synthetic body".ljust(80) + np.uint32(len(tri)).tobytes() + rec.tobytes())


def hang_bodies(n, out, mats, seed):
    rng = np.random.default_rng(seed)
    L, W_, H_ = np.array(BODY) / 1000
    centre = np.array([-150 + BODY[0] / 2, 0, -800 - BODY[2] / 2]) / 1000
    placed, truth = [], []
    while len(placed) < n:
        c = rng.uniform([0.6, -0.6, 0.9], [9.5, 1.6, 3.0])
        if any(np.linalg.norm(c - q) < 1.25 for q in placed):
            continue
        placed.append(c)
        ax = rng.normal(size=3) * [1, 0.6, 1]  # mostly across the view
        ax /= np.linalg.norm(ax)
        z = np.cross(ax, rng.normal(size=3))
        z /= np.linalg.norm(z)
        if z[1] > 0 and len(placed) % 5:  # four in five show their windows to the aisle
            z = -z
        R = np.stack([ax, np.cross(z, ax), z], 1)
        t = c - R @ centre
        k = len(placed) - 1
        for j, (mat, v, f) in enumerate(cad_parts(True)):
            me = bpy.data.meshes.new(f"cad{k}_{j}")
            me.from_pydata([tuple(np.array(q) / 1000) for q in v], [], f)
            me.materials.append(mats[("red", "green", "yellow")[k % 3] if mat == "body" else mat])
            ob = bpy.data.objects.new(me.name, me)
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R, t
            ob.matrix_world = Matrix(M.tolist())
            bpy.context.scene.collection.objects.link(ob)
        # a label the CAD knows nothing about
        side = [(0, -1), (0, 1)][k % 2]
        v, f = _block((350, side[1] * W_ * 500 - 1, -960), (620, side[1] * W_ * 500 + 1, -860))
        me = bpy.data.meshes.new(f"label{k}")
        me.from_pydata([tuple(np.array(q) / 1000) for q in v], [], f)
        me.materials.append(poster_material(f"label{k}", 900 + k))
        ob = bpy.data.objects.new(me.name, me)
        ob.matrix_world = Matrix(M.tolist())
        bpy.context.scene.collection.objects.link(ob)
        truth.append({"R": R.tolist(), "t": t.tolist()})
    write_stl(out / "body.stl")
    (out / "bodies.json").write_text(json.dumps({"unit_scale": 0.001, "dims": BODY, "bodies": truth}))


# ---------------------------------------------------------------- cameras

def smooth(keys, u):
    """Catmull-Rom through ``keys`` at ``u`` in 0..1."""
    P = np.array([keys[0]] + list(keys) + [keys[-1]], float)
    s = u * (len(keys) - 1)
    i = min(int(s), len(keys) - 2)
    t = s - i
    a, b, c, d = P[i:i + 4]
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)


CLIPS = {
    # name: (seconds, camera position keys, look-at keys, seed)
    # Walking: metres of baseline inside the clip.
    "walk_a": (13, [(1.0, -5.5, 1.6), (2.2, -5.2, 1.65), (3.6, -5.6, 1.6)],
               [(-0.5, 4, 1.4), (4, 4, 1.8), (9, 4, 1.4)], 1),
    "walk_b": (13, [(9.5, -5.0, 1.6), (8.2, -5.6, 1.55), (7.0, -5.2, 1.65)],
               [(13.5, 4, 1.3), (8, 4, 1.7), (3, 4, 1.5)], 2),
    # Standing still and looking around: the centre moves ~20 cm, as a person's
    # does. This is the capture the tool has to live with.
    "stand_a": (13, [(2.0, -4.6, 1.6), (2.12, -4.52, 1.63), (1.95, -4.65, 1.58), (2.05, -4.6, 1.6)],
                [(-1.0, 4, 1.4), (3, 4, 1.9), (7, 4, 1.3), (12, 4, 1.5)], 3),
    "stand_b": (13, [(5.5, -5.2, 1.6), (5.4, -5.12, 1.58), (5.6, -5.25, 1.62), (5.5, -5.15, 1.6)],
                [(0, 4, 1.5), (4, 4, 1.2), (8, 4, 1.9), (12, 4, 1.4)], 4),
    "stand_c": (13, [(9.0, -4.4, 1.6), (9.1, -4.5, 1.62), (8.95, -4.35, 1.58), (9.05, -4.4, 1.6)],
                [(14, 4, 1.4), (9, 4, 1.8), (5, 4, 1.3), (1, 4, 1.6)], 5),
    # One identical bay each, walked past, from slightly different places.
    "bay_1": (10, [(21.6, -4.4, 1.6), (22.8, -4.7, 1.62), (24.2, -4.4, 1.58)],
              [(21.5, 4, 1.3), (23.5, 4, 1.6), (25.5, 4, 1.3)], 6),
    "bay_3": (10, [(40.0, -4.8, 1.6), (39.0, -4.5, 1.57), (37.9, -4.7, 1.63)],
              [(41.5, 4, 1.4), (39.5, 4, 1.5), (37.5, 4, 1.3)], 7),
}


def camera_pose(clip, u, sec):
    """World-to-camera ``R, t`` (x right, y down, z forward), with hand shake."""
    _, pos, look, seed = CLIPS[clip]
    rng = np.random.default_rng(seed)
    t = u * sec
    def shake(amp):
        return np.array([sum(a * math.sin(2 * math.pi * f * t + p) for a, f, p in
                             zip(rng.uniform(0.3, 1, 4) * amp / 2, rng.uniform(0.25, 1.7, 4),
                                 rng.uniform(0, 6.3, 4))) for _ in range(3)])
    C = smooth(pos, u) + shake(0.012)
    target = smooth(look, u)
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    wob = np.radians(shake(0.5))
    wob[2] *= 2.5  # people roll a phone more than they mis-aim it
    R = np.array(Matrix.Rotation(wob[2], 3, "Z") @ Matrix.Rotation(wob[1], 3, "Y") @ Matrix.Rotation(wob[0], 3, "X")) @ R
    return R, -R @ C


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--clips", default=",".join(CLIPS))
    ap.add_argument("--stills", action="store_true", help="first, middle and last frame of each clip only")
    ap.add_argument("--bodies", type=int, default=0)
    ap.add_argument("--body-seed", type=int, default=21)
    ap.add_argument("--only", nargs="*", default=[], help="clip:frame,frame,...")
    a = ap.parse_args(argv)
    only = {c: {int(v) for v in f.split(",")} for c, f in (o.split(":") for o in a.only)}
    if only:
        a.clips = ",".join(only)
    out = Path(a.out).resolve()  # Blender reads a relative render path from the drive root

    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    mats = {
        "concrete": noise_material("concrete", (0.16, 0.155, 0.15), (0.38, 0.37, 0.35), 1.1, 14),
        "wall": noise_material("wall", (0.42, 0.44, 0.44), (0.62, 0.63, 0.6), 0.8, 9),
        "roof": noise_material("roof", (0.1, 0.11, 0.12), (0.2, 0.21, 0.22), 0.9, 8),
        "beam": noise_material("beam", (0.2, 0.24, 0.28), (0.36, 0.4, 0.44), 2.5, 18),
        "steel": noise_material("steel", (0.28, 0.29, 0.3), (0.55, 0.56, 0.57), 3, 30, 0.3, 0.45),
        "dark": noise_material("dark", (0.02, 0.02, 0.022), (0.08, 0.08, 0.085), 4, 30),
        "green": noise_material("green", (0.05, 0.16, 0.12), (0.14, 0.32, 0.23), 2.5, 24),
        "blue": noise_material("blue", (0.03, 0.08, 0.22), (0.1, 0.22, 0.45), 2.5, 24),
        "orange": noise_material("orange", (0.4, 0.13, 0.02), (0.7, 0.28, 0.06), 2.5, 24),
        "yellow": noise_material("yellow", (0.5, 0.33, 0.02), (0.8, 0.58, 0.08), 3, 26),
        "red": noise_material("red", (0.3, 0.03, 0.02), (0.55, 0.1, 0.07), 3, 26),
        "wood": noise_material("wood", (0.22, 0.13, 0.06), (0.42, 0.28, 0.15), 5, 30),
        "card": noise_material("card", (0.3, 0.2, 0.11), (0.48, 0.35, 0.21), 3, 26),
        "lamp": emission_material("lamp", 6.0),
        "glass": noise_material("glass", (0.01, 0.01, 0.015), (0.04, 0.04, 0.06), 4, 30, 0.0, 0.15),
    }
    hall = build_hall()
    sc = bpy.context.scene
    for x in np.arange(-1, 46, 4.0):
        for y in (-6.0, -0.2):
            hall.box("lamp", (x, y, 5.5), (x + 1.4, y + 0.25, 5.56))
            li = bpy.data.lights.new("lamp", "AREA")
            li.shape, li.size, li.size_y, li.energy = "RECTANGLE", 1.4, 0.5, 170
            lo = bpy.data.objects.new("lamp", li)
            lo.location = (x + 0.7, y + 0.12, 5.45)
            sc.collection.objects.link(lo)
    hall.build(mats)
    build_cell().build(mats)
    for i, x in enumerate(BAYS, 1):
        build_bay(i, x).build(mats)
    if a.bodies:
        out.mkdir(parents=True, exist_ok=True)
        hang_bodies(a.bodies, out, mats, a.body_seed)

    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.8, 0.85, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.45

    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit, cam.sensor_height = "VERTICAL", 36.0
    cam.lens = F / H * 36.0
    cam.clip_start, cam.clip_end = 0.05, 100
    co = bpy.data.objects.new("cam", cam)
    co.rotation_mode = "QUATERNION"
    sc.collection.objects.link(co)
    sc.camera = co
    r = sc.render
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            r.engine = eng
            break
        except TypeError:
            continue
    sc.eevee.taa_render_samples = 16
    sc.eevee.shadow_pool_size = "1024"  # the default overflows here and drops shadows at random
    sc.view_settings.view_transform = "Standard"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.compression = 15

    flip = np.diag([1.0, -1.0, -1.0])
    for clip in a.clips.split(","):
        sec = CLIPS[clip][0]
        n = int(sec * FPS)
        truth = {"clip": clip, "width": W, "height": H, "f": F, "fps": FPS, "frames": []}
        for i in range(n):
            R, t = camera_pose(clip, i / (n - 1), sec)
            truth["frames"].append({"frame": i, "R": R.tolist(), "t": t.tolist()})
            if (a.stills and i not in (0, n // 2, n - 1)) or (only and i not in only[clip]):
                continue
            M = np.eye(4)
            M[:3, :3] = R.T @ flip
            M[:3, 3] = -R.T @ t
            co.matrix_world = Matrix(M.tolist())
            r.filepath = str(out / clip / f"{i:06d}.png")
            bpy.ops.render.render(write_still=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{clip}.json").write_text(json.dumps(truth))
        print(f"[synth] {clip}: {n} poses", flush=True)


main()
