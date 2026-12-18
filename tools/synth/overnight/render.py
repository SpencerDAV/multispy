"""Render the overnight clips: one hall, a different camera per clip.

Run inside Blender, headless, with an ABSOLUTE output directory::

    blender -b --factory-startup -P tools/synth/overnight/render.py -- OUT_DIR [--clips a,b] [--stills]

The hall, materials and hand-shake model come from ``tools/synth/scene.py``:
that file is executed here without its final ``main()`` call, so the geometry
can never drift between the overnight set and the regular matrix. The setup
block below (materials, lamps, world, render settings) is a copy of the one in
``scene.main()``; keep the two in step if either changes.

Per clip, the camera's focal length (px) and resolution come from
``spec.CAMERAS``. A camera with ``k1 < 0`` (barrel) is rendered with
*overscan*: a larger canvas at the same focal, wide enough that every pixel of
the distorted frame has an undistorted source. ``encode.py`` refuses k1 < 0 for
exactly this reason; ``encode_mixed.py`` crops the overscan away.

Writes ``OUT_DIR/<clip>/NNNNNN.png`` and ``OUT_DIR/<clip>.json``. A clip whose
json exists and whose frame count is complete is skipped, so an interrupted
night resumes where it stopped.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec  # noqa: E402

# ---- scene.py, minus its main() call
_src = (HERE.parent / "scene.py").read_text(encoding="utf-8")
_body, _, _tail = _src.rpartition("\nmain()")
assert _tail.strip() == "", "scene.py no longer ends with a bare main() call; update render.py"
S = {"__name__": "synth_scene", "__file__": str(HERE.parent / "scene.py")}
exec(compile(_body, str(HERE.parent / "scene.py"), "exec"), S)


def overscan(cam: dict) -> float:
    """Canvas scale needed so a barrel-distorted frame has a source for every pixel."""
    k1 = cam["k1"]
    if k1 >= 0:
        return 1.0
    rd = math.hypot(cam["w"], cam["h"]) / 2 / cam["f"]
    if 3 * k1 * rd * rd <= -1:
        raise SystemExit(f"k1 {k1} folds over inside the frame; it is not a valid lens")
    ru = rd
    for _ in range(50):  # Newton on ru (1 + k1 ru^2) = rd
        ru -= (ru * (1 + k1 * ru * ru) - rd) / (1 + 3 * k1 * ru * ru)
    if 1 + 3 * k1 * ru * ru <= 0:
        raise SystemExit(f"k1 {k1} has no monotonic inverse at this field of view")
    return ru / rd * 1.03  # 3% margin for interpolation at the border


def setup_scene():
    """Copy of the setup in scene.main(); keep in step."""
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    nm, em = S["noise_material"], S["emission_material"]
    mats = {
        "concrete": nm("concrete", (0.16, 0.155, 0.15), (0.38, 0.37, 0.35), 1.1, 14),
        "wall": nm("wall", (0.42, 0.44, 0.44), (0.62, 0.63, 0.6), 0.8, 9),
        "roof": nm("roof", (0.1, 0.11, 0.12), (0.2, 0.21, 0.22), 0.9, 8),
        "beam": nm("beam", (0.2, 0.24, 0.28), (0.36, 0.4, 0.44), 2.5, 18),
        "steel": nm("steel", (0.28, 0.29, 0.3), (0.55, 0.56, 0.57), 3, 30, 0.3, 0.45),
        "dark": nm("dark", (0.02, 0.02, 0.022), (0.08, 0.08, 0.085), 4, 30),
        "green": nm("green", (0.05, 0.16, 0.12), (0.14, 0.32, 0.23), 2.5, 24),
        "blue": nm("blue", (0.03, 0.08, 0.22), (0.1, 0.22, 0.45), 2.5, 24),
        "orange": nm("orange", (0.4, 0.13, 0.02), (0.7, 0.28, 0.06), 2.5, 24),
        "yellow": nm("yellow", (0.5, 0.33, 0.02), (0.8, 0.58, 0.08), 3, 26),
        "red": nm("red", (0.3, 0.03, 0.02), (0.55, 0.1, 0.07), 3, 26),
        "wood": nm("wood", (0.22, 0.13, 0.06), (0.42, 0.28, 0.15), 5, 30),
        "card": nm("card", (0.3, 0.2, 0.11), (0.48, 0.35, 0.21), 3, 26),
        "lamp": em("lamp", 6.0),
    }
    hall = S["build_hall"]()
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
    S["build_cell"]().build(mats)
    for i, x in enumerate(S["BAYS"], 1):
        S["build_bay"](i, x).build(mats)
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.8, 0.85, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.45
    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit, cam.sensor_height = "VERTICAL", 36.0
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
    sc.eevee.shadow_pool_size = "1024"
    sc.view_settings.view_transform = "Standard"
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.compression = 15
    return sc, cam, co


def done(out: Path, clip: str, n: int) -> bool:
    j = out / f"{clip}.json"
    return j.exists() and len(list((out / clip).glob("*.png"))) >= n


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--clips", default=",".join(spec.CLIPS))
    ap.add_argument("--stills", action="store_true", help="first, middle and last frame only (for a look)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if not out.is_absolute():
        raise SystemExit("give an absolute output path: Blender resolves relative ones from the drive root")

    # The shake model reads scene.CLIPS[clip] = (seconds, pos, look, seed).
    S["CLIPS"].update({name: (sec, pos, look, seed) for name, (_, sec, pos, look, seed) in spec.CLIPS.items()})
    sc, cam, co = setup_scene()
    r = sc.render
    flip = np.diag([1.0, -1.0, -1.0])
    for clip in a.clips.split(","):
        cname, sec, *_ = spec.CLIPS[clip]
        c = spec.CAMERAS[cname]
        n = int(sec * spec.FPS)
        if not a.stills and done(out, clip, n):
            print(f"[overnight] {clip}: already rendered", flush=True)
            continue
        s = overscan(c)
        rw, rh = 2 * math.ceil(c["w"] * s / 2), 2 * math.ceil(c["h"] * s / 2)
        r.resolution_x, r.resolution_y = rw, rh
        cam.lens = c["f"] / rh * 36.0  # VERTICAL fit: sensor height spans the canvas height
        truth = {"clip": clip, "camera": cname, "width": c["w"], "height": c["h"], "f": c["f"], "k1": c["k1"],
                 "render_width": rw, "render_height": rh, "fps": spec.FPS, "frames": []}
        for i in range(n):
            R, t = S["camera_pose"](clip, i / (n - 1), sec)
            truth["frames"].append({"frame": i, "R": R.tolist(), "t": t.tolist()})
            if a.stills and i not in (0, n // 2, n - 1):
                continue
            target = out / clip / f"{i:06d}.png"
            if not a.stills and target.exists():
                continue
            M = np.eye(4)
            M[:3, :3] = R.T @ flip
            M[:3, 3] = -R.T @ t
            co.matrix_world = Matrix(M.tolist())
            r.filepath = str(target)
            bpy.ops.render.render(write_still=True)
        if not a.stills:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{clip}.json").write_text(json.dumps(truth))
        print(f"[overnight] {clip}: {n} poses, camera {cname} {c['w']}x{c['h']} f {c['f']} k1 {c['k1']}, "
              f"canvas {rw}x{rh}", flush=True)


main()
