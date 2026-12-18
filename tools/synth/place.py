"""Score two-click CAD placement against the synthetic hall's exact poses.

    python tools/synth/place.py PROJECT_DIR VIDEO_DIR BODIES_DIR [--px 12] [--seed 0]

``BODIES_DIR`` is ``scene.py --bodies N``'s output (``bodies.json``,
``body.stl``), ``VIDEO_DIR`` the encoded clips and their truth, and
``PROJECT_DIR`` what ``msvideo build`` made of them. Nothing here tells the fit
anything a person would not: it is handed the CAD file and, for each body, two
clicks in one photo, each ``--px`` off the true end in a random direction.

The first body is placed in a scene with no units and sets them; the rest
follow. Errors are measured after mapping the truth into the solved scene by the
*cameras* alone, so a wrong scale is not absorbed -- it shows as ``size`` and in
every position. Placements the tool called weak are scored too, apart: the
question is whether the wrong ones are the ones it flagged.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multispy import bodyfit  # noqa: E402
from multispy.geometry import project as project_px  # noqa: E402
from multispy.mesh import load_mesh  # noqa: E402
from multispy.part import intrinsics_for  # noqa: E402
from multispy.project import ObjectTemplate, Project  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("videos")
    ap.add_argument("bodies")
    ap.add_argument("--px", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stretch", type=float, default=1.0,
                    help="use a model this much too long, to see whether it is caught")
    ap.add_argument("--save", help="write the project with the placements in it here")
    a = ap.parse_args()
    pdir, vdir, bdir = Path(a.project), Path(a.videos), Path(a.bodies)
    P = Project.load(pdir / "project.multispy")
    labels = {v["label"]: Path(v["video"]).stem
              for v in json.loads((pdir / "frontend.json").read_text())["videos"]}
    truth = {k: json.loads((vdir / f"{c}.json").read_text())["frames"] for k, c in labels.items()}
    cams = {}
    for im in P.images:
        k, f = im.id.split("_f")
        q = truth[k][int(f)]
        cams[im.id] = np.array(q["R"]), np.array(q["t"])
    world = json.loads((bdir / "bodies.json").read_text())
    mesh = load_mesh(bdir / "body.stl")
    P.templates["cad"] = ObjectTemplate(id="cad", name="cad", mesh_path=str((bdir / "body.stl").resolve()),
                                        unit_scale=world["unit_scale"])
    true_body = bodyfit.body_from_mesh(mesh)
    if a.stretch != 1:
        mesh.vertices = mesh.vertices * [a.stretch, 1, 1]
    body = bodyfit.body_from_mesh(mesh)
    rng = np.random.default_rng(a.seed)

    def ends(i):
        b = world["bodies"][i]
        e = np.array([-0.5, 0.5])[:, None] * true_body.length * true_body.axes[0] + true_body.centre
        return e * world["unit_scale"] @ np.array(b["R"]).T + np.array(b["t"])

    todo = []
    for i in range(len(world["bodies"])):
        best = None
        for im in P.images:
            if im.R is None or im.t is None:
                continue
            uv = project_px(*cams[im.id], intrinsics_for(P, im), ends(i))
            if np.isnan(uv).any() or (uv < 40).any() or (uv > [im.width - 40, im.height - 40]).any():
                continue
            size = np.linalg.norm(uv[1] - uv[0])
            if best is None or size > best[0]:
                best = size, im.id, uv
        if best:
            todo.append((i, best[1], best[2]))
    print(f"{len(todo)} of {len(world['bodies'])} bodies are whole in some photo; "
          f"clicks {a.px:g} px off")
    rows, queue, tried_first = [], list(todo), 0
    while queue:
        i, iid, uv = queue.pop(0)
        off = rng.normal(size=(2, 2))
        off *= a.px / np.linalg.norm(off, axis=1, keepdims=True)
        t0 = time.time()
        r = bodyfit.place_body(P, P.templates["cad"], mesh, iid, uv + off)
        dt = time.time() - t0
        if not r.scale_source and r.verdict != "good" and tried_first < len(todo):
            # nothing has set the scale yet: a person would try another first
            print(f"  body {i}: {r.verdict} as the first body, trying it again later "
                  f"({'; '.join(r.reasons)})")
            queue.append((i, iid, uv))
            tried_first += 1
            continue
        if r.R is None:
            rows.append((i, r.verdict, None))
            print(f"  body {i}: {r.verdict}: {'; '.join(r.reasons)}")
            continue
        inst = bodyfit.keep_placement(P, r.to_dict())
        k, Rg, tg = bodyfit.camera_similarity(cams, P)
        b = world["bodies"][i]
        R_true, t_true = np.array(b["R"]), np.array(b["t"])
        u = world["unit_scale"]
        c_true = k * Rg @ (R_true @ true_body.centre * u + t_true) + tg
        turn = float(bodyfit._turn(inst.R, Rg @ R_true))
        shift = 1000 * float(np.linalg.norm(inst.R @ body.centre * u + inst.t - c_true))
        rows.append((i, r.verdict, (turn, shift)))
        st = r.stats
        offered = ""
        if turn > 10 or shift > 50:  # is the right one at least behind "other way round"?
            at = [j + 1 for j, o in enumerate(inst.fit["others"])
                  if bodyfit._turn(np.array(o["R"]), Rg @ R_true) < 10 and 1000 * np.linalg.norm(
                      np.array(o["R"]) @ body.centre * u + np.array(o["t"]) - c_true) < 50]
            offered = f" [right one offered {at[0]} of {len(inst.fit['others'])}]" if at else " [right one not offered]"
        print(f"  body {i}: {r.verdict:5s} {turn:6.2f} deg {shift:6.1f} mm | {st['views']:2d} views, "
              f"repeat {st.get('repeat', math.nan) * 1000 * body.length * u:5.1f} mm "
              f"{st.get('repeat_deg', math.nan):5.2f} deg, margin {st['margin']:.2f}, "
              f"median {st['median_px']:.1f} px, length {st['wants_length']:g} (+{st['length_gain']:.2f}), "
              f"size {st.get('wants_size', 1):.3f}, {dt:.0f} s"
              + offered + (f"; scene scale off by {(k - 1) * 100:+.1f}%" if r.resize != 1 else "")
              + (f" | {'; '.join(r.reasons)}" if r.reasons else ""), flush=True)
    for v in ("good", "weak"):
        e = np.array([x[2] for x in rows if x[1] == v and x[2]]).reshape(-1, 2)
        if len(e):
            print(f"{v}: {len(e)}, median {np.median(e[:, 0]):.2f} deg {np.median(e[:, 1]):.1f} mm, "
                  f"worst {e[:, 0].max():.2f} deg {e[:, 1].max():.1f} mm, "
                  f"wrong way round {(e[:, 0] > 35).sum()}")
    if a.save:
        P.save(Path(a.save))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
