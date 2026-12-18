"""Score an msvideo project whose clips come from *different* cameras.

    .venv-video\\Scripts\\python.exe tools\\synth\\overnight\\score_mixed.py PROJECT_DIR VIDEO_DIR [--json OUT]

Extends ``tools/synth/score.py`` (which assumes one camera for the whole set)
with per-clip intrinsics. For every clip, against that clip's own truth:

* solved focal, error in %, and solved k1 against true k1;
* **lens profile error, px**: the largest distance, anywhere inside the frame,
  between where the true lens and the solved lens put the same ray. Focal and
  k1 trade against each other (a 1.5% focal error hid a wrongly locked k1 on
  the hall), so this is the honest single number for "is the camera model
  right", and the one the threshold uses;
* rotation error after one best-fit world rotation, and camera centres after
  one similarity fit, in cm and in % of the cameras' extent;
* posed / keyframes.

Also: how many cross-video tie points are physically true, using each mark's
own camera.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from score import rotation_errors, umeyama, undistort  # noqa: E402
import spec  # noqa: E402


def profile_error_px(f_t: float, k1_t: float, f_e: float, k1_e: float, w: int, h: int) -> float:
    """Worst image-radius disagreement between true and solved lens over the frame."""
    rho_max = np.hypot(w, h) / 2
    ru = np.linspace(0, 1, 400)
    # ru range: the true lens's undistorted radius at the frame corner
    r_corner = rho_max / f_t
    for _ in range(30):
        r_corner -= (r_corner * (1 + k1_t * r_corner ** 2) - rho_max / f_t) / (1 + 3 * k1_t * r_corner ** 2)
    ru = ru * r_corner
    rho_t = f_t * ru * (1 + k1_t * ru ** 2)
    rho_e = f_e * ru * (1 + k1_e * ru ** 2)
    return float(np.abs(rho_e - rho_t).max())


def tie_error_px(marks) -> float:
    """``marks``: [(R, t, px, f, w, h, k1)]. Worst reprojection of the best point."""
    A, obs = [], []
    for R, t, px, f, w, h, k1 in marks:
        x = undistort(px, f, w, h, k1)
        P = np.c_[R, t]
        A += [x[0] * P[2] - P[0], x[1] * P[2] - P[1]]
        obs.append((R, t, x, f))
    X = np.linalg.svd(np.array(A))[2][-1]
    if abs(X[3]) < 1e-12:
        return np.inf
    X = X[:3] / X[3]
    err = []
    for R, t, x, f in obs:
        c = R @ X + t
        if c[2] <= 0:
            return np.inf
        err.append(f * np.linalg.norm(c[:2] / c[2] - x))
    return max(err)


def score(pdir: Path, vdir: Path) -> dict:
    d = json.loads((pdir / "project.multispy").read_text(encoding="utf-8"))
    fe = json.loads((pdir / "frontend.json").read_text(encoding="utf-8"))
    truth = {v["label"]: json.loads((vdir / (Path(v["video"]).stem + ".json")).read_text()) for v in fe["videos"]}
    group_of = {im["id"].split("_f")[0]: im["group"] for im in d["images"]}

    def true_pose(image_id):
        lab, fr = image_id.split("_f")
        q = truth[lab]["frames"][int(fr)]
        return np.array(q["R"]), np.array(q["t"])

    out = {"clips": {}, "pairs": [], "solve": fe.get("solve", {})}
    solved = [im for im in d["images"] if im["R"] is not None and im["t"] is not None]
    for v in fe["videos"]:
        lab, T = v["label"], truth[v["label"]]
        g = d["groups"].get(group_of.get(lab, lab), {})
        r = {"clip": T["clip"], "camera": T.get("camera"), "true_f": T["f"], "true_k1": T["k1"],
             "keyframes": len(v["keyframes"]), "posed": sum(im["id"].startswith(lab + "_") for im in solved),
             "front_end_focal": v["focal"]["written"], "focal_note": v["focal"]["note"]}
        if g.get("f"):
            r["f"], r["k1"] = g["f"], g.get("k1", 0.0)
            r["focal_err_pct"] = 100 * (g["f"] - T["f"]) / T["f"]
            r["profile_px"] = profile_error_px(T["f"], T["k1"], g["f"], g.get("k1", 0.0), T["width"], T["height"])
        out["clips"][lab] = r
    # poses, all solved cameras together (one world for the whole project)
    if len(solved) >= 3:
        Tp = [true_pose(im["id"]) for im in solved]
        e = rotation_errors([np.array(im["R"]) for im in solved], [R for R, _ in Tp])
        src = np.array([-np.array(im["R"]).T @ np.array(im["t"]) for im in solved])
        dst = np.array([-R.T @ t for R, t in Tp])
        s, R, c = umeyama(src, dst)
        ce = np.linalg.norm(s * src @ R.T + c - dst, axis=1) * 100
        ext = float(np.linalg.norm(np.ptp(dst, axis=0)) * 100)
        out["all"] = dict(rot_median=float(np.median(e)), rot_max=float(e.max()), centre_median_cm=float(np.median(ce)),
                          centre_max_cm=float(ce.max()), extent_cm=ext, centre_max_pct=float(100 * ce.max() / max(ext, 1e-9)),
                          posed=len(solved), keyframes=len(d["images"]))
        for lab in out["clips"]:
            sel = [i for i, im in enumerate(solved) if im["id"].startswith(lab + "_")]
            if sel:
                out["clips"][lab].update(rot_max=float(e[sel].max()), centre_max_cm=float(ce[sel].max()))
    marks: dict[str, list] = {}
    for im in d["images"]:
        lab = im["id"].split("_f")[0]
        T = truth[lab]
        R, t = true_pose(im["id"])
        for pid, px in im["observations"].items():
            marks.setdefault(pid, []).append((R, t, px, T["f"], T["width"], T["height"], T["k1"]))
    for kind, test in (("cross", lambda p: p.startswith("x")), ("within", lambda p: not p.startswith("x"))):
        err = np.array([tie_error_px(m) for p, m in marks.items() if test(p) and len(m) > 1])
        if len(err):
            out[kind + "_ties"] = {"n": int(len(err)), "true_5px": int((err < 5).sum())}
    out["pairs"] = [{k: p[k] for k in ("a", "b", "support", "quarters", "margin", "links", "joined_position", "note")}
                    for p in fe["pairs"]]
    return out


def verdict(o: dict, th: dict = spec.THRESHOLDS) -> tuple[bool, list[str]]:
    """Pass only if every clip is posed and every number is inside the thresholds."""
    why = []
    a = o.get("all")
    if not a:
        return False, ["fewer than 3 cameras solved"]
    if a["posed"] < a["keyframes"]:
        why.append(f"{a['keyframes'] - a['posed']} keyframe(s) unposed")
    if a["rot_median"] > th["rot_median_deg"]:
        why.append(f"rotation median {a['rot_median']:.2f} deg")
    if a["rot_max"] > th["rot_max_deg"]:
        why.append(f"rotation max {a['rot_max']:.2f} deg")
    if a["centre_max_pct"] > th["centre_pct"]:
        why.append(f"centre max {a['centre_max_pct']:.2f}% of extent")
    for lab, c in o["clips"].items():
        if "focal_err_pct" not in c:
            why.append(f"{lab}: no focal solved")
            continue
        if abs(c["focal_err_pct"]) > th["focal_pct"] and c["profile_px"] > th["profile_px"]:
            why.append(f"{lab} ({c['camera']}): focal {c['focal_err_pct']:+.2f}%, lens profile {c['profile_px']:.1f} px")
    return not why, why


def show(name: str, o: dict) -> str:
    ok, why = verdict(o)
    lines = [f"== {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else "  (" + "; ".join(why) + ")")]
    for p in o["pairs"]:
        lines.append(f"   {p['a']}-{p['b']}: support {p['support']} margin {p['margin']:.1f} links {p['links']} "
                     f"joined {p['joined_position']} {p['note']}")
    for lab, c in o["clips"].items():
        f = (f"f {c['f']:.0f} vs {c['true_f']:.0f} ({c['focal_err_pct']:+.2f}%), k1 {c['k1']:+.4f} vs "
             f"{c['true_k1']:+.4f}, profile {c['profile_px']:.2f} px") if "f" in c else "no focal"
        pose = f"rot max {c['rot_max']:.2f} deg, centre max {c['centre_max_cm']:.1f} cm" if "rot_max" in c else "unposed"
        lines.append(f"   {lab} {c['clip']:<14} {c['camera']:<9} posed {c['posed']:>2}/{c['keyframes']:<2} {f}; {pose}")
    if "all" in o:
        a = o["all"]
        lines.append(f"   all: rot {a['rot_median']:.3f}/{a['rot_max']:.3f} deg, centre {a['centre_median_cm']:.1f}/"
                     f"{a['centre_max_cm']:.1f} cm of {a['extent_cm']:.0f} ({a['centre_max_pct']:.2f}%)")
    for k in ("within_ties", "cross_ties"):
        if k in o:
            lines.append(f"   {k}: {o[k]['true_5px']}/{o[k]['n']} true")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("videos")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = score(Path(a.project), Path(a.videos))
    print(show(Path(a.project).name, res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
