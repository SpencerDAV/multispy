"""Score an ``msvideo`` project against the synthetic truth.

    .venv-video\\Scripts\\python.exe tools\\synth\\score.py PROJECT_DIR VIDEO_DIR

Prints, for every video and for all solved cameras together:

* rotation error after one best-fit world rotation (degrees), and the same for
  the front end's own vanishing-point rotations;
* camera-centre error after a similarity fit, in **centimetres** of the real
  scene -- scale is a free gauge here, so the truth's own is used;
* how many cross-video tie points are *true*: triangulated from the true
  cameras, do their marks actually meet? A join made of false ties can still
  solve with a clean RMS, and this is the only line that says so.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def umeyama(a: np.ndarray, b: np.ndarray):
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = (S * np.diag(D)).sum() / max((A ** 2).sum() / len(a), 1e-18)
    R = U @ D @ Vt
    return s, R, mb - s * R @ ma


def rotation_errors(R_est: list, R_true: list) -> np.ndarray:
    """Per-camera degrees after the best single world rotation ``R_est ~ R_true Q``."""
    U, _, Vt = np.linalg.svd(sum(t.T @ e for t, e in zip(R_true, R_est)))
    Q = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return np.array([np.degrees(np.arccos(np.clip((np.trace(e @ (t @ Q).T) - 1) / 2, -1, 1)))
                     for e, t in zip(R_est, R_true)])


def undistort(px, f, w, h, k1):
    d = (np.asarray(px, float) - [w / 2, h / 2]) / f
    x = d.copy()
    for _ in range(12):
        x = d / (1 + k1 * (x ** 2).sum(-1, keepdims=True))
    return x


def tie_error_px(marks, f, w, h, k1) -> float:
    """Worst reprojection of the best 3D point under the true cameras."""
    A, obs = [], []
    for R, t, px in marks:
        x = undistort(px, f, w, h, k1)
        P = np.c_[R, t]
        A += [x[0] * P[2] - P[0], x[1] * P[2] - P[1]]
        obs.append((R, t, x))
    X = np.linalg.svd(np.array(A))[2][-1]
    if abs(X[3]) < 1e-12:
        return np.inf
    X = X[:3] / X[3]
    err = []
    for R, t, x in obs:
        c = R @ X + t
        if c[2] <= 0:
            return np.inf
        err.append(f * np.linalg.norm(c[:2] / c[2] - x))
    return max(err)


def score(pdir: Path, vdir: Path) -> dict:
    d = json.loads((pdir / "project.multispy").read_text(encoding="utf-8"))
    fe = json.loads((pdir / "frontend.json").read_text(encoding="utf-8"))
    truth = {v["label"]: json.loads((vdir / (Path(v["video"]).stem + ".json")).read_text()) for v in fe["videos"]}
    t0 = next(iter(truth.values()))
    f, w, h, k1 = t0["f"], t0["width"], t0["height"], t0["k1"]

    def true_pose(image_id):
        lab, fr = image_id.split("_f")
        q = truth[lab]["frames"][int(fr)]
        return np.array(q["R"]), np.array(q["t"])

    out = {"videos": {}, "true_f": f, "true_k1": k1,
           "focal": {g: (round(v["f"], 1), round(v["k1"], 4)) for g, v in d["groups"].items()}}
    solved = [im for im in d["images"] if im["R"] is not None and im["t"] is not None]
    rows = {v["label"]: [im for im in solved if im["id"].startswith(v["label"] + "_")] for v in fe["videos"]}
    rows["all"] = solved
    for lab, ims in rows.items():
        kfs = [k for v in fe["videos"] if lab in ("all", v["label"]) for k in v["keyframes"]]
        r = {"keyframes": len(kfs), "posed": len(ims)}
        e = rotation_errors([np.array(k["R_vanishing_points"]) for k in kfs], [true_pose(k["id"])[0] for k in kfs])
        r["vp_rot_deg"] = (float(np.median(e)), float(e.max()))
        if len(ims) >= 3:
            T = [true_pose(im["id"]) for im in ims]
            e = rotation_errors([np.array(im["R"]) for im in ims], [R for R, _ in T])
            src = np.array([-np.array(im["R"]).T @ np.array(im["t"]) for im in ims])
            dst = np.array([-R.T @ t for R, t in T])
            s, R, c = umeyama(src, dst)
            ce = np.linalg.norm(s * src @ R.T + c - dst, axis=1) * 100
            r.update(rot_deg=(float(np.median(e)), float(e.max())), centre_cm=(float(np.median(ce)), float(ce.max())),
                     extent_cm=float(np.linalg.norm(np.ptp(dst, axis=0)) * 100))
        out["videos"][lab] = r
    marks: dict[str, list] = {}
    for im in d["images"]:
        R, t = true_pose(im["id"])
        for pid, px in im["observations"].items():
            marks.setdefault(pid, []).append((R, t, px))
    for kind, test in (("cross", lambda p: p.startswith("x")), ("within", lambda p: not p.startswith("x"))):
        err = np.array([tie_error_px(m, f, w, h, k1) for p, m in marks.items() if test(p) and len(m) > 1])
        if len(err):
            out[kind + "_ties"] = {"n": len(err), "true_5px": int((err < 5).sum()), "median_px": float(np.median(err))}
    if "solve" in fe:
        out["rms_px"] = fe["solve"]["rms_px"]
        out["axis_sign_warnings"] = fe["solve"]["axis_sign_warnings"]
    out["pairs"] = [{k: p[k] for k in ("a", "b", "support", "quarters", "links", "joined_position")} for p in fe["pairs"]]
    return out


def show(name: str, o: dict) -> None:
    print(f"== {name}: true f {o['true_f']:.0f} k1 {o['true_k1']}; solved (f, k1) {o['focal']}; "
          f"RMS {o.get('rms_px', float('nan')):.2f} px; sign warnings {o.get('axis_sign_warnings')}")
    for p in o["pairs"]:
        print(f"   {p['a']}-{p['b']}: support {p['support']} links {p['links']} joined {p['joined_position']}")
    for lab, r in o["videos"].items():
        line = f"   {lab:<4} posed {r['posed']:>2}/{r['keyframes']:<2}  vp rot {r['vp_rot_deg'][0]:.2f}/{r['vp_rot_deg'][1]:.2f}"
        if "rot_deg" in r:
            line += (f"  solved rot {r['rot_deg'][0]:.2f}/{r['rot_deg'][1]:.2f} deg  centre {r['centre_cm'][0]:.1f}/"
                     f"{r['centre_cm'][1]:.1f} cm of {r['extent_cm']:.0f}")
        print(line)
    for k in ("within_ties", "cross_ties"):
        if k in o:
            print(f"   {k}: {o[k]['true_5px']}/{o[k]['n']} true (<5 px), median {o[k]['median_px']:.2f} px")


if __name__ == "__main__":
    vd = Path(sys.argv[-1])
    for p in sys.argv[1:-1]:
        show(Path(p).name, score(Path(p), vd))
