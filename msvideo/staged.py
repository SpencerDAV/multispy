"""Staged intrinsics: calibrate each clip alone, solve jointly locked, then polish.

Why staged. On the overnight mixed-camera case (nine clips, five unknown
cameras) each clip's own front-end focal was close -- the main lens came out at
1317-1332 px against a true 1324 -- but one joint solve with nine free focal
lengths and nine free k1 walked them to 1939 and 1985 px with k1 up to 1.6,
from an initialisation with 893 marks behind their camera. The ties were 96%
true; the joint solve diverged on its own. Each clip, solved alone, has far
fewer ways to go wrong: its own lines and its own parallax pin its own lens.
So:

1. **calibrate** -- every clip is solved on its own (its keyframes, its
   within-clip ties, no cross ties) and its camera group's focal and k1 read
   back. A clip that cannot place keyframes alone (a pure pan, say) keeps the
   front end's estimate, which for a pan is the rotation-based focal.
2. **joint, locked** -- the whole project is solved with every camera group's
   intrinsics locked at those values. The joint solve then only has to find
   poses and points, which is the part cross ties are good at.
3. **polish** -- the intrinsics the user left free are unlocked again and the
   bundle refined warm, from the locked answer rather than a fresh
   initialisation. That lets a clip whose own data could not pin its focal (a
   telephoto's vanishing points sit far outside its frame) borrow from the
   others, without handing the start back to a linear initialisation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from multispy.project import Project

LABEL_PREFIX = "auto:trk:"


@dataclass
class StagedSettings:
    enabled: bool = True
    min_posed: int = 3
    """A clip's own solve counts as a calibration only if it placed this many
    keyframes; fewer means it had no parallax to speak of."""
    polish: bool = True
    free_uncalibrated: bool = False
    """Off by default. On: a group none of whose clips could calibrate itself
    stays free in the joint solve instead of being locked at the front end's
    guess. That guess
    was 16% out on the overnight tele; locked there, none of its true ties
    could fit, and the rejection removed them. Joined to calibrated clips from
    a good start, the joint solve recovers it (3892 against 3920 px). Only
    when some other group did calibrate itself, though: with none (the
    overnight B4, two far clips from one spot) both focals drifted together,
    the tele to +6.3% and the poses to 1.05 deg, against +0.16% and 0.05 deg
    locked. And it costs frames: MultiSpy drops a frame whose lines cannot
    measure a focal when its group's focal is free (it keeps it when locked),
    so the overnight landscape clip lost 2 of 14. On C1 with the robust start,
    freeing gave 0.035 deg / 0.6 cm with 67 of 88 posed; locking 0.039 deg /
    0.9 cm with 69. Worth turning on once MultiSpy lends such a frame its
    group's focal instead of dropping it."""


@dataclass
class ClipCalibration:
    clip: str
    group: str
    f: float
    k1: float
    source: str
    """``"own solve"`` or ``"front end"``."""
    posed: int = 0
    of: int = 0
    rms_px: float | None = None
    front_end_f: float | None = None


@dataclass
class StagedInfo:
    clips: list[ClipCalibration] = field(default_factory=list)
    locked: dict[str, dict] = field(default_factory=dict)
    """Per group: the focal and k1 the joint solve was locked at."""
    polished: dict[str, dict] = field(default_factory=dict)
    """Per group: what the polish moved them to."""
    polish_note: str = ""


def clip_of(image_id: str) -> str:
    return image_id.split("_", 1)[0]


def _log(msg: str) -> None:
    print(f"[msvideo] {msg}", flush=True)


def calibrate_clips(project: Project, s: StagedSettings, max_iterations: int | None = None,
                    analytic_jac: bool = False, ftol: float | None = None) -> list[ClipCalibration]:
    """Solve every clip on its own and read back its camera group."""
    from multispy.solve import solve

    within = {p.id for p in project.points if (p.label or "").startswith(LABEL_PREFIX)}
    clips: dict[str, list] = {}
    for im in project.images:
        clips.setdefault(clip_of(im.id), []).append(im)
    out = []
    for clip, ims in clips.items():
        gids = {im.group for im in ims}
        assert len(gids) == 1, f"clip {clip} spans camera groups {gids}"
        gid = gids.pop()
        sub = Project(name=f"{project.name}-{clip}")
        sub.settings = copy.deepcopy(project.settings)
        sub.groups[gid] = copy.deepcopy(project.groups[gid])
        used: set[str] = set()
        for im in ims:
            c = copy.deepcopy(im)
            c.observations = {p: uv for p, uv in im.observations.items() if p in within}
            c.R = c.t = None
            used |= set(c.observations)
            sub.images.append(c)
        sub.points = [copy.deepcopy(p) for p in project.points if p.id in used]
        f0 = project.groups[gid].f
        rep = solve(sub, max_iterations=max_iterations, analytic_jac=analytic_jac, ftol=ftol)
        g = sub.groups[gid]
        if rep.ok and rep.n_images_positioned >= s.min_posed and g.f is not None:
            cal = ClipCalibration(clip, gid, float(g.f), float(g.k1), "own solve", rep.n_images_positioned,
                                  len(ims), float(rep.rms_reprojection_px), f0)
        else:
            cal = ClipCalibration(clip, gid, float(f0), float(project.groups[gid].k1), "front end",
                                  rep.n_images_positioned, len(ims), None, f0)
        _log(f"  {clip}: {cal.source}, f {cal.f:.1f} (front end {f0:.1f}), k1 {cal.k1:+.4f}, "
             f"{cal.posed}/{cal.of} posed")
        out.append(cal)
    return out


def lock_groups(project: Project, cals: list[ClipCalibration],
                free_uncalibrated: bool = False) -> tuple[dict, dict]:
    """Lock every camera group at its clips' calibration. Returns the values
    locked at and the user's own lock flags, for :func:`unlock_groups`. With
    ``free_uncalibrated``, a group with no clip that calibrated itself keeps
    the user's flags, if any other group's clips did calibrate themselves
    (see ``StagedSettings.free_uncalibrated``)."""
    by_group: dict[str, list[ClipCalibration]] = {}
    for c in cals:
        by_group.setdefault(c.group, []).append(c)
    locked, flags = {}, {}
    anchored = any(c.source == "own solve" for c in cals)
    for gid, cs in by_group.items():
        g = project.groups[gid]
        flags[gid] = (g.lock_focal, g.lock_k1)
        own = [c for c in cs if c.source == "own solve"]
        if not g.lock_focal and own:
            g.f = float(np.median([c.f for c in own]))
        if not g.lock_k1 and own:
            g.k1 = float(np.median([c.k1 for c in own]))
        if not own and free_uncalibrated and anchored:
            locked[gid] = {"f": g.f, "k1": g.k1, "from": "left free: no clip calibrated itself"}
            continue
        g.lock_focal, g.lock_k1 = True, True
        locked[gid] = {"f": g.f, "k1": g.k1, "from": [c.clip for c in own] or "front end"}
    return locked, flags


def unlock_groups(project: Project, flags: dict) -> bool:
    """Restore the user's lock flags. True if anything is now free."""
    free = False
    for gid, (lf, lk) in flags.items():
        g = project.groups[gid]
        g.lock_focal, g.lock_k1 = lf, lk
        free |= not lf or not lk
    return free


def polish(project: Project, locked_report, max_iterations: int | None = None, analytic_jac: bool = False,
           ftol: float | None = None):
    """Refine the locked joint answer with the free intrinsics free, warm.

    ``multispy.solve.solve`` always starts again from the control lines and a
    linear initialisation, which is exactly the start that diverged; this runs
    only its bundle adjustment, from the poses and points already in the
    project. The bundle's own two passes (measure, cull, answer) still run."""
    from multispy.geometry import Intrinsics
    from multispy.solve import SolveReport, _fill_statistics, bundle_adjust

    main = [iid for iid, r in locked_report.images.items() if r.positioned]
    have = {p.id: p for p in project.points}
    pids = [pid for pid, r in locked_report.points.items()
            if r.triangulated and pid in have and have[pid].xyz is not None]
    intr = {}
    for iid in main:
        im = project.image(iid)
        g = project.group_of(im)
        cx, cy = g.principal_point_for(im.width, im.height)
        intr[iid] = Intrinsics(f=g.f, cx=cx, cy=cy, k1=g.k1)
    rep = SolveReport()
    problem, x = bundle_adjust(project, intr, main, pids, rep, max_iterations=max_iterations,
                               analytic_jac=analytic_jac, ftol=ftol)
    _fill_statistics(project, problem, x, rep)
    rep.ok = True
    return rep
