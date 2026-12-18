"""Videos in, one MultiSpy project out.

Each video goes through ``single.process_video`` (phase 1: keyframes, labelled
control lines, tracked ties). With more than one, ``cross.py`` then matches
keyframes between videos, settles the quarter turn about vertical that
separates their labels, and adds tie points that cross between them. The
project is written through ``multispy.project`` and solved once headless, so
the report can say what came out -- including which videos ended up joined in
position, which only in orientation, and which not at all.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from multispy.project import CameraGroup, ImageView, Project, TiePoint

from . import cross as xv
from . import staged as st
from .single import VideoResult, VideoSettings, VideoSpec, process_video, save_keyframes

LABEL_PREFIX = "auto:trk:"
"""Within-video tie points. Every point this front end writes carries a prefix,
the way ``harvest.py`` does, so all of them can be found and removed at once."""
CROSS_PREFIX = "auto:xv:"
"""Tie points that cross between videos -- the only ones matched by appearance."""


@dataclass
class BuildSettings:
    video: VideoSettings = field(default_factory=VideoSettings)
    cross: xv.CrossSettings = field(default_factory=xv.CrossSettings)
    staged: st.StagedSettings = field(default_factory=st.StagedSettings)
    robust_start: bool = True
    """Start every joint solve that has cross-video ties from
    ``robust_start.robust_initialize`` instead of MultiSpy's linear
    initialisation, which false cross ties corrupt. On the overnight 9-clip
    case, the bundle warm-started from it reached 0.2 deg / 1.4 cm before any
    rejection, and judging the ties against that flagged 35 (33 false, 2 true)
    where the old start's state flagged 589-655 (about 560 of them true)."""
    warm_resolve: bool = True
    """Start each re-solve after a cross-tie rejection from the previous
    answer (``robust_start.warm_start``) rather than from scratch. Removing a
    few ties moves the answer very little, and the cold re-solve spent its full
    iteration budget walking back to it."""
    ftol: float | None = 1e-6
    """scipy's relative cost tolerance for every solve the build runs
    (``multispy.solve.solve(ftol=...)``); None is scipy's 1e-8. At 1e-8 the
    overnight 9-clip case's warm re-solves each ran their full 2 x 120
    iterations with the cost moving in its sixth figure. At 1e-6 they stop
    after 9-17 iterations; the whole solve stage went from 312 to 117 s with
    the poses, focals and rejected ties unchanged against truth (0.037 deg /
    1.0 cm either way). 1e-5 also matched truth, at 73 s; 1e-6 is the margin."""
    analytic_jacobian: bool = True
    """Closed-form Jacobian for every solve (``multispy/jacobian.py``) instead
    of scipy's finite differences: 22x faster per Jacobian on the standing-clip
    case, and more exact -- near a camera the finite differences' default step
    was 5% out where the analytic value matched a fine step to eight figures."""
    max_iterations: int | None = 120
    """Exact cap on solver iterations per call, for every solve the build runs
    (``multispy.solve.solve(max_iterations=...)``); None is MultiSpy's own
    budget. That budget is ``iterations x (column groups + 1)`` real
    iterations, since scipy's ``trf`` leaves the finite-difference Jacobian
    calls out of ``nfev``: 1920 per call on the overnight 9-clip case. Its
    joint solve kept going through all of them with the cost falling 0.04%
    and the poses not moving at all; capped at 120, its solve stage took 27
    instead of 103 minutes and came out more accurate (0.047 against 0.066 deg
    median, 0.6 against 1.2 cm). MultiSpy keeps its own default because its
    hand-clicked worst cases do need the long tail -- see ``bundle_adjust``."""
    same_camera: bool = False
    """Every clip shot on one lens at one zoom: share a single camera group.
    On the synthetic hall, two walking clips with the focal free each drifted
    to their own wrong answer (1135 and 824 px against 1000) when grouped
    separately; see ``docs/multispy-video-frontend.md``."""


def _log(msg: str) -> None:
    print(f"[msvideo] {msg}", flush=True)


def build(specs: list[VideoSpec], project_dir: str | Path, s: BuildSettings, run_solve: bool = True) -> dict:
    t0 = time.time()
    project_dir = Path(project_dir)
    photos = project_dir / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    vs = s.video
    up = vs.axis.up_axis

    videos: list[VideoResult] = []
    for spec in specs:
        vr = process_video(spec, vs, project_dir)
        save_keyframes(vr, photos, vs)
        videos.append(vr)

    # ---- join the videos
    pairs: dict[tuple[int, int], xv.PairResult] = {}
    matches: dict[tuple[int, int], list] = {}
    for i, j in combinations(range(len(videos)), 2):
        _log(f"matching {videos[i].label} x {videos[j].label} "
             f"({len(videos[i].keys)} x {len(videos[j].keys)} keyframes)")
        pr, kept = xv.match_videos(videos[i], videos[j], up, s.cross, seed=i * 31 + j)
        pairs[(i, j)] = pr
        if kept:
            matches[(i, j)] = kept
        _log(f"  support per quarter turn {pr.support}, margin {pr.margin:.1f}: "
             + (f"{pr.quarters * 90} deg" if pr.quarters is not None else pr.note))
    M = xv.resolve_yaws(videos, pairs, up) if len(videos) > 1 else {0: np.eye(3)}
    for vi, vr in enumerate(videos):
        if vi in M:
            vr.rotate_world(M[vi], vs)
            # quarter turns, read back for the report
            c = M[vi][(up + 1) % 3, (up + 1) % 3]
            sn = M[vi][(up + 2) % 3, (up + 1) % 3]
            vr.yaw_quarters = int(round(np.degrees(np.arctan2(sn, c)) / 90)) % 4
        else:
            vr.yaw_quarters = None
    cross_ties, links = ([], {})
    if matches:
        matches = {p: m for p, m in matches.items() if p[0] in M and p[1] in M}
        cross_ties, links = xv.build_cross_ties(videos, matches, s.cross)
        _log(f"cross-tie funnel: {getattr(xv.build_cross_ties, 'last_stats', {})}")
    for (i, j), pr in pairs.items():
        pr.links = links.get((i, j), 0)
        pr.joined_position = any({i, j} <= {vi for vi, _ in t.obs} for t in cross_ties)
    # A clip joined to another in position gets its depth from the cross ties,
    # whose rays open 5-45 deg. Its own weakest ties then do more harm than good:
    # on two real inspection-cell clips, within-clip ties at 2-4 deg (about 5% of them
    # false, against well under 1% on the synthetic hall) left MultiSpy's linear
    # initialisation ill-conditioned with 817 observations behind their camera,
    # and the bundle flipped cameras. Cross ties alone solved at 0.14 deg;
    # adding back only the within ties at 4 deg or more gave 0.12 deg, 0.78%.
    joined = {vi for t in cross_ties for vi, _ in t.obs}
    for vi in joined:
        vr = videos[vi]
        before = len(vr.ties)
        vr.ties = [t for t in vr.ties if t.ray_angle_deg >= s.cross.within_gate_when_joined_deg]
        _log(f"{vr.label}: joined in position, so within-clip ties need "
             f"{s.cross.within_gate_when_joined_deg} deg: {before} -> {len(vr.ties)}")
    if len(videos) > 1:
        _log(f"cross-video tie points: {len(cross_ties)} kept")

    # ---- the project
    project = Project(name=project_dir.name)
    by_id: dict[str, ImageView] = {}
    if s.same_camera:
        # One phone, one lens, one zoom: one focal constrained by every clip,
        # started from the median of the clips' own estimates.
        f0 = float(np.median([vr.focal for vr in videos]))
        project.groups["cam"] = CameraGroup(id="cam", f=f0, k1=vs.k1, lock_focal=videos[0].lock_focal,
                                            lock_k1=vs.lock_k1)
    for vr in videos:
        gid = "cam" if s.same_camera else vr.label
        if not s.same_camera:
            project.groups[gid] = CameraGroup(id=gid, f=vr.focal, k1=vs.k1, lock_focal=vr.lock_focal,
                                              lock_k1=vs.lock_k1)
        for k in vr.keys:
            im = ImageView(id=vr.image_id(k), path=f"photos/{vr.photo_name(k)}", width=vr.ts.width,
                           height=vr.ts.height, group=gid, axis_lines=vr.lines_for(k, vs))
            project.images.append(im)
            by_id[im.id] = im
    n_within = 0
    for vi, vr in enumerate(videos):
        for t in vr.ties:
            # A cross tie and a within-clip tie may name the same physical
            # point; that costs a duplicate point, never a wrong one.
            pid = f"{vr.label}t{t.tid}"
            project.points.append(TiePoint(id=pid, label=f"{LABEL_PREFIX}{vr.label}:{t.tid}"))
            for k, (x, y) in t.obs.items():
                by_id[vr.image_id(k)].observations[pid] = [float(x), float(y)]
            n_within += 1
    for n, t in enumerate(cross_ties):
        pid = f"x{n}"
        project.points.append(TiePoint(id=pid, label=f"{CROSS_PREFIX}{n}"))
        for (vi, k), (x, y) in t.obs.items():
            by_id[videos[vi].image_id(k)].observations[pid] = [float(x), float(y)]
    path = project.save(project_dir / "project.multispy")

    summary = {
        "settings": asdict(s),
        "videos": [_video_summary(vr) for vr in videos],
        "pairs": [asdict(pr) for pr in pairs.values()],
        "cross_ties": len(cross_ties),
        "within_ties": n_within,
        "cross_ray_angle_deg_quantiles": (np.percentile([t.ray_angle_deg for t in cross_ties], [10, 50, 90])
                                          .round(2).tolist() if cross_ties else []),
    }

    if run_solve:
        report = solve_project(project, s, summary)
        project.save(path)
        sign = [w for w in report.warnings if "axis" in w.lower()
                and any(x in w.lower() for x in ("sign", "handed", "opposite"))]
        placed = {im.id for im in project.images if im.R is not None and im.t is not None}
        summary["solve"] = {
            "ok": report.ok, "posed": report.n_images_positioned, "of": len(project.images),
            "posed_per_video": {vr.label: sum(vr.image_id(k) in placed for k in vr.keys) for vr in videos},
            "points": report.n_points_triangulated, "rms_px": report.rms_reprojection_px,
            "line_rms_px": report.rms_line_px, "focals": report.focals,
            "messages": report.messages, "warnings": report.warnings, "axis_sign_warnings": len(sign),
        }
        _log(f"solve: {report.n_images_positioned}/{len(project.images)} posed "
             f"({summary['solve']['posed_per_video']}), {report.n_points_triangulated} points, "
             f"RMS {report.rms_reprojection_px:.2f} px, lines {report.rms_line_px:.2f} px, "
             f"{len(report.warnings)} warning(s), {len(sign)} about axis signs")
    summary["seconds"] = round(time.time() - t0, 1)
    (project_dir / "frontend.json").write_text(json.dumps(summary, indent=1, default=_jsonable), encoding="utf-8")
    (project_dir / "frontend-report.md").write_text(render_report(summary), encoding="utf-8")
    return summary


def solve_project(project: Project, s: BuildSettings, summary: dict):
    """Solve the written project; staged when more than one clip and any
    intrinsic is free (see ``staged.py``). Fills ``summary`` in place."""
    from multispy.solve import initialize_structure, solve

    clips = {st.clip_of(im.id) for im in project.images}
    free = any(not g.lock_focal or not g.lock_k1 for g in project.groups.values())
    staged = s.staged.enabled and len(clips) > 1 and free
    flags = {}
    if staged:
        _log("staged intrinsics: calibrating each clip on its own")
        t0 = time.time()
        cals = st.calibrate_clips(project, s.staged, s.max_iterations, s.analytic_jacobian, s.ftol)
        _log(f"  per-clip solves took {time.time() - t0:.0f} s")
        locked, flags = st.lock_groups(project, cals, s.staged.free_uncalibrated)
        summary["staged"] = {"clips": [asdict(c) for c in cals], "locked": locked}
        _log(f"solving jointly with intrinsics locked: "
             + ", ".join(f"{g} f {v['f']:.1f} k1 {v['k1']:+.4f}" for g, v in locked.items()))
    else:
        _log("solving")
    from .robust_start import robust_initialize, snapshot_solution, warm_start

    has_cross = any(p.id.startswith("x") for p in project.points)
    start = robust_initialize if (s.robust_start and has_cross) else None
    t0 = time.time()
    # The screen exists for MultiSpy's own start; with the robust start the
    # solve's own state is good enough to judge the ties by.
    screened = [] if start else screen_cross_ties(project, s.cross, s.analytic_jacobian)
    summary["cross_screened"] = screened
    if screened:
        _log(f"  screen ({time.time() - t0:.0f} s) dropped {len(screened)} cross-video tie point(s) a short "
             "solve could not fit")
    t0 = time.time()
    report = solve(project, max_iterations=s.max_iterations, start=start,
                       analytic_jac=s.analytic_jacobian, ftol=s.ftol)
    _log(f"  solved in {time.time() - t0:.0f} s")
    # Every rejection is followed by a re-solve, so the last thing to touch the
    # project is always a solve. It used to reject once more after the final
    # re-solve and stop there: the saved project then held fewer ties than its
    # solution was made from, and a clip whose last cross ties went in that
    # final pass kept a pose nothing supported any more -- which the polish
    # then refined with nothing holding it, to 80 km out on the overnight C1.
    rejected = []
    for rnd in range(3):
        bad = reject_cross_outliers(project, report, s.cross)[0]
        if not bad:
            break
        rejected.append(bad)
        _log(f"  dropped {len(bad)} cross-video tie point(s) the solve could not fit; re-solving")
        t0 = time.time()
        cold = start or initialize_structure
        again = warm_start(snapshot_solution(project, report), cold) if s.warm_resolve else start
        report = solve(project, max_iterations=s.max_iterations, start=again,
                       analytic_jac=s.analytic_jacobian, ftol=s.ftol)
        _log(f"  re-solved in {time.time() - t0:.0f} s")
    summary["cross_rejected_after_solve"] = rejected
    stale = clear_unplaced_positions(project, report)
    if stale:
        _log(f"  {stale} keyframe(s) lost their last link to the solved group in the re-solve; "
             "their old positions are cleared (rotations kept)")
    if staged:
        summary["staged"]["locked_solve"] = {
            "posed": report.n_images_positioned, "rms_px": report.rms_reprojection_px,
            "line_rms_px": report.rms_line_px}
        if st.unlock_groups(project, flags) and s.staged.polish and report.ok:
            _log("polishing with the free intrinsics unlocked, from the locked answer")
            before = {g: (project.groups[g].f, project.groups[g].k1) for g in flags}
            t0 = time.time()
            pol = st.polish(project, report, s.max_iterations, s.analytic_jacobian, s.ftol)
            _log(f"  polish took {time.time() - t0:.0f} s")
            pol.messages = ([f"[locked joint solve] {m}" for m in report.messages]
                            + [f"[polish] {m}" for m in pol.messages])
            pol.warnings = report.warnings + [f"[polish] {w}" for w in pol.warnings]
            summary["staged"]["polished"] = {
                g: {"f_before": before[g][0], "f": project.groups[g].f,
                    "k1_before": before[g][1], "k1": project.groups[g].k1} for g in flags}
            _log("  polish moved: " + ", ".join(
                f"{g} f {before[g][0]:.1f}->{project.groups[g].f:.1f} k1 {before[g][1]:+.4f}->"
                f"{project.groups[g].k1:+.4f}" for g in flags))
            report = pol
    return report


def clear_unplaced_positions(project: Project, report) -> int:
    """Drop the position of every keyframe the latest solve did not place.

    ``multispy.solve`` writes positions only for the connected group it solved
    and leaves every other image's ``t`` as it found it. After
    :func:`reject_cross_outliers` removes a clip's last cross ties, the re-solve
    no longer reaches that clip -- and its keyframes keep the positions from the
    round before, which look exactly like a solve. On the overnight worst case
    that was a whole close-range clip sitting 10 m out, counted as posed."""
    n = 0
    for im in project.images:
        r = report.images.get(im.id)
        if im.t is not None and not (r is not None and r.positioned):
            im.t = None
            n += 1
    return n


def reject_cross_outliers(project: Project, report, s: xv.CrossSettings) -> list[list[str]]:
    """Remove cross-video tie points the solve fits far worse than their peers.

    The checks before the solve -- confirmation by two keyframe pairs, one track
    per clip -- leave about 1% false. That is enough: one false tie that spans
    a dozen keyframes drags its whole clip, and the solve's own outlier pass,
    running from that dragged state, then culls good marks instead. Measured
    on three standing clips of the synthetic hall: a single false tie at 441 px
    held a clip 1.1 deg off, with 329 marks culled. The threshold is relative to
    the other cross ties, so a solve that is honestly loose everywhere loses
    nothing. Returns one list of removed ids, for the report.
    """
    pts = {pid: p for pid, p in report.points.items() if pid.startswith("x") and p.triangulated}
    if len(pts) < 10:
        return [[]]
    med = float(np.median([p.max_px for p in pts.values()]))
    thr = max(s.post_solve_max_px, s.post_solve_factor * med)
    bad = {pid for pid, p in pts.items() if p.max_px > thr}
    # The solve's own outlier pass may already have culled a false tie's marks,
    # so its remaining residual looks fine -- but the bundle was dragged before
    # the cull and the second pass may not recover (on the synthetic standing
    # clips it hit the iteration limit with a clip still 1.1 deg off). A cross
    # tie that lost a good share of its marks is removed too; the re-solve then
    # starts from a fresh initialisation without it. `n_observations` counts
    # only the marks the solve kept.
    marks: dict[str, int] = {}
    for im in project.images:
        if im.R is None:
            continue
        for pid in im.observations:
            if pid.startswith("x"):
                marks[pid] = marks.get(pid, 0) + 1
    for pid, n in marks.items():
        kept = report.points[pid].n_observations if pid in report.points else 0
        if n - kept >= max(2, 0.3 * n):
            bad.add(pid)
    # A clip the rejection leaves hanging by a few cross ties is detached: see
    # CrossSettings.min_links_after_solve. Repeated, because detaching one clip
    # can leave another short.
    clip = lambda iid: iid.split("_", 1)[0]  # noqa: E731
    seen: dict[str, set[str]] = {}
    for im in project.images:
        for pid in im.observations:
            if pid.startswith("x") and pid not in bad:
                seen.setdefault(pid, set()).add(clip(im.id))
    while True:
        per_clip: dict[str, set[str]] = {}
        for pid, cl in seen.items():
            if len(cl) > 1:
                for c in cl:
                    per_clip.setdefault(c, set()).add(pid)
        short = {c: ps for c, ps in per_clip.items() if len(ps) < s.min_links_after_solve}
        if not short:
            break
        for ps in short.values():
            bad |= ps
            for pid in ps:
                seen.pop(pid, None)
    bad = sorted(bad)
    drop_points(project, bad)
    return [bad]


def drop_points(project: Project, ids) -> None:
    """Remove tie points and every mark on them."""
    drop = set(ids)
    if not drop:
        return
    project.points = [p for p in project.points if p.id not in drop]
    for im in project.images:
        for pid in drop:
            im.observations.pop(pid, None)


def screen_cross_ties(project: Project, s: xv.CrossSettings, analytic_jac: bool = False) -> list[str]:
    """Find false cross ties with a short solve on a copy, and drop them.

    The real solve then starts from exactly the state it would have had, minus
    those ties. See ``CrossSettings.screen_max_iterations`` for why: a solve that
    still carries them can grind through MultiSpy's whole iteration budget.
    The post-solve rejection still runs afterwards, so anything the screen
    misses is caught there as before."""
    from multispy.solve import solve

    if s.screen_max_iterations <= 0 or not any(p.id.startswith("x") for p in project.points):
        return []
    trial = copy.deepcopy(project)
    rep = solve(trial, max_iterations=s.screen_max_iterations, analytic_jac=analytic_jac)
    bad = reject_cross_outliers(trial, rep, s)[0]
    drop_points(project, bad)
    return bad


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _video_summary(vr: VideoResult) -> dict:
    ties = vr.ties
    return {
        "label": vr.label, "video": str(vr.spec.path), "start": vr.spec.start, "end": vr.spec.end,
        "frames": len(vr.ts.frames), "focal": vr.focal_info,
        "reference_frame": vr.frame_idx(vr.ref_k),
        "anchored_frames": sum(fa.anchored for fa in vr.frame_axes),
        "eligible_frames": int(vr.eligible.sum()),
        "yaw_quarters": vr.yaw_quarters,
        "up": {k: v for k, v in vr.up_info.items() if k != "M"},
        "keyframes": [
            {"id": vr.image_id(k), "frame": vr.frame_idx(k), "sharp_rel": round(float(vr.sharp_rel[k]), 3),
             "anchor_residual_deg": round(vr.frame_axes[k].residual_deg, 3),
             "anchor_jump_deg": round(vr.frame_axes[k].jump_deg, 3),
             "ties": vr.tie_rep.per_keyframe.get(k, 0),
             "R_vanishing_points": vr.frame_axes[k].R.tolist()}
            for k in vr.keys
        ],
        "ties": {"candidates": vr.tie_rep.candidates, "failed_verification": vr.tie_rep.failed_verification,
                 "low_parallax": vr.tie_rep.low_parallax, "kept": vr.tie_rep.kept,
                 "keyframes_without_ties": [vr.frame_idx(k) for k in vr.keys if vr.tie_rep.per_keyframe.get(k, 0) < 2],
                 "ray_angle_deg_quantiles": (np.percentile([t.ray_angle_deg for t in ties], [10, 50, 90])
                                             .round(2).tolist() if ties else [])},
    }


def render_report(s: dict) -> str:
    out = ["# msvideo build", ""]
    for v in s["videos"]:
        f = v["focal"]
        rng = f"{v['start']}..{v['end'] if v['end'] is not None else 'end'}"
        yaw = ("reference frame" if v["yaw_quarters"] == 0 and v is s["videos"][0]
               else f"turned {v['yaw_quarters'] * 90} deg into the shared frame" if v["yaw_quarters"] is not None
               else "**orientation not joined to the others**")
        out += [
            f"## {v['label']}: {Path(v['video']).name} frames {rng}",
            "",
            f"- {v['frames']} frames tracked; tracking lost hold at {len(f['tracking_breaks_at_frame'])} step(s)",
            f"- focal written {f['written']:.1f} px ({f['note']}). Estimates: rotations "
            f"{f['from_rotations'] and round(f['from_rotations'], 1)}, vanishing points "
            f"{f['from_vanishing_points'] and round(f['from_vanishing_points'], 1)}",
            f"- labels from frame {v['reference_frame']}; {v['anchored_frames']} frames anchored; {yaw}",
            f"- {len(v['keyframes'])} keyframes; {v['ties']['kept']} within-video tie points "
            f"({v['ties']['low_parallax']} tracks dropped for no parallax)",
        ]
        if v["ties"]["keyframes_without_ties"]:
            out.append(f"- **keyframes with no tie carrying parallax:** {v['ties']['keyframes_without_ties']} -- "
                       "the camera only turned there; MultiSpy will solve their rotation and leave them unplaced")
        out.append("")
    if s["pairs"]:
        out += ["## Between videos", "",
                "| pair | keyframe pairs matched | support per quarter turn | turn | tie points with parallax | joined |",
                "|---|---|---|---|---|---|"]
        for p in s["pairs"]:
            joined = "**position**" if p["joined_position"] else ("orientation only" if p["quarters"] is not None
                                                                  else "no")
            turn = f"{p['quarters'] * 90} deg" if p["quarters"] is not None else p["note"]
            out.append(f"| {p['a']}-{p['b']} | {p['matched_pairs']}/{p['keyframe_pairs']} | {p['support']} | "
                       f"{turn} | {p['links']} | {joined} |")
        out += ["", f"{s['cross_ties']} cross-video tie points kept (ray angle 10/50/90%: "
                f"{s['cross_ray_angle_deg_quantiles']} deg). These are the only points matched by appearance: "
                "repeated identical hardware in parallel bays can fake a link, so check the solve's culled marks.",
                ""]
    if "solve" in s:
        v = s["solve"]
        out += ["## Solve", "",
                f"- posed {v['posed']} of {v['of']} keyframes ({v['posed_per_video']}), {v['points']} points",
                f"- reprojection RMS {v['rms_px']:.2f} px, control-line RMS {v['line_rms_px']:.2f} px",
                f"- focal per group: {v['focals']}",
                f"- axis-sign / handedness warnings: **{v['axis_sign_warnings']}**"]
        stg = s.get("staged")
        if stg:
            out.append("- staged intrinsics: each clip calibrated alone, joint solve locked, then polished:")
            pol = stg.get("polished", {})
            for c in stg["clips"]:
                out.append(f"  - {c['clip']}: {c['source']}, f {c['f']:.1f} (front end {c['front_end_f']:.1f}), "
                           f"k1 {c['k1']:+.4f}, {c['posed']}/{c['of']} posed alone")
            for g, pv in pol.items():
                out.append(f"  - group {g}: polish f {pv['f_before']:.1f} -> {pv['f']:.1f}, "
                           f"k1 {pv['k1_before']:+.4f} -> {pv['k1']:+.4f}")
        scr = s.get("cross_screened") or []
        if scr:
            out.append(f"- cross-video tie points dropped by a short screening solve before the real one: "
                       f"{', '.join(scr)}")
        rej = s.get("cross_rejected_after_solve") or []
        if rej:
            out.append(f"- cross-video tie points removed after the solve and re-solved without: "
                       f"{', '.join(', '.join(r) for r in rej)}")
        if v["messages"] or v["warnings"]:
            out += ["", "From the solve:", ""] + [f"- {m}" for m in v["messages"] + v["warnings"]]
    out += ["", f"Built in {s['seconds']} s.", ""]
    return "\n".join(out)
