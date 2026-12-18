"""The overnight mixed-camera campaign, end to end, resumable.

    .venv-video\\Scripts\\python.exe tools\\synth\\overnight\\run_overnight.py [--cases A1_same_cam,...]
        [--root C:/Animation Studio/MultiSpy/projects/_synth_overnight] [--builds 2] [--stills-only]

Phases run strictly one after another and never overlap:

1. **render** -- one Blender process at a time, clips missing frames only.
   Before it starts, it waits until no solver is running anywhere on the
   machine (another session's msvideo build, run_matrix.py, a multispy solve):
   rendering beside a solve is what the user asked never to happen.
2. **encode** -- one clip at a time.
3. **build** -- at most ``--builds`` (default 2) msvideo builds at once, each
   case skipped if its ``frontend.json`` already holds a solve. Before it
   starts, it checks that no Blender process from this campaign is alive.
4. **score** -- every case against exact truth, written to
   ``ROOT/summary.md`` (the morning read) and ``ROOT/results.json``.

Everything is logged to ``ROOT/overnight.log``. Kill it at any point and run it
again: finished steps are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import spec  # noqa: E402

BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
PY = str(REPO / ".venv-video" / "Scripts" / "python.exe")
SOLVER_MARKERS = ("msvideo", "run_matrix", "multispy solve", "solve_once", ".venv-video")
"""Command-line fragments that mean a solver is running. ``.venv-video`` is on
the list because solves are also run as ``python -`` scripts, whose command
line names nothing else; any other process of that interpreter counts as busy.
``run_overnight.py`` itself is excluded by process id and by name."""

LOG: Path | None = None


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    if LOG:
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def processes() -> list[tuple[int, str, str]]:
    """(pid, name, command line) for every process, via CIM."""
    ps = ("Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.Name)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    rows = []
    for ln in out.splitlines():
        parts = ln.split("\t", 2)
        if len(parts) == 3 and parts[0].strip().isdigit():
            rows.append((int(parts[0]), parts[1], parts[2]))
    return rows


def solvers_running() -> list[str]:
    me = os.getpid()
    return [f"{pid} {cmd[:120]}" for pid, name, cmd in processes()
            if pid != me and name.lower().startswith("python") and any(m in cmd for m in SOLVER_MARKERS)
            and "run_overnight.py" not in cmd]


def campaign_blenders_running() -> list[str]:
    return [f"{pid} {cmd[:120]}" for pid, name, cmd in processes()
            if name.lower() == "blender.exe" and "overnight" in cmd]


def wait_until_no_solver(poll_s: int = 60) -> None:
    while True:
        busy = solvers_running()
        if not busy:
            return
        log(f"waiting to render: {len(busy)} solver process(es) running, e.g. {busy[0]}")
        time.sleep(poll_s)


def phase_render(root: Path, clips: list[str], stills: bool) -> None:
    out = root / ("stills" if stills else "render")
    todo = []
    for c in clips:
        n = int(spec.CLIPS[c][1] * spec.FPS)
        if stills or not ((out / f"{c}.json").exists() and len(list((out / c).glob("*.png"))) >= n):
            todo.append(c)
    if not todo:
        log("render: nothing to do")
        return
    wait_until_no_solver()
    log(f"render: {len(todo)} clip(s): {', '.join(todo)}")
    cmd = [BLENDER, "-b", "--factory-startup", "-P", str(HERE / "render.py"), "--", str(out.resolve()),
           "--clips", ",".join(todo)] + (["--stills"] if stills else [])
    with (root / "render.log").open("a", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f"render failed (exit {rc}); see {root / 'render.log'}")
    log("render: done")


def phase_encode(root: Path, clips: list[str]) -> None:
    log("encode: starting")
    rc = subprocess.run([PY, str(HERE / "encode_mixed.py"), str(root / "render"), str(root / "videos"),
                         "--clips", ",".join(clips)], cwd=REPO,
                        stdout=(root / "encode.log").open("a"), stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f"encode failed (exit {rc}); see {root / 'encode.log'}")
    log("encode: done")


def built(pdir: Path) -> bool:
    fe = pdir / "frontend.json"
    try:
        return "solve" in json.loads(fe.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def build_case(root: Path, name: str) -> tuple[str, float, int]:
    clips, extra, _ = spec.CASES[name]
    pdir = root / "runs" / name
    if built(pdir):
        return name, 0.0, 0
    pdir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "msvideo", "build", str(pdir), "--step", "1", *extra]
    for c in clips:
        cmd += ["--video", str(root / "videos" / f"{c}.mp4")]
    env = dict(os.environ, OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", MKL_NUM_THREADS="8")
    t = time.time()
    log(f"build {name}: starting ({len(clips)} clips)")
    with (pdir / "build.log").open("w") as fh:
        rc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
    log(f"build {name}: exit {rc} after {time.time() - t:.0f} s")
    return name, time.time() - t, rc


def phase_build(root: Path, cases: list[str], workers: int) -> None:
    left = campaign_blenders_running()
    if left:
        raise SystemExit(f"refusing to build while a campaign Blender is alive: {left}")
    with ThreadPoolExecutor(max(1, min(2, workers))) as ex:
        list(ex.map(lambda n: build_case(root, n), cases))


def phase_score(root: Path, cases: list[str]) -> None:
    from score_mixed import score, show, verdict
    results, lines = {}, [f"# Overnight mixed-camera run, {datetime.now():%Y-%m-%d %H:%M}", "",
                          f"Thresholds: {spec.THRESHOLDS}", "", "| case | verdict | why | expectation |",
                          "|---|---|---|---|"]
    detail = []
    for n in cases:
        pdir = root / "runs" / n
        try:
            o = score(pdir, root / "videos")
            if n in spec.EXPECT_NO_POSITION_JOIN:
                joined = [f"{p['a']}-{p['b']}" for p in o["pairs"] if p["joined_position"]]
                ok = not joined and not o.get("cross_ties")
                why = [] if ok else [f"joined in position: {', '.join(joined) or 'cross ties written'}"]
            else:
                ok, why = verdict(o)
            results[n] = o
            lines.append(f"| {n} | {'PASS' if ok else 'FAIL'} | {'; '.join(why) or '-'} | {spec.CASES[n][2]} |")
            detail.append("```\n" + show(n, o) + "\n```")
        except Exception as exc:  # noqa: BLE001 - one broken case must not hide the rest
            tail = (pdir / "build.log").read_text(errors="replace").strip().splitlines()[-3:] \
                if (pdir / "build.log").exists() else []
            lines.append(f"| {n} | ERROR | {type(exc).__name__}: {exc} | {spec.CASES[n][2]} |")
            detail.append(f"```\n{n}: build log ends:\n" + "\n".join(tail) + "\n```")
    (root / "results.json").write_text(json.dumps(results, indent=1))
    (root / "summary.md").write_text("\n".join(lines + ["", "## Detail", ""] + detail) + "\n", encoding="utf-8")
    log(f"score: written {root / 'summary.md'}")


def main() -> int:
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "projects" / "_synth_overnight"))
    ap.add_argument("--cases", default=",".join(spec.CASES))
    ap.add_argument("--builds", type=int, default=2)
    ap.add_argument("--stills-only", action="store_true", help="render 3 stills per clip to look at, then stop")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    LOG = root / "overnight.log"
    cases = a.cases.split(",")
    clips = sorted({c for n in cases for c in spec.CASES[n][0]})
    log(f"campaign: {len(cases)} case(s), {len(clips)} clip(s), root {root}")
    phase_render(root, clips, a.stills_only)
    if a.stills_only:
        return 0
    phase_encode(root, clips)
    phase_build(root, cases, a.builds)
    phase_score(root, cases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
