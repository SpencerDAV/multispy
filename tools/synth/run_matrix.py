"""Build every synthetic case and score it.

    .venv-video\\Scripts\\python.exe tools\\synth\\run_matrix.py SYNTH_DIR [case ...]

``SYNTH_DIR/k0`` and ``SYNTH_DIR/k1`` hold the videos from ``encode.py``.
Cases run three at a time; each build's log sits beside its project.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from score import score, show  # noqa: E402

F = ["--focal", "1000"]
CASES = {
    # name: (video set, clips, extra arguments, what should happen)
    "walk1": ("k0", ["walk_a"], F, "solves"),
    "stand1": ("k0", ["stand_a"], F, "rotations solve; positions weak, ~20 cm of baseline"),
    "walk2": ("k0", ["walk_a", "walk_b"], F, "joins"),
    "stand3": ("k0", ["stand_a", "stand_b", "stand_c"], F, "joins: the real use case"),
    "all5": ("k0", ["walk_a", "walk_b", "stand_a", "stand_b", "stand_c"], F, "joins"),
    "disjoint": ("k0", ["walk_a", "bay_3"], F, "refuses: no shared scene"),
    "bays": ("k0", ["bay_1", "bay_3"], F, "should refuse: identical equipment, different place"),
    "focal_k0": ("k0", ["walk_a", "walk_b"], [], "f -> 1000 with no distortion to blame"),
    "focal_k1": ("k1", ["walk_a", "walk_b"], [], "is f biased when k1 is wrongly locked at 0?"),
    "focal_k1_free": ("k1", ["walk_a", "walk_b"], ["--free-k1"], "f -> 1000, k1 -> 0.011"),
    "focal_k0_shared": ("k0", ["walk_a", "walk_b"], ["--same-camera"], "f -> 1000 from both clips at once"),
    "stand3_free": ("k1", ["stand_a", "stand_b", "stand_c"], ["--same-camera", "--free-k1"],
                    "the realistic case: one phone, focal and distortion unknown"),
}


def run(base: Path, name: str) -> float:
    vids, clips, extra, _ = CASES[name]
    pdir = base / "runs" / name
    pdir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "msvideo", "build", str(pdir), "--step", "1", *extra]
    for c in clips:
        cmd += ["--video", str(base / vids / f"{c}.mp4")]
    t = time.time()
    with (pdir / "build.log").open("w") as fh:
        subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    return time.time() - t


def main() -> int:
    base = Path(sys.argv[1]).resolve()
    names = sys.argv[2:] or list(CASES)
    with ThreadPoolExecutor(3) as ex:
        times = dict(zip(names, ex.map(lambda n: run(base, n), names)))
    results = {}
    for n in names:
        print(f"\n[{n}] expected: {CASES[n][3]}   ({times[n]:.0f} s)")
        try:
            results[n] = score(base / "runs" / n, base / CASES[n][0])
            show(n, results[n])
        except Exception as exc:  # noqa: BLE001 - one failed case must not hide the rest
            log = (base / "runs" / n / "build.log").read_text(errors="replace").strip().splitlines()
            print(f"   FAILED ({type(exc).__name__}: {exc}); log ends: {log[-1] if log else 'empty'}")
    (base / "runs" / "results.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
