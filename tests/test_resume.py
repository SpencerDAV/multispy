"""Starting a solve from the solution already in the project.

Run: python tests/test_resume.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import multispy.solve as ms  # noqa: E402
from multispy.project import Project  # noqa: E402
from test_synthetic import build_project  # noqa: E402


def centres(p):
    """Camera centres up to the origin and scale, which this scene leaves free."""
    c = {im.id: -im.R.T @ im.t for im in p.images if im.t is not None}
    a = np.array(list(c.values()))
    return {k: (v - a.mean(0)) / np.linalg.norm(a - a.mean(0)) for k, v in c.items()}


def solved():
    p, *_ = build_project()
    assert ms.solve(p).ok
    return p


def fresh_starts(fn):
    """How many times ``fn`` fell back on the linear start."""
    real, n = ms.initialize_structure, []
    ms.initialize_structure = lambda *a, **k: (n.append(1), real(*a, **k))[1]
    try:
        out = fn()
    finally:
        ms.initialize_structure = real
    return len(n), out


def test_it_is_off_unless_asked_for():
    p = solved()
    assert not p.settings.resume_solve
    n, r = fresh_starts(lambda: ms.solve(p))
    assert n == 1 and not any("resumed" in m for m in r.messages)


def test_it_resumes_and_lands_in_the_same_place():
    p = solved()
    want = centres(p)
    p.settings.resume_solve = True
    p = Project.from_dict(p.to_dict(), path=p.path)
    assert p.settings.resume_solve, "the choice did not survive the file"
    rng = np.random.default_rng(0)
    for im in p.images:
        im.t = im.t + rng.normal(0, 0.03, 3)
    n, r = fresh_starts(lambda: ms.solve(p))
    assert n == 0 and r.ok and any("resumed" in m for m in r.messages)
    got = centres(p)
    worst = max(np.linalg.norm(got[k] - want[k]) for k in want)
    assert worst < 0.005, worst


def test_a_photo_with_no_position_sends_it_back_to_the_start():
    p = solved()
    p.settings.resume_solve = True
    p.images[0].t = None
    n, r = fresh_starts(lambda: ms.solve(p))
    assert n == 1 and r.ok and any("could not resume" in w for w in r.warnings)
    assert p.images[0].t is not None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
