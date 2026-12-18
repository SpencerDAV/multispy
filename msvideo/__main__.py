"""Command line.

    python -m msvideo build <project_dir> --video a.mp4 [--video b.mp4@1200:3400 ...]
                            [--step 5] [--focal F] [--k1 K] [--free-k1] [--no-solve]

Each ``--video`` is one clip, optionally with a frame range as ``@START:END``.
Every clip gets its own camera group; with more than one, keyframes are matched
between clips and the clips joined where the evidence allows.

Run from the MultiSpy folder with the video venv, so ``multispy`` imports:

    .venv-video\\Scripts\\python.exe -m msvideo build projects\\mine --video a.mp4 --video b.mp4
"""

from __future__ import annotations

import argparse
import sys

from .build import BuildSettings, build
from .single import VideoSpec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="msvideo")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="one or more videos -> one MultiSpy project")
    b.add_argument("project_dir")
    b.add_argument("--video", required=True, action="append",
                   help="clip path, optionally with a frame range: clip.mp4@START:END; repeat for more clips")
    b.add_argument("--step", type=int, default=5, help="track every Nth decoded frame")
    b.add_argument("--focal", type=float, default=None, help="known focal in px; locks every group")
    b.add_argument("--k1", type=float, default=0.0)
    b.add_argument("--free-k1", action="store_true", help="let the bundle refine radial distortion")
    b.add_argument("--up-axis", type=int, default=2, choices=(0, 1, 2))
    b.add_argument("--rot-step", type=float, default=None, help="degrees between keyframes")
    b.add_argument("--min-parallax", type=float, default=None,
                   help="drop tie tracks whose rays never open wider than this (deg)")
    b.add_argument("--same-camera", action="store_true",
                   help="all clips shot on one lens at one zoom: share one camera group")
    b.add_argument("--accept-ambiguous", action="store_true",
                   help="join clips whose matches all agree but could also be two identical bays. Only when you "
                        "have seen the same thing in both")
    b.add_argument("--no-staged", action="store_true",
                   help="solve every clip's intrinsics jointly from the start instead of calibrating each clip "
                        "alone, locking, then polishing (see msvideo/staged.py)")
    b.add_argument("--no-solve", action="store_true")
    a = p.parse_args(argv)

    s = BuildSettings(same_camera=a.same_camera)
    s.staged.enabled = not a.no_staged
    s.cross.accept_ambiguous = a.accept_ambiguous
    v = s.video
    v.step, v.focal, v.k1, v.lock_k1 = a.step, a.focal, a.k1, not a.free_k1
    v.axis.up_axis = a.up_axis
    if a.rot_step:
        v.keyframes.rot_step_deg = a.rot_step
    if a.min_parallax is not None:
        v.ties.min_ray_angle_deg = a.min_parallax
        s.cross.min_ray_angle_deg = a.min_parallax
    specs = [VideoSpec.parse(text, f"v{i}") for i, text in enumerate(a.video)]
    build(specs, a.project_dir, s, run_solve=not a.no_solve)
    return 0


if __name__ == "__main__":
    sys.exit(main())
