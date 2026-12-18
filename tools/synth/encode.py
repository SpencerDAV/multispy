"""Rendered pinhole frames -> phone-like videos with known distortion.

    .venv-video\\Scripts\\python.exe tools\\synth\\encode.py RENDER_DIR OUT_DIR [--k1 0.011] [--noise 2.0]

Distortion is applied here rather than in Blender so it is exactly the model
MultiSpy and COLMAP's SIMPLE_RADIAL use -- ``x_d = x_u (1 + k1 r_u^2)`` -- and
so one render yields several lenses. ``k1`` must be >= 0: a negative one would
need pixels from outside the rendered frame.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


def distortion_maps(w: int, h: int, f: float, k1: float) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel of the distorted image, where to read the pinhole one (OpenCV pixels)."""
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xd, yd = (u - w / 2) / f, (v - h / 2) / f
    rd = np.hypot(xd, yd)
    ru = rd.copy()
    for _ in range(12):  # Newton on ru (1 + k1 ru^2) = rd
        ru -= (ru * (1 + k1 * ru ** 2) - rd) / (1 + 3 * k1 * ru ** 2)
    s = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
    return ((xd * s * f + w / 2 - 0.5).astype(np.float32), (yd * s * f + h / 2 - 0.5).astype(np.float32))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("render")
    ap.add_argument("out")
    ap.add_argument("--k1", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=2.0, help="sensor noise, grey levels")
    a = ap.parse_args()
    if a.k1 < 0:
        ap.error("k1 must be >= 0")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for tj in sorted(Path(a.render).glob("*.json")):
        truth = json.loads(tj.read_text())
        if "frames" not in truth:  # bodies.json: where the CAD was hung
            continue
        w, h, clip = truth["width"], truth["height"], truth["clip"]
        mx, my = distortion_maps(w, h, truth["f"], a.k1)
        rng = np.random.default_rng(0)
        p = subprocess.Popen(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", str(truth["fps"]), "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
             str(out / f"{clip}.mp4")], stdin=subprocess.PIPE)
        for fr in truth["frames"]:
            img = cv2.imread(str(Path(a.render) / clip / f"{fr['frame']:06d}.png"))
            if a.k1:
                img = cv2.remap(img, mx, my, cv2.INTER_CUBIC)
            img = img + rng.normal(0, a.noise, img.shape).astype(np.float32)
            p.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
        p.stdin.close()
        if p.wait():
            raise SystemExit(f"ffmpeg failed on {clip}")
        truth["k1"] = a.k1
        (out / f"{clip}.json").write_text(json.dumps(truth))
        print(f"{clip}: {len(truth['frames'])} frames, k1 {a.k1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
