"""Overnight renders -> videos, each with its own camera's distortion.

    .venv-video\\Scripts\\python.exe tools\\synth\\overnight\\encode_mixed.py RENDER_DIR OUT_DIR [--noise 2.0]

Unlike ``encode.py`` this takes every camera from the clip's own truth json
(written by ``render.py``): resolution, focal, k1 of either sign. A barrel lens
(k1 < 0) was rendered on an overscan canvas larger than the output frame at the
same focal; the distortion map reads from that canvas, so the crop is the map
itself. The model is SIMPLE_RADIAL: ``x_d = x_u (1 + k1 r_u^2)``.

An mp4 that already exists beside its json is skipped (resumable).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

FFMPEG = shutil.which("ffmpeg") or r"C:\Tools\ffmpeg-2025-11-27-git-61b034a47c-full_build\bin\ffmpeg.exe"


def distortion_maps(w: int, h: int, f: float, k1: float, rw: int, rh: int) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel of the distorted ``w x h`` frame, where to read the
    ``rw x rh`` pinhole canvas (OpenCV pixel centres). Same focal, same centre."""
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xd, yd = (u - w / 2) / f, (v - h / 2) / f
    rd = np.hypot(xd, yd)
    ru = rd.copy()
    for _ in range(30):
        ru -= (ru * (1 + k1 * ru ** 2) - rd) / (1 + 3 * k1 * ru ** 2)
    if np.any(1 + 3 * k1 * ru ** 2 <= 0):
        raise SystemExit(f"k1 {k1} is not invertible over this frame")
    s = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
    mx = (xd * s * f + rw / 2 - 0.5).astype(np.float32)
    my = (yd * s * f + rh / 2 - 0.5).astype(np.float32)
    if mx.min() < -0.5 or my.min() < -0.5 or mx.max() > rw - 0.5 or my.max() > rh - 0.5:
        raise SystemExit("the render canvas is too small for this distortion; raise the overscan in render.py")
    return mx, my


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("render")
    ap.add_argument("out")
    ap.add_argument("--noise", type=float, default=2.0, help="sensor noise, grey levels")
    ap.add_argument("--clips", default=None, help="comma list; default every clip with a truth json")
    a = ap.parse_args()
    render, out = Path(a.render), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    want = set(a.clips.split(",")) if a.clips else None
    for tj in sorted(render.glob("*.json")):
        truth = json.loads(tj.read_text())
        clip = truth["clip"]
        if want is not None and clip not in want:
            continue
        mp4, oj = out / f"{clip}.mp4", out / f"{clip}.json"
        if mp4.exists() and oj.exists():
            print(f"{clip}: already encoded")
            continue
        w, h, f, k1 = truth["width"], truth["height"], truth["f"], truth["k1"]
        rw, rh = truth["render_width"], truth["render_height"]
        mx, my = distortion_maps(w, h, f, k1, rw, rh)
        rng = np.random.default_rng(0)
        tmp = out / f"{clip}.partial.mp4"
        p = subprocess.Popen(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", str(truth["fps"]), "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
             str(tmp)], stdin=subprocess.PIPE)
        for fr in truth["frames"]:
            img = cv2.imread(str(render / clip / f"{fr['frame']:06d}.png"))
            if img is None or img.shape[:2] != (rh, rw):
                p.stdin.close()
                p.wait()
                raise SystemExit(f"{clip}: frame {fr['frame']} missing or the wrong size")
            img = cv2.remap(img, mx, my, cv2.INTER_CUBIC)
            img = img + rng.normal(0, a.noise, img.shape).astype(np.float32)
            p.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
        p.stdin.close()
        if p.wait():
            raise SystemExit(f"ffmpeg failed on {clip}")
        tmp.replace(mp4)
        oj.write_text(json.dumps(truth))
        print(f"{clip}: {len(truth['frames'])} frames, {w}x{h}, f {f}, k1 {k1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
