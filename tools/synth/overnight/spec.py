"""Cameras, clips and cases for the overnight mixed-camera campaign.

Plain data only, so Blender's Python and the venv can both import it. The plan
and the reasoning behind every case are in
``C:/Animation Studio/docs/multispy-overnight-camera-tests.md``.

Focal lengths are 35 mm-equivalent turned into pixels through the image
diagonal (``f_px = f_eq / 43.27 * diag_px``), which is how a phone's "13 mm /
26 mm / 77 mm" maps onto its frames. Every camera is *unknown* to msvideo in
every case: no ``--focal`` is passed.

Hall coordinates are scene.py's: metres, Z up, the cell at x 0..14, y 0..5.5,
cameras normally on the -Y side. The hall's inside is x -5..46, y -9..6.2.
"""

from __future__ import annotations

import math

DIAG_35MM = 43.27


def _f(f_eq_mm: float, w: int, h: int) -> float:
    return f_eq_mm / DIAG_35MM * math.hypot(w, h)


CAMERAS = {
    # name: width, height, focal px, k1 (SIMPLE_RADIAL, normalised radius)
    # Ultrawide, uncorrected barrel. Real phone ultrawides arrive corrected (see
    # memory "ultrawide-distortion-not-the-cap"); this is the action-camera worst
    # case, and needs an overscan render because k1 < 0.
    "uw": dict(w=1080, h=1920, f=round(_f(13, 1080, 1920), 1), k1=-0.04),
    "main": dict(w=1080, h=1920, f=round(_f(26, 1080, 1920), 1), k1=0.011),
    "main_land": dict(w=1920, h=1080, f=round(_f(26, 1920, 1080), 1), k1=0.008),
    "tele": dict(w=1080, h=1920, f=round(_f(77, 1080, 1920), 1), k1=0.002),
    # A 4:3 stills-like camera, modest resolution so it renders overnight.
    "still43": dict(w=2016, h=1512, f=round(_f(26, 2016, 1512), 1), k1=-0.012),
}

FPS = 12

CLIPS = {
    # name: (camera, seconds, position keys, look-at keys, shake seed)
    # Front of the cell, ~5-9 m away: the "ordinary" captures.
    "o_main_walk": ("main", 13, [(1.0, -5.5, 1.6), (2.2, -5.2, 1.65), (3.6, -5.6, 1.6)],
                    [(-0.5, 4, 1.4), (4, 4, 1.8), (9, 4, 1.4)], 21),
    "o_main_stand": ("main", 13, [(5.5, -5.2, 1.6), (5.4, -5.12, 1.58), (5.6, -5.25, 1.62), (5.5, -5.15, 1.6)],
                     [(0, 4, 1.5), (4, 4, 1.2), (8, 4, 1.9), (12, 4, 1.4)], 22),
    "o_uw_walk": ("uw", 13, [(9.5, -5.0, 1.5), (8.4, -5.5, 1.55), (7.2, -5.1, 1.6)],
                  [(12, 4, 1.3), (8, 4, 1.6), (4, 4, 1.4)], 23),
    "o_land_stand": ("main_land", 13, [(9.0, -4.4, 1.6), (9.1, -4.5, 1.62), (8.95, -4.35, 1.58), (9.05, -4.4, 1.6)],
                     [(14, 4, 1.4), (9, 4, 1.8), (5, 4, 1.3), (1, 4, 1.6)], 24),
    # Side view: from the gap between the cell and bay 1, looking back along -X
    # across the cell. ~90 deg from the front views.
    "o_still_side": ("still43", 13, [(16.0, 1.8, 1.7), (15.9, 2.0, 1.72), (16.05, 2.6, 1.68), (16.0, 2.9, 1.7)],
                     [(9, 0.5, 1.2), (9, 2.5, 1.5), (9, 4.0, 1.3), (6, 4.5, 1.6)], 25),
    # Close-ups, 1-1.5 m from equipment.
    "c_main_close": ("main", 13, [(4.6, 2.9, 1.5), (4.68, 2.95, 1.52), (4.55, 2.86, 1.49), (4.62, 2.9, 1.5)],
                     [(3.6, 4.6, 1.3), (5.0, 4.8, 1.6), (6.5, 4.8, 1.2), (7.6, 4.6, 1.5)], 26),
    "c_uw_close": ("uw", 13, [(10.5, 2.4, 1.4), (10.6, 2.45, 1.42), (10.45, 2.35, 1.38), (10.5, 2.4, 1.4)],
                   [(9.0, 3.5, 1.0), (10.6, 3.6, 1.5), (12.2, 3.6, 1.1), (13.5, 4.3, 1.4)], 27),
    # Far corner, ~15 m from the cell centre, looking diagonally: a large change
    # of scale *and* of direction from everything above.
    "f_main_far": ("main", 13, [(-4.0, -8.5, 2.0), (-3.92, -8.45, 2.02), (-4.06, -8.55, 1.98), (-4.0, -8.5, 2.0)],
                   [(2, 3, 1.3), (6, 3.5, 1.4), (10, 3.5, 1.3), (13, 3, 1.5)], 28),
    "f_tele_far": ("tele", 13, [(-3.6, -8.3, 1.8), (-3.55, -8.25, 1.82), (-3.66, -8.35, 1.78), (-3.6, -8.3, 1.8)],
                   [(3, 4, 1.4), (5.5, 4.4, 1.6), (8, 4.2, 1.2), (10.5, 3.8, 1.5)], 29),
}

# name: (clips, extra msvideo arguments, expectation for the plan and summary)
CASES = {
    # A: different cameras, ordinary distances.
    "A1_same_cam": (["o_main_walk", "o_main_stand"], ["--free-k1", "--same-camera"],
                    "sanity: one unknown camera, two positions -> very close fit"),
    "A2_uw_plus_main": (["o_main_walk", "o_uw_walk"], ["--free-k1"],
                        "two unknown lenses, one with uncorrected barrel"),
    "A3_aspects_side": (["o_main_stand", "o_land_stand", "o_still_side"], ["--free-k1"],
                        "portrait, landscape and 4:3; the 4:3 sees the cell from the side"),
    # B: scale and distance.
    "B1_close_mid_far": (["c_main_close", "o_main_stand", "f_main_far"], ["--free-k1", "--same-camera"],
                         "one camera at 1.5, 6 and 15 m: the mid clip bridges"),
    "B2_close_far_only": (["c_main_close", "f_main_far"], ["--free-k1", "--same-camera"],
                          "10x scale gap with no bridge: refusing is the honest answer"),
    "B3_tele_plus_main": (["f_tele_far", "o_main_stand"], ["--free-k1"],
                          "tele focal unknown, vanishing points far outside the frame"),
    "B4_tele_main_same_spot": (["f_tele_far", "f_main_far"], ["--free-k1"],
                               "two lenses from one spot: orientation joins, position cannot"),
    # C: worst cases.
    "C1_worst_all": (list(CLIPS), ["--free-k1"],
                     "every camera and distance at once, all unknown"),
    "C2_worst_no_bridge": (["c_uw_close", "f_tele_far", "o_still_side"], ["--free-k1"],
                           "close ultrawide, far tele, side 4:3; nothing ordinary to bridge them"),
}

# Cases whose honest answer is "not joined in position". They pass when no pair
# is joined in position and no cross tie was written; a join is a FAIL, because
# with these captures any position join is a false one or a lucky one.
EXPECT_NO_POSITION_JOIN = {"B2_close_far_only", "B4_tele_main_same_spot"}

# "A very close fit", against exact truth. The plan explains the choices.
THRESHOLDS = dict(rot_median_deg=0.10, rot_max_deg=0.30, centre_pct=0.5, focal_pct=0.5, profile_px=1.0)
