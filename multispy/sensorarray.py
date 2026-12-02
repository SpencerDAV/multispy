"""The whole calibration file as one rigid body, so the photographs can place it in one go.

:mod:`multispy.sensors` already turns a calibration export into one
:class:`~multispy.project.ObjectInstance` per sensor. That is the right shape for
judging the file -- each sensor is a separate claim and deserves a separate
verdict -- and the wrong shape for using it, because fifteen free bodies are
fifteen poses to mark and fit, each needing three anchors in two photographs
before it is determined at all. On the rear-module cell that came to 28 bodies
and 582 anchor marks, and the bodies were still the least reliable thing in the
project.

This module takes the other reading of the same file. The sensors are **bolted to
one steel structure**: their relative positions are not fifteen independent
unknowns, they are a single rigid assembly whose shape the calibration file
already states. So the whole array is welded into one mesh, in part coordinates,
and placed as a single body with six degrees of freedom. Three anchors anywhere
across the cell then determine the pose of all of it, and the body's own extent
-- 3.0 metres on the file this was built against -- is the lever that makes those
three marks worth far more than three marks on a 170 mm sensor.

**The array's local frame is part space.** Deliberately, and it is the whole
trick: the merged mesh is written in the part's own millimetres, so a vertex of
the array at local ``(4656, -600, 545)`` is the point the calibration file calls
``(4656, -600, 545)``. The instance's pose is then exactly the transform from
part space into the reconstruction's world, and its inverse -- which
:func:`locate` reports -- is where the photographs sit in part space. That is the
measurement this module exists to produce, and it is read off the pose rather
than computed from anything else.

**What was measured about the sensor CAD, which the sensor module had to leave
open.** :func:`multispy.sensors.place_sensors` backs the body off the
field-of-view centre by the declared standoff, and its docstring says plainly
that the sign of that step is an assumption no residual can check. On the three
sensor models this cell uses, the step should not be taken at all: the STL's own
origin *is* the field-of-view centre. Measured off the files -- 917-4007 and
917-4008 occupy local z from -568.2 to -400.0 against a declared standoff of 400,
and 917-4012 occupies -768.2 to -600.0 against a declared 600 -- the body's near
face sits at exactly minus the standoff along local Z, to the millimetre, on all
three. So the standoff is already built into the model, local +Z is the sight
line, and the correct placement is the FOV centre with no arithmetic. That is
checked per model rather than assumed: :func:`measure_sight_line` tries all six
axis directions and reports the margin by which the winner won, and a model whose
origin sits at the body instead is placed the other way and said so.

**What is still not settled, and cannot be from the file.** The roll about the
sight line. The models are 70 x 168 mm in section, so a quarter turn about the
sight line is a visibly different body, but nothing in the export names the
sensor's own roll convention and the hand-fitted poses on this cell are too weak
in orientation to arbitrate -- a 500 mm standoff turns a few degrees of
orientation error into 40 mm at the model origin, and the measured spread between
the hand fits and the file is 70 mm. So ``roll`` is a quarter-turn index passed
in, and the way to settle it is to draw the array over a photograph at each of
the four and look. A wrong roll leaves every body in the right place facing the
wrong way, which is obvious in one glance and invisible in any residual this
module can compute.

**Who is allowed in the array.** By default, only the sensors
:func:`multispy.sensors.diagnose` did not convict. A rigid body cannot flex, so a
sensor the file puts half a metre from where it is does not sit there quietly --
it drags the whole array's pose towards itself, and the pose is the one number
this module is for. On the rear-module file three sensors from one 2015 session
carry about 412 mm of part-X error between them; including them moves the array
and reports no complaint, because a rigid fit has nowhere to put the disagreement
except in the pose. The excluded sensors are listed, not dropped silently, and
``include`` will take them if you want to see what they do.

**The honest limit on the whole idea.** The array is only as rigid as the
structure, and the structure is rigid in steel but not in the file: every sensor
in it was calibrated on a different day, and a session calibrated against a part
that sat 412 mm out writes that error into the *relative* geometry of the array,
not just its absolute position. So a poor array fit is not evidence that the
photographs are wrong, and :func:`fit_from_anchors` reports each sensor's own
residual against the fitted body for exactly that reason -- the per-sensor
numbers are where a bad session shows itself, and the single pose is where it
hides.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .geometry import SolvedCamera, similarity_fit, triangulate_views
from .mesh import FEATURE_ANGLE_DEG, Mesh, load_mesh
from .sensors import (
    CONSISTENT,
    EDGE,
    EXPLAINED,
    SUSPECT,
    UNTESTABLE,
    CalibrationReport,
    SensorClaim,
    infer_depth_axis,
    session_key,
)

PART_NUMBER_RE = re.compile(r"^(9[12][067])-(\d)(\d)(\d)(\d)(?:\D.*)?$")
"""A sensor part number: ABC-WXYZ, with A always 9, B 1 or 2, C 0, 6 or 7, and
anything at all after the four digits as long as a non-digit separates it.

That trailing slack is not decoration. Real libraries carry 917-4017-001
beside 917-4012, and a pattern anchored at the fourth digit refused the first
outright -- no match, no substitute looked for, the sensor dropped with a
message about a missing file. What identifies the body is the family ABC and
the last two digits YZ; W, X and whatever follows do not change its shape."""


def part_key(part: str) -> tuple[str, str] | None:
    """``(ABC, YZ)`` -- what has to agree for two numbers to be one body."""
    m = PART_NUMBER_RE.match(part.strip())
    if m is None:
        return None
    abc, _w, _x, y, z = m.groups()
    return (abc, y + z)


def part_rank(part: str) -> tuple[str, str, str]:
    """``(ABC, WX, rest)`` -- how close a candidate is, after the key matches."""
    m = PART_NUMBER_RE.match(part.strip())
    if m is None:
        return ("", "", part)
    abc, w, x, y, z = m.groups()
    return (abc, w + x, part.strip()[len(f"{abc}-{w}{x}{y}{z}"):])


def match_part(part: str, catalogue: Sequence[str]) -> list[str]:
    """Names in ``catalogue`` that can stand in for ``part``, best first.

    Driven by what is actually there rather than by generating candidates and
    asking after each one. That inversion is the whole of the flexibility: a
    generated name has to guess the shape of the thing it is looking for, and
    guessed 917-4017 while the library held 917-4017-001. Reading the library
    and parsing what it holds cannot miss for that reason, and it is also what
    lets a failure say what IS there.

    Ranked so the nearest miss wins: an exact name first, then one sharing all
    four digits and differing only in a suffix, then WX ascending. Ties go to
    the shorter name, which is the plain part number rather than a revision of
    it.
    """
    want = part.strip()
    key = part_key(want)
    if key is None:
        return []
    exact, same_digits, rest = [], [], []
    for name in catalogue:
        name = name.strip()
        if part_key(name) != key:
            continue
        if name == want:
            exact.append(name)
        elif part_rank(name)[1] == part_rank(want)[1]:
            same_digits.append(name)
        else:
            rest.append(name)
    by_rank = sorted(rest, key=lambda n: (part_rank(n)[1], len(n), n))
    return exact + sorted(same_digits, key=lambda n: (len(n), n)) + by_rank


def part_substitutes(part: str) -> list[str]:
    """Every ABC-WXYZ number differing from ``part`` only in W and X.

    Kept for a caller with no catalogue to offer -- it generates names rather
    than reading a library, so it cannot reach 917-4017-001 and the catalogue
    path is the one to prefer. :func:`build_array` uses it only as a fallback.
    """
    m = PART_NUMBER_RE.match(part.strip())
    if m is None:
        return []
    abc, w, x, y, z = m.groups()
    wx, yz = w + x, y + z
    return [f"{abc}-{n:02d}{yz}" for n in range(100) if f"{n:02d}" != wx]


EVERY_VERDICT = (CONSISTENT, EDGE, EXPLAINED, SUSPECT, UNTESTABLE)
"""Every verdict :func:`multispy.sensors.diagnose` can return.

Passed as ``include`` to weld the whole file regardless of what the
field-of-view check made of it. The check still runs and each member still
carries its verdict, so a residual can convict a sensor afterwards -- which is
the difference between this and ``report=None``, where nothing is known about
any of them. It is a worse array than the default and sometimes the only one
available: a file whose nominals are stale convicts sensors whose transforms
are fine, and no array at all answers no questions."""


ARRAY_TEMPLATE = "tpl_sensor_array"
ARRAY_INSTANCE = "sensor_array"
ARRAY_MESH_NAME = "sensor-array.stl"

SIGHT_MARGIN = 3.0
"""How many times better the winning sight-line direction must score than the
runner-up before the measurement is called decisive.

Not a tolerance on the fit itself -- that is reported separately in millimetres
-- but on the *discrimination*. On the three models here the winner scores 0.0 mm
and the runner-up hundreds, so this never binds; it exists so that a model whose
geometry does not actually settle the question comes back undecided instead of
coming back with whichever direction happened to win by a hair.
"""


MEASURED_FRAMES: dict[str, list[list[float]]] = {
    "917-4007": [
        [-0.928651, 0.006254, -0.370903],
        [-0.000088, -0.999862, -0.016640],
        [-0.370955, -0.015420, 0.928523],
    ],
    "917-4008": [
        [-0.928651, 0.006254, -0.370903],
        [-0.000088, -0.999862, -0.016640],
        [-0.370955, -0.015420, 0.928523],
    ],
    "917-4012": [
        [-0.928651, 0.006254, -0.370903],
        [-0.000088, -0.999862, -0.016640],
        [-0.370955, -0.015420, 0.928523],
    ],
}
"""Model-to-calibration frames measured, not derived, for the Perceptron sensor CAD.

Measured on 2 December 2026 from ``projects/rearmod3``: seven sensors whose
field-of-view centres matched a hand-fitted body to better than 60 mm, each
giving ``C = claim.R.T @ instance.R`` independently. The seven agree to within
6.2 degrees of their mean, and the per-model means -- four 917-4012 bodies
against three 917-4008 ones -- differ from the pooled frame by 2.1 and 1.6
degrees, which is why one matrix serves all three models.

**Why this is not a quarter turn.** Composing the frame from the model's own
sight line and the file's depth axis assumes the CAD axes are a signed
permutation of the calibration's. These are not: the measured frame is a 180
degree turn about the sight line with a further 22 degrees on top, so no choice
of ``roll`` reaches it. Drawn over a photograph the composed frame is visibly
close and visibly not right; this one lands on the sensors.

**What it inherits.** Hand-fitted orientation is the weak channel in this whole
program -- a body 170 mm across at 4 metres carries degrees of orientation error
for every millimetre of position error -- so the 22 degrees is measured against
poses that are themselves soft, and some part of it may be their bias rather than
the CAD's convention. It is used because it demonstrably draws better than the
alternative, not because it is exact. Re-measure it with
:func:`measure_model_frame` against any project whose bodies are better fitted,
and re-measure it outright if the sensor CAD is ever re-exported.
"""


# --------------------------------------------------------- the model's own frame


@dataclass
class SightLine:
    """Which way a sensor model looks, measured from its own geometry.

    The question this answers is not cosmetic. The calibration file states a
    field-of-view centre and a standoff, and where the body goes depends entirely
    on what the model's origin means: at the FOV centre, the body is already
    drawn in the right place and the standoff must not be applied twice; at the
    body, it must be applied once, in the right direction.
    """

    axis: int = 2
    """Model-local axis index of the sight line."""
    sign: float = 1.0
    """``+1`` when the model looks along ``+axis``, i.e. when the body lies on the
    negative side of its own origin."""
    origin_at_fov: bool = False
    """The model's origin is the field-of-view centre, so no standoff step is
    needed. False means the origin sits at the body and the standoff applies."""
    error: float = 0.0
    """How far the measurement missed by, in model units. The gap between the
    declared standoff and the distance from the origin to the body's near face
    along the winning direction -- 0.0 mm on all three models of this cell."""
    margin: float = 0.0
    """Runner-up error divided by the winner's, floored at the winner being
    exact. Above :data:`SIGHT_MARGIN` the measurement is decisive."""
    decisive: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": int(self.axis),
            "sign": float(self.sign),
            "origin_at_fov": bool(self.origin_at_fov),
            "error": round(float(self.error), 4),
            "margin": round(float(self.margin), 3),
            "decisive": bool(self.decisive),
            "note": self.note,
        }

    def direction(self) -> np.ndarray:
        """Unit model-local vector pointing from the body at the part."""
        d = np.zeros(3)
        d[int(self.axis)] = float(self.sign)
        return d


def measure_sight_line(mesh: Mesh, standoff: float) -> SightLine:
    """Work out from the geometry alone where this model's origin sits.

    For each of the six axis directions ``d``, ask what the model would mean if
    ``d`` were the sight line: the body should then lie entirely on the ``-d``
    side of the origin with its near face a standoff away, so the score is
    ``|max(v . d) + standoff|`` over every vertex. A model drawn about its FOV
    centre scores zero on one direction and the body's own length on the others,
    which is a margin of hundreds, not percent.

    A model drawn about the body itself scores ``standoff`` everywhere and wins
    nothing; that case is detected separately, by the body straddling its origin,
    and comes back with ``origin_at_fov`` false so the standoff is applied the
    old way.
    """
    out = SightLine()
    if not mesh.n_vertices:
        out.note = "the model has no vertices, so nothing could be measured"
        return out

    V = np.asarray(mesh.vertices, dtype=float)
    scores: list[tuple[float, int, float]] = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            reach = float(np.max(V[:, axis] * sign))
            scores.append((abs(reach + standoff), axis, sign))
    scores.sort()
    best, axis, sign = scores[0]
    runner = scores[1][0]

    lo, hi = mesh.bounds()
    straddles = bool(lo[axis] < 0.0 < hi[axis])
    out.axis, out.sign, out.error = axis, sign, best
    out.margin = float("inf") if best < 1e-9 else runner / best
    out.decisive = out.margin >= SIGHT_MARGIN and best <= max(1.0, 0.02 * standoff)

    if standoff <= 0.0:
        out.origin_at_fov = False
        out.note = (
            "the file declares no standoff for this sensor, so there is nothing to measure the "
            "model against. The origin is taken to be the body and the field-of-view centre is "
            "used as the body position unchanged -- which is wrong by one standoff if this model "
            "is drawn like the others, so check it against a photograph"
        )
        return out

    if out.decisive and not straddles:
        out.origin_at_fov = True
        out.note = (
            f"the body's near face sits {abs(float(np.max(V[:, axis] * sign))):.1f} model units "
            f"along {'+-'[sign < 0]}{'XYZ'[axis]} from the origin against a declared standoff of "
            f"{standoff:.1f}, missing by {best:.2f} and beating the next direction by "
            f"{out.margin:.0f}x. So this model is drawn about its field-of-view centre and the "
            f"standoff is already in the geometry: applying it again would put the body two "
            f"standoffs from the part"
        )
        return out

    out.origin_at_fov = False
    out.note = (
        f"the geometry does not settle where this model's origin is: the best sight-line "
        f"direction, {'+-'[sign < 0]}{'XYZ'[axis]}, misses the declared standoff of "
        f"{standoff:.1f} by {best:.2f} model units and beats the next by only {out.margin:.1f}x"
        + (", and the body straddles its own origin" if straddles else "")
        + ". The body is placed a standoff back from the field-of-view centre instead, the way "
        "place_sensors does it, which is the assumption that module's docstring warns about"
    )
    return out


def model_frame(
    sight: SightLine, depth_axis: int, *, roll: int = 0, aim_sign: float = 1.0
) -> np.ndarray:
    """The rotation taking model-local coordinates into the calibration's local axes.

    Composed rather than tabulated, because the two ends are measured separately
    and a table would hide which half was wrong. The sight line comes from
    :func:`measure_sight_line` (the model's end) and ``depth_axis`` from
    :func:`multispy.sensors.infer_depth_axis` (the file's end); this maps one onto
    the other and leaves ``roll`` -- a quarter turn about the sight line -- as the
    one free choice, because nothing in either end names it.

    ``aim_sign`` is the matching question at the file's end: whether the
    direction-cosine row on the depth axis points from the sensor at the part or
    the other way. ``+1`` says at the part, which is what makes the file's
    standoff subtract.
    """
    d_model = sight.direction()
    u_model, v_model = _complete(d_model)

    target = np.zeros(3)
    target[int(depth_axis)] = float(aim_sign)
    a_cal, b_cal = _complete(target)
    turn = int(roll) % 4
    for _ in range(turn):
        a_cal, b_cal = b_cal, -a_cal

    From = np.column_stack([u_model, v_model, d_model])
    To = np.column_stack([a_cal, b_cal, target])
    return To @ From.T


def _complete(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit axes making ``(u, v, d)`` a right-handed axis-aligned frame."""
    axis = int(np.argmax(np.abs(d)))
    others = [i for i in range(3) if i != axis]
    u, v = np.zeros(3), np.zeros(3)
    u[others[0]] = 1.0
    v[others[1]] = 1.0
    if np.dot(np.cross(u, v), d) < 0:
        v = -v
    return u, v


# ------------------------------------------------------------- welding the array


@dataclass
class ArrayMember:
    """One sensor's place in the merged body, and what the file said about it."""

    serial: str
    part_number: str = ""
    session: str = ""
    verdict: str = ""
    model: str = ""
    v0: int = 0
    v1: int = 0
    """Half-open vertex range in the merged mesh. Kept so that a residual, a
    colour or a visibility test can be attributed back to the sensor it belongs
    to -- a merged mesh with no such map is one body with nothing to say about
    which part of it disagrees, and which part disagrees is the whole diagnostic
    value of putting them in one body."""
    f0: int = 0
    f1: int = 0
    centre: list[float] = field(default_factory=list)
    """The sensor's field-of-view centre in part millimetres: the file's own
    ``cfov``, carried through unchanged."""
    R: list[list[float]] = field(default_factory=list)
    t: list[float] = field(default_factory=list)
    """Where this sensor's own model sits inside the array:
    ``p_array = R @ p_model + t``, both in the file's units.

    Kept per member rather than recomputed, because it is what lets a point
    known on the *single sensor* -- an anchor somebody already clicked on a body
    placed the old way -- be expressed on the welded array. Without it the array
    can only be marked from scratch, and on this cell that would throw away 377
    clicks."""
    anchors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "serial": self.serial,
            "part_number": self.part_number,
            "session": self.session,
            "verdict": self.verdict,
            "model": self.model,
            "vertices": [self.v0, self.v1],
            "faces": [self.f0, self.f1],
            "centre": [round(float(v), 3) for v in self.centre],
            "R": [[round(float(v), 8) for v in row] for row in self.R],
            "t": [round(float(v), 4) for v in self.t],
            "anchors": list(self.anchors),
        }


@dataclass
class ArrayBuild:
    """The merged array, in part millimetres, and everything questionable about it."""

    mesh: Mesh | None = None
    members: list[ArrayMember] = field(default_factory=list)
    anchors: list[tuple[str, np.ndarray]] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    depth_axis: int = 0
    roll: int = 0
    aim_sign: float = 1.0
    sight: dict[str, SightLine] = field(default_factory=dict)
    """Per part number, what the model's own geometry said about its origin."""
    span: float = 0.0
    """Largest distance between two members' field-of-view centres, in
    millimetres. The lever the array's pose is determined on, and the reason
    three marks on it are worth more than three marks on any one sensor: 3018 mm
    on the file this was built against, against a 337 mm sensor body."""
    sessions: list[str] = field(default_factory=list)
    measured_frame: bool = False
    """The model frame came from a measurement rather than from ``roll``."""
    measured_parts: list[str] = field(default_factory=list)
    """Part numbers whose frame came from :data:`MEASURED_FRAMES` rather than
    from the caller or from a quarter turn."""
    substituted: dict[str, str] = field(default_factory=dict)
    """Part number from the file -> part number whose model was used instead.

    A substitution is an assumption about the hardware, not a measurement, so
    it is recorded per part and said out loud rather than folded into the
    build. The body it produces is only as right as the claim that the two part
    numbers describe the same shape."""
    missing_models: list[str] = field(default_factory=list)
    """Part numbers no model could be found for, in file order.

    Kept apart from :attr:`skipped`, which is keyed by serial and holds the
    sentence a person reads. This is the short list a caller can act on --
    offer the file picker, name the three models to load -- without parsing
    those sentences back. The commonest way for this build to produce nothing
    is a project that simply has not got the sensor CAD in it yet, and that is
    a different situation from a file full of convicted sensors."""
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.mesh is not None and bool(self.members)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_members": len(self.members),
            "n_vertices": 0 if self.mesh is None else int(self.mesh.n_vertices),
            "n_faces": 0 if self.mesh is None else int(self.mesh.n_faces),
            "n_anchors": len(self.anchors),
            "members": [m.to_dict() for m in self.members],
            "skipped": dict(self.skipped),
            "substituted": dict(self.substituted),
            "missing_models": list(self.missing_models),
            "depth_axis": int(self.depth_axis),
            "roll": int(self.roll),
            "aim_sign": float(self.aim_sign),
            "sight": {k: v.to_dict() for k, v in self.sight.items()},
            "span": round(float(self.span), 1),
            "sessions": list(self.sessions),
            "measured_frame": bool(self.measured_frame),
            "measured_parts": list(self.measured_parts),
            "messages": list(self.messages),
            "warnings": list(self.warnings),
        }


def build_array(
    claims: Sequence[SensorClaim],
    report: CalibrationReport | None = None,
    *,
    mesh_for: Callable[[str], str | Path | None],
    depth_axis: int | None = None,
    include: Sequence[str] = (CONSISTENT, EDGE),
    roll: int = 0,
    aim_sign: float = 1.0,
    model_frame_override: np.ndarray | dict[str, np.ndarray] | None = None,
    use_measured_frames: bool = True,
    anchors_per_sensor: int = 3,
    catalogue: dict[str, str] | None = None,
) -> ArrayBuild:
    """Weld every surviving sensor into one mesh, in the part's own coordinates.

    ``mesh_for`` maps a part number to its model file, the same contract
    :func:`multispy.sensors.place_sensors` uses, so a caller that already knows
    where its sensor CAD lives does not have to learn a second convention. A part
    number with no model of its own falls back to :func:`part_substitutes` -- a
    number differing only in W and X, which this cell treats as the same body --
    and
    the substitution is recorded in :attr:`ArrayBuild.substituted` and said in
    the messages, because it is an assumption about the hardware rather than
    anything measured here. A part with no model and no substitute is skipped
    with a reason and listed in :attr:`ArrayBuild.missing_models`, rather than
    drawn as a box: a stand-in body in the right place is the one thing that
    would make a wrong roll or a wrong sight line impossible to see.

    ``report`` is :func:`multispy.sensors.diagnose`'s verdicts, and ``include``
    which of them are allowed in. Pass ``report=None`` to take the file at face
    value, which is worth doing exactly once -- to see what the convicted sensors
    do to the fit -- and never as a default.

    ``model_frame_override`` replaces the composed ``roll``/``aim_sign`` frame
    with a matrix, for one model or for all of them, and it is how a *measured*
    convention gets used instead of a guessed one -- see
    :func:`measure_model_frame`. It exists because the composed frame assumes the
    CAD axes are a signed permutation of the calibration's, and on this cell they
    are not: the measured frame is a 180 degree turn with a further 22 degrees on
    top, which no quarter turn reaches.
    """
    out = ArrayBuild(roll=int(roll), aim_sign=float(aim_sign))
    claims = [c for c in claims if c.enabled]
    if not claims:
        out.warnings.append("the import holds no enabled sensors, so there is no array to build")
        return out

    inferred = infer_depth_axis(claims)
    out.depth_axis = int(depth_axis if depth_axis is not None else inferred.axis)
    if depth_axis is None:
        out.warnings.append(
            f"the depth axis was taken from the field-of-view extents, which voted "
            f"{inferred.name}. On the Rear Module export that vote is wrong: the direction from a "
            f"photographically fitted sensor body to its own declared field-of-view centre sits "
            f"6-11 degrees off the Z row of the direction cosines and 90-100 degrees off the X "
            f"row, so the sight line is Z there and the vote is measuring something else. It only "
            f"affects the composed frame -- pass depth_axis=2, or a measured frame, and check one "
            f"overlay"
        )
    verdicts = {v.serial: v for v in (report.verdicts if report is not None else [])}

    verts: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    n_v = 0
    n_f = 0
    cache: dict[str, Mesh] = {}

    for claim in claims:
        verdict = verdicts.get(claim.serial)
        if report is not None:
            if verdict is None:
                out.skipped[claim.serial] = "no verdict was reached for it"
                continue
            if verdict.verdict not in include:
                out.skipped[claim.serial] = (
                    f"{verdict.verdict}: {verdict.worst_feature} at {verdict.ratio:.1f}x its "
                    f"field of view"
                    if verdict.worst_feature
                    else verdict.verdict
                )
                continue

        part = claim.part_number or "sensor"
        # ``model_part`` is the part number whose CAD is actually used, which
        # is ``part`` unless a substitution was made. Everything downstream
        # that is a property of the GEOMETRY keys off it -- the mesh cache, the
        # sight line, the measured CAD frame -- because those describe the
        # model on disk and not the serial number in the file. Keying them off
        # ``part`` would apply 917-1018's frame to 917-4018's vertices.
        model_part = part
        path = mesh_for(part)
        if not path:
            if catalogue:
                # Read the library and parse what is in it. The generated-name
                # path below can only find numbers shaped the way it guesses,
                # and a library holding 917-4017-001 defeats it.
                available = [(n, catalogue[n]) for n in match_part(part, list(catalogue))]
            else:
                available = [(v, found) for v in part_substitutes(part) if (found := mesh_for(v))]
            if available and available[0][0] == part:
                # the catalogue had it after all, under its own name
                model_part, path = available[0]
                available = []
            if available:
                model_part, path = available[0]
                if part not in out.substituted:
                    out.substituted[part] = model_part
                    out.messages.append(
                        f"{part} has no model, so {model_part} was used for its body. They "
                        f"share the family and the last two digits, which is what this cell "
                        f"counts as the same sensor -- but nothing here measured that, so "
                        f"the shape of every {part} in the array is exactly as good as that "
                        f"claim. Check one overlay before reading millimetres off it"
                    )
                    if len(available) > 1:
                        out.warnings.append(
                            f"{part} could have been substituted by any of "
                            + ", ".join(v for v, _ in available)
                            + f"; {model_part} was taken, being the nearest miss. If that "
                            f"is the wrong body, take the others out of the models the "
                            f"project can see -- this picks by number and cannot tell them "
                            f"apart"
                        )
            elif path:
                pass
            else:
                why = f"no model file for part number {part!r}"
                if catalogue:
                    near = sorted(n for n in catalogue if part_key(n) is not None)
                    why += (
                        ". The sensor models this project can see are "
                        + (", ".join(near) if near else "none")
                    )
                if part_key(part) is None:
                    # the difference between "we looked and there was nothing"
                    # and "we could not even look" is the whole diagnosis here:
                    # a part number the rule does not recognise gets no
                    # substitutes at all, and saying only "no model file" sends
                    # someone hunting for a file that would not have been used.
                    why += (
                        f", and {part!r} is not of the form ABC-WXYZ (A=9, B=1 or 2, "
                        f"C=0, 6 or 7), so no substitute could be looked for either"
                    )
                out.skipped[claim.serial] = why
                if part not in out.missing_models:
                    out.missing_models.append(part)
                continue
        if model_part not in cache:
            try:
                cache[model_part] = load_mesh(Path(path))
            except (ValueError, OSError) as exc:
                out.skipped[claim.serial] = f"model {model_part!r} could not be read: {exc}"
                continue
            cache[model_part].source = str(path)
        mesh = cache[model_part]

        if model_part not in out.sight:
            out.sight[model_part] = measure_sight_line(mesh, float(claim.standoff))
        sight = out.sight[model_part]

        C = _frame_for(model_part, model_frame_override)
        if C is None and use_measured_frames and model_part in MEASURED_FRAMES:
            C = np.array(MEASURED_FRAMES[model_part], dtype=float)
            if model_part not in out.measured_parts:
                out.measured_parts.append(model_part)
        if C is None:
            C = model_frame(sight, out.depth_axis, roll=roll, aim_sign=aim_sign)
        else:
            out.measured_frame = True
        R = claim.R @ C
        t = (
            np.asarray(claim.cfov, dtype=float)
            if sight.origin_at_fov
            else claim.position(out.depth_axis, sign=aim_sign)
        )

        V = np.asarray(mesh.vertices, dtype=float) @ R.T + t
        F = np.asarray(mesh.faces, dtype=np.int64) + n_v
        member = ArrayMember(
            serial=claim.serial,
            part_number=part,
            session=session_key(claim),
            verdict="" if verdict is None else verdict.verdict,
            model=Path(str(path)).name,
            v0=n_v,
            v1=n_v + len(V),
            f0=n_f,
            f1=n_f + len(F),
            centre=[float(v) for v in np.asarray(claim.cfov, dtype=float)],
            R=[[float(v) for v in row] for row in R],
            t=[float(v) for v in t],
        )
        for name, xyz in _member_anchors(mesh, R, t, claim.serial, anchors_per_sensor):
            member.anchors.append(name)
            out.anchors.append((name, xyz))
        verts.append(V)
        faces.append(F)
        n_v += len(V)
        n_f += len(F)
        out.members.append(member)

    if not out.members:
        out.warnings.append(
            "no sensor survived into the array: "
            + "; ".join(f"{k} ({v})" for k, v in sorted(out.skipped.items()))
        )
        # Which of the two dead ends it was decides what to do about it, and
        # the list above is long enough that nobody should have to count it.
        convicted = sum(1 for v in out.skipped.values() if "field of view" in v)
        if convicted:
            out.warnings.append(
                f"{convicted} of them for their field of view alone. That check compares the "
                "file's transforms against its own nominals, so a file with stale nominals "
                "convicts sensors whose transforms are fine. Build again with every verdict "
                "allowed in to get an array out of it -- a rough one, and the only one on "
                "offer"
            )
        if out.missing_models:
            out.warnings.append(
                "the models it could not find were "
                + ", ".join(out.missing_models)
                + ". Each has to be in the project, or in its models/ folder, as a file "
                "named for its part number or for one differing only in the two digits "
                "after the dash"
            )
        return out

    out.mesh = Mesh(
        vertices=np.vstack(verts),
        faces=np.vstack(faces),
        source="sensor array (calibration file, part coordinates)",
    )
    centres = np.array([m.centre for m in out.members], dtype=float)
    out.span = float(np.linalg.norm(centres.max(axis=0) - centres.min(axis=0)))
    out.sessions = sorted({m.session for m in out.members if m.session})

    out.messages.append(
        f"{len(out.members)} sensor(s) welded into one body spanning {out.span:.0f} mm, in part "
        f"coordinates. Its pose is therefore the transform from part space into this "
        f"reconstruction's world, and three anchors anywhere on it fix all six degrees of "
        f"freedom -- on a {out.span:.0f} mm body, not a 170 mm one"
    )
    # Admitted on a verdict the default would have refused. Said as a warning
    # rather than left to the per-member verdicts, because the cost is not
    # local to those sensors: the body is rigid, so a sensor the file puts half
    # a metre out pulls the whole array's pose towards itself, and the array's
    # own residuals cannot then single it out -- the error has been spread over
    # every member. The verdicts are still on the members, so a sensor can be
    # convicted afterwards and the array rebuilt without it.
    admitted = sorted(
        {m.serial: m.verdict for m in out.members if m.verdict not in ("", CONSISTENT, EDGE)}
        .items()
    )
    if admitted:
        out.warnings.append(
            f"{len(admitted)} sensor(s) the field-of-view check convicted were welded in "
            "anyway: "
            + "; ".join(f"{serial} ({verdict})" for serial, verdict in admitted)
            + ". A rigid body cannot flex, so each of them drags the whole array's pose "
            "rather than standing out in its residual. Read the pose as a rough locate "
            "and rebuild without them once you know which marks to trust"
        )
    if len(out.sessions) > 1:
        out.warnings.append(
            f"these sensors come from {len(out.sessions)} calibration sessions "
            f"({', '.join(out.sessions)}). The array is rigid in steel but the file is not: an "
            f"error shared by one session is written into the array's own shape, not just its "
            f"position, so read the per-sensor residuals and not only the pose"
        )
    undecided = [k for k, v in out.sight.items() if not v.decisive]
    if undecided:
        out.warnings.append(
            f"the sight line could not be measured decisively for model(s) "
            f"{', '.join(sorted(undecided))}, so those bodies are placed a standoff back from "
            f"their field-of-view centre on the old assumption. Draw one over a photograph: a "
            f"wrong choice puts it an equal distance the wrong side of the part"
        )
    if out.measured_parts:
        out.messages.append(
            f"model(s) {', '.join(out.measured_parts)} were oriented from the frames measured off "
            f"rearmod3's hand-fitted bodies, not from a quarter turn -- see MEASURED_FRAMES, "
            f"which also says what that measurement inherits. Pass use_measured_frames=False to "
            f"compose the frame instead and see the difference over a photograph"
        )
    elif out.measured_frame:
        out.messages.append(
            "the model frame was supplied rather than composed from a quarter turn, so the "
            "orientation of these bodies is only as good as whatever measured it -- state that "
            "source alongside any angle read off this array"
        )
    else:
        out.messages.append(
            f"the roll about the sight line is quarter turn {int(roll) % 4} of 4, which is a "
            f"choice and not a measurement -- nothing in the export names the sensor's roll "
            f"convention, and on this cell the true frame is not a quarter turn at all. A wrong "
            f"roll leaves every body in the right place facing the wrong way, which no residual "
            f"here can see and one photograph settles"
        )
    if out.skipped:
        out.messages.append(
            f"{len(out.skipped)} sensor(s) kept out of the array: "
            + "; ".join(f"{k} ({v})" for k, v in sorted(out.skipped.items()))
            + ". A rigid body cannot flex, so a sensor the file puts half a metre out would drag "
            "the whole array's pose instead of standing out"
        )
    return out


def _frame_for(
    part: str, override: np.ndarray | dict[str, np.ndarray] | None
) -> np.ndarray | None:
    """One model's frame out of an override that may be a matrix or a per-part map."""
    if override is None:
        return None
    if isinstance(override, dict):
        found = override.get(part)
        return None if found is None else np.asarray(found, dtype=float)
    return np.asarray(override, dtype=float)


def _member_anchors(
    mesh: Mesh, R: np.ndarray, t: np.ndarray, serial: str, count: int
) -> list[tuple[str, np.ndarray]]:
    """A few markable points on one sensor, named by serial and moved into part space.

    Taken from the model's own :meth:`~multispy.mesh.Mesh.anchor_candidates`
    rather than invented, so they are points a person can actually find in a
    photograph -- a corner, a port centre -- and not the middle of a flat face,
    which nothing in an image locates. Named by serial because an anchor on a
    merged body is useless without knowing which sensor it is on: that name is
    what lets a residual convict one sensor rather than the array.
    """
    if count <= 0:
        return []
    try:
        found = mesh.anchor_candidates(max_candidates=64)
    except Exception:  # a degenerate model should not stop the array being built
        found = []
    out: list[tuple[str, np.ndarray]] = []
    for i, cand in enumerate(found[: max(0, int(count))]):
        p = np.asarray(cand.xyz, dtype=float) @ R.T + t
        out.append((f"{serial}-{i + 1}", p))
    return out


# ---------------------------------------------------------- putting it in a project


def write_stl(path: str | Path, mesh: Mesh, name: str = "sensor-array") -> Path:
    """Write a binary STL. The merged array has to reach disk as a file.

    Not because a mesh could not be held in memory, but because every other path
    in this program that draws a body -- the 3D view, the photo overlay, the
    wireframe projection, the exporters -- reaches it through
    ``ObjectTemplate.mesh_path``. Writing the array out as an ordinary model file
    means it is an ordinary known object from that moment on, with nothing
    downstream needing to know it was welded together here.

    Binary rather than ascii at 20,000 facets: the ascii form of this cell's array
    is about 20x the size and nothing reads it that cannot read binary.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tri = np.asarray(mesh.vertices, dtype=float)[np.asarray(mesh.faces, dtype=np.int64)]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-18)

    with path.open("wb") as fh:
        fh.write(f"{name}"[:80].ljust(80, "\0").encode("ascii", "replace"))
        fh.write(struct.pack("<I", len(tri)))
        for n, t in zip(normals, tri):
            fh.write(struct.pack("<12fH", *n, *t[0], *t[1], *t[2], 0))
    return path


@dataclass
class InstallReport:
    """What went into the project, and what is now true of it."""

    ok: bool = False
    template: str = ""
    instance: str = ""
    mesh_path: str = ""
    n_anchors: int = 0
    pinned: bool = False
    """The array was dropped at the identity because the project is already in
    part space, so it is drawn in every photograph with no fitting at all."""
    anchors_off: bool = False
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in vars(self).items()}


def install(
    project: Any,
    build: ArrayBuild,
    *,
    mesh_name: str = ARRAY_MESH_NAME,
    template_id: str = ARRAY_TEMPLATE,
    instance_id: str = ARRAY_INSTANCE,
    anchors_off: bool = True,
) -> InstallReport:
    """Write the array out and put it in the project as a single known object.

    ``anchors_off`` is **on by default**, and that is the most consequential
    decision in this module. A marked body is normally evidence about where the
    cameras are, and a correctly marked one is strong evidence. But this body's
    shape came out of a document that :mod:`multispy.sensors` has already shown
    can be wrong by half a metre, and the thing being measured here is the
    transform between the calibration and the reconstruction. A body that is
    allowed to move the cameras and is then judged by how well it matches them
    has not been tested -- it has been fitted to itself, which is the circularity
    ``uncertainty.py``'s docstring names. So the marks place the array against the
    cameras the photographs already produced, and cannot reach back. Turn it off
    deliberately, once the array has earned it.

    The array lands at the identity when the project is already in part space,
    because there its pose is not an unknown: part space is the frame the array
    is drawn in, so the identity *is* the claim, and whether it lands on the real
    sensors in the photographs is a free and complete check of the calibration,
    the nominals and the cameras at once. Nothing is fitted to produce it.
    """
    from .project import MeshPiece, ObjectAnchor, ObjectInstance, ObjectTemplate

    out = InstallReport(template=template_id, instance=instance_id)
    if not build.ok or build.mesh is None:
        out.warnings.extend(build.warnings)
        out.warnings.append("nothing was installed: the array is empty")
        return out

    root = Path(getattr(project, "path", None) or ".").parent
    rel = f"models/{mesh_name}"
    try:
        written = write_stl(root / rel, build.mesh)
    except OSError as exc:
        out.warnings.append(f"the array mesh could not be written: {exc}")
        return out
    out.mesh_path = rel

    scale = float(getattr(project, "nominal_scale", 0.001) or 0.001)
    units = str(getattr(project, "nominal_units", "mm") or "mm")
    template = project.templates.get(template_id)
    if template is None:
        template = ObjectTemplate(id=template_id, name="sensor array")
        project.templates[template_id] = template
    template.name = "sensor array"
    template.mesh_path = rel
    template.units = units
    template.unit_scale = scale
    template.crease_angle = FEATURE_ANGLE_DEG
    template.anchors = [
        ObjectAnchor(name=name, xyz=[float(v) for v in xyz]) for name, xyz in build.anchors
    ]
    out.n_anchors = len(template.anchors)
    # Which stretch of the merged mesh is which sensor, carried into the
    # project so the body stops being anonymous the moment it is one file.
    # The vertex ranges already exist on the members; writing them down is what
    # lets a drawing colour the convicted sensors apart from the rest, and lets
    # anyone reading the project afterwards see that the array is fifteen
    # things and not one.
    template.pieces = [
        MeshPiece(name=m.serial, v0=m.v0, v1=m.v1, f0=m.f0, f1=m.f1, verdict=m.verdict)
        for m in build.members
    ]

    inst = next((o for o in project.instances if o.id == instance_id), None)
    if inst is None:
        inst = ObjectInstance(id=instance_id, template=template_id)
        project.instances.append(inst)
    inst.template = template_id
    inst.label = f"sensor array ({len(build.members)} sensors)"
    inst.calibrated = ",".join(build.sessions)
    inst.anchors_off = bool(anchors_off)
    out.anchors_off = bool(anchors_off)

    in_part_space = bool(getattr(project, "in_part_space", lambda: False)())
    if in_part_space:
        inst.R = np.eye(3)
        inst.t = np.zeros(3)
        inst.manual = True
        inst.pose_in_part_space = True
        out.pinned = True
        out.messages.append(
            "the project is already in part space, so the array was dropped at the identity "
            "rather than fitted. Its wireframe is now in every solved photograph with no search "
            "and no marks: if it lands on the real sensors, the calibration file, the point "
            "nominals and the cameras all agree, and if it lands 400 mm off along one sensor's "
            "sight line, the sight line is the thing to look at first"
        )
    else:
        out.messages.append(
            "this project is not in part space, so the array has no pose yet. Drag it over a "
            "photograph until it sits on the real sensors -- it is one body, so that one drag "
            "places all of them -- then snap three or more of its anchors onto the features they "
            "name and solve. The pose that comes back is the transform from part space into this "
            "reconstruction"
        )
    out.messages.append(
        f"the array is one known object of {build.mesh.n_faces} facets, local units {units} and "
        f"local coordinates that are part coordinates. {out.n_anchors} anchor(s) are offered on "
        f"it, named by sensor serial"
    )
    if anchors_off:
        out.messages.append(
            "its anchor marks are kept out of the solve, so they place the array against the "
            "cameras the photographs produced and cannot move them. That is what makes the "
            "resulting pose a measurement of the calibration rather than a fit of the "
            "calibration to itself"
        )
    out.ok = True
    # The build's own warnings are deliberately not copied onto this report.
    # They belong to the build, which every caller of this function already
    # holds, and copying them printed every one of them twice.
    out.messages.append(f"array mesh written to {written}")
    return out


# ------------------------------------------------- reading the answer off the pose


@dataclass
class LocateReport:
    """Where the photographs sit in part space, read off the array's pose.

    Every number here is a consequence of one 6-DoF pose and nothing else. That
    is the point of welding the array in part coordinates: the measurement is not
    computed from the cameras, the nominals and the file together -- it is the
    inverse of a single rigid transform, so there is one thing to be wrong and it
    is visible in a photograph.
    """

    ok: bool = False
    stage: str = "not started"
    instance: str = ""
    provenance: str = ""
    """How the array got the pose being read: ``identity`` (dropped in part
    space, nothing fitted), ``manual`` (set by hand over a photograph),
    ``anchors`` (fitted to marks), ``locked``, or ``unknown``."""
    n_members: int = 0
    n_anchor_marks: int = 0
    rotation_deg: float = 0.0
    """How far the reconstruction's axes sit from the part's, in degrees. Zero
    when the two frames agree. On a project put into part space by control lines
    and point nominals this should be small, and a large value is a real
    disagreement between the calibration's axes and the control lines' -- which
    is diagnostic, not a bug: the control lines own the world axes and the
    calibration is a separate claim about them."""
    rotation_axis: list[float] = field(default_factory=list)
    part_origin_in_world: list[float] = field(default_factory=list)
    """Where the part's origin lands in the reconstruction, in nominal units."""
    world_origin_in_part: list[float] = field(default_factory=list)
    """The mirror image, and the one that answers the question this feature was
    built for: where the reconstruction's own origin sits in part space."""
    cameras: list[dict[str, Any]] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stage": self.stage,
            "instance": self.instance,
            "provenance": self.provenance,
            "n_members": self.n_members,
            "n_anchor_marks": self.n_anchor_marks,
            "rotation_deg": round(float(self.rotation_deg), 4),
            "rotation_axis": [round(float(v), 6) for v in self.rotation_axis],
            "part_origin_in_world": [round(float(v), 3) for v in self.part_origin_in_world],
            "world_origin_in_part": [round(float(v), 3) for v in self.world_origin_in_part],
            "cameras": list(self.cameras),
            "messages": list(self.messages),
            "warnings": list(self.warnings),
        }


def locate(project: Any, *, instance_id: str = ARRAY_INSTANCE) -> LocateReport:
    """Report the reconstruction's place in part space from the array's pose.

    The honest limit, stated here because it is easy to lose: this says where the
    photographs sit *relative to the calibration file*, not relative to the part.
    The two differ by whatever the file gets wrong, and a session calibrated
    against a part sitting 412 mm out is wrong by 412 mm in a way nothing in this
    function can see. What it does give is a figure that does not depend on the
    three clustered datum points a typed-nominal frame rests on, and whose lever
    arm is the array's own 3 metre span -- which is the whole reason for the
    feature.
    """
    out = LocateReport(instance=instance_id)
    inst = next((o for o in getattr(project, "instances", []) if o.id == instance_id), None)
    if inst is None:
        out.stage = "no sensor array in this project"
        out.messages.append("Build one from a calibration file first.")
        return out
    template = project.templates.get(inst.template)
    if template is None:
        out.stage = "the array's template is missing"
        out.warnings.append(f"template {inst.template!r} is not in this project")
        return out
    if inst.R is None or inst.t is None:
        out.stage = "the array has no pose yet"
        out.messages.append(
            "Place it first: drag it onto one photograph, or mark three of its anchors and solve."
        )
        return out

    scale = float(template.unit_scale or 0.001)
    R = np.asarray(inst.R, dtype=float)
    t = np.asarray(inst.t, dtype=float)

    out.provenance = (
        "locked"
        if inst.locked
        else "anchors"
        if not inst.manual
        else "identity"
        if float(np.abs(R - np.eye(3)).max()) < 1e-9 and float(np.abs(t).max()) < 1e-12
        else "manual"
    )
    out.n_members = len({a.name.rpartition("-")[0] or a.name for a in template.anchors})
    keys = {f"{instance_id}/{a.name}" for a in template.anchors}
    out.n_anchor_marks = sum(
        1 for im in project.images for key in im.anchor_obs if key in keys
    )

    cos = (float(np.trace(R)) - 1.0) / 2.0
    out.rotation_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    w, V = np.linalg.eig(R)
    axis = np.real(V[:, int(np.argmin(np.abs(w - 1.0)))])
    norm = float(np.linalg.norm(axis))
    out.rotation_axis = [float(v) for v in (axis / norm if norm > 1e-12 else axis)]

    out.part_origin_in_world = [float(v) for v in t / scale]
    out.world_origin_in_part = [float(v) for v in (-R.T @ t) / scale]

    for im in project.images:
        centre = im.center()
        if centre is None:
            out.cameras.append({"image": im.id, "positioned": False})
            continue
        p = (R.T @ (np.asarray(centre, dtype=float) - t)) / scale
        out.cameras.append(
            {
                "image": im.id,
                "positioned": True,
                "centre_part": [round(float(v), 2) for v in p],
            }
        )

    units = str(getattr(project, "nominal_units", "mm") or "mm")
    out.ok = True
    out.stage = "done"
    out.messages.append(
        f"the reconstruction's origin sits at "
        f"({', '.join(f'{v:.1f}' for v in out.world_origin_in_part)}) {units} in part space, and "
        f"its axes are {out.rotation_deg:.2f} degrees from the part's. Read off one rigid pose, "
        f"not fitted from these numbers"
    )
    if out.provenance == "identity":
        out.messages.append(
            "that pose is the identity, because the project was already in part space when the "
            "array was installed -- so this is not an independent measurement of anything. It is "
            "the calibration file's claim, drawn where the existing nominals say it goes. The "
            "check worth doing is visual: does the array land on the real sensors in the photos"
        )
    elif out.provenance == "manual":
        out.warnings.append(
            "this pose was set by hand over a photograph, so it is an eye fit: good to "
            "centimetres on a body this size, and carrying no residual anyone can read. Snap and "
            "nudge three or more anchors and solve to turn it into a measurement"
        )
    if out.n_anchor_marks and out.n_anchor_marks < 6:
        out.warnings.append(
            f"only {out.n_anchor_marks} anchor mark(s) on the array. Three anchors in two photos "
            f"each is the minimum that determines a pose, and the minimum is also the point at "
            f"which a single mis-clicked anchor moves the whole answer with nothing to contradict "
            f"it"
        )
    if not inst.anchors_off:
        out.warnings.append(
            "this array's marks are inside the solve, so the calibration has been allowed to move "
            "the cameras. Whatever agreement is reported below is then partly the cameras having "
            "been pulled towards the file, which is the circularity this feature is supposed to "
            "avoid -- set anchors_off on the instance unless you meant this"
        )
    return out


# -------------------------------------------- fitting the array to the photographs


@dataclass
class MemberResidual:
    """One sensor's own disagreement with the pose the whole array was given."""

    serial: str = ""
    n_anchors: int = 0
    rms: float = 0.0
    """Distance from this sensor's marked anchors to where the fitted array puts
    them, in nominal units."""
    worst: float = 0.0
    used: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "serial": self.serial,
            "n_anchors": self.n_anchors,
            "rms": round(float(self.rms), 3),
            "worst": round(float(self.worst), 3),
            "used": bool(self.used),
            "note": self.note,
        }


@dataclass
class ArrayFit:
    """The rigid fit of the whole array to its marks, and who disagreed with it."""

    ok: bool = False
    stage: str = "not started"
    n_anchors: int = 0
    n_views: int = 0
    rms: float = 0.0
    """Fit residual in nominal units, over the anchors that were used."""
    scale: float = 1.0
    worst_triangulation_px: float = 0.0
    thin_angle_deg: float = 0.0
    """Smallest ray angle any used anchor was triangulated on. A mark seen twice
    from nearly the same place has a depth nobody measured, and it enters the fit
    looking exactly like a good one -- see ``multispy.harvest`` for the same trap
    costing a solve."""
    members: list[MemberResidual] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stage": self.stage,
            "n_anchors": self.n_anchors,
            "n_views": self.n_views,
            "rms": round(float(self.rms), 3),
            "scale": round(float(self.scale), 6),
            "worst_triangulation_px": round(float(self.worst_triangulation_px), 2),
            "thin_angle_deg": round(float(self.thin_angle_deg), 2),
            "members": [m.to_dict() for m in self.members],
            "dropped": list(self.dropped),
            "messages": list(self.messages),
            "warnings": list(self.warnings),
        }


def fit_from_anchors(
    project: Any,
    *,
    instance_id: str = ARRAY_INSTANCE,
    allow_scale: bool = False,
    cull: float = 3.0,
    apply: bool = True,
) -> ArrayFit:
    """Fit the array's six degrees of freedom to its marks, and name the sensors
    that do not fit.

    The arithmetic is the easy direction, exactly as in
    :func:`multispy.solve.place_muted_instances`: the cameras are finished and
    fixed, each anchor is triangulated from its own marks alone, and the array is
    fitted rigidly to the result. Nothing here can reach the cameras.

    **The reweighting is per sensor, not per anchor**, and that is the point of
    the whole module. A rigid body cannot flex, so a sensor the file puts in the
    wrong place does not produce one large residual -- it produces a small, even
    disagreement spread over the pose, which no per-mark outlier test will find.
    Grouping the residuals by serial and culling whole sensors is the pattern
    ``_reweight_instances`` uses on bodies, applied one level down, and it is
    what turns "the array fits to 14 mm" into "fourteen sensors fit to 3 mm and
    this one is 40 mm out".

    ``allow_scale`` is a units check and not a degree of freedom anyone wants:
    the array's size is CAD and calibration truth. A scale that comes back near
    1000 or 0.001 says the project's nominal units and the file's disagree. Leave
    it off for the pose you keep.
    """
    from .part import intrinsics_for

    out = ArrayFit()
    inst = next((o for o in getattr(project, "instances", []) if o.id == instance_id), None)
    if inst is None:
        out.stage = "no sensor array in this project"
        return out
    template = project.templates.get(inst.template)
    if template is None:
        out.stage = "the array's template is missing"
        return out
    scale = float(template.unit_scale or 0.001)
    locals_mm = {a.name: np.asarray(a.xyz, dtype=float) for a in template.anchors}

    cams: dict[str, SolvedCamera] = {}
    for im in project.active_images():
        if im.R is None or im.t is None:
            continue
        cams[im.id] = SolvedCamera(
            iid=im.id,
            R=np.asarray(im.R, dtype=float),
            t=np.asarray(im.t, dtype=float),
            cam=intrinsics_for(project, im),
            width=im.width,
            height=im.height,
        )
    out.n_views = len(cams)

    marks: dict[str, list[tuple[str, np.ndarray]]] = {}
    for im in project.active_images():
        if im.id not in cams:
            continue
        for key, uv in im.anchor_obs.items():
            iid, _sep, name = key.partition("/")
            if iid != instance_id or name not in locals_mm:
                continue
            marks.setdefault(name, []).append((im.id, np.asarray(uv, dtype=float)))

    source: list[np.ndarray] = []
    target: list[np.ndarray] = []
    names: list[str] = []
    worst_px = 0.0
    thin = 180.0
    for name, seen in sorted(marks.items()):
        if len(seen) < 2:
            continue
        X, err, angle = triangulate_views([cams[i] for i, _ in seen], [uv for _, uv in seen])
        if not np.all(np.isfinite(X)) or not math.isfinite(err):
            continue
        source.append(locals_mm[name] * scale)
        target.append(X)
        names.append(name)
        worst_px = max(worst_px, float(err))
        thin = min(thin, float(angle))
    out.n_anchors = len(names)
    out.worst_triangulation_px = worst_px
    out.thin_angle_deg = 0.0 if not names else thin

    if len(names) < 3:
        out.stage = "not enough marked anchors"
        out.warnings.append(
            f"{len(names)} anchor(s) of this array reached two or more photographs. Three is the "
            f"minimum that fixes a pose, and two leaves the array free to spin about the line "
            f"joining them"
        )
        return out

    S = np.array(source)
    T = np.array(target)
    serials = [n.rpartition("-")[0] or n for n in names]

    keep = np.ones(len(names), dtype=bool)
    fit = similarity_fit(S, T, allow_scale=allow_scale)
    for _pass in range(3):
        fit = similarity_fit(S[keep], T[keep], allow_scale=allow_scale)
        pred = fit.scale * (S @ fit.R.T) + fit.t
        err = np.linalg.norm(T - pred, axis=1) / scale
        by_serial: dict[str, list[float]] = {}
        for s, e in zip(serials, err):
            by_serial.setdefault(s, []).append(float(e))
        medians = np.array([float(np.median(v)) for v in by_serial.values()])
        level = float(np.median(medians))
        spread = float(np.median(np.abs(medians - level))) * 1.4826
        limit = level + cull * max(spread, 1e-6)
        bad = {s for s, v in by_serial.items() if float(np.median(v)) > limit}
        if len(by_serial) - len(bad) < 2 or not bad:
            break
        keep = np.array([s not in bad for s in serials])

    pred = fit.scale * (S @ fit.R.T) + fit.t
    err = np.linalg.norm(T - pred, axis=1) / scale
    for serial in sorted(set(serials)):
        rows = [i for i, s in enumerate(serials) if s == serial]
        used = bool(keep[rows].any())
        e = err[rows]
        out.members.append(
            MemberResidual(
                serial=serial,
                n_anchors=len(rows),
                rms=float(np.sqrt(np.mean(e * e))),
                worst=float(np.max(e)),
                used=used,
                note=""
                if used
                else "this sensor's marks sit far enough off the rigid array that it was left out "
                "of the pose. Either its transform in the file is wrong, or its anchors were "
                "clicked on the wrong corner -- both are worth looking at before trusting it",
            )
        )
        if not used:
            out.dropped.append(serial)

    out.rms = float(np.sqrt(np.mean(err[keep] ** 2)))
    out.scale = float(fit.scale)
    out.ok = True
    out.stage = "done"

    if apply:
        inst.R = np.asarray(fit.R, dtype=float)
        inst.t = np.asarray(fit.t, dtype=float)
        inst.manual = False
        inst.pose_in_part_space = bool(
            getattr(project, "in_part_space", lambda: False)()
        )

    units = str(getattr(project, "nominal_units", "mm") or "mm")
    out.messages.append(
        f"the array was fitted rigidly to {int(keep.sum())} of {len(names)} marked anchors across "
        f"{out.n_views} photograph(s), to {out.rms:.2f} {units} rms. The cameras were held fixed, "
        f"so none of this moved them"
    )
    if out.dropped:
        out.messages.append(
            f"{len(out.dropped)} sensor(s) were culled for disagreeing with the rigid array: "
            + ", ".join(out.dropped)
            + ". That is the interesting output, not the rms: a rigid fit absorbs a bad sensor "
            "into the pose, so a sensor that still stands out is one the array could not explain"
        )
    if allow_scale and abs(math.log10(max(out.scale, 1e-12))) > 0.05:
        out.warnings.append(
            f"the free scale came back at {out.scale:.4g}, not 1. The array's size is CAD and "
            f"calibration truth, so this is a units disagreement between the file and this "
            f"project's nominals, not a measurement -- and a factor near 1000 is the classic one"
        )
    if out.thin_angle_deg and out.thin_angle_deg < 5.0:
        out.warnings.append(
            f"the thinnest triangulation angle among the used anchors is "
            f"{out.thin_angle_deg:.1f} degrees. Below about 5 the anchor's depth is not really "
            f"measured, and it enters this fit looking exactly like a good one"
        )
    if out.worst_triangulation_px > 8.0:
        out.warnings.append(
            f"the worst anchor triangulated to {out.worst_triangulation_px:.1f} px against its "
            f"own marks, which usually means two different features were marked under one anchor "
            f"name rather than one feature marked imprecisely"
        )
    return out


# ------------------------------------------- measuring the model frame from a project


@dataclass
class MeasuredFrame:
    """A model frame read off a project that already has bodies fitted to photographs."""

    frames: dict[str, np.ndarray] = field(default_factory=dict)
    pooled: np.ndarray | None = None
    spread_deg: float = 0.0
    """Worst angle between any one sensor's frame and the pooled mean. This is
    the number that says whether a frame was measured or merely computed: a
    spread near the thing being measured means the bodies disagree and the
    answer is noise wearing a matrix."""
    pairs: list[dict[str, Any]] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": {k: np.asarray(v).round(6).tolist() for k, v in self.frames.items()},
            "pooled": None if self.pooled is None else np.asarray(self.pooled).round(6).tolist(),
            "spread_deg": round(float(self.spread_deg), 3),
            "pairs": list(self.pairs),
            "messages": list(self.messages),
            "warnings": list(self.warnings),
        }


def measure_model_frame(
    project: Any, claims: Sequence[SensorClaim], *, max_mm: float = 60.0
) -> MeasuredFrame:
    """Read the model-to-calibration frame off bodies somebody already fitted.

    The correspondence is the delicate part, and it is made **independent of the
    answer**: each sensor is matched to the fitted body whose model origin is
    nearest its declared field-of-view centre. That works because these models
    are drawn about the FOV centre, so the match is a comparison of two positions
    and does not involve any orientation -- which is what stops this measuring
    the convention it assumed. Matching on rotation instead was tried first and
    is circular; it returned two matches out of fifteen and a different answer
    for each.

    Only pairs closer than ``max_mm`` are used, and the pairing is one-to-one
    (greedy nearest-neighbour double-claims bodies and quietly halves the
    sample). Each surviving pair gives one frame; the mean is orthonormalised and
    the spread about it is reported, because a frame is only a measurement if the
    sensors agree on it.
    """
    out = MeasuredFrame()
    bodies: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for inst in getattr(project, "instances", []):
        template = project.templates.get(inst.template)
        if template is None or inst.R is None or inst.t is None or inst.id == ARRAY_INSTANCE:
            continue
        scale = float(template.unit_scale or 0.001)
        bodies.append(
            (
                inst.id,
                Path(str(template.mesh_path or "")).stem,
                np.asarray(inst.R, dtype=float),
                np.asarray(inst.t, dtype=float) / scale,
            )
        )
    if not bodies or not claims:
        out.warnings.append(
            "nothing to measure against: this project has no placed bodies, so the model frame "
            "has to come from a quarter turn and a photograph instead"
        )
        return out

    B = np.array([b[3] for b in bodies])
    P = np.array([np.asarray(c.cfov, dtype=float) for c in claims])
    D = np.linalg.norm(P[:, None, :] - B[None, :, :], axis=2)
    taken: set[int] = set()
    matched: list[tuple[SensorClaim, tuple[str, str, np.ndarray, np.ndarray], float]] = []
    for i, j in sorted(
        ((i, int(np.argmin(D[i]))) for i in range(len(claims))), key=lambda p: D[p[0], p[1]]
    ):
        order = np.argsort(D[i])
        for k in order:
            if int(k) in taken:
                continue
            if D[i, k] <= max_mm:
                taken.add(int(k))
                matched.append((claims[i], bodies[int(k)], float(D[i, int(k)])))
            break

    if len(matched) < 2:
        out.warnings.append(
            f"only {len(matched)} sensor(s) matched a fitted body within {max_mm:.0f} mm, which "
            f"is not a measurement. Either these bodies are not these sensors, or the project is "
            f"not in the same frame as the file"
        )
        return out

    grouped: dict[str, list[np.ndarray]] = {}
    for claim, body, dist in matched:
        C = claim.R.T @ body[2]
        grouped.setdefault(claim.part_number or "sensor", []).append(C)
        out.pairs.append(
            {
                "serial": claim.serial,
                "part_number": claim.part_number,
                "instance": body[0],
                "model": body[1],
                "distance_mm": round(dist, 1),
            }
        )

    from .geometry import orthonormalize

    pooled = orthonormalize(np.mean([C for v in grouped.values() for C in v], axis=0))
    out.pooled = pooled
    out.frames = {k: orthonormalize(np.mean(v, axis=0)) for k, v in grouped.items()}
    out.spread_deg = max(
        _angle_between(pooled, C) for v in grouped.values() for C in v
    )
    out.messages.append(
        f"the model frame was measured from {len(matched)} sensor(s) matched to fitted bodies by "
        f"field-of-view centre, agreeing to {out.spread_deg:.1f} degrees. The matching used "
        f"positions only, so it could not have assumed the frame it then measured"
    )
    if out.spread_deg > 15.0:
        out.warnings.append(
            f"those bodies disagree by {out.spread_deg:.0f} degrees about what the frame is, "
            f"which is most of a quarter turn: this is not a measurement yet. Fitted orientation "
            f"is the weakest thing in a project of this kind -- a 170 mm body at 4 m turns a "
            f"millimetre of position error into degrees -- so trust it only when the spread is "
            f"small"
        )
    return out


def _angle_between(A: np.ndarray, B: np.ndarray) -> float:
    cos = (float(np.trace(np.asarray(A).T @ np.asarray(B))) - 1.0) / 2.0
    return float(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))


# ------------------------------------- inheriting clicks already made on the bodies


@dataclass
class AdoptionReport:
    """Marks carried from separately placed sensor bodies onto the welded array."""

    ok: bool = False
    n_marks: int = 0
    n_anchors: int = 0
    pairs: list[dict[str, Any]] = field(default_factory=list)
    unmatched_members: list[str] = field(default_factory=list)
    unmatched_bodies: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_marks": self.n_marks,
            "n_anchors": self.n_anchors,
            "pairs": list(self.pairs),
            "unmatched_members": list(self.unmatched_members),
            "unmatched_bodies": list(self.unmatched_bodies),
            "messages": list(self.messages),
            "warnings": list(self.warnings),
        }


def adopt_body_marks(
    project: Any,
    build: ArrayBuild,
    *,
    instance_id: str = ARRAY_INSTANCE,
    max_mm: float = 60.0,
) -> AdoptionReport:
    """Carry the clicks already made on individual sensor bodies onto the array.

    A cell that was marked the old way has the evidence the array needs and no
    way to use it: the clicks belong to ``obj7/a3``, and the array wants
    ``sensor_array/100641-a3``. The two name the same corner of the same model,
    so the mark transfers exactly -- the anchor's position in the model is known,
    :attr:`ArrayMember.R` and :attr:`ArrayMember.t` say where that model sits in
    the array, and the pixel the user clicked does not change at all. On the
    rear-module cell that is 377 clicks the array would otherwise ask for again.

    **Nothing is moved and nothing is deleted.** The original bodies keep their
    marks and their poses; this copies the observations under new keys. If the
    array turns out to be the wrong idea, deleting it leaves the project exactly
    as it was.

    The correspondence is by field-of-view centre against the body's own origin,
    the same positional match :func:`measure_model_frame` uses and for the same
    reason: it involves no orientation, so it cannot assume what it is about to
    measure. A body further than ``max_mm`` from any sensor is left alone and
    named, because a wrong pairing here is worse than a missing one -- it would
    put a real click on the wrong sensor and convict an innocent transform.

    **What this does not buy.** These marks already shaped the cameras in a
    project where the bodies voted, so a fit built on them tests the calibration
    file against the photographs *as reconstructed with those marks in them*, not
    against a reconstruction that never saw them. It is still the photographs
    arbitrating the file, which is the question; it is not an independent check
    of the cameras.
    """
    from .project import ObjectAnchor, anchor_key, clean_anchor_name

    out = AdoptionReport()
    inst = next((o for o in project.instances if o.id == instance_id), None)
    template = None if inst is None else project.templates.get(inst.template)
    if inst is None or template is None:
        out.warnings.append("there is no sensor array in this project to carry marks onto")
        return out

    scale = float(template.unit_scale or 0.001)
    bodies = []
    for other in project.instances:
        if other.id == instance_id or other.R is None or other.t is None:
            continue
        other_template = project.templates.get(other.template)
        if other_template is None or not other_template.anchors:
            continue
        bodies.append((other, other_template))
    if not bodies:
        out.warnings.append(
            "no separately placed bodies carry anchors, so there is nothing to inherit"
        )
        return out

    taken: set[str] = set()
    existing = {a.name for a in template.anchors}
    for member in build.members:
        if not member.R:
            out.unmatched_members.append(member.serial)
            continue
        centre = np.asarray(member.centre, dtype=float)
        best: tuple[float, Any, Any] | None = None
        for other, other_template in bodies:
            if other.id in taken:
                continue
            origin = np.asarray(other.t, dtype=float) / float(other_template.unit_scale or 0.001)
            dist = float(np.linalg.norm(centre - origin))
            if best is None or dist < best[0]:
                best = (dist, other, other_template)
        if best is None or best[0] > max_mm:
            out.unmatched_members.append(member.serial)
            continue
        dist, other, other_template = best
        taken.add(other.id)

        R = np.asarray(member.R, dtype=float)
        t = np.asarray(member.t, dtype=float)
        ratio = float(other_template.unit_scale or 0.001) / scale
        carried = 0
        for anchor in other_template.anchors:
            key = anchor_key(other.id, anchor.name)
            marks = [(im, im.anchor_obs[key]) for im in project.images if key in im.anchor_obs]
            if not marks:
                continue
            name = clean_anchor_name(f"{member.serial}-{anchor.name}")
            local = np.asarray(anchor.xyz, dtype=float) * ratio
            if name not in existing:
                template.anchors.append(
                    ObjectAnchor(
                        name=name,
                        xyz=[float(v) for v in (R @ local + t)],
                    )
                )
                existing.add(name)
                out.n_anchors += 1
            for im, uv in marks:
                im.anchor_obs[anchor_key(instance_id, name)] = [float(uv[0]), float(uv[1])]
                carried += 1
                out.n_marks += 1
            member.anchors.append(name)
        out.pairs.append(
            {
                "serial": member.serial,
                "instance": other.id,
                "label": other.label,
                "distance_mm": round(dist, 1),
                "marks": carried,
            }
        )

    out.unmatched_bodies = [o.id for o, _t in bodies if o.id not in taken]
    out.ok = out.n_marks > 0
    if out.ok:
        out.messages.append(
            f"{out.n_marks} mark(s) on {out.n_anchors} anchor(s) carried from "
            f"{len(out.pairs)} separately placed body(ies) onto the array. The clicks "
            f"themselves are unchanged and the original bodies keep theirs -- the same pixel "
            f"now also names a point on the welded body"
        )
    else:
        out.warnings.append(
            "no marks were carried: no sensor in the array matched a placed body within "
            f"{max_mm:.0f} mm of its field-of-view centre"
        )
    if out.unmatched_members:
        out.messages.append(
            f"{len(out.unmatched_members)} sensor(s) in the array had no body within "
            f"{max_mm:.0f} mm and inherit nothing: {', '.join(out.unmatched_members)}"
        )
    if out.unmatched_bodies:
        out.messages.append(
            f"{len(out.unmatched_bodies)} placed body(ies) matched no sensor and were left "
            f"alone: {', '.join(out.unmatched_bodies[:8])}"
            + ("..." if len(out.unmatched_bodies) > 8 else "")
        )
    return out
