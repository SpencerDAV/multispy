"""Project data model and JSON persistence.

A project is one ``.multispy`` JSON file plus the photos it points at. Image
paths are stored relative to the project file so a project folder stays
portable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np

from .dirgroup import DirectionGroup
from .mesh import FEATURE_ANGLE_DEG

FORMAT_VERSION = 4
"""Bumped from 3 when reference planes arrived.

Additive fields have not bumped this before, and the reasoning was that an
older build ignoring an unknown key is harmless. It is not harmless here,
because the server autosaves: an older build would open a project carrying
datum planes, drop them on the floor as an unknown key, and write them out of
existence the next time anything touched the file. A refusal to open is a
worse afternoon and a better outcome than losing the drawing's datums without
being told."""
"""Version 2 adds object templates and instances. Version 3 adds the part
instance and the per-image record of an edge refinement. Older files load
unchanged -- they simply have none."""

ANCHOR_SEP = "/"
"""Separates instance id from anchor name in an observation key.

Anchor observations live in the same flat ``{key: [u, v]}`` shape as tie points
so that the solver's pruning, connectivity and linear-initialisation stages can
treat both alike, which is what keeps this feature out of three different code
paths. Anchor names are sanitised to keep the key unambiguous.
"""


def anchor_key(instance_id: str, anchor_name: str) -> str:
    return f"{instance_id}{ANCHOR_SEP}{anchor_name}"


def split_anchor_key(key: str) -> tuple[str, str]:
    instance_id, _sep, anchor_name = key.partition(ANCHOR_SEP)
    return instance_id, anchor_name


def clean_anchor_name(name: str) -> str:
    """Anchor names index into observation keys, so the separator cannot appear."""
    cleaned = str(name or "").replace(ANCHOR_SEP, "-").strip()
    return cleaned[:60] or "anchor"


@dataclass
class AxisLine:
    """A control line segment, drawn along a world axis -- or along a direction
    the solve works out, if it names a direction group.

    Direction matters for an axis line: ``p0 -> p1`` is taken to point along the
    *positive* axis, which is how the sign ambiguity of the vanishing point gets
    resolved. It does not matter for a grouped line, whose residual is odd in the
    direction and squared; see ``dirgroup``.
    """

    axis: int  # 0=X, 1=Y, 2=Z
    p0: list[float]
    p1: list[float]
    uncertain: bool = False
    """Drawn along an edge you are not sure is really parallel to the axis.

    Not the same as deleting it. A doubtful line still says something, and in a
    photo with only two lines on an axis it may be all there is -- so it keeps
    contributing, at ``Settings.uncertain_factor`` times its usual sigma, and it
    is the first thing dropped when the solve decides something has to go."""
    direction_group: str | None = None
    """``DirectionGroup.id`` this line follows, instead of a world axis.

    The whole point of a group is that the direction has no name in the part's
    coordinate system: a cable tray, a conduit run, a handrail. You cannot say
    which axis such an edge follows, but you can say the edge in this photo is
    the same one -- or parallel to it -- in the next. ``None`` is an ordinary
    axis line, which is what every project written before groups existed
    contains.

    When this is set, ``axis`` is meaningless and is not read anywhere: the
    direction is a solve parameter. ``axis_segments`` therefore leaves a grouped
    line out, because a direction that is itself an output of the bundle cannot
    calibrate the camera that sees it."""

    def length(self) -> float:
        return float(np.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]))

    @property
    def is_free(self) -> bool:
        """True when this line follows a solved direction rather than a world axis."""
        return self.direction_group is not None


@dataclass
class CameraGroup:
    """A set of images sharing intrinsics -- i.e. shot on one camera at one zoom.

    Grouping is what makes the whole approach stable: one focal length
    constrained by every image's control lines *and* every tie point beats N
    independent focal lengths each constrained by four clicks.
    """

    id: str
    f: float | None = None
    cx: float | None = None
    cy: float | None = None
    pp_frame: list[int] | None = None
    """Image size ``cx``/``cy`` were measured in, as ``[width, height]``.

    A group shares one focal length because every photograph in it was taken
    through the same lens at the same zoom. It cannot share one principal point
    *in pixels* on the same reasoning: turn the phone on its side and the centre
    of the frame moves from (2000, 924) to (924, 2000), while the lens has not
    changed at all. Absolute pixels with no record of the frame they were read
    in are therefore ambiguous, and the ambiguity is not harmless -- applied to
    the wrong orientation they put the principal point a thousand pixels outside
    the picture, which is a large, quiet error that no residual names.

    So the frame is recorded alongside, and :meth:`principal_point_for` hands
    back the plain image centre for any photograph this was not measured in.
    ``None`` means either that no principal point was ever solved, or that the
    project predates this field -- see :func:`repair_principal_points`."""

    k1: float = 0.0
    lock_focal: bool = False
    lock_principal_point: bool = True
    lock_k1: bool = True
    exif_key: str | None = None
    """Which camera, at which zoom, this group was created for -- see
    :func:`multispy.exif.camera_key`.

    Written by the importer so a later import of the same lens lands in this
    group rather than starting a second one for it. Advisory only: nothing in
    the solve reads it, and clearing it costs nothing but the matching."""

    def principal_point_for(self, width: int, height: int) -> tuple[float, float]:
        """Where this group's principal point falls in an image of this size.

        The image centre unless this group carries a principal point that was
        measured in a frame of exactly these dimensions. Deliberately not
        rotated into another orientation: a real principal point sits within a
        percent or so of the centre, the rotation that would carry it there is
        not recorded anywhere (EXIF orientation 6 and 8 turn opposite ways and
        the file may be long gone), and guessing it wrong costs more than
        ignoring an offset of a few pixels. See :attr:`pp_frame`.
        """
        centre = (width / 2.0, height / 2.0)
        if self.cx is None or self.cy is None:
            return centre
        if self.pp_frame is not None and tuple(self.pp_frame) != (width, height):
            return centre
        if not (0.0 <= self.cx <= width and 0.0 <= self.cy <= height):
            # No frame recorded and it does not even land on the picture. This
            # is the legacy case repair_principal_points exists to clean up;
            # refusing it here too means a project read by some other path
            # still cannot be solved with a principal point off the sensor.
            return centre
        return (float(self.cx), float(self.cy))


@dataclass
class ImageView:
    id: str
    path: str
    width: int
    height: int
    group: str = "cam0"
    enabled: bool = True
    axis_lines: list[AxisLine] = field(default_factory=list)
    observations: dict[str, list[float]] = field(default_factory=dict)
    anchor_obs: dict[str, list[float]] = field(default_factory=dict)
    """Known-object anchors marked in this photo, keyed ``"<instance>/<anchor>"``.

    Kept separate from ``observations`` because these are not free points -- their
    world positions are dictated by the instance's pose and the model's geometry.
    """
    # solved extrinsics, world-to-camera
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    edge_refined: bool = False
    """This camera's pose was nudged by the edge refinement rather than by the
    solve alone.

    Recorded on the image, not in a report, because the pose outlives the report
    that produced it: a project reopened a week later would otherwise give no
    sign that one of its cameras carries a number no bundle adjustment ever
    agreed to."""
    R_unrefined: np.ndarray | None = None
    t_unrefined: np.ndarray | None = None
    """The pose as the solve left it, kept so a refinement can be undone exactly.

    Cheap insurance against the failure mode this whole feature has: an
    alignment onto the wrong edges is confident, plausible and wrong, and the
    only honest answer to it is to be able to put the old pose back without
    re-solving the entire project."""

    def axis_segments(self) -> dict[int, np.ndarray]:
        """Control lines regrouped as ``{axis: (N,4) array}`` for the geometry code.

        Grouped lines are left out, and that is the single place the rule lives:
        calibration reads this, and a vanishing point can only measure a camera
        against a direction already known. A line following a direction the
        bundle has yet to work out has nothing to offer here -- see ``dirgroup``
        for why a photo carrying only such lines still will not calibrate.
        """
        out: dict[int, list[list[float]]] = {}
        for ln in self.axis_lines:
            if ln.is_free:
                continue
            out.setdefault(ln.axis, []).append([ln.p0[0], ln.p0[1], ln.p1[0], ln.p1[1]])
        return {a: np.array(v, dtype=float) for a, v in out.items()}

    def free_lines(self) -> list[AxisLine]:
        """Control lines in this photo that follow a solved direction."""
        return [ln for ln in self.axis_lines if ln.is_free]

    def center(self) -> np.ndarray | None:
        """Camera centre in world coordinates."""
        if self.R is None or self.t is None:
            return None
        return -self.R.T @ self.t


@dataclass
class TiePoint:
    id: str
    label: str = ""
    xyz: np.ndarray | None = None
    nominal: list[float] | None = None
    """Where this point is *supposed* to be, in ``Project.nominal_units``.

    This is what puts a reconstruction into part space. A photogrammetric solve
    has no idea where the origin is or which way is up; a drawing does. Give
    three or more points the coordinates the drawing states and the solved frame
    stops being arbitrary and becomes the part's own frame -- at which point a
    CAD model of the part can be dropped in at the identity and the fit is
    meaningful.

    Stored in the project's nominal units rather than in metres, because that is
    what you read off the drawing, and a round 120.0 that silently becomes
    0.12000000000000001 in the file is a round number nobody can search for."""
    nominal_sigma: float | None = None
    """Tolerance on this point's nominal, in nominal units. ``None`` uses
    ``Settings.sigma_nominal``.

    A real tolerance, not a formality: it is what decides whether the solve
    bends to meet the drawing or the drawing bends to meet the solve. Tight on
    the datum features that define the frame, loose on everything else.

    One number for all three axes, which is right for a nominal somebody typed
    off a drawing and wrong for a metrology feature -- see
    ``nominal_sigma_axes``."""
    nominal_sigma_axes: list[float | None] | None = None
    """Per-axis tolerance, in nominal units, where one number will not do.

    Three entries; any one ``None`` falls back to ``nominal_sigma`` and then to
    ``Settings.sigma_nominal``. ``None`` for the whole field means the scalar
    governs every axis, which is the common case and stays untouched.

    This exists because a single-axis feature is not a point with a tolerance,
    it is a *plane* with a tolerance. A Perceptron ``Range`` or
    ``OneDimensionMinRange`` row measures one axis and says so outright, in
    ``Enabled``/``Disabled`` flags per axis. Applying its half-millimetre
    tolerance to the two axes nobody inspected does not state the drawing, it
    invents an inspection: on the PRM1 cell that pinned four axes -- p5's X and
    Z at 0.5 mm, p14's at 3.0 mm -- against photographs that have no opinion
    about them at all.

    The fix is a looser sigma on those axes rather than no sigma, and that
    distinction is measured, not aesthetic. Dropping the four uninspected locks
    on PRM1 took the origin's 95% radius from 27.61 mm to 60.67 mm and swung its
    weak direction 54 degrees while the reprojection RMS held at 2.0 px -- every
    camera that marks p5 is looking down the axis in question, so the lock is
    weak evidence and the only evidence that axis has. A nominal with a ``None``
    coordinate is the way to say "no evidence"; this field is the way to say
    "evidence worth less"."""
    nominal_source: str = ""
    """Which named feature this point's nominal was taken from, if any.

    Provenance again, and for the same reason ``ObjectInstance.calibrated``
    carries a session: a typed nominal and one adopted from a calibration file
    are different kinds of claim. A typed one is what someone read off a drawing.
    An adopted one inherits everything that was wrong with the sitting that
    produced it, so when a session turns out to have been calibrated against a
    part positioned half a metre out, this is what makes it possible to find
    every nominal that came from it instead of re-checking all of them."""
    uncertain: bool = False
    """Marked where you could not quite see the feature.

    Keeps contributing, at ``Settings.uncertain_factor`` times its usual sigma,
    and is dropped sooner than a confident mark when the outlier pass runs."""

    def nominal_sigma_on(self, axis: int, default: float) -> float:
        """Tolerance governing one axis of this point's nominal, in nominal units.

        The fallback chain written once, in one place, because it has three
        links and every caller that re-implemented it would be a place for the
        per-axis value to be quietly ignored: the per-axis entry, then the
        scalar, then the project default the caller hands in.

        ``default`` is passed rather than read, because a tie point does not
        know which project it belongs to and should not have to.
        """
        axes = self.nominal_sigma_axes
        if axes is not None and 0 <= axis < len(axes) and axes[axis] is not None:
            return float(axes[axis])
        if self.nominal_sigma is not None:
            return float(self.nominal_sigma)
        return float(default)

    def nominal_is_partial(self) -> bool:
        """True when this point states some axes of its nominal and not others.

        A different thing from carrying no nominal at all, and worth its own
        question: a partial nominal contributes to the solve but cannot help fix
        the frame, which is the distinction :meth:`Project.in_part_space` turns
        on.
        """
        if not self.nominal or len(self.nominal) != 3:
            return False
        stated = [v is not None for v in self.nominal]
        return any(stated) and not all(stated)


@dataclass
class ReferencePlane:
    """A datum surface, typed in from the drawing and carried into the CAD export.

    Stated in part space and in the project's nominal units, because that is
    the frame and those are the numbers a drawing's datums arrive in: "Z = 995"
    is something somebody reads off a print, and a plane stored in metres would
    make that a conversion done by hand every time it is typed or read back.

    A plane is not evidence and never enters the solve. It is a surface the
    measurement is *reported against* -- the thing a CAD user dimensions to
    once the scene is open in front of them. That is why it carries no
    tolerance and no residual: it states where a datum is, rather than claiming
    to have found one.

    ``normal`` and ``offset`` rather than three points on the surface, because
    a datum on a drawing is a direction and a distance, and three points would
    invite a plane that is nearly but not exactly the one that was meant.

    That is the right argument for a datum off a print, and the wrong one for
    every surface in the cell that no drawing describes: a fence, a floor, the
    face of a tooling plate. Those have no stated direction and no stated
    distance -- they are simply there, in the photographs, and what is wanted
    is the plane they lie in. So a plane may instead name four ``corners``,
    which are ordinary tie points marked across the photographs like any
    other, and the solve fits the surface to where they land. ``normal`` and
    ``offset`` are then outputs rather than inputs: recomputed after every
    bundle, stored so that everything downstream -- ``describe``, ``basis``,
    the exporter -- keeps working without knowing which kind of plane it has.
    """

    id: str
    label: str = ""
    normal: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    """Plane normal in part space. Need not be unit length."""
    offset: float = 0.0
    """Signed distance from the origin along ``normal``, in nominal units."""
    size: float | None = None
    """Half-width of the square drawn for it, in nominal units.

    A plane is infinite and a CAD file cannot hold an infinite face, so one gets
    drawn at some size. ``None`` sizes it to the scene, which is right until
    somebody wants a datum that visibly overhangs the part.

    Ignored for a drawn plane, which has four real corners and therefore a real
    extent -- the one case where the size is measured rather than chosen.
    """

    corners: list[str] = field(default_factory=list)
    """Tie-point ids, in order around the quad, for a plane drawn on the photos.

    Four of them, and empty for a typed plane. They are ordinary tie points:
    marked in two or more photographs each, triangulated by the same solve as
    everything else, and carrying their own residuals. Nothing about this plane
    is a separate kind of evidence -- it is four points and the surface through
    them.
    """

    quad: list[list[float]] | None = None
    """The four corners projected onto the fitted plane, in nominal units.

    Projected rather than raw, because four measured points are never exactly
    coplanar and a CAD face must be. The gap between the two is what
    :attr:`flatness` reports, so the face is exact and the error is stated
    instead of being quietly absorbed into the geometry.
    """

    flatness: float | None = None
    """How far the worst corner sat off the fitted plane, in nominal units.

    The honest version of "these four points define a plane": they do not,
    quite, and this says by how much. Nothing uses it but the panel, which is
    the point -- it is for the person deciding whether to trust the surface.
    """

    @property
    def is_drawn(self) -> bool:
        """Was this fitted to marked corners rather than typed off a drawing?"""
        return len(self.corners) >= 3

    def unit_normal(self) -> np.ndarray:
        n = np.array(self.normal, dtype=float)
        length = float(np.linalg.norm(n))
        if length < 1e-12:
            return np.array([0.0, 0.0, 1.0])
        return n / length

    def origin(self) -> np.ndarray:
        """The point on the plane closest to the origin, in nominal units."""
        return self.unit_normal() * float(self.offset)

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(u, v, n)``: two in-plane directions and the normal.

        ``u`` is chosen against whichever world axis the normal leans on least,
        so a plane normal to Z gets a sensible X-ish ``u`` rather than a
        degenerate one.
        """
        n = self.unit_normal()
        seed = np.eye(3)[int(np.argmin(np.abs(n)))]
        u = seed - n * float(seed @ n)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        return u, np.cross(n, u), n

    def describe(self, units: str = "mm") -> str:
        """How the panel and the export name it, e.g. ``Z = 995 mm``."""
        n = self.unit_normal()
        for axis, name in enumerate("XYZ"):
            if abs(abs(n[axis]) - 1.0) < 1e-9:
                value = self.offset * (1.0 if n[axis] > 0 else -1.0)
                return f"{name} = {value:g} {units}"
        return (
            f"n=({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f}) at {self.offset:g} {units}"
        )


@dataclass
class ObjectAnchor:
    """A point on a known object's surface, in the model's own local coordinates
    and its own units.

    Only features a person can unambiguously identify in a photograph are worth
    marking -- body corners, mount-hole centres, the rim of a lens. The middle of
    a flat face is unmarkable because nothing in the photo locates it.
    """

    name: str
    xyz: list[float]


@dataclass
class MeshPiece:
    """A named stretch of one mesh: which vertices and faces belong to it.

    A template normally describes one body, and then this is empty. It is for a
    mesh welded out of several -- the sensor array, where fifteen sensors become
    one rigid object -- and it is what keeps that body from being anonymous once
    it is one file. Without it the merged mesh can be drawn and placed but not
    *discussed*: nothing can say which sixth of it the file convicted, which
    sixth a residual belongs to, or which sixth to leave out and build again.

    ``verdict`` is whatever the thing that welded it had to say about the piece
    -- for the array, the field-of-view verdict from
    :func:`multispy.sensors.diagnose`. Carried rather than recomputed, because
    it is a judgement made at build time against the file, and the project that
    holds the mesh afterwards has no way to reach that file again.
    """

    name: str
    v0: int = 0
    v1: int = 0
    f0: int = 0
    f1: int = 0
    verdict: str = ""


@dataclass
class OpticalFrame:
    """Where a camera actually looks, relative to the body the CAD model describes.

    Without this, solving a camera array tells you where each plastic shell sits,
    which is not what anyone wants to know. With it, the solve reports the real
    extrinsics of every camera in the rig: entrance pupil and optical axis.

    ``forward`` and ``up`` are directions in model-local coordinates; ``center``
    is a position in model-local units.
    """

    center: list[float]
    forward: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    up: list[float] = field(default_factory=lambda: [0.0, -1.0, 0.0])
    fov_deg: float | None = None
    """Nominal horizontal field of view, if known. Only ever used for drawing a
    frustum at the right size -- nothing in the solve depends on it, since the
    photos being marked come from a different camera entirely."""


@dataclass
class ObjectTemplate:
    """A known object: its mesh, its real size, and the points marked on it.

    One template, many instances -- which is the whole point for a camera array.
    Ten identical cameras share one template, so measuring the body once pins all
    ten placements, and every anchor marked in every photo refines the same
    shared geometry.
    """

    id: str
    name: str = ""
    mesh_path: str | None = None
    units: str = "mm"
    unit_scale: float = 0.001
    """World units per model unit. Kept explicitly alongside ``units`` so an
    unusual scale factor survives a round trip."""
    crease_angle: float = FEATURE_ANGLE_DEG
    """Facet-to-facet angle below which an edge is not drawn, in degrees.

    A property of the part rather than of the file: a heavily filleted body, or
    one tessellated finely enough that no two neighbouring facets differ by much,
    loses its curves from the wireframe entirely at the default. Stored per
    template because one project can hold both a machined bracket and a turned
    shaft, which want different answers."""
    anchors: list[ObjectAnchor] = field(default_factory=list)
    pieces: list[MeshPiece] = field(default_factory=list)
    """Named stretches of the mesh, for a body welded out of several. Empty for
    an ordinary one-body model, which is almost all of them."""
    optical: OpticalFrame | None = None

    def anchor(self, name: str) -> ObjectAnchor | None:
        return next((a for a in self.anchors if a.name == name), None)

    def anchor_points(self) -> dict[str, np.ndarray]:
        """Anchors in world units, keyed by name."""
        return {
            a.name: np.array(a.xyz, dtype=float) * self.unit_scale for a in self.anchors
        }


@dataclass
class ObjectInstance:
    """One placement of a template in the scene, with a 6-DoF pose to solve for.

    ``R`` and ``t`` map model-local world-unit coordinates into the scene:
    ``X_world = R @ p_local + t``. Note this is object-to-world, the opposite
    sense from an image's world-to-camera ``R``.
    """

    id: str
    template: str
    label: str = ""
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    locked: bool = False
    """Hold this placement fixed during the bundle adjustment. Useful once one
    body is trusted and you want it to define the frame for the rest."""
    anchors_off: bool = False
    """This body's anchor marks are not evidence about where the cameras are.

    The body stays in the scene, keeps every anchor the user clicked, and is
    still placed and still reported with its shape error -- but its marks are
    out of the solve entirely: out of the connectivity graph, out of the linear
    initialisation, out of the bundle. The cameras and the tie points come out
    exactly as they would if the body had never been marked, and the body is
    then fitted to those cameras rather than allowed to move them.

    This is the setting the CAD guard's verdict leads to. ``cadguard`` could
    already measure the damage a bad body does and put the body-free cameras
    back, but the marks stayed live, so the next press of Solve re-made the
    mess: the restore was a snapshot, not a decision. A flag on the instance is
    the decision, and it survives the file.

    It is deliberately per *instance* rather than per template, because the
    thing that goes wrong is one placement's marks -- an anchor clicked on the
    wrong one of two similar corners -- and the same model placed nine other
    times may be marked perfectly. :data:`Settings.anchors_in_solve` is the
    blunt instrument for when none of them should vote.

    Distinct from deleting the marks, which is the only way this could be done
    before, and distinct in the way that matters: a deleted mark cannot be
    re-examined, cannot be re-clicked against what it used to be, and takes its
    body's placement with it. Nothing here is destructive."""
    is_part: bool = False
    """This is *the part itself*, not an object placed in the scene.

    A placed object has an unknown pose that anchors measure. The part has no
    pose to measure: once the point nominals have put the reconstruction into
    the part's own coordinate frame, the part is at the origin by definition,
    because that frame was built from the part's own drawing. So this instance
    is pinned at ``R = I, t = 0`` and never enters the bundle as a parameter --
    it carries no anchors, costs no unknowns, and its wireframe lands in every
    photograph the moment the cameras are solved.

    The flag lives on the instance rather than the template because it is a
    statement about a *placement*, which is what an instance is: the same CAD
    file could legitimately be the part in one project and a placed object in
    another. It sits beside ``locked`` and ``manual`` for the same reason -- all
    three say where a pose came from.

    At most one instance in a project carries it; :meth:`Project.set_part`
    enforces that."""
    manual: bool = False
    """This pose was set by hand, by dragging the model over a photograph, and
    is not to be thrown away.

    A solve normally clears the pose of any body it cannot place from anchors,
    which is right for a stale fit but wrong for a placement someone has just
    made by eye. ``locked`` would also preserve it, but ``locked`` means
    something else -- that this body defines the world frame -- so a hand-placed
    body needs a flag of its own. The pose still moves with the scene when the
    coordinates are re-expressed, and anchors still override it: three anchors
    in two photos measure the pose far better than an eye can judge it."""
    pose_in_part_space: bool = False
    """This pose is already expressed in part space, so re-expressing the scene
    must leave it alone.

    The bug this exists to stop, which cost a real placement three metres: when a
    solve re-expresses the scene in part space it carries hand-placed bodies
    along, because nothing downstream reconstructs them. Every other pose in the
    scene is rebuilt from scratch each solve and so is correctly in the *old*
    frame when that transform is applied -- but a manual pose is loaded from the
    project file, where the previous solve already left it in part space. Apply
    the transform again and it moves by the whole part-space offset. Solve again
    and it moves again. Measured on this cell: 2.9 metres per solve, cumulative,
    marching a fixture clean off the scene while the solve reported nothing wrong
    because a manual pose has no residual to report.

    So the frame a pose is in has to be recorded rather than assumed. False means
    the pose predates this flag or was set against an unaligned scene, and must
    be carried; True means it is already in part space and must not be touched.
    Set when the transform is applied, and set by the front end when a body is
    dragged in a project that is already in part space."""
    calibrated: str = ""
    """This pose came out of a sensor calibration file, and this says which one.

    The third provenance, beside ``locked`` and ``manual``, and it exists for the
    same reason they do: everything downstream has to know where a pose came
    from. A calibrated pose is not a measurement this project made, it is a claim
    imported from a document that :mod:`multispy.sensors` has already shown can
    be wrong by half a metre -- so it must never be mistaken for a solved pose,
    and a solve must not silently discard it either.

    It holds the calibration session rather than a bare ``True`` because that is
    the unit the faults come in: sensors calibrated in one sitting share whatever
    was wrong with that setup, so being able to see at a glance which bodies in
    the scene came from the same morning is worth the extra string.

    The circularity this guards is the one ``uncertainty.py`` names. Imported
    poses make excellent nominals -- they are spread across the whole cell, which
    is exactly what shortens the lever arm on the origin -- but a fit judged by
    how well it met nominals taken from the thing being judged has proved
    nothing. Keeping the provenance means a report can say which bodies are
    evidence and which are assumptions."""
    fit: dict[str, Any] = field(default_factory=dict)
    """How :mod:`multispy.bodyfit` placed this body, if it did: the verdict and
    its reasons, the two clicks, and the lookalike orientations it passed over.

    Empty for every other body. A body with one is also ``manual``, because no
    anchors stand behind it, but it differs from an eye-fit in one way that
    matters: it was measured against the cameras, so a re-solve that moves the
    cameras has to carry it along (see ``bodyfit.snapshot``)."""


@dataclass
class AxisLockConstraint:
    """Pins one world coordinate of a point. Three of these pin an origin, and a
    shared value across several points states a plane (``z = 0`` for a floor)."""

    point: str
    axis: int
    value: float = 0.0
    sigma: float = 0.01
    type: str = "axis_lock"
    source: str = "constraint"
    """``"constraint"`` when someone typed it, ``"nominal"`` when it was
    generated from a point's nominal XYZ. The solve treats the two identically;
    this only keeps the UI from showing a drawing's worth of generated locks in
    a panel meant for the handful a person entered by hand."""


@dataclass
class DistanceConstraint:
    """A known real-world distance between two tie points. One of these turns the
    solve from arbitrary-scale into metric."""

    point_a: str
    point_b: str
    value: float
    sigma: float = 0.01
    type: str = "distance"


Constraint = AxisLockConstraint | DistanceConstraint


@dataclass
class Settings:
    sigma_px: float = 1.5
    """Expected click accuracy for tie points, in pixels."""
    sigma_line_px: float = 2.0
    """Expected accuracy of control line endpoints, in pixels."""
    sigma_anchor_px: float = 2.0
    """Floor on a known-object anchor mark's accuracy, in pixels.

    A *floor*, not an estimate: ``reweight_instances`` raises it per body to
    whatever that body's own marks turn out to deserve. Keep it near
    ``sigma_px``, and resist the urge to set it high.

    That is counter-intuitive, because an anchor really is the least reliable
    thing in the project -- a tie point is a feature you can see and click,
    while an anchor is a model vertex whose position you have to *judge* from
    one 2D projection with all three axes guessed at once, and it has no free
    position to absorb the mistake: the model's geometry is rigid, so whatever
    you get wrong is pushed into the camera poses instead of staying local.

    But loosening the whole class is the wrong response, and measurably so. On
    the rig scene with one body deliberately mis-marked, raising this from 1.5
    to 6.0 made the *other* bodies' baselines worse by 2x (0.54 mm -> 1.08 mm),
    because it softens the well-marked bodies just as much as the bad one and
    they are what was holding the solve together. Discrimination is what helps,
    not blanket distrust: let this stay tight and let the per-body sigma and the
    outlier cull find the body that actually deserves to be doubted."""
    anchor_count_ref: float = 6.0
    """Anchor marks per body beyond which extra ones stop buying linear
    influence, so a densely marked object cannot outvote the tie-point network
    that holds the cameras. 0 disables the normalisation."""
    reweight_instances: bool = True
    """After a first pass, give each body a sigma measured from its own
    residuals, so an object that disagrees with the photos declares itself
    unreliable instead of dragging the cameras over to meet it."""
    anchors_in_solve: bool = True
    """Let known-object anchor marks be evidence about the cameras at all.

    Turn it off and every body behaves as though :attr:`~ObjectInstance.anchors_off`
    were set on it: the cameras and tie points are solved from tie points,
    control lines and nominals alone, and the bodies are fitted to the result
    afterwards. Nothing is deleted and nothing stops being drawn.

    The blunt instrument, and the one the user asked for by name after the
    per-body machinery kept being the long way round: on a cell with 28 bodies
    and 582 anchor marks, "this fit was good before the models went in" is a
    statement about all of them, and finding out which three are lying is a
    separate afternoon's work. This is the switch that says *not now* to the
    whole class without losing a single click.

    Default on, because a correctly marked body is a stronger claim than any
    tie point and is worth more than one -- see ``cadguard`` for the measured
    difference between the two cases. Off is a position, not a repair: the
    report says so on every solve, because a project quietly ignoring 582 marks
    while reporting a lovely RMS would be the most misleading state this
    program could be in."""
    sigma_nominal: float = 0.1
    """Default tolerance on a point nominal, in the project's nominal units.

    The number that decides whether the drawing bends to the photos or the
    photos bend to the drawing. Loose enough by default that a nominal places
    the part without overriding what the images actually show; tighten it per
    point on the datum features that are supposed to define the frame."""
    origin_good: float = 5.0
    """At or under this, the origin's confidence sphere reads green, in nominal
    units. A default, not a standard: the only right value is the tolerance the
    part is actually inspected to, and anyone reading the colour without
    setting this is reading my guess, not their requirement. The figure itself
    is always drawn beside the sphere for that reason."""
    origin_warn: float = 20.0
    """Over this, the sphere reads red. Between the two, amber."""
    sensor_tol: float = 10.0
    """How far a calibrated sensor may aim from the working volume the other
    sensors agree on and still count as agreeing, in nominal units.

    Loose on purpose, and chosen by the person inspecting the cell rather than
    here. It is the floor on the consensus threshold as well as the pass mark:
    :func:`multispy.sensors.robust_scale` will not let a cluster of sensors that
    happen to agree to a millimetre convict every honest sensor outside it, so
    this number is what the file is actually held to when it is unusually
    self-consistent."""
    sensor_warn: float = 50.0
    """Past this a sensor's transform counts as badly wrong rather than drifted,
    in nominal units. It also picks which description a failing sensor gets: a
    miss inside this, at a small implied aim angle, reads as a mechanical nudge,
    while one far outside it reads as a transform calibrated against the wrong
    nominal feature."""
    uncertain_factor: float = 3.0
    """How much looser a mark flagged uncertain is weighted, and how much sooner
    it is culled. 1.0 makes the flag a label with no effect on the solve."""
    cull_sigma: float = 5.0
    """Clicked marks worse than this many sigma after the first pass are dropped
    from the second. 0 disables culling. Guarded: nothing is dropped that would
    leave a track, an image or a body without enough marks to stay solvable."""
    cull_ceiling_factor: float = 8.0
    """Ceiling on the sigma an anchor mark is *culled* against, as a multiple of
    the tie-point scale the same pass measured. 0 removes the ceiling.

    A body's cull threshold is ``cull_sigma`` times its own sigma, and that
    sigma widens when the body fits badly -- so without a ceiling, the worse a
    body is marked the harder it becomes to catch any single bad mark on it.
    On the rear-module cell that reached 879 px, and 23 of 28 bodies had every
    mark beyond their own threshold: the check was still running and could no
    longer fail. Pinning the ceiling to the tie points, which no one body can
    widen, keeps a blunder catchable however loose its body has become. It does
    not touch how the body is *weighted*; a badly marked body still declares
    itself unreliable, it just stops excusing its own outliers."""
    huber_f_scale: float = 3.0
    """Robust loss knee, in multiples of sigma. Clicks beyond this get downweighted."""
    solve_principal_point: bool = False
    """Try the 3-vanishing-point orthocenter during initialisation. Noisy; off by default."""
    refine_focal: bool = True
    focal_bound_factor: float = 1.5
    """How far the bundle may move the focal length from the value the control
    lines measured, as a multiplying factor either way. Anything at or below 1
    removes the bound entirely -- to hold the focal still, set ``lock_focal`` on
    the camera group, which says so plainly and does not pretend to refine.

    A bound rather than a prior, because the focal does not need steering inside
    this window -- it needs a wall around a trap outside it. The focal is the one
    parameter shared by every image in a group, so a single badly marked known
    object can buy itself a cheap fit by shrinking it, and the cost lands on all
    nine photographs at once. Measured on the cell this was found on: a known
    object whose anchors were clicked onto the wrong features, already
    down-weighted to 569 px by ``reweight_instances``, still dragged a 2786 px
    focal to 1.6 px and reported convergence at a cost of 1.04e5 -- while the
    same solve with the focal held still finished at 3557. The collapse is not a
    cheaper answer the solver preferred, it is a local minimum it fell into and
    could not climb back out of, which is why tapering the body's weight cannot
    stop it and a wall can. A synthetic version of the same body takes the focal
    to 0.016 px, and to *negative* values on another seed: a camera turned
    inside out.

    1.5 is deliberately generous. The legitimate refinement on that cell moved
    the focal by 1% (2786 -> 2757), which is 0.4 of the control lines' own
    stated uncertainty, and EXIF agreed with the lines to 0.35%; a bundle that
    wants to move it by half has not refined a calibration, it has lost one.
    The number is a setting because control lines can be genuinely poor -- see
    the warning ``calibrate_all`` raises past 8% -- and someone in that position
    may need the room. Widen it before suspecting it, and prefer
    ``lock_focal`` if the focal is known."""
    edge_refine: bool = False
    """Allow the image-edge refinement to touch camera poses at all.

    Off, deliberately. Stage one -- projecting the part's wireframe from the
    pose the nominals already imply -- is pure geometry and cannot be wrong in
    any way the solve was not already wrong. Stage two looks at the photograph
    and is a different kind of claim: on a busy background it can find a
    confident alignment onto the wrong edges, and a wrong answer delivered
    confidently is worse than no answer. So it is opt-in, per image, and
    reversible."""
    edge_sigma_px: float = 1.6
    """Gaussian blur, in pixels of the *working* image, before the gradient.

    Sets what counts as an edge: too little and every bit of texture is one, too
    much and a real silhouette softens into nothing."""
    edge_percentile: float = 92.0
    """Gradient-magnitude percentile above which a pixel is kept as an edge.

    A percentile rather than an absolute threshold because exposure varies
    wildly between photographs and an absolute number tuned on one of them is
    wrong on the next."""
    edge_truncate_px: float = 24.0
    """Chamfer distances are clipped here, in working pixels.

    The single most important number for not being dragged onto a background:
    an unclipped chamfer cost lets one wireframe edge that found nothing pull
    the whole pose towards whatever distant clutter is nearest. Clipped, an edge
    with no support simply stops voting."""
    edge_orientation_bins: int = 8
    """Separate distance fields, one per edge direction.

    The other defence against clutter. A vertical window frame behind the part
    is a strong edge, but it is not a *candidate* for a horizontal wireframe
    edge, and binning by orientation is what lets the cost say so."""
    edge_soften_px: float = 3.0
    """Distance at which a chamfer residual stops growing, in working pixels.

    Truncation alone is not enough and the measurement said so. The cost is an
    RMS, so a handful of samples sitting near the clip dominate it -- on a clean
    synthetic render at the *correct* pose, 95% of the wireframe lay within a
    pixel of its edge and the cost still read 7 px, because the remaining 5%
    (edges the detector never found) were at the cap. The optimiser could then
    lower the cost by dragging the pose to rescue those few at the expense of
    the many, which is the opposite of what it is for.

    A saturating residual, ``d / sqrt(1 + (d/soften)^2)``, fixes that properly:
    a sample that found its edge votes in proportion to how far off it is, and a
    sample that found nothing contributes an almost constant term with almost no
    gradient. Set it near the accuracy you expect of the alignment, not near the
    size of the mistakes you want it to fix."""
    edge_max_shift_px: float = 40.0
    """How far a refinement may move the projection of the part's centre, in
    original image pixels. A correction, not a search: anything larger means the
    solve was not close to begin with, and sliding onto distant edges is exactly
    the failure being guarded against."""
    edge_min_improvement: float = 0.08
    """Fractional drop in chamfer cost below which a refinement is not worth
    accepting. Keeps noise-level wobble from being recorded as a change."""
    edge_max_reproj_worsening_px: float = 0.25
    """How much a refinement may raise that image's own mark reprojection RMS
    before it is rejected outright.

    The independent check. Chamfer cost is the thing being minimised, so of
    course it goes down; the clicked marks in that photo were not part of the
    objective and have every right to veto the result."""
    resume_solve: bool = False
    """Start a solve from the poses and points already in the project, instead of
    working them out again from the marks.

    Off, because starting fresh is what makes a solve a check: a camera in the
    wrong place is found out rather than refined. It is for a scene the linear
    start cannot manage -- several captures joined end to end, where each link
    is a handful of points and the start has no sense of which way the chain
    runs. On the project this was added for, 110 frames that solve to 1.1 px
    from where they stand came out at 135 px from scratch. The solve says in its
    messages that it resumed, and falls back to a fresh start if any camera it
    needs has no position yet."""
    gauge_weight: float = 1e-3
    """Weak prior holding the solution near its initialisation in the 7 gauge
    directions. Too small to bias anything, large enough to keep the normal
    equations full rank when the user has supplied no constraints."""


UNIT_SCALES: dict[str, float] = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}
"""World metres per unit, for the units a drawing is likely to be dimensioned in."""


@dataclass
class Project:
    name: str = "untitled"
    images: list[ImageView] = field(default_factory=list)
    groups: dict[str, CameraGroup] = field(default_factory=dict)
    points: list[TiePoint] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    direction_groups: list[DirectionGroup] = field(default_factory=list)
    """Shared directions whose orientation the solve works out.

    A list rather than a dict, unlike ``groups``, because the order is the order
    the user made them in and the panel shows them that way; there are a handful
    of these, not hundreds."""
    templates: dict[str, ObjectTemplate] = field(default_factory=dict)
    instances: list[ObjectInstance] = field(default_factory=list)
    reference_planes: list[ReferencePlane] = field(default_factory=list)
    """Datum surfaces to carry into the CAD export. See :class:`ReferencePlane`.

    A list rather than a dict, and for the same reason as ``direction_groups``:
    there are a handful, the order is the order somebody made them in, and the
    panel shows them that way."""
    settings: Settings = field(default_factory=Settings)
    nominal_units: str = "mm"
    """Units the point nominals are typed in. Drawings are rarely in metres."""
    nominal_scale: float = 0.001
    """World metres per nominal unit. Kept explicitly beside ``nominal_units``,
    the same way a template does, so an odd scale survives a round trip."""
    calibration_nominals: list[dict[str, Any]] | None = None
    """Features a calibration import offered as nominals, as
    ``sensors.NominalCandidate.to_dict()``.

    Stored with the project so the file does not have to be re-imported every
    session, and so the pick-list a point was chosen from is still there to be
    audited later. Withheld candidates are kept in the list rather than filtered
    out, with their reason, because "this feature exists and here is why you may
    not use it" is more useful than its absence."""
    origin_uncertainty: dict[str, Any] | None = None
    """Last measured spread of the part-space origin, as
    ``uncertainty.OriginUncertainty.to_dict()``. Stored rather than recomputed
    because it costs a few dozen re-solves, and carries the fingerprint of the
    data it was measured on so a later edit shows as stale instead of silently
    describing a project that no longer exists."""
    path: Path | None = None
    load_notes: list[str] = field(default_factory=list)
    """Repairs made while reading the file, for the next solve to pass on.

    Not saved: by the time the project is written again the repair is in the
    file itself and there is nothing left to report. Kept because the repairs
    happen in :meth:`from_dict`, which has no report to write to and no user
    watching, and silently correcting someone's intrinsics is exactly the habit
    that produced the fault being corrected -- see
    :func:`repair_principal_points`."""

    # ---------------------------------------------------------------- lookups

    def image(self, image_id: str) -> ImageView | None:
        return next((im for im in self.images if im.id == image_id), None)

    def point(self, point_id: str) -> TiePoint | None:
        return next((p for p in self.points if p.id == point_id), None)

    def direction_group(self, group_id: str) -> DirectionGroup | None:
        return next((g for g in self.direction_groups if g.id == group_id), None)

    def direction_group_lines(self) -> dict[str, list[tuple[ImageView, AxisLine]]]:
        """Every grouped control line, keyed by the group id it names.

        Keyed by the id on the *line* rather than built from
        ``direction_groups``, so a line naming a group that has been deleted
        shows up here and can be reported instead of vanishing silently. The
        solve and the panel both count from this, which is what keeps the "lines
        across photos" figure the user is shown the same one the solve used.
        """
        out: dict[str, list[tuple[ImageView, AxisLine]]] = {}
        for im in self.images:
            for ln in im.axis_lines:
                if ln.direction_group is not None:
                    out.setdefault(ln.direction_group, []).append((im, ln))
        return out

    def next_direction_group_id(self) -> str:
        used = {g.id for g in self.direction_groups} | set(self.direction_group_lines())
        i = 0
        while f"d{i}" in used:
            i += 1
        return f"d{i}"

    def nominal_constraints(self) -> list["AxisLockConstraint"]:
        """Every point nominal, expanded into the axis locks it already means.

        Deliberately not a new kind of residual. "This point is at X=120" is
        exactly what an axis lock says, so expanding nominals into locks means
        the nominals inherit the whole existing apparatus for free: the datum
        residuals, the asked-versus-achieved report, the sigmas-off warning, the
        scale-is-metric detection. A separate parallel implementation would have
        had to re-earn all of that, and would drift out of step with it.

        Regenerated on demand rather than stored, so editing a nominal cannot
        leave a stale lock behind.

        Each lock takes its own axis's tolerance, via
        :meth:`TiePoint.nominal_sigma_on`. The sigma is per lock and always was
        -- it is only the *source* of the number that used to be shared -- so a
        single-axis feature now produces one tight lock and two loose ones
        instead of three tight ones, with nothing downstream needing to know.
        """
        out: list[AxisLockConstraint] = []
        default = float(self.settings.sigma_nominal)
        for pt in self.points:
            if not pt.nominal or len(pt.nominal) != 3:
                continue
            for axis in range(3):
                value = pt.nominal[axis]
                if value is None:
                    continue
                sigma = pt.nominal_sigma_on(axis, default)
                out.append(
                    AxisLockConstraint(
                        point=pt.id,
                        axis=axis,
                        value=float(value) * self.nominal_scale,
                        sigma=max(sigma * self.nominal_scale, 1e-9),
                        source="nominal",
                    )
                )
        return out

    def all_constraints(self) -> list["Constraint"]:
        """What the solver should actually read: the constraints someone typed,
        plus the ones the nominals imply. Explicit ones come first so their
        indices in the report stay stable as nominals come and go."""
        return list(self.constraints) + self.nominal_constraints()

    def in_part_space(self) -> bool:
        """True once the nominals pin all seven gauge freedoms.

        Three non-collinear nominal'd points is the real test, but counting
        them is not enough -- three points in a row leave a rotation about that
        row free. Collinearity is checked against the nominals themselves,
        since those are known before anything is solved.

        Only *fully* specified nominals count. A point stating one axis and not
        the others is real evidence and goes into the solve as a lock, but it
        cannot sit in a triangle -- there is no third coordinate to put it at --
        and counting it here would promise a frame that
        :func:`~multispy.solve.align_to_nominals` then declines to build. It
        used to be counted, and worse than wrongly: ``np.array`` on a nominal
        holding a ``None`` builds an object array, and the rank test on one
        raises ``LinAlgError: SVD did not converge`` from inside a method whose
        whole job is to answer True or False. This was the one place a partial
        nominal crashed rather than being skipped."""
        pts = [
            np.array([float(v) for v in p.nominal], dtype=float)
            for p in self.points
            if p.nominal and len(p.nominal) == 3 and all(v is not None for v in p.nominal)
        ]
        if len(pts) < 3:
            return False
        P = np.array(pts) - np.mean(pts, axis=0)
        return bool(np.linalg.matrix_rank(P, tol=1e-6) >= 2)

    def instance(self, instance_id: str) -> ObjectInstance | None:
        return next((o for o in self.instances if o.id == instance_id), None)

    # ------------------------------------------------------------- the part

    def part_instance(self) -> ObjectInstance | None:
        """The instance designated as the part itself, if any."""
        return next((o for o in self.instances if o.is_part), None)

    def part_template(self) -> ObjectTemplate | None:
        inst = self.part_instance()
        return None if inst is None else self.template_of(inst)

    def pin_part(self) -> ObjectInstance | None:
        """Hold the part at the origin.

        Called everywhere a pose could have been disturbed -- after loading,
        before and after a solve -- because the identity is not a starting guess
        that refinement improves on. It is the definition of the coordinate
        frame the nominals built, and anything that moved the part off it would
        be re-expressing the answer in coordinates that are no longer the
        drawing's.
        """
        inst = self.part_instance()
        if inst is None:
            return None
        inst.R = np.eye(3)
        inst.t = np.zeros(3)
        inst.locked = True
        inst.manual = False
        return inst

    def set_part(self, template_id: str, label: str = "") -> ObjectInstance:
        """Designate a template as the part, and pin its placement at the origin.

        Reuses the existing part instance when there is one, so swapping the CAD
        file for a corrected export does not leave two parts behind. Any anchor
        marks that were made against it are deliberately left alone: they are
        harmless (the part takes no pose from them) and deleting a user's marks
        on a flag change would be a nasty surprise.
        """
        if template_id not in self.templates:
            raise KeyError(f"unknown template {template_id!r}")
        for other in self.instances:
            other.is_part = False
        inst = next((o for o in self.instances if o.id == "part"), None)
        if inst is None:
            inst = ObjectInstance(id="part", template=template_id)
            self.instances.append(inst)
        inst.template = template_id
        inst.label = label or inst.label or (self.templates[template_id].name or "part")
        inst.is_part = True
        self.pin_part()
        return inst

    def clear_part(self) -> bool:
        """Stop treating anything as the part. Returns whether something changed.

        The instance goes rather than reverting to an ordinary placed object: a
        pose of exactly identity is not a placement anybody made, and leaving it
        in the objects list would read as a body solved at the origin.
        """
        inst = self.part_instance()
        if inst is None:
            return False
        self.instances = [o for o in self.instances if o is not inst]
        for im in self.images:
            for key in [k for k in im.anchor_obs if split_anchor_key(k)[0] == inst.id]:
                del im.anchor_obs[key]
        return True

    def placed_object_instances(self) -> list[ObjectInstance]:
        """Instances that are placements to be solved -- everything but the part.

        What the solver's object machinery should iterate. The part is not a
        placement: giving it to ``fit_instances`` would have it looking for
        anchors that are not there and then clearing the one pose that is known
        for certain.
        """
        return [o for o in self.instances if not o.is_part]

    def part_unit_ratio(self) -> float | None:
        """How the part model's declared units compare with the nominals'.

        1.0 when they agree. Anything else is reported rather than applied: a
        model declared in metres against a drawing dimensioned in millimetres is
        off by exactly 1000, and silently rescaling it would make every residual
        in the fit report look immaculate while the wireframe landed a thousand
        times too large in every photograph.
        """
        template = self.part_template()
        if template is None:
            return None
        if self.nominal_scale <= 0:
            return None
        return float(template.unit_scale) / float(self.nominal_scale)

    def template_of(self, instance: ObjectInstance) -> ObjectTemplate | None:
        return self.templates.get(instance.template)

    def next_instance_id(self) -> str:
        used = {o.id for o in self.instances}
        i = 0
        while f"obj{i}" in used:
            i += 1
        return f"obj{i}"

    def next_template_id(self) -> str:
        i = 0
        while f"tpl{i}" in self.templates:
            i += 1
        return f"tpl{i}"

    def next_plane_id(self) -> str:
        used = {p.id for p in self.reference_planes}
        i = 0
        while f"pl{i}" in used:
            i += 1
        return f"pl{i}"

    # -------------------------------------------------------- known objects

    def anchor_world_points(self) -> dict[str, np.ndarray]:
        """Every valid anchor observation key mapped to its model-local position
        in world units.

        Keys naming a missing instance, a missing template or a deleted anchor
        are simply absent, which is how stale marks get ignored rather than
        crashing a solve.

        The part is left out. Its pose is not measured from anchors -- it is the
        origin by definition -- so an anchor mark on the part has nothing to
        contribute to a placement and would instead be read as evidence about
        the cameras. The marks are not deleted, only ignored: see
        :meth:`part_anchor_keys`.
        """
        out: dict[str, np.ndarray] = {}
        for inst in self.placed_object_instances():
            template = self.template_of(inst)
            if template is None:
                continue
            for name, xyz in template.anchor_points().items():
                out[anchor_key(inst.id, name)] = xyz
        return out

    def anchors_are_evidence(self, instance: ObjectInstance) -> bool:
        """May this body's anchor marks say anything about where the cameras are?

        False when the project switch is off or this placement's own flag is set
        -- see :attr:`Settings.anchors_in_solve` and
        :attr:`ObjectInstance.anchors_off`. The part is never evidence either,
        for the separate reason :meth:`anchor_world_points` gives, but the part
        is not a placed object so it does not reach here.
        """
        if not self.settings.anchors_in_solve:
            return False
        return not instance.anchors_off

    def muted_instances(self) -> list[ObjectInstance]:
        """Placed bodies whose anchors are out of the solve, in file order."""
        return [
            inst
            for inst in self.placed_object_instances()
            if not self.anchors_are_evidence(inst)
        ]

    def muted_anchor_keys(self) -> set[str]:
        """Anchor keys the solve must not read as evidence.

        Every key belonging to a muted body, whether or not anybody has marked
        it. Taken from the templates rather than from the marks because this is
        the set the solve *filters* against, and a filter built from the marks
        would have to be rebuilt every time one was clicked.
        """
        muted = {inst.id for inst in self.muted_instances()}
        if not muted:
            return set()
        return {
            key
            for key in self.anchor_world_points()
            if split_anchor_key(key)[0] in muted
        }

    def plane_corner_points(self) -> set[str]:
        """Tie-point ids that exist to be the corners of a drawn surface.

        The solve keeps these out of the bundle and triangulates them against
        the finished cameras instead, so a surface someone sketched along a
        fence cannot move the cameras that measured the part. They are still
        ordinary points in every other respect -- marked the same way, drawn
        the same way, reported the same way -- and a point that is a corner of
        two surfaces is named once here, like any other set member.
        """
        return {
            cid
            for plane in self.reference_planes
            for cid in plane.corners
        }

    def solving_anchor_points(self) -> dict[str, np.ndarray]:
        """:meth:`anchor_world_points`, less the bodies that are not voting.

        What every stage of the solve that reads anchors *as evidence* should
        use: connectivity, pruning, the linear initialisation, the scale fit and
        the bundle. The unfiltered version stays for the two jobs that are not
        about evidence -- deciding which marks are stale, which must never
        delete a muted body's clicks, and placing the muted bodies afterwards
        against the cameras the rest of the project produced.
        """
        muted = self.muted_anchor_keys()
        points = self.anchor_world_points()
        if not muted:
            return points
        return {k: v for k, v in points.items() if k not in muted}

    def n_muted_anchor_marks(self) -> int:
        """Anchor marks actually clicked on muted bodies, across active images.

        Reported rather than inferred, because "the bodies are out of the solve"
        and "582 clicks are out of the solve" land very differently on the
        person who made them.
        """
        muted = self.muted_anchor_keys()
        if not muted:
            return 0
        return sum(
            sum(1 for key in im.anchor_obs if key in muted) for im in self.active_images()
        )

    def part_anchor_keys(self) -> set[str]:
        """Observation keys that name the part.

        Exists so the stale-mark sweep can tell "this anchor's object is gone"
        from "this anchor belongs to the part and is deliberately inert". The
        two look identical from ``anchor_world_points`` alone, and treating the
        second as the first would quietly delete a user's clicks.
        """
        inst = self.part_instance()
        if inst is None:
            return set()
        return {
            key
            for im in self.images
            for key in im.anchor_obs
            if split_anchor_key(key)[0] == inst.id
        }

    def anchor_observations_of(self, key: str) -> list[tuple[ImageView, np.ndarray]]:
        return [
            (im, np.array(im.anchor_obs[key], dtype=float))
            for im in self.active_images()
            if key in im.anchor_obs
        ]

    def merged_observations(self, image: ImageView, valid: set[str] | None = None) -> dict[str, list[float]]:
        """Tie points and anchor marks as one table.

        The solver's pruning, connectivity and linear-initialisation stages all
        want "every 2D mark in this photo that refers to a 3D position", with no
        interest in which kind it is. Giving them one table is what lets known
        objects reuse those stages untouched instead of duplicating them.
        """
        merged = dict(image.observations)
        for key, uv in image.anchor_obs.items():
            if valid is None or key in valid:
                merged[key] = uv
        return merged

    def instance_center(self, instance: ObjectInstance) -> np.ndarray | None:
        """World position of a placed instance, taken as its anchor centroid.

        The anchor centroid rather than the mesh's: it needs no mesh file to be
        loadable, and it is the part of the object the solve actually saw.
        """
        template = self.template_of(instance)
        if template is None or instance.R is None or instance.t is None:
            return None
        points = list(template.anchor_points().values())
        local = np.mean(points, axis=0) if points else np.zeros(3)
        return instance.R @ local + instance.t

    def instance_optical(self, instance: ObjectInstance) -> tuple[np.ndarray, np.ndarray] | None:
        """World-space entrance pupil and unit optical axis of a placed instance,
        or None if its template declares no optical frame.

        This is the difference between knowing where a camera's shell is and
        knowing where the camera looks, which is the only version of the answer
        a camera array is actually after.
        """
        template = self.template_of(instance)
        if template is None or template.optical is None:
            return None
        if instance.R is None or instance.t is None:
            return None
        center_local = np.array(template.optical.center, dtype=float) * template.unit_scale
        forward = np.array(template.optical.forward, dtype=float)
        norm = float(np.linalg.norm(forward))
        if norm < 1e-12:
            return None
        return instance.R @ center_local + instance.t, instance.R @ (forward / norm)

    def placed_instances(self) -> list[ObjectInstance]:
        return [o for o in self.instances if o.R is not None and o.t is not None]

    def prune_stale_anchor_obs(self) -> int:
        """Drop anchor marks whose instance, template or anchor has gone. Returns
        how many were removed."""
        valid = set(self.anchor_world_points()) | self.part_anchor_keys()
        removed = 0
        for im in self.images:
            stale = [k for k in im.anchor_obs if k not in valid]
            for k in stale:
                del im.anchor_obs[k]
            removed += len(stale)
        return removed

    def group_of(self, image: ImageView) -> CameraGroup:
        if image.group not in self.groups:
            self.groups[image.group] = CameraGroup(id=image.group)
        return self.groups[image.group]

    def active_images(self) -> list[ImageView]:
        return [im for im in self.images if im.enabled]

    def observations_of(self, point_id: str) -> list[tuple[ImageView, np.ndarray]]:
        out = []
        for im in self.active_images():
            if point_id in im.observations:
                out.append((im, np.array(im.observations[point_id], dtype=float)))
        return out

    def next_point_id(self) -> str:
        used = {p.id for p in self.points}
        i = 0
        while f"p{i}" in used:
            i += 1
        return f"p{i}"

    def next_image_id(self) -> str:
        used = {im.id for im in self.images}
        i = 0
        while f"img{i}" in used:
            i += 1
        return f"img{i}"

    def resolve_path(self, image: ImageView) -> Path:
        p = Path(image.path)
        if p.is_absolute() or self.path is None:
            return p
        return (self.path.parent / p).resolve()

    def resolve_mesh_path(self, template: ObjectTemplate) -> Path | None:
        if not template.mesh_path:
            return None
        p = Path(template.mesh_path)
        if p.is_absolute() or self.path is None:
            return p
        return (self.path.parent / p).resolve()

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": FORMAT_VERSION,
            "name": self.name,
            "origin_uncertainty": self.origin_uncertainty,
            "calibration_nominals": self.calibration_nominals,
            "settings": asdict(self.settings),
            "groups": {gid: asdict(g) for gid, g in self.groups.items()},
            "images": [
                {
                    "id": im.id,
                    "path": im.path,
                    "width": im.width,
                    "height": im.height,
                    "group": im.group,
                    "enabled": im.enabled,
                    "axis_lines": [asdict(ln) for ln in im.axis_lines],
                    "observations": im.observations,
                    "anchor_obs": im.anchor_obs,
                    "R": im.R.tolist() if im.R is not None else None,
                    "t": im.t.tolist() if im.t is not None else None,
                    "notes": im.notes,
                    "edge_refined": im.edge_refined,
                    "R_unrefined": im.R_unrefined.tolist() if im.R_unrefined is not None else None,
                    "t_unrefined": im.t_unrefined.tolist() if im.t_unrefined is not None else None,
                }
                for im in self.images
            ],
            "points": [
                {
                    "id": p.id,
                    "label": p.label,
                    "xyz": p.xyz.tolist() if p.xyz is not None else None,
                    "nominal": p.nominal,
                    "nominal_sigma": p.nominal_sigma,
                    "nominal_sigma_axes": p.nominal_sigma_axes,
                    "nominal_source": p.nominal_source,
                    "uncertain": p.uncertain,
                }
                for p in self.points
            ],
            "nominal_units": self.nominal_units,
            "nominal_scale": self.nominal_scale,
            "constraints": [asdict(c) for c in self.constraints],
            "direction_groups": [asdict(g) for g in self.direction_groups],
            "reference_planes": [asdict(p) for p in self.reference_planes],
            "templates": {
                tid: {
                    "id": t.id,
                    "name": t.name,
                    "mesh_path": t.mesh_path,
                    "units": t.units,
                    "unit_scale": t.unit_scale,
                    "crease_angle": t.crease_angle,
                    "anchors": [asdict(a) for a in t.anchors],
                    "pieces": [asdict(x) for x in t.pieces],
                    "optical": asdict(t.optical) if t.optical is not None else None,
                }
                for tid, t in self.templates.items()
            },
            "instances": [
                {
                    "id": o.id,
                    "template": o.template,
                    "label": o.label,
                    "locked": o.locked,
                    "anchors_off": o.anchors_off,
                    "manual": o.manual,
                    "pose_in_part_space": o.pose_in_part_space,
                    "calibrated": o.calibrated,
                    **({"fit": o.fit} if o.fit else {}),
                    "is_part": o.is_part,
                    "R": o.R.tolist() if o.R is not None else None,
                    "t": o.t.tolist() if o.t is not None else None,
                }
                for o in self.instances
            ],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], path: Path | None = None) -> "Project":
        version = d.get("version", FORMAT_VERSION)
        if version > FORMAT_VERSION:
            raise ValueError(
                f"project file is format version {version}, this build understands {FORMAT_VERSION}"
            )

        settings = Settings(**{k: v for k, v in d.get("settings", {}).items() if k in Settings.__annotations__})
        groups = {
            gid: CameraGroup(**{k: v for k, v in g.items() if k in CameraGroup.__annotations__})
            for gid, g in d.get("groups", {}).items()
        }

        images = []
        for raw in d.get("images", []):
            im = ImageView(
                id=raw["id"],
                path=raw["path"],
                width=int(raw["width"]),
                height=int(raw["height"]),
                group=raw.get("group", "cam0"),
                enabled=bool(raw.get("enabled", True)),
                axis_lines=[
                    AxisLine(
                        axis=int(l["axis"]),
                        p0=list(l["p0"]),
                        p1=list(l["p1"]),
                        uncertain=bool(l.get("uncertain", False)),
                        direction_group=l.get("direction_group") or None,
                    )
                    for l in raw.get("axis_lines", [])
                ],
                observations={k: list(v) for k, v in raw.get("observations", {}).items()},
                anchor_obs={k: list(v) for k, v in raw.get("anchor_obs", {}).items()},
                notes=list(raw.get("notes", [])),
                edge_refined=bool(raw.get("edge_refined", False)),
            )
            if raw.get("R") is not None:
                im.R = np.array(raw["R"], dtype=float)
            if raw.get("t") is not None:
                im.t = np.array(raw["t"], dtype=float)
            if raw.get("R_unrefined") is not None:
                im.R_unrefined = np.array(raw["R_unrefined"], dtype=float)
            if raw.get("t_unrefined") is not None:
                im.t_unrefined = np.array(raw["t_unrefined"], dtype=float)
            images.append(im)

        points = []
        for raw in d.get("points", []):
            pt = TiePoint(
                id=raw["id"],
                label=raw.get("label", ""),
                uncertain=bool(raw.get("uncertain", False)),
            )
            if raw.get("xyz") is not None:
                pt.xyz = np.array(raw["xyz"], dtype=float)
            nominal = raw.get("nominal")
            if nominal is not None and len(nominal) == 3:
                pt.nominal = [None if v is None else float(v) for v in nominal]
            if raw.get("nominal_sigma") is not None:
                pt.nominal_sigma = float(raw["nominal_sigma"])
            axes = raw.get("nominal_sigma_axes")
            if axes is not None and len(axes) == 3:
                # A ``None`` entry is kept as ``None``, never coerced to 0.0 --
                # the same distinction ``nominal`` makes, and for the same
                # reason: zero is an infinitely tight tolerance, which is the
                # most destructive value this field can hold.
                pt.nominal_sigma_axes = [None if v is None else float(v) for v in axes]
            pt.nominal_source = str(raw.get("nominal_source", "") or "")
            points.append(pt)

        constraints: list[Constraint] = []
        for raw in d.get("constraints", []):
            kind = raw.get("type")
            if kind == "axis_lock":
                constraints.append(
                    AxisLockConstraint(
                        point=raw["point"],
                        axis=int(raw["axis"]),
                        value=float(raw.get("value", 0.0)),
                        sigma=float(raw.get("sigma", 0.01)),
                    )
                )
            elif kind == "distance":
                constraints.append(
                    DistanceConstraint(
                        point_a=raw["point_a"],
                        point_b=raw["point_b"],
                        value=float(raw["value"]),
                        sigma=float(raw.get("sigma", 0.01)),
                    )
                )
            else:
                raise ValueError(f"unknown constraint type {kind!r}")

        direction_groups = [
            DirectionGroup(
                id=raw["id"],
                label=raw.get("label", ""),
                # the solved direction is an output, so a file that never had one
                # loads with none rather than with a zero vector
                d=None if raw.get("d") is None else [float(v) for v in raw["d"]],
            )
            for raw in d.get("direction_groups") or []
        ]

        templates: dict[str, ObjectTemplate] = {}
        for tid, raw in (d.get("templates") or {}).items():
            optical_raw = raw.get("optical")
            templates[tid] = ObjectTemplate(
                id=raw.get("id", tid),
                name=raw.get("name", ""),
                mesh_path=raw.get("mesh_path"),
                units=raw.get("units", "mm"),
                unit_scale=float(raw.get("unit_scale", 0.001)),
                crease_angle=float(raw.get("crease_angle", FEATURE_ANGLE_DEG)),
                anchors=[
                    ObjectAnchor(name=clean_anchor_name(a["name"]), xyz=[float(v) for v in a["xyz"]])
                    for a in raw.get("anchors", [])
                ],
                pieces=[
                    MeshPiece(
                        name=str(x.get("name", "")),
                        v0=int(x.get("v0", 0)),
                        v1=int(x.get("v1", 0)),
                        f0=int(x.get("f0", 0)),
                        f1=int(x.get("f1", 0)),
                        verdict=str(x.get("verdict", "")),
                    )
                    for x in raw.get("pieces", [])
                ],
                optical=None
                if not optical_raw
                else OpticalFrame(
                    center=[float(v) for v in optical_raw["center"]],
                    forward=[float(v) for v in optical_raw.get("forward", [0.0, 0.0, 1.0])],
                    up=[float(v) for v in optical_raw.get("up", [0.0, -1.0, 0.0])],
                    fov_deg=None
                    if optical_raw.get("fov_deg") is None
                    else float(optical_raw["fov_deg"]),
                ),
            )

        instances: list[ObjectInstance] = []
        for raw in d.get("instances", []):
            inst = ObjectInstance(
                id=raw["id"],
                template=raw["template"],
                label=raw.get("label", ""),
                locked=bool(raw.get("locked", False)),
                anchors_off=bool(raw.get("anchors_off", False)),
                manual=bool(raw.get("manual", False)),
                pose_in_part_space=bool(raw.get("pose_in_part_space", False)),
                calibrated=str(raw.get("calibrated", "") or ""),
                fit=dict(raw.get("fit") or {}),
                is_part=bool(raw.get("is_part", False)),
            )
            if raw.get("R") is not None:
                inst.R = np.array(raw["R"], dtype=float)
            if raw.get("t") is not None:
                inst.t = np.array(raw["t"], dtype=float)
            instances.append(inst)

        # At most one part, whatever the file says, and pinned at the origin.
        # A file is user-editable and a second ``is_part`` would otherwise make
        # every later lookup depend on list order.
        seen_part = False
        for inst in instances:
            if not inst.is_part:
                continue
            if seen_part:
                inst.is_part = False
            seen_part = True

        reference_planes = [
            ReferencePlane(
                id=raw.get("id") or f"pl{i}",
                label=raw.get("label", ""),
                normal=[float(v) for v in raw.get("normal", [0.0, 0.0, 1.0])],
                offset=float(raw.get("offset", 0.0)),
                size=None if raw.get("size") is None else float(raw["size"]),
                corners=[str(c) for c in (raw.get("corners") or [])],
                quad=(
                    None if raw.get("quad") is None
                    else [[float(v) for v in c] for c in raw["quad"]]
                ),
                flatness=(
                    None if raw.get("flatness") is None else float(raw["flatness"])
                ),
            )
            for i, raw in enumerate(d.get("reference_planes", []))
        ]

        project = cls(
            name=d.get("name", "untitled"),
            images=images,
            groups=groups,
            points=points,
            constraints=constraints,
            direction_groups=direction_groups,
            templates=templates,
            instances=instances,
            reference_planes=reference_planes,
            settings=settings,
            nominal_units=d.get("nominal_units", "mm"),
            nominal_scale=float(d.get("nominal_scale", 0.001)),
            origin_uncertainty=d.get("origin_uncertainty") or None,
            calibration_nominals=d.get("calibration_nominals") or None,
            path=path,
        )
        project.pin_part()
        project.load_notes = repair_principal_points(project)
        return project

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("no path to save to")
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        # write to a sibling temp file first so an interrupted save can't eat the project
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(target)
        self.path = target
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), path=path)


def repair_principal_points(project: "Project") -> list[str]:
    """Work out which frame each group's principal point was measured in.

    Projects written before :attr:`CameraGroup.pp_frame` existed carry a
    principal point in bare pixels, and some of them carry one nobody ever
    asked for: until this was fixed the bundle wrote ``cx``/``cy`` back to the
    group on every solve, locked or not, having seeded them from whichever
    photograph happened to come first in the group. On a group holding both
    portrait and landscape shots of the same phone that is a coin toss, and the
    losing half were then solved with their principal point a thousand pixels
    off the sensor -- a large error that produces no residual of its own,
    because every control line and every mark simply bends around it.

    So: adopt the frame if exactly one of the group's own image sizes can
    account for the stored point, and drop the point if none can. One size
    accounting for it is the normal case, since a principal point sits within a
    percent or two of the centre and the sizes in a group differ by far more
    than that. Where several sizes would fit, the point is near enough to all
    their centres to be worth little either way, so the centre is taken and
    nothing is lost.

    Returns one line per group changed, for whoever wants to tell the user.
    """
    notes: list[str] = []
    for gid, group in sorted(project.groups.items()):
        if group.cx is None or group.cy is None or group.pp_frame is not None:
            continue
        sizes = {(im.width, im.height) for im in project.images if im.group == gid}
        if not sizes:
            continue
        # "Accounts for it" means the point lands where a principal point can:
        # within a tenth of the frame of its centre. Generous against real
        # manufacturing offsets (a percent or two) and still nowhere near
        # admitting the centre of a differently shaped frame.
        fits = [
            (w, h)
            for (w, h) in sizes
            if abs(group.cx - w / 2.0) <= 0.1 * w and abs(group.cy - h / 2.0) <= 0.1 * h
        ]
        if len(fits) == 1:
            group.pp_frame = [int(fits[0][0]), int(fits[0][1])]
            if len(sizes) > 1:
                notes.append(
                    f"camera group {gid}: its principal point ({group.cx:.0f}, {group.cy:.0f}) "
                    f"can only have been measured in the {fits[0][0]}x{fits[0][1]} photographs, "
                    "so the others in the group now use their own centre."
                )
            continue
        group.cx = group.cy = None
        if len(fits) > 1:
            notes.append(
                f"camera group {gid}: its principal point sat near the centre of several of "
                "these frames at once, which tells us nothing, so it has been cleared."
            )
        else:
            shapes = ", ".join(f"{w}x{h}" for w, h in sorted(sizes))
            notes.append(
                f"camera group {gid}: its stored principal point was not near the centre of any "
                f"photograph in it ({shapes}), so it was never measured -- an older version of "
                "this tool wrote it there. Cleared; each photograph now uses its own centre."
            )
    return notes
