"""Welding a calibration file into one rigid body, and what that buys.

The scene is a synthetic measurement cell: six sensors spread over 2.5 metres,
their models drawn about their own field-of-view centres the way the real
Perceptron CAD is, and four cameras around them. Synthetic because the question
here is not "does this parse" -- ``test_sensors`` covers the file -- but "does
the pose that comes out mean what the module says it means", and that needs a
ground truth to compare against.

What these tests defend:

* **The model's origin is measured, not assumed.** The whole placement turns on
  whether the STL is drawn about its body or about the point it measures, and
  the two differ by a standoff -- 400 to 600 mm, which is most of the distance
  between neighbouring sensors. A test puts a model of each kind through
  :func:`measure_sight_line` and insists it tells them apart and says which.
* **Local coordinates are part coordinates.** That is what makes the array's
  pose the transform the feature exists to report, so a test reads a vertex back
  out and checks it against the file's own numbers.
* **A bad sensor is named, not absorbed.** A rigid body has nowhere to put a
  disagreement except the pose, so the failure this module could quietly have is
  a clean-looking fit dragged 30 mm sideways by one wrong transform. The test
  shifts one sensor by 150 mm and insists the fit culls *that serial*.
* **The lever is the point.** Three marks on a 2.5 m array have to beat three
  marks on a 340 mm sensor by a wide margin on the same pixel noise, or the
  array is just a convenience.

Run directly for a readable report::

    .venv\\Scripts\\python.exe tests\\test_sensorarray.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multispy.calibfile import read_export
from multispy.geometry import Intrinsics, project as project_points
from multispy.mesh import Mesh, load_mesh
from multispy.project import CameraGroup, ImageView, Project, TiePoint, anchor_key
from multispy.sensorarray import (
    ARRAY_INSTANCE,
    ARRAY_TEMPLATE,
    EVERY_VERDICT,
    build_array,
    match_part,
    part_key,
    part_substitutes,
    fit_from_anchors,
    install,
    locate,
    measure_model_frame,
    measure_sight_line,
    write_stl,
)
from multispy.sensors import CONSISTENT, SUSPECT, diagnose

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sensors import Cell  # noqa: E402  (fixture reuse, house convention)

TOL, WARN = 10.0, 50.0
LEVER: dict[str, float] = {}
"""Filled by the lever test so the report can print what it measured."""
WIDTH, HEIGHT = 4032, 3024
FOCAL = 2800.0

SENSORS = [
    ("200001", (4600.0, -600.0, 545.0), 600.0, "TEST-600"),
    ("200002", (5200.0, -500.0, 520.0), 400.0, "TEST-400"),
    ("200003", (5800.0, 400.0, 700.0), 600.0, "TEST-600"),
    ("200004", (6400.0, -450.0, 640.0), 400.0, "TEST-400"),
    ("200005", (6900.0, 520.0, 610.0), 600.0, "TEST-600"),
    ("200006", (7100.0, -80.0, 700.0), 400.0, "TEST-400"),
]
"""Serial, field-of-view centre in part millimetres, standoff, part number."""


# --------------------------------------------------------------------- fixtures


def body_mesh(standoff: float, *, about_fov: bool = True) -> Mesh:
    """A sensor body as the real CAD draws it: a block, a standoff away from the
    origin along -Z, with the origin at the point the sensor measures.

    ``about_fov=False`` draws the same block about its own centre instead, which
    is the other convention and the one the standoff has to be applied for.
    """
    half = np.array([168.0, 35.0, 84.0])
    centre = np.array([120.0, 0.0, -(standoff + 84.0)]) if about_fov else np.zeros(3)
    corners = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float
    )
    verts = centre + corners * half
    faces = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7],
            [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
            [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ],
        dtype=np.int64,
    )
    return Mesh(vertices=verts, faces=faces)


def model_dir(tmp: Path, *, about_fov: bool = True) -> Path:
    out = tmp / "models"
    out.mkdir(parents=True, exist_ok=True)
    write_stl(out / "TEST-600.stl", body_mesh(600.0, about_fov=about_fov))
    write_stl(out / "TEST-400.stl", body_mesh(400.0, about_fov=about_fov))
    return out


def mesh_for(models: Path):
    def lookup(part: str):
        found = models / f"{part}.stl"
        return found if found.exists() else None

    return lookup


def export_text(*, shift: dict[str, tuple[float, float, float]] | None = None) -> str:
    """The six-sensor cell as a calibration export, optionally with one transform moved.

    ``shift`` moves what the file *says* about a sensor's position while leaving
    the feature it measures where it is -- which is the fault this whole family
    of tools is about, and is not the same as moving the sensor.
    """
    cell = Cell()
    shift = shift or {}
    for serial, cfov, standoff, part in SENSORS:
        cell.sensor(
            serial,
            np.array(cfov, dtype=float),
            standoff=standoff,
            part=part,
            aim=np.array([0.0, 0.0, -1.0]),
            date="1/2/2020 9:00:00 AM",
            shift=shift.get(serial),
        )
    return cell.text()


def built(tmp: Path, **kwargs):
    text = kwargs.pop("text", None) or export_text()
    imported = read_export(text)
    report = diagnose(imported.sensors, tol=TOL, warn=WARN)
    kwargs.setdefault("depth_axis", 0)
    kwargs.setdefault("use_measured_frames", False)
    return imported, report, build_array(
        imported.sensors, report, mesh_for=mesh_for(model_dir(tmp)), **kwargs
    )


def cameras() -> list[tuple[np.ndarray, np.ndarray]]:
    """Four cameras around the cell, in part metres, world-to-camera."""
    centre = np.array([5.9, 0.0, 0.6])
    out = []
    for az in (-50.0, -15.0, 20.0, 60.0):
        a = math.radians(az)
        C = centre + np.array([2.6 * math.sin(a) - 1.2, 3.4 * math.cos(a), 1.6])
        forward = centre - C
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        R = np.vstack([right, down, forward])
        out.append((R, -R @ C))
    return out


def scene(tmp: Path, *, pose=None, marks_from=None, noise_px: float = 0.0, seed: int = 3,
          only: list[str] | None = None, **kwargs):
    """A project holding the array, with its anchors marked in four photographs.

    ``pose`` is the true (R, t) taking part space into the world. ``marks_from``
    is the build the *marks* are generated from, which is how a filed array that
    disagrees with reality gets tested: the project carries one array and the
    photographs show another.
    """
    rng = np.random.default_rng(seed)
    imported, report, build = built(tmp, **kwargs)
    project = Project(name="cell", nominal_units="mm", nominal_scale=0.001)
    project.path = tmp / "cell.multispy"
    project.groups["cam0"] = CameraGroup(id="cam0", f=FOCAL)
    # Three nominals so the project is in part space: not decoration, since that
    # is what decides whether the array is dropped at the identity or left for
    # the user to place.
    for i, xyz in enumerate(((4500.0, -700.0, 400.0), (7200.0, 650.0, 500.0),
                             (5900.0, 0.0, 900.0))):
        point = TiePoint(id=f"d{i}", label=f"datum {i}")
        point.nominal = list(xyz)
        project.points.append(point)
    installed = install(project, build)

    R_true, t_true = pose if pose is not None else (np.eye(3), np.zeros(3))
    inst = next(o for o in project.instances if o.id == ARRAY_INSTANCE)
    inst.R, inst.t = np.asarray(R_true, float), np.asarray(t_true, float)

    truth = marks_from if marks_from is not None else build
    truth_points = {name: np.asarray(xyz, float) * 0.001 for name, xyz in truth.anchors}
    cam = Intrinsics(f=FOCAL, cx=WIDTH / 2.0, cy=HEIGHT / 2.0)
    for ci, (R, t) in enumerate(cameras()):
        image = ImageView(
            id=f"img{ci}", path=f"photos/{ci}.jpg", width=WIDTH, height=HEIGHT, group="cam0"
        )
        image.R, image.t = R, t
        for name, local in truth_points.items():
            if only is not None and name not in only:
                continue
            world = R_true @ local + t_true
            uv = project_points(R, t, cam, world[None, :])[0]
            if not np.isfinite(uv).all():
                continue
            if not (0 <= uv[0] < WIDTH and 0 <= uv[1] < HEIGHT):
                continue
            if noise_px:
                uv = uv + rng.normal(0.0, noise_px, 2)
            image.anchor_obs[anchor_key(ARRAY_INSTANCE, name)] = [float(uv[0]), float(uv[1])]
        project.images.append(image)
    return project, build, installed


# ------------------------------------------------------------------------ tests


def test_the_model_origin_is_measured_to_be_the_fov_centre():
    sight = measure_sight_line(body_mesh(600.0), 600.0)
    assert sight.origin_at_fov, "a model drawn about its FOV centre was not recognised"
    assert sight.axis == 2 and sight.sign > 0, f"sight line came back as {sight.axis}/{sight.sign}"
    assert sight.error < 1.0, f"missed the declared standoff by {sight.error:.2f} mm"
    assert sight.decisive and sight.margin > 3.0, f"margin only {sight.margin:.1f}x"
    assert "standoff" in sight.note


def test_a_model_drawn_about_its_body_is_told_apart():
    sight = measure_sight_line(body_mesh(600.0, about_fov=False), 600.0)
    assert not sight.origin_at_fov, (
        "a model drawn about its own body was read as being drawn about the field of view, "
        "which places every sensor one standoff out"
    )
    assert "does not settle" in sight.note


def test_the_array_is_welded_in_part_coordinates():
    with tempfile.TemporaryDirectory() as d:
        imported, _report, build = built(Path(d))
        assert build.ok and len(build.members) == len(SENSORS)
        claims = {c.serial: c for c in imported.sensors}
        for member in build.members:
            V = np.asarray(build.mesh.vertices)[member.v0 : member.v1]
            cfov = np.asarray(claims[member.serial].cfov, float)
            # the body is a standoff away from the point the file names, and the
            # mesh is in the file's own coordinates, so this is a direct check
            # against the export rather than against another of our own numbers
            reach = float(np.min(np.linalg.norm(V - cfov, axis=1)))
            standoff = float(claims[member.serial].standoff)
            assert abs(reach - standoff) < 5.0, (
                f"{member.serial} sits {reach:.0f} mm from its field-of-view centre, "
                f"not the declared {standoff:.0f}"
            )
        assert build.span > 2000.0, f"span only {build.span:.0f} mm"


def test_a_convicted_sensor_is_left_out_and_named():
    with tempfile.TemporaryDirectory() as d:
        text = export_text(shift={"200003": (900.0, 0.0, 0.0)})
        imported, report, build = built(Path(d), text=text)
        verdict = next(v for v in report.verdicts if v.serial == "200003")
        assert verdict.verdict == SUSPECT, f"the moved sensor was called {verdict.verdict}"
        assert "200003" in build.skipped, "a convicted sensor was welded into the array anyway"
        assert "field of view" in build.skipped["200003"]
        assert all(m.serial != "200003" for m in build.members)


# ------------------------------------------------- substituting a missing model
#
# The cell's part numbers read ABC-WXYZ, and W and X are the digits its owner
# treats as not changing the body: 917-1018, 917-4018 and 917-4318 are the same
# sensor to look at, so ABC and YZ are what must match. A file naming a part the
# models library has not got is therefore buildable, as long as the
# substitution is said out loud -- it is a claim about hardware, and the
# array's shape rests on it.
#
# The fixtures below end in distinct YZ (12 and 07, as the real cell's
# 917-4012 and 917-4007 do) because under this rule YZ is the whole of the
# identity: two part numbers sharing it are interchangeable whatever else they
# say, which is exactly what the ambiguity warning is for.


def real_shaped_export(part_by_serial: dict[str, str]) -> str:
    """The six-sensor cell with part numbers of the real ABC-WXYZ shape."""
    cell = Cell()
    for serial, cfov, standoff, _part in SENSORS:
        cell.sensor(
            serial,
            np.array(cfov, dtype=float),
            standoff=standoff,
            part=part_by_serial[serial],
            aim=np.array([0.0, 0.0, -1.0]),
            date="1/2/2020 9:00:00 AM",
        )
    return cell.text()


def shaped_models(tmp: Path, names: dict[str, float]) -> Path:
    """A models folder holding exactly the part numbers asked for."""
    out = tmp / "models"
    out.mkdir(parents=True, exist_ok=True)
    for name, standoff in names.items():
        write_stl(out / f"{name}.stl", body_mesh(standoff, about_fov=True))
    return out


def by_standoff(far: str, near: str) -> dict[str, str]:
    """Part number per serial, one for each of the cell's two standoffs."""
    return {s: (far if st == 600.0 else near) for s, _c, st, _p in SENSORS}


def shaped_build(tmp: Path, parts: dict[str, str], models: dict[str, float]):
    imported = read_export(real_shaped_export(parts))
    report = diagnose(imported.sensors, tol=TOL, warn=WARN)
    return build_array(
        imported.sensors,
        report,
        mesh_for=mesh_for(shaped_models(tmp, models)),
        depth_axis=0,
        use_measured_frames=False,
    )


def test_a_part_number_may_carry_more_than_four_digits():
    """917-4017-001 is a real shape, and the first rule refused it outright.

    Anchoring the pattern at the fourth digit meant no match, no substitute
    looked for, and a message about a missing file -- for a library that had
    the right body in it under a longer name.
    """
    assert part_key("917-4017-001") == ("917", "17")
    assert part_key("917-4017") == part_key("917-4017-001") == part_key("917-1017")
    assert part_key("917-4012") != part_key("917-4017")
    # the family still has to agree, and the shape still guards the rule
    assert part_key("918-4017") is None and part_key("TEST-600") is None
    # a longer number finds itself before it finds a cousin
    cat = ["917-1017", "917-4017-001", "917-4012"]
    assert match_part("917-4017-001", cat)[0] == "917-4017-001"
    assert match_part("917-1017", cat)[0] == "917-1017"
    # and a number in neither borrows, nearest WX first
    assert match_part("917-9917", cat) == ["917-1017", "917-4017-001"]
    assert match_part("917-4099", cat) == []


def test_the_catalogue_is_read_rather_than_guessed_at():
    with tempfile.TemporaryDirectory() as d:
        models = shaped_models(Path(d), {"917-4012-001": 600.0, "917-4007-002": 400.0})
        imported = read_export(real_shaped_export(by_standoff("917-1012", "917-1007")))
        report = diagnose(imported.sensors, tol=TOL, warn=WARN)
        build = build_array(
            imported.sensors, report, mesh_for=mesh_for(models),
            catalogue={f.stem: str(f) for f in models.glob("*.stl")},
            depth_axis=0, use_measured_frames=False,
        )
        assert build.ok, f"a suffixed library welded nothing: {build.warnings}"
        assert build.substituted == {"917-1012": "917-4012-001",
                                     "917-1007": "917-4007-002"}, build.substituted
        assert len(build.members) == len(SENSORS)


def test_a_failure_says_what_the_library_does_hold():
    with tempfile.TemporaryDirectory() as d:
        models = shaped_models(Path(d), {"917-4099": 600.0})
        imported = read_export(real_shaped_export(by_standoff("917-1012", "917-1007")))
        report = diagnose(imported.sensors, tol=TOL, warn=WARN)
        build = build_array(
            imported.sensors, report, mesh_for=mesh_for(models),
            catalogue={f.stem: str(f) for f in models.glob("*.stl")},
            depth_axis=0, use_measured_frames=False,
        )
        assert not build.ok
        reason = build.skipped[SENSORS[0][0]]
        assert "917-4099" in reason, f"the reason does not say what is there: {reason}"


def test_only_the_two_digits_after_the_dash_may_vary():
    got = part_substitutes("917-1018")
    assert "917-4018" in got, "the example from the cell owner is not offered"
    assert "917-4318" in got, "X is free too, not just W"
    assert all(v.startswith("917-") and v.endswith("18") for v in got), got
    assert all(len(v) == len("917-1018") for v in got), got
    assert "917-1018" not in got, "a part number is not its own substitute"
    assert len(got) == 99, f"expected the ninety-nine other values of WX, got {len(got)}"
    # ABC and YZ are the identity: neither may move
    assert "918-4018" not in got and "917-4019" not in got, got
    # the shape is the guard: B is 1 or 2 and C is 0, 6 or 7, so nothing else
    # is eligible however much it looks like a part number
    for wrong in ("918-4012", "937-4012", "917-40125", "TEST-600", "9174012", ""):
        assert part_substitutes(wrong) == [], f"{wrong!r} should not be substitutable"


def test_a_missing_model_is_taken_from_the_same_number_with_another_wx():
    with tempfile.TemporaryDirectory() as d:
        # the library holds neither part the file names, only their WX variants
        build = shaped_build(
            Path(d),
            by_standoff("917-1012", "917-1007"),
            {"917-4012": 600.0, "917-4007": 400.0},
        )
        assert build.ok, f"nothing was welded: {build.warnings}"
        assert len(build.members) == len(SENSORS), f"only {len(build.members)} welded"
        assert build.substituted == {"917-1012": "917-4012", "917-1007": "917-4007"}, \
            build.substituted
        assert not build.missing_models, build.missing_models
        said = " ".join(build.messages)
        for part in ("917-1012", "917-4012", "917-1007", "917-4007"):
            assert part in said, f"{part} is not named in the messages"
        # the member still reports the part number the FILE gave, because that
        # is what identifies the sensor; only its geometry was borrowed
        assert {m.part_number for m in build.members} == {"917-1012", "917-1007"}
        assert {m.model for m in build.members} == {"917-4012.stl", "917-4007.stl"}


def test_a_substitution_may_differ_in_both_digits_at_once():
    with tempfile.TemporaryDirectory() as d:
        # 1012 -> 4312 moves W and X together, which the earlier W-only rule
        # would have refused
        build = shaped_build(
            Path(d),
            by_standoff("917-1012", "917-1007"),
            {"917-4312": 600.0, "917-2807": 400.0},
        )
        assert build.substituted == {"917-1012": "917-4312", "917-1007": "917-2807"}, \
            build.substituted
        assert len(build.members) == len(SENSORS)


def test_a_part_with_no_substitute_is_named_and_the_rest_are_still_built():
    with tempfile.TemporaryDirectory() as d:
        # 917-1012 can borrow 917-4012. 920-1007 cannot borrow anything here:
        # ABC must match, and 920 is not 917.
        build = shaped_build(
            Path(d), by_standoff("917-1012", "920-1007"), {"917-4012": 600.0}
        )
        assert build.ok, "the sensors that could be matched were not welded"
        assert build.substituted == {"917-1012": "917-4012"}, build.substituted
        assert build.missing_models == ["920-1007"], build.missing_models
        welded = {m.serial for m in build.members}
        assert len(welded) == 3, f"expected the three 917-1012 sensors, got {welded}"
        for serial, _c, standoff, _p in SENSORS:
            if standoff == 400.0:
                assert serial in build.skipped, f"{serial} was welded with no model"
                assert "920-1007" in build.skipped[serial]


def test_an_ambiguous_substitution_is_reported_rather_than_chosen_quietly():
    with tempfile.TemporaryDirectory() as d:
        build = shaped_build(
            Path(d),
            by_standoff("917-1012", "917-1007"),
            {"917-4012": 600.0, "917-2012": 600.0, "917-4007": 400.0},
        )
        assert build.substituted["917-1012"] == "917-2012", \
            f"the lowest WX should win, got {build.substituted['917-1012']}"
        warned = " ".join(build.warnings)
        assert "917-2012" in warned and "917-4012" in warned, \
            "an ambiguous substitution went unmentioned"
        # the unambiguous one has only the one candidate, so it must not warn
        assert "917-4007" not in warned, warned


def test_a_part_number_of_another_shape_is_never_substituted():
    with tempfile.TemporaryDirectory() as d:
        # the stock fixture's TEST-600 / TEST-400 are not ABC-WXYZ, so even a
        # library full of near misses must not be drawn on, however wide the
        # rule for real part numbers is
        imported = read_export(export_text())
        report = diagnose(imported.sensors, tol=TOL, warn=WARN)
        models = shaped_models(Path(d), {"TEST-500": 600.0, "TEST-300": 400.0})
        build = build_array(
            imported.sensors, report, mesh_for=mesh_for(models),
            depth_axis=0, use_measured_frames=False,
        )
        assert not build.substituted, build.substituted
        assert set(build.missing_models) == {"TEST-600", "TEST-400"}, build.missing_models


# ------------------------------------------- building in spite of the verdicts
#
# The field-of-view check compares the file's transforms against the file's own
# nominals. Stale nominals therefore convict sensors whose transforms are
# sound, and on such a file the default refuses every sensor and produces
# nothing. EVERY_VERDICT is the way out: a rough array rather than no array.


def test_every_verdict_welds_a_convicted_sensor_and_says_so():
    with tempfile.TemporaryDirectory() as d:
        text = export_text(shift={"200003": (900.0, 0.0, 0.0)})
        imported = read_export(text)
        report = diagnose(imported.sensors, tol=TOL, warn=WARN)

        strict = build_array(imported.sensors, report, mesh_for=mesh_for(model_dir(Path(d))),
                             depth_axis=0, use_measured_frames=False)
        assert "200003" in strict.skipped, "the default let a convicted sensor in"

        loose = build_array(imported.sensors, report, mesh_for=mesh_for(model_dir(Path(d))),
                            include=EVERY_VERDICT, depth_axis=0, use_measured_frames=False)
        assert "200003" not in loose.skipped, "EVERY_VERDICT still refused it"
        assert len(loose.members) == len(strict.members) + 1
        # the verdict is kept on the member, which is what separates this from
        # throwing the diagnosis away: the sensor can still be convicted later
        member = next(m for m in loose.members if m.serial == "200003")
        assert member.verdict == SUSPECT, f"verdict lost: {member.verdict!r}"
        warned = " ".join(loose.warnings)
        assert "200003" in warned and "convicted" in warned,             f"a convicted sensor was welded in silently: {loose.warnings}"
        # and a clean build must not carry that warning
        clean = build_array(read_export(export_text()).sensors,
                            diagnose(read_export(export_text()).sensors, tol=TOL, warn=WARN),
                            mesh_for=mesh_for(model_dir(Path(d))),
                            include=EVERY_VERDICT, depth_axis=0, use_measured_frames=False)
        assert not any("convicted" in w for w in clean.warnings), clean.warnings


def test_an_empty_build_says_which_dead_end_it_was():
    with tempfile.TemporaryDirectory() as d:
        # every sensor convicted: the models are all present, so the only
        # reason is the verdicts, and the advice must be about them
        shifts = {s: (900.0, 0.0, 0.0) for s, _c, _st, _p in SENSORS}
        imported = read_export(export_text(shift=shifts))
        report = diagnose(imported.sensors, tol=TOL, warn=WARN)
        build = build_array(imported.sensors, report, mesh_for=mesh_for(model_dir(Path(d))),
                            depth_axis=0, use_measured_frames=False)
        assert not build.ok and not build.members
        warned = " ".join(build.warnings)
        assert "field of view" in warned, warned
        assert "every verdict allowed in" in warned,             f"nothing told the reader how to get an array out of it: {build.warnings}"


def test_an_unrecognisable_part_number_says_no_substitute_was_possible():
    with tempfile.TemporaryDirectory() as d:
        # TEST-600 is not ABC-WXYZ, so the reason is not "we looked and found
        # nothing" but "we could not look"
        imported = read_export(export_text())
        report = diagnose(imported.sensors, tol=TOL, warn=WARN)
        empty = Path(d) / "empty"
        empty.mkdir()
        build = build_array(imported.sensors, report, mesh_for=mesh_for(empty),
                            depth_axis=0, use_measured_frames=False)
        reason = build.skipped[SENSORS[0][0]]
        assert "ABC-WXYZ" in reason, reason
        assert "no substitute could be looked for" in reason, reason


def test_the_array_mesh_round_trips_through_a_file():
    with tempfile.TemporaryDirectory() as d:
        _imported, _report, build = built(Path(d))
        path = write_stl(Path(d) / "array.stl", build.mesh)
        back = load_mesh(path)
        assert back.n_faces == build.mesh.n_faces
        lo_a, hi_a = build.mesh.bounds()
        lo_b, hi_b = back.bounds()
        assert np.allclose(lo_a, lo_b, atol=1e-3) and np.allclose(hi_a, hi_b, atol=1e-3)


def test_locate_inverts_a_known_pose():
    angle = math.radians(12.0)
    R = np.array(
        [[math.cos(angle), -math.sin(angle), 0.0],
         [math.sin(angle), math.cos(angle), 0.0],
         [0.0, 0.0, 1.0]]
    )
    t = np.array([0.4, -1.1, 0.25])
    with tempfile.TemporaryDirectory() as d:
        project, _build, _installed = scene(Path(d), pose=(R, t))
        found = locate(project)
        assert found.ok, found.stage
        assert abs(found.rotation_deg - 12.0) < 1e-6, found.rotation_deg
        expected = (-R.T @ t) * 1000.0
        assert np.allclose(found.world_origin_in_part, expected, atol=1e-6), (
            f"{found.world_origin_in_part} != {expected.tolist()}"
        )
        camera = next(c for c in found.cameras if c["positioned"])
        assert camera["centre_part"][0] > 0.0


def test_the_identity_pose_is_not_reported_as_a_measurement():
    with tempfile.TemporaryDirectory() as d:
        project, _build, installed = scene(Path(d))
        assert installed.pinned
        found = locate(project)
        assert found.provenance == "identity"
        assert any("not an independent measurement" in m for m in found.messages), (
            "an array dropped at the identity reported its own pose as a finding"
        )


def test_the_marks_are_kept_out_of_the_solve_by_default():
    with tempfile.TemporaryDirectory() as d:
        project, _build, _installed = scene(Path(d))
        inst = next(o for o in project.instances if o.id == ARRAY_INSTANCE)
        assert inst.anchors_off, (
            "the array's marks went into the solve, so the calibration is free to move the "
            "cameras it is about to be judged against"
        )


def test_the_project_round_trips_with_the_array_in_it():
    with tempfile.TemporaryDirectory() as d:
        project, build, _installed = scene(Path(d))
        back = Project.from_dict(project.to_dict(), path=project.path)
        template = back.templates[ARRAY_TEMPLATE]
        assert len(template.anchors) == len(build.anchors)
        assert template.units == "mm" and abs(template.unit_scale - 0.001) < 1e-12
        assert any(o.id == ARRAY_INSTANCE for o in back.instances)


def test_each_sensor_keeps_its_own_stretch_of_the_merged_mesh():
    """The welded body must stay able to say which sixth of it is which sensor.

    Without this the array is one anonymous object: nothing can colour a
    convicted sensor apart from the rest, attribute a residual, or name what to
    leave out and build again. The ranges exist on the members at build time;
    this is about their surviving into the project and back off disk.
    """
    with tempfile.TemporaryDirectory() as d:
        project, build, _installed = scene(Path(d))
        back = Project.from_dict(project.to_dict(), path=project.path)
        pieces = back.templates[ARRAY_TEMPLATE].pieces
        assert len(pieces) == len(build.members), f"{len(pieces)} pieces for {len(build.members)}"
        assert [x.name for x in pieces] == [m.serial for m in build.members]
        # the ranges must tile the mesh exactly: every vertex belongs to one
        # sensor and no vertex to two, or a colour would bleed between bodies
        assert pieces[0].v0 == 0
        for earlier, later in zip(pieces, pieces[1:]):
            assert earlier.v1 == later.v0, f"gap or overlap at {later.name}"
        assert pieces[-1].v1 == build.mesh.n_vertices, "the last piece does not reach the end"
        for x, m in zip(pieces, build.members):
            assert (x.v0, x.v1, x.f0, x.f1) == (m.v0, m.v1, m.f0, m.f1), x.name
            assert x.verdict == m.verdict


def test_a_convicted_member_is_marked_as_such_on_the_body():
    with tempfile.TemporaryDirectory() as d:
        # 200003 is convicted, so the default would drop it; admitted by
        # EVERY_VERDICT it must arrive on the body wearing its verdict
        text = export_text(shift={"200003": (900.0, 0.0, 0.0)})
        project, build, _installed = scene(Path(d), text=text, include=EVERY_VERDICT)
        pieces = project.templates[ARRAY_TEMPLATE].pieces
        bad = [x for x in pieces if x.verdict == SUSPECT]
        assert [x.name for x in bad] == ["200003"], [(x.name, x.verdict) for x in pieces]
        assert bad[0].v1 > bad[0].v0, "the convicted piece has no vertices to draw"
        # and the sensors that passed must not be marked
        assert all(x.verdict == CONSISTENT for x in pieces if x.name != "200003"),             [(x.name, x.verdict) for x in pieces]


def test_fit_recovers_a_known_pose_from_marks():
    angle = math.radians(-8.0)
    R = np.array(
        [[math.cos(angle), 0.0, math.sin(angle)], [0.0, 1.0, 0.0],
         [-math.sin(angle), 0.0, math.cos(angle)]]
    )
    t = np.array([-0.3, 0.6, 0.15])
    with tempfile.TemporaryDirectory() as d:
        project, _build, _installed = scene(Path(d), pose=(R, t), noise_px=0.0)
        inst = next(o for o in project.instances if o.id == ARRAY_INSTANCE)
        inst.R, inst.t = np.eye(3), np.zeros(3)      # throw the answer away first
        fit = fit_from_anchors(project)
        assert fit.ok, fit.stage
        assert fit.rms < 1.0, f"{fit.rms:.3f} mm rms on noiseless marks"
        assert np.allclose(inst.R, R, atol=1e-6) and np.allclose(inst.t, t, atol=1e-6)


def test_a_bad_sensor_is_named_rather_than_absorbed():
    """One sensor's transform is 80 mm out; the photographs show the truth.

    The failure this guards is a rigid fit quietly splitting the difference: the
    pose moves a little, the rms rises a little, and nothing says which sensor
    did it.
    """
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _i, _r, truth = built(tmp)
        filed_text = export_text(shift={"200004": (80.0, 0.0, 0.0)})
        _fi, filed_report, filed = built(tmp, text=filed_text)
        verdict = next(v for v in filed_report.verdicts if v.serial == "200004")
        assert verdict.verdict == CONSISTENT, (
            "this test needs a sensor the field-of-view test cannot catch -- otherwise it is "
            "measuring diagnose(), not the array"
        )
        assert any(m.serial == "200004" for m in filed.members)
        project, _filed2, _installed = scene(
            tmp, text=filed_text, marks_from=truth, noise_px=0.3
        )
        fit = fit_from_anchors(project)
        assert fit.ok, fit.stage
        assert "200004" in fit.dropped, (
            f"the 80 mm sensor was absorbed into the pose instead of being named; "
            f"dropped={fit.dropped}, rms={fit.rms:.1f} mm"
        )
        kept = [m for m in fit.members if m.used]
        assert len(kept) >= 4, f"the cull took too much: only {len(kept)} sensors left"
        assert max(m.rms for m in kept) < 20.0, "the surviving sensors still disagree"


def test_the_array_beats_one_sensor_on_the_same_three_marks():
    """The lever arm is the whole argument for welding them together."""
    angle = math.radians(5.0)
    R = np.array(
        [[math.cos(angle), -math.sin(angle), 0.0],
         [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    t = np.array([0.2, -0.4, 0.1])
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _i, _r, build = built(tmp)
        by_serial: dict[str, list[str]] = {}
        for member in build.members:
            by_serial[member.serial] = list(member.anchors)
        one_sensor = by_serial["200001"][:3]
        spread = [by_serial[s][0] for s in ("200001", "200003", "200006")]

        errors = LEVER
        for label, names in (("one sensor", one_sensor), ("across the array", spread)):
            worst = 0.0
            for seed in range(6):
                project, _b, _ins = scene(
                    tmp, pose=(R, t), noise_px=1.0, seed=seed, only=names
                )
                inst = next(o for o in project.instances if o.id == ARRAY_INSTANCE)
                inst.R, inst.t = np.eye(3), np.zeros(3)
                fit = fit_from_anchors(project)
                if not fit.ok:
                    continue
                cos = (float(np.trace(np.asarray(inst.R).T @ R)) - 1.0) / 2.0
                worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
            errors[label] = worst

        assert errors["across the array"] * 4.0 < errors["one sensor"], (
            f"three marks spread over the array ({errors['across the array']:.3f} deg) did not "
            f"beat three on one sensor ({errors['one sensor']:.3f} deg) by 4x -- the lever is "
            f"the reason this module exists"
        )


def test_measuring_the_frame_needs_bodies_to_measure_against():
    with tempfile.TemporaryDirectory() as d:
        imported = read_export(export_text())
        empty = Project(name="bare", nominal_units="mm", nominal_scale=0.001)
        empty.path = Path(d) / "bare.multispy"
        measured = measure_model_frame(empty, imported.sensors)
        assert measured.pooled is None
        assert any("no placed bodies" in w for w in measured.warnings)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"  ok   {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  ERR  {fn.__name__}: {type(exc).__name__}: {exc}")

    with tempfile.TemporaryDirectory() as d:
        _i, report, build = built(Path(d))
        print()
        print(f"{len(build.members)} sensor(s) welded, span {build.span:.0f} mm, "
              f"{build.mesh.n_faces} facets, {len(build.anchors)} anchors")
        print(f"grade {report.grade(TOL, WARN)}; "
              f"{sum(1 for v in report.verdicts if v.verdict == CONSISTENT)} consistent")
    if LEVER:
        print("worst pose error over 6 seeds at 1 px of mark noise, three marks each:")
        for label, deg in LEVER.items():
            print(f"  {label:>18}: {deg:6.3f} deg")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
