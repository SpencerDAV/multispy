"""The operations behind the UI, independent of how the request arrived.

Two front ends use these. :mod:`multispy.server` wraps them in a local HTTP
server. The browser runs them directly: under Pyodide the whole package is
loaded into the page and the UI calls straight into Python with no network in
between.

Keeping the operations here rather than inside the request handler is what lets
the static build be *the same application* rather than a reimplementation of it.
The only thing the browser replaces is the transport, and even the filesystem
carries over, because Pyodide gives Python a real (virtual) one -- so photos and
models are written and read exactly as they are on disk.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from . import (
    bodyfit,
    cadguard,
    calibfile,
    exif,
    export,
    nominalcheck,
    sensorarray,
    sensorcheck,
    sensors,
    uncertainty,
    viewpoint,
)
from .geometry import AXIS_NAMES, _observability_advice, analyse_axes
from .mesh import FEATURE_ANGLE_DEG, MESH_SUFFIXES, UNIT_SCALES, load_mesh, suggest_units
from .part import PartFitReport, part_fit, place_part
from .project import CameraGroup, ImageView, ObjectTemplate, Project
from .solve import solve

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
DISPLAY_MAX_DIM = 2400
"""Photos are served downscaled for display. All marked coordinates stay in
original-image pixels; the client scales by width/display_width."""

MAX_UPLOAD_BYTES = 120 * 1024 * 1024

_SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._- ()")

EXPORT_FORMATS = ("colmap", "blender", "transforms", "ply", "step", "rig")

SHARED_ROUTES = frozenset(
    {
        "/api/state",
        "/api/solve",
        "/api/exif",
        "/api/regroup",
        "/api/observability",
        "/api/mesh",
        "/api/rig",
        "/api/remove_image",
        "/api/set_part",
        "/api/part_fit",
        "/api/place_part",
        "/api/edge_refine",
        "/api/place_body",
        "/api/keep_body",
        "/api/edge_revert",
        "/api/origin_uncertainty",
        "/api/check_calibration",
        "/api/check_sensors_in_photos",
        "/api/check_nominal_shape",
        "/api/viewpoints",
        "/api/check_cad",
        "/api/mute_bodies",
        "/api/use_calibration_nominals",
        "/api/build_sensor_array",
        "/api/locate_sensor_array",
    }
)
"""Routes :meth:`Workspace.handle` answers, and both front ends therefore share.

Everything outside this set needs something only one of them has: a projects
directory on disk, a folder to export into, or a browser download.
"""

READ_ONLY_SLOW = frozenset({"/api/place_body"})
"""Shared routes that take seconds and never touch the open project, so the
server answers them without the lock and the photos keep loading meanwhile."""


# --------------------------------------------------------------------------
# filenames and files
# --------------------------------------------------------------------------


def sanitize_filename(name: str, allowed: set[str] | None = None) -> str | None:
    """Reduce an uploaded name to a bare, safe filename, or None if unusable.

    Uploads arrive with a client-supplied name, so this drops any directory part
    and keeps only known-safe characters -- nothing from the request gets to
    choose where a file lands.
    """
    base = Path(str(name or "")).name
    cleaned = "".join(c for c in base if c in _SAFE_CHARS).strip(" .")
    if not cleaned or Path(cleaned).suffix.lower() not in (allowed or IMAGE_SUFFIXES):
        return None
    return cleaned[:160]


def unique_path(folder: Path, name: str) -> Path:
    """A free path in ``folder``, suffixing ``-2``, ``-3`` ... on collision."""
    target = folder / name
    if not target.exists():
        return target
    stem, suffix = Path(name).stem, Path(name).suffix
    for i in range(2, 10000):
        candidate = folder / f"{stem}-{i}{suffix}"
        if not candidate.exists():
            return candidate
    raise OSError("could not find a free filename")


def project_owns(project: Project, path: Path) -> bool:
    """True if ``path`` is a photo this project copied into its own folder.

    Only these may be deleted from disk; photos referenced from somewhere else
    on the machine are the user's and are merely unlinked from the set.
    """
    if project.path is None:
        return False
    try:
        photos = (project.path.parent / "photos").resolve()
        return path.resolve().is_relative_to(photos)
    except (OSError, ValueError):
        return False


def image_dimensions(path: Path) -> tuple[int, int]:
    """Dimensions as displayed, i.e. after applying EXIF orientation.

    Getting this wrong is a classic source of silent misalignment: the browser
    honours the EXIF rotation tag, so a project that stored the raw dimensions
    would have every click offset.
    """
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return int(img.width), int(img.height)


def add_images_from_folder(project: Project, folder: str | Path) -> list[ImageView]:
    folder = Path(folder).expanduser()
    existing = {project.resolve_path(im) for im in project.images}
    added = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES or path.resolve() in existing:
            continue
        try:
            width, height = image_dimensions(path)
        except Exception:  # noqa: BLE001 - unreadable file, just skip it
            continue
        try:
            rel = path.resolve().relative_to(project.path.parent.resolve()).as_posix()
        except (ValueError, AttributeError):
            rel = str(path.resolve())
        view = ImageView(
            id=project.next_image_id(), path=rel, width=width, height=height, group="cam0"
        )
        project.images.append(view)
        added.append(view)
    # The group a photograph belongs in is a property of the photograph, not a
    # default: a set shot across a phone's wide, main and telephoto lenses has
    # three cameras in it, and calling them one is the single wrong assumption
    # that a solve cannot recover from. Done once for the batch rather than per
    # file, so every new image is placed knowing about the others.
    exif.assign_camera_groups(project, added)
    return added


def list_projects(root: Path) -> list[dict]:
    out = []
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            f = folder / "project.multispy"
            if not f.is_file():
                continue
            n_images = 0
            try:
                n_images = len(json.loads(f.read_text(encoding="utf-8")).get("images", []))
            except Exception:  # noqa: BLE001 - a broken project should still list
                pass
            out.append({
                "name": folder.name,
                "path": str(f),
                "images": n_images,
                "modified": f.stat().st_mtime,
            })
    out.sort(key=lambda p: -p["modified"])
    return out


def display_jpeg(path: Path, cache: dict | None = None) -> tuple[bytes, int]:
    """Downscaled JPEG for the canvas, plus its width, memoised by file mtime."""
    key = (str(path), path.stat().st_mtime, DISPLAY_MAX_DIM)
    if cache is not None and key in cache:
        data = cache[key]
        return data, _jpeg_width(data)
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((DISPLAY_MAX_DIM, DISPLAY_MAX_DIM), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        data = buf.getvalue()
        width = img.width
    if cache is not None:
        if len(cache) > 64:
            cache.clear()
        cache[key] = data
    return data, width


def _jpeg_width(data: bytes) -> int:
    with Image.open(io.BytesIO(data)) as img:
        return int(img.width)


def thumbnail_jpeg(path: Path, size: int = 220, cache: dict | None = None) -> bytes:
    key = (str(path), path.stat().st_mtime, size)
    if cache is not None and key in cache:
        return cache[key]
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        data = buf.getvalue()
    if cache is not None:
        cache[key] = data
    return data


# --------------------------------------------------------------------------
# payloads
# --------------------------------------------------------------------------


def project_payload(project: Project) -> dict:
    """The project as the client holds it, plus where its photos actually are."""
    data = project.to_dict()
    data["_path"] = str(project.path) if project.path else None
    # Whether the stored origin sphere still describes this data. Computed here
    # rather than in the client so the digest has exactly one implementation.
    stored = project.origin_uncertainty
    data["_origin_stale"] = bool(
        stored and stored.get("fingerprint") != uncertainty.fingerprint(project)
    )
    data["_images_meta"] = {}
    for im in project.images:
        path = project.resolve_path(im)
        data["_images_meta"][im.id] = {
            "exists": path.exists(),
            "absolute": str(path),
            "name": path.name,
        }
    # The same question for the CAD models, and it had been going unasked.
    #
    # A template keeps a path, not the geometry, so a project whose models are
    # not beside it is a project whose bodies cannot be drawn and cannot be
    # exported -- and until this was here, nothing said so. The photos had this
    # flag from the start and a missing photo is obvious anyway; a missing
    # model was invisible, and the way it showed up was a STEP file with every
    # camera and every anchor cross in it and not one solid, which reads as an
    # exporter that cannot carry meshes rather than as a file it could not
    # find.
    data["_models_meta"] = {}
    for tid, template in project.templates.items():
        path = project.resolve_mesh_path(template)
        data["_models_meta"][tid] = {
            "attached": path is not None,
            "exists": path is not None and path.exists(),
            "absolute": str(path) if path is not None else None,
            "name": path.name if path is not None else None,
        }
    return data


def exif_payload(project: Project) -> dict:
    """What EXIF says about each camera group's focal length."""
    return {
        "groups": {
            gid: exif.summarise_group(project, gid).to_dict()
            for gid in sorted({im.group for im in project.active_images()})
        }
    }


def observability_payload(body: dict) -> dict:
    """Can these control lines determine a focal length, and how well?

    Stateless and cheap, so the UI can call it while the user is still drawing --
    the whole point is to answer before a full markup exists.
    """
    width = int(body.get("width") or 0)
    height = int(body.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("need image dimensions")

    by_axis: dict[int, list[list[float]]] = {}
    origin: dict[int, list[int]] = {}
    for idx, ln in enumerate(body.get("axis_lines") or []):
        # a grouped line has no world axis to analyse: its direction is an output
        # of the bundle, so it cannot contribute to a vanishing point here any
        # more than it can in ``calibrate_all``
        if ln.get("direction_group"):
            continue
        axis = int(ln["axis"])
        by_axis.setdefault(axis, []).append(
            [float(ln["p0"][0]), float(ln["p0"][1]), float(ln["p1"][0]), float(ln["p1"][1])]
        )
        # Grouped lines were skipped, so the row a sign check reports is not the
        # line's position in the photo's own list. Carried along rather than
        # recomputed, because an off-by-one here points the user's eye at an
        # innocent line, which is worse than not pointing it anywhere.
        origin.setdefault(axis, []).append(idx)
    segments = {a: np.array(v, dtype=float) for a, v in by_axis.items()}

    analysis = analyse_axes(segments, width, height, sigma_px=float(body.get("sigma_px") or 2.0))
    axes_out = {}
    for axis, vp in analysis.axes.items():
        major, _minor = vp.sigma_px()
        axes_out[str(axis)] = {
            "name": AXIS_NAMES[axis],
            "lines": int(vp.n_segments),
            "median_length_px": float(vp.median_length_px),
            "at_infinity": bool(vp.at_infinity),
            "distance_px": float(vp.distance_px),
            "lever": float(vp.distance_px / vp.median_length_px) if vp.median_length_px else None,
            "sigma_major_px": None if major == float("inf") else major,
            "residual_px": vp.residual_px,
        }
    pairs_out = [
        {
            "name": f"{AXIS_NAMES[p.axis_a]}x{AXIS_NAMES[p.axis_b]}",
            "focal_px": p.focal_px,
            "relative_sigma": p.relative_sigma,
            "verdict": p.verdict,
            "limiting": None if p.limiting_axis is None else AXIS_NAMES[p.limiting_axis],
            "note": p.note,
        }
        for p in analysis.pairs
    ]
    best = None
    if analysis.best is not None:
        best = next(p for p in pairs_out if p["note"] == analysis.best.note)

    # Reversed control lines, kept apart from "problems" -- those are advice
    # about how well the focal length is observable, this is an error with a fix.
    #
    # Two numbers per line, and they are not interchangeable. ``index`` is the
    # row in the photo's own list, which the canvas needs and nobody should ever
    # read; ``n`` counts within the axis, which is what the solve report, the
    # panel text and the buttons all say, so that one reversed line is "Z #2"
    # everywhere it is mentioned rather than #2 in one place and #8 in another.
    def _ref(rows: list[int], vote) -> dict:
        return {"index": rows[vote.index], "n": vote.index + 1}

    reversed_out = []
    for axis in analysis.contested_axes:
        check = analysis.signs[axis]
        rows = origin.get(axis, [])
        reversed_out.append({
            "axis": axis,
            "name": AXIS_NAMES[axis],
            "lines": [_ref(rows, v) for v in check.dissenting if v.index < len(rows)],
            "agreeing": [
                _ref(rows, v) for v in check.votes
                if v.agrees and v.length_px > 0.0 and v.index < len(rows)
            ],
            "worst_opposition_deg": check.worst_opposition_deg,
            "majority_px": check.majority_px,
            "minority_px": check.minority_px,
            "too_close_to_call": bool(check.too_close_to_call),
            "message": check.message(),
        })
    return {
        "axes": axes_out,
        "pairs": pairs_out,
        "best": best,
        # ...and not said twice: analyse_axes appends the same sentence to
        # problems so that a client reading only text still gets it
        "problems": [p for p in analysis.problems
                     if p not in {r["message"] for r in reversed_out}],
        "reversed": reversed_out,
        "advice": _observability_advice(analysis) if analysis.best else "",
    }


def mesh_payload(path: Path, cache: dict | None = None,
                 angle_deg: float = FEATURE_ANGLE_DEG) -> dict:
    """Wireframe and pickable corners for one model, memoised by mtime.

    The crease angle is part of the key. The same file at two angles is two
    different wireframes, and handing back the cached one would quietly ignore
    the setting that was just changed -- which looks exactly like the setting
    not working.
    """
    key = (str(path), path.stat().st_mtime, float(angle_deg))
    if cache is not None and key in cache:
        return cache[key]
    mesh = load_mesh(path)
    units, why = suggest_units(mesh)
    payload = mesh.display_payload(angle_deg=angle_deg)
    payload["suggested_units"] = units
    payload["units_note"] = why
    if cache is not None:
        if len(cache) > 8:
            cache.clear()
        cache[key] = payload
    return payload


def write_exports(
    project: Project,
    out_dir: str | Path,
    formats=None,
    step_shape: str = "none",
) -> dict[str, str]:
    """Every requested export, into ``out_dir``. Returns what was written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = list(formats or EXPORT_FORMATS)
    written: dict[str, str] = {}
    # Done once, before the three exporters that name photographs, so they all
    # point at the same copies and only the first visit pays for writing them.
    images_dir = out_dir / "images"
    if {"colmap", "blender", "transforms", "blend"} & set(formats):
        if export.upright_images(project, images_dir):
            written["images"] = str(images_dir)
    if "colmap" in formats:
        written["colmap"] = str(export.export_colmap(project, out_dir / "sparse", images_dir))
    if "blender" in formats:
        written["blender"] = str(
            export.export_blender(project, out_dir / "import_cameras.py", images_dir)
        )
    if "transforms" in formats:
        written["transforms"] = str(
            export.export_transforms_json(project, out_dir / "transforms.json", images_dir)
        )
    if "ply" in formats:
        written["ply"] = str(export.export_ply(project, out_dir / "tiepoints.ply"))
    if "step" in formats:
        written["step"] = str(
            export.export_step(project, out_dir / "scene.step", shape=step_shape)
        )
    # Not in EXPORT_FORMATS, so Export never triggers it: this one shells out
    # to Blender, which is slow enough to notice and absent on plenty of
    # machines. It is asked for by name, by the Blend button or the CLI.
    if "blend" in formats:
        from . import blendfile

        written["blend"] = str(
            blendfile.build_blend(
                project,
                out_dir / "scene.blend",
                images_dir=images_dir,
                script_path=out_dir / "import_cameras.py",
            )
        )
    # only worth writing when there is something placed to describe
    if "rig" in formats and project.placed_instances():
        written["rig"] = str(export.export_rig(project, out_dir / "rig.json"))
        written["rig_csv"] = str(export.export_rig_csv(project, out_dir / "rig.csv"))
    return written


def export_zip(project: Project, formats=None, work_dir: str | Path = "/tmp/ms_export") -> bytes:
    """Every export as one zip, for a front end with nowhere to put a folder.

    The browser has no directory to drop files into, so the exports are written
    to a scratch directory and packed. Same writers, same output -- only the
    delivery differs.
    """
    work_dir = Path(work_dir)
    if work_dir.exists():
        for item in sorted(work_dir.rglob("*"), reverse=True):
            item.unlink() if item.is_file() else item.rmdir()
    work_dir.mkdir(parents=True, exist_ok=True)
    write_exports(project, work_dir, formats)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(work_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(work_dir).as_posix())
    return buf.getvalue()


def step_bytes(
    project: Project,
    shape: str = "none",
    work_dir: str | Path = "/tmp/ms_step",
) -> bytes:
    """The STEP scene on its own, for a front end with nowhere to put a folder.

    Written through the same scratch directory as :func:`export_zip` and for the
    same reason, but handed back bare rather than packed: a zip holding one file
    is an extra step between the user and the thing they asked for, and a
    browser can download a ``.step`` as readily as a ``.zip``.

    ``shape`` is exposed here because the browser build has no command line to
    fall back to. The default leaves the bodies out, which is the form every
    CAD seat reads; somebody who needs the geometry to travel in the file has
    to be able to pick a shape from the page itself, or there is no route to
    any of them at all.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out = export.export_step(project, work_dir / "scene.step", shape=shape)
    data = out.read_bytes()
    out.unlink()  # a scratch file, and the next call wants a clean name
    return data


# --------------------------------------------------------------------------
# a workspace, and the routes over it
# --------------------------------------------------------------------------


class Workspace:
    """One open project and the folder its files live in.

    The folder is real on disk under the local server, and virtual under
    Pyodide. Nothing here cares which, which is the point.
    """

    def __init__(self, project: Project, root: Path | None = None, autosave: bool = True):
        self.project = project
        self.root = Path(root) if root is not None else (
            project.path.parent if project.path else Path(".")
        )
        self.autosave = autosave
        self.display_cache: dict[Any, bytes] = {}
        self.mesh_cache: dict[Any, dict] = {}
        self.geometry_cache: dict[Any, Any] = {}
        """Loaded :class:`multispy.mesh.Mesh` objects, keyed by path and mtime.

        Separate from ``mesh_cache``, which holds the thinned *display* payload
        the client draws. The part's fit and its edge alignment need the real
        triangles -- the display payload has had its edges sorted, trimmed and
        its faces dropped entirely -- and re-parsing a production OBJ on every
        request is the difference between a fit report that feels instant and
        one that does not."""
        self.last_report: dict | None = None

    # ---------------------------------------------------------------- files

    def adopt(self, raw: dict) -> Project:
        """Replace the open project with the client's version of it."""
        incoming = Project.from_dict(raw, path=self.project.path)
        incoming.path = self.project.path
        self.project = incoming
        return incoming

    def save(self) -> str | None:
        if not self.autosave or self.project.path is None:
            return None
        return str(self.project.save())

    def add_photo(self, name: str, data: bytes) -> dict:
        """Copy one photo into the project and register it."""
        safe = sanitize_filename(name, IMAGE_SUFFIXES)
        if safe is None:
            raise ValueError(
                "unsupported or unsafe filename -- use "
                + ", ".join(sorted(IMAGE_SUFFIXES))
            )
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")

        photos = self.root / "photos"
        photos.mkdir(parents=True, exist_ok=True)
        target = unique_path(photos, safe)
        target.write_bytes(data)
        try:
            width, height = image_dimensions(target)
        except Exception as exc:  # noqa: BLE001 - not actually a decodable image
            target.unlink(missing_ok=True)
            raise ValueError(f"{safe} is not a readable image") from exc

        view = ImageView(
            id=self.project.next_image_id(),
            path=f"photos/{target.name}",
            width=width,
            height=height,
            group="cam0",
        )
        self.project.images.append(view)
        exif.assign_camera_groups(self.project, [view])
        self.save()
        return {
            "image": view.id, "name": target.name,
            "width": width, "height": height, "group": view.group,
        }

    def add_model(self, name: str, data: bytes) -> dict:
        """Copy one CAD model in, and create a template for it."""
        safe = sanitize_filename(name, MESH_SUFFIXES)
        if safe is None:
            raise ValueError(
                "unsupported model file -- use "
                + ", ".join(sorted(MESH_SUFFIXES))
                + ". STEP, IGES and other parametric CAD formats need a geometry kernel to "
                "read; convert once in Blender or FreeCAD and the units carry over."
            )
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"model is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")

        models = self.root / "models"
        models.mkdir(parents=True, exist_ok=True)
        target = unique_path(models, safe)
        target.write_bytes(data)
        try:
            payload = mesh_payload(target, self.mesh_cache)
        except Exception as exc:  # noqa: BLE001 - unreadable or unsupported geometry
            target.unlink(missing_ok=True)
            raise ValueError(f"could not read {safe}: {exc}") from exc

        template_id = self.project.next_template_id()
        units = payload["suggested_units"]
        self.project.templates[template_id] = ObjectTemplate(
            id=template_id,
            name=Path(safe).stem,
            mesh_path=f"models/{target.name}",
            units=units,
            unit_scale=UNIT_SCALES.get(units, 0.001),
        )
        self.save()
        return {
            "project": project_payload(self.project),
            "template": template_id,
            "mesh": payload,
        }

    def geometry_for(self, project: Project, template: ObjectTemplate):
        """The template's real triangle mesh, memoised by file mtime."""
        path = project.resolve_mesh_path(template)
        if path is None:
            raise ValueError("this object has no model file")
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"model file is missing: {path}")
        key = (str(path), path.stat().st_mtime)
        if key not in self.geometry_cache:
            if len(self.geometry_cache) > 4:
                self.geometry_cache.clear()
            self.geometry_cache[key] = load_mesh(path)
        return self.geometry_cache[key]

    def part_geometry(self, project: Project):
        """``(instance, template, mesh)`` for the designated part.

        Raises rather than returning a sentinel: every caller here needs all
        three, and a route that answered "no part" by returning half a tuple
        would push that check into four places instead of one.
        """
        inst = project.part_instance()
        if inst is None:
            raise KeyError("no model is marked as the part in this project")
        template = project.template_of(inst)
        if template is None:
            raise KeyError(f"the part's template {inst.template!r} is missing")
        return inst, template, self.geometry_for(project, template)

    def photo_bytes(self, image_id: str, thumb: bool = False) -> bytes:
        image = self.project.image(image_id)
        if image is None:
            raise KeyError("unknown image")
        path = self.project.resolve_path(image)
        if not path.exists():
            raise FileNotFoundError(f"missing file: {path}")
        if thumb:
            return thumbnail_jpeg(path, cache=self.display_cache)
        return display_jpeg(path, self.display_cache)[0]

    # --------------------------------------------------------------- routes

    def handle(self, route: str, body: dict | None = None) -> dict:
        """Dispatch one UI request. Raises ValueError/KeyError on bad input.

        The route names are the same strings the HTTP server answers, so the
        client can target either front end without knowing which it has.
        """
        body = body or {}

        if route == "GET /api/state":
            return {"project": project_payload(self.project), "report": self.last_report}

        if route == "/api/state":
            self.adopt(body["project"])
            return {"saved": self.save()}

        if route == "/api/solve":
            project = self.adopt(body["project"])
            report = solve(project, run_bundle=bool(body.get("bundle", True)))
            self.last_report = report.to_dict()
            if body.get("save", True):
                self.save()
            return {"project": project_payload(self.project), "report": self.last_report}

        if route == "/api/exif":
            # read-only: a question should not move the open project
            return exif_payload(Project.from_dict(body["project"], path=self.project.path))

        # Regroup what is already here. Auto-grouping on import only helps the
        # next set of photographs; this is the same decision applied to a
        # project that predates it, which is where every project that needs it
        # actually is.
        if route == "/api/regroup":
            project = self.adopt(body["project"])
            moved = exif.assign_camera_groups(project)
            self.save()
            return {
                "project": project_payload(self.project),
                "moved": moved,
                "groups": sorted({im.group for im in project.images}),
            }

        if route == "/api/observability":
            return observability_payload(body)

        if route == "/api/mesh":
            project = Project.from_dict(body["project"], path=self.project.path)
            template = project.templates.get(body.get("template"))
            if template is None:
                raise KeyError("unknown template")
            path = project.resolve_mesh_path(template)
            if path is None:
                raise ValueError("this object has no model file")
            if not path.exists():
                raise FileNotFoundError(f"model file is missing: {path}")
            return {
                "template": template.id,
                "mesh": mesh_payload(path, self.mesh_cache, template.crease_angle),
            }

        # The origin's confidence sphere. Its own route, and never folded into
        # /api/solve, because it costs tens of re-solves: a solve that silently
        # got 40x slower would be a worse bargain than an estimate you ask for.
        if route == "/api/origin_uncertainty":
            project = self.adopt(body["project"])
            n = int(body.get("n") or uncertainty.DEFAULT_SAMPLES)
            n = max(1, min(n, 512))
            result = uncertainty.origin_uncertainty(project, n=n, seed=int(body.get("seed") or 0))
            project.origin_uncertainty = result.to_dict()
            self.save()
            return {"project": project_payload(self.project), "uncertainty": result.to_dict()}

        # Reading a sensor calibration file and judging it. Takes the file's text
        # rather than a path, because the browser build has no filesystem to hand
        # one over from, and the text is what an upload already produces.
        #
        # Deliberately read-only: it does not touch the project. Turning imported
        # poses into nominals and then judging the fit by how well those nominals
        # were met would be circular -- the trap uncertainty.py's docstring names
        # -- so looking at the file and believing it are separate actions.
        if route == "/api/check_calibration":
            project = Project.from_dict(body["project"], path=self.project.path)
            imported = calibfile.read_export(body.get("text") or "")
            s = project.settings
            report = sensors.diagnose(
                imported.sensors,
                tol=float(s.sensor_tol),
                warn=float(s.sensor_warn),
                units=project.nominal_units,
                depth_axis=(
                    int(body["depth_axis"]) if body.get("depth_axis") is not None else None
                ),
            )
            return {
                "import": imported.to_dict(),
                "report": report.to_dict(),
                "grade": report.grade(float(s.sensor_tol), float(s.sensor_warn)),
            }

        # Asking the photographs about the bodies a calibration import placed.
        # Its own route and not folded into the import, because it reads every
        # photograph and builds an edge field per image -- seconds, not
        # milliseconds -- and because the two are different claims: the import
        # asks whether the file contradicts itself, and this asks whether the
        # cell agrees with it.
        if route == "/api/check_sensors_in_photos":
            project = self.adopt(body["project"])
            text = body.get("calibration_text") or ""
            filed = None
            if text:
                imported = calibfile.read_export(text)
                filed = sensors.diagnose(
                    imported.sensors,
                    tol=float(project.settings.sensor_tol),
                    warn=float(project.settings.sensor_warn),
                    units=project.nominal_units,
                )
            result = sensorcheck.check_sensors(
                project,
                mesh_loader=lambda path: load_mesh(path),
                calibration=filed,
            )
            return {"check": result.to_dict()}

        # Read-only, and deliberately not folded into /api/solve: the comparison
        # only means anything against a solve the nominals are NOT driving, so it
        # runs its own with them stripped out. Folding it in would have left it
        # reading the very numbers it is supposed to be auditing.
        if route == "/api/check_nominal_shape":
            project = Project.from_dict(body["project"], path=self.project.path)
            report = nominalcheck.check_nominal_shape(
                project,
                tol_sigmas=float(
                    body.get("tol_sigmas") or nominalcheck.DEFAULT_TOL_SIGMAS
                ),
                warn_sigmas=float(
                    body.get("warn_sigmas") or nominalcheck.DEFAULT_WARN_SIGMAS
                ),
            )
            return {"shape": report.to_dict(), "verdict": report.verdict}

        # Read-only and deliberately cheap: no re-solve, no Monte Carlo. It reads
        # the poses as they stand and apportions the information they already
        # carry, which is why it can run on every solve without being asked for.
        # The weak direction it apportions along comes from the stored origin
        # measurement rather than from anything computed here -- see the module
        # docstring for why those are different questions.
        if route == "/api/viewpoints":
            project = Project.from_dict(body["project"], path=self.project.path)
            report = viewpoint.viewpoint_report(project)
            return {"viewpoints": report.to_dict(), "verdict": report.verdict}

        # Two full solves, so this is the expensive one on this list -- and its own
        # route rather than part of /api/solve for that reason, and for a better
        # one: /api/solve saves by default, and a check that answers "did the
        # bodies make this worse" must not be able to write the worse answer to
        # disk on its way to telling you about it. Read-only, like the shape
        # check, and for the same reason: the comparison only means anything
        # against a solve the bodies are NOT in, so it runs its own.
        #
        # ``apply`` is separate and explicit. Putting the body-free cameras back
        # is a real edit to the project, and it is not something to do as a side
        # effect of looking.
        if route == "/api/check_cad":
            project = Project.from_dict(body["project"], path=self.project.path)
            report = cadguard.check_cad_bodies(project)
            out: dict[str, Any] = {"cad": report.to_dict(), "verdict": report.verdict}
            if body.get("apply"):
                project = self.adopt(body["project"])
                out["applied"] = cadguard.restore_without_bodies(project, report)
                self.save()
                out["project"] = project_payload(self.project)
            return out

        # Fitting a CAD model to the photos from two clicks. Looks and answers;
        # it changes nothing, which is what lets the server run it without
        # holding the project for the twenty seconds it takes, and what makes a
        # weak answer something to show rather than something to undo.
        if route == "/api/place_body":
            project = Project.from_dict(body["project"], path=self.project.path)
            template = project.templates.get(body.get("template"))
            if template is None:
                raise KeyError("unknown template")
            result = bodyfit.place_body(
                project, template, self.geometry_for(project, template),
                str(body.get("image")), body.get("clicks") or [],
            )
            return {"placement": result.to_dict()}

        if route == "/api/keep_body":
            project = self.adopt(body["project"])
            inst = bodyfit.keep_placement(
                project, body["placement"], instance=body.get("instance"))
            self.save()
            return {"project": project_payload(self.project), "instance": inst.id}

        # The lasting half of the CAD guard, and its own route because it is a
        # different kind of act from /api/check_cad: that one looks and must not
        # be able to write, this one decides and must. It does not re-run the
        # check -- muting is a choice the user is entitled to make without a
        # verdict, and most often it is made because the fit was good before the
        # models went in, which needs no measurement to notice.
        #
        # Re-solves, so the project on disk is in the state the switch describes
        # rather than carrying a camera solution the bodies still dictated.
        if route == "/api/mute_bodies":
            project = self.adopt(body["project"])
            raw = body.get("instances")
            instances = [str(i) for i in raw] if isinstance(raw, list) else None
            applied, fresh = cadguard.mute_bodies(project, instances=instances)
            if fresh is not None:
                self.last_report = fresh.to_dict()
            self.save()
            return {
                "applied": applied,
                "project": project_payload(self.project),
                "report": self.last_report,
            }

        # Adopting the file's feature coordinates as nominals you can pick from.
        # A separate route from /api/check_calibration, which stays read-only:
        # looking at a calibration file and taking its word for where things are
        # ought to be two deliberate actions, not one. This is the second.
        #
        # The candidates are stored, not applied. Nothing becomes a point's
        # nominal until somebody picks it for that point, because which clicked
        # feature IS which named feature is a judgement only the person marking
        # the photographs can make.
        if route == "/api/use_calibration_nominals":
            project = self.adopt(body["project"])
            imported = calibfile.read_export(body.get("text") or "")
            filed = sensors.diagnose(
                imported.sensors,
                tol=float(project.settings.sensor_tol),
                warn=float(project.settings.sensor_warn),
                units=project.nominal_units,
            )
            # The project's own default goes in because a single-axis feature
            # with no stated limits still has axes the cell does not inspect,
            # and widening them has to widen something.
            candidates = sensors.nominal_candidates(
                imported.sensors,
                filed,
                default_sigma=float(project.settings.sigma_nominal),
            )
            project.calibration_nominals = [c.to_dict() for c in candidates]
            self.save()
            usable = sum(1 for c in candidates if c.usable)
            return {
                "project": project_payload(self.project),
                "n_candidates": len(candidates),
                "n_usable": usable,
                "warnings": imported.warnings,
                # NOT "report". The client adopts any payload carrying
                # "project", and in ``adopt`` "report" means the SOLVE report --
                # so returning the sensor verdicts under that name replaced it
                # with an object that has ``ok`` but no ``rms_reprojection_px``,
                # and every later render of the solve panel threw until the page
                # was reloaded and re-solved. The two reports are both honestly
                # called a report; only one of them owns that key.
                "sensor_report": filed.to_dict(),
            }

        # The whole calibration as one body. A third deliberate action beside
        # reading the file and adopting its nominals, and the one that changes
        # the project's geometry, so it is not folded into either: this writes a
        # mesh to disk and adds a known object.
        #
        # It needs a filesystem, for the models it welds and for the array it
        # writes, so the browser build can offer everything here except this.
        # Saying so is better than a 404 that reads as a bug.
        if route == "/api/build_sensor_array":
            project = self.adopt(body["project"])
            s = project.settings
            imported = calibfile.read_export(body.get("text") or "")
            filed = sensors.diagnose(
                imported.sensors,
                tol=float(s.sensor_tol),
                warn=float(s.sensor_warn),
                units=project.nominal_units,
            )
            root = Path(self.project.path or ".").parent
            models = Path(body.get("models_dir") or (root / "models"))
            if not models.is_absolute():
                models = root / models

            def mesh_for(part: str) -> str | None:
                # A model the project already holds counts, whatever folder it
                # came from, and is looked at before the directory. The browser
                # build has no projects/<name>/models to glob -- a model gets
                # there by being dropped on the canvas, and lands in the
                # workspace as a template -- so searching a directory alone made
                # this route answer "no model file for 917-4008" to someone
                # looking at 917-4008 in their own Known objects list. Matched
                # on the file's stem, because that is the one name the user did
                # not choose: a template can be renamed, a mesh file keeps the
                # part number it was exported under.
                want = part.strip().lower()
                for tpl in project.templates.values():
                    # through resolve_mesh_path, because a template stores its
                    # mesh as "models/917-4012.stl" relative to the project
                    # file. Testing that string directly resolves it against
                    # the process working directory instead, which is the
                    # project folder on the desktop by luck and "/" in Pyodide
                    # by design -- so the check passed locally and failed in
                    # the browser, the one build that needs it.
                    resolved = project.resolve_mesh_path(tpl)
                    if (resolved is not None
                            and resolved.stem.strip().lower() == want
                            and resolved.exists()):
                        return str(resolved)
                for suffix in (".stl", ".obj", ".ply"):
                    found = models / f"{part}{suffix}"
                    if found.exists():
                        return str(found)
                return None

            def catalogue() -> dict[str, str]:
                """Every model this project can see, by file stem.

                Both the templates it holds and whatever is sitting in its
                models folder. The folder half matters because dropping a
                dozen STL files into models/ is how a person stocks a project,
                and nothing had read them unless a template already named one
                -- so a folder full of the right CAD looked, from here, like
                an empty library.
                """
                out: dict[str, str] = {}
                if models.is_dir():
                    for found in sorted(models.iterdir()):
                        if found.is_file() and found.suffix.lower() in MESH_SUFFIXES:
                            out.setdefault(found.stem, str(found))
                for tpl in project.templates.values():
                    resolved = project.resolve_mesh_path(tpl)
                    if resolved is not None and resolved.exists():
                        out.setdefault(resolved.stem, str(resolved))
                return out

            # "include_all" is the client's switch for a file whose nominals
            # are stale enough to convict sensors that are fine. It admits
            # every verdict but keeps the diagnosis, so each member still
            # carries what the check made of it -- unlike "trust_file", which
            # does not run the check at all and leaves nothing to convict a
            # sensor with later.
            include = tuple(
                body.get("include")
                or (sensorarray.EVERY_VERDICT if body.get("include_all")
                    else (sensors.CONSISTENT, sensors.EDGE))
            )
            build = sensorarray.build_array(
                imported.sensors,
                None if body.get("trust_file") else filed,
                mesh_for=mesh_for,
                depth_axis=(
                    int(body["depth_axis"]) if body.get("depth_axis") is not None else None
                ),
                include=include,
                catalogue=catalogue(),
                roll=int(body.get("roll") or 0),
                aim_sign=float(body.get("aim_sign") or 1.0),
                use_measured_frames=bool(body.get("use_measured_frames", True)),
            )
            installed = sensorarray.install(
                project, build, anchors_off=bool(body.get("anchors_off", True))
            )
            if installed.ok:
                self.save()
            return {
                "project": project_payload(self.project),
                "import": imported.to_dict(),
                # "sensor_report", not "report" -- see /api/use_calibration_nominals
                "sensor_report": filed.to_dict(),
                "build": build.to_dict(),
                "install": installed.to_dict(),
                "locate": sensorarray.locate(project).to_dict(),
            }

        # Reading the answer off the array's pose, and optionally fitting that
        # pose to its marks first. Separate from the build because the build
        # happens once and this is asked after every time the array is moved.
        if route == "/api/locate_sensor_array":
            project = self.adopt(body["project"])
            fit = None
            if body.get("fit"):
                fit = sensorarray.fit_from_anchors(
                    project, allow_scale=bool(body.get("allow_scale"))
                )
                if fit.ok:
                    self.save()
            return {
                "project": project_payload(self.project),
                "fit": None if fit is None else fit.to_dict(),
                "locate": sensorarray.locate(project).to_dict(),
            }

        if route == "/api/rig":
            project = Project.from_dict(body["project"], path=self.project.path)
            return export.rig_payload(project)

        # ---- the part: designating it, placing it, and checking the fit
        #
        # Designation is its own route rather than a field the client sets in
        # the project payload, because it has invariants to enforce -- one part
        # at most, pinned at the identity -- and a flag the client could set
        # directly would put those in the client as well as here.
        if route == "/api/set_part":
            project = self.adopt(body["project"])
            template_id = body.get("template")
            if template_id is None:
                changed = project.clear_part()
                self.save()
                return {"project": project_payload(self.project), "cleared": changed}
            inst = project.set_part(str(template_id), label=str(body.get("label") or ""))
            self.save()
            out: dict[str, Any] = {
                "project": project_payload(self.project),
                "instance": inst.id,
                "template": inst.template,
            }
            # The units check is the one thing worth answering at the moment of
            # designation rather than at the next solve: it needs no solve, and
            # a model declared in the wrong units is best caught before anyone
            # reads a wireframe that is a thousand times too big.
            out["fit"] = part_fit(project).to_dict()
            return out

        if route == "/api/place_part":
            project = self.adopt(body["project"])
            _inst, template, mesh = self.part_geometry(project)
            placement = place_part(project, mesh=mesh)
            self.save()
            return {
                "project": project_payload(self.project),
                "placement": placement.to_dict(),
                "fit": part_fit(project, mesh=mesh).to_dict(),
            }

        if route == "/api/part_fit":
            # read-only: asking how well the part fits must not move anything
            project = Project.from_dict(body["project"], path=self.project.path)
            try:
                _inst, _template, mesh = self.part_geometry(project)
            except (KeyError, ValueError, FileNotFoundError):
                mesh = None
            return {"fit": part_fit(project, mesh=mesh).to_dict()}

        if route == "/api/edge_refine":
            from .edgefit import refine_images

            project = self.adopt(body["project"])
            _inst, template, mesh = self.part_geometry(project)
            ids = [str(i) for i in (body.get("images") or [])]
            if not ids:
                raise ValueError("name at least one image to refine")
            # The display JPEG, not the original file: the gradients are
            # computed on a downscaled working image anyway, and the field maps
            # itself back to original pixels from the image's stored dimensions.
            refine = refine_images(
                project, mesh, template, ids, source_for=lambda iid: self.photo_bytes(iid)
            )
            self.save()
            return {
                "project": project_payload(self.project),
                "refine": refine.to_dict(),
                "fit": part_fit(project, mesh=mesh).to_dict(),
            }

        if route == "/api/edge_revert":
            from .edgefit import revert_image_pose

            project = self.adopt(body["project"])
            ids = [str(i) for i in (body.get("images") or [])]
            if not ids:
                ids = [im.id for im in project.images if im.edge_refined]
            reverted = [iid for iid in ids if (im := project.image(iid)) and revert_image_pose(im)]
            self.save()
            return {"project": project_payload(self.project), "reverted": reverted}

        if route == "/api/remove_image":
            project = self.adopt(body["project"])
            image = project.image(body.get("image_id"))
            if image is None:
                raise KeyError("unknown image")
            resolved = project.resolve_path(image)
            owned = project_owns(project, resolved) or self.project.path is None
            project.images = [im for im in project.images if im.id != image.id]
            deleted = False
            if body.get("delete_file") and owned:
                try:
                    resolved.unlink(missing_ok=True)
                    deleted = True
                except OSError:
                    pass
            self.save()
            return {"project": project_payload(self.project), "deleted_file": deleted}

        raise KeyError(f"unknown route {route!r}")


def bundle_zip(workspace: Workspace) -> bytes:
    """The whole workspace as one zip: the project file, its photos and models.

    This is what "save" has to mean on a front end with no disk. Saving the
    marks alone would reopen into a project every one of whose photos is
    missing, which is not a saved project -- so the files travel with it.
    """
    project = workspace.project
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.multispy", json.dumps(project.to_dict(), indent=2))
        for folder in ("photos", "models"):
            base = workspace.root / folder
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    zf.write(path, f"{folder}/{path.relative_to(base).as_posix()}")
    return buf.getvalue()


def open_bundle(workspace: Workspace, data: bytes) -> Project:
    """Replace a workspace from a zip written by :func:`bundle_zip`.

    Members are checked against the workspace root before anything is written:
    the archive is user-supplied, and a crafted entry could otherwise climb out
    of it.
    """
    root = workspace.root
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        if "project.multispy" not in names:
            raise ValueError("this zip has no project.multispy in it")
        for name in names:
            if name.endswith("/"):
                continue
            target = (root / name).resolve()
            if not str(target).startswith(str(root.resolve())):
                raise ValueError(f"refusing an archive entry that escapes the project: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(name))

    project = Project.load(root / "project.multispy")
    project.path = root / "project.multispy"
    workspace.project = project
    workspace.display_cache.clear()
    workspace.mesh_cache.clear()
    workspace.last_report = None
    return project


def _basename(path: str) -> str:
    # either separator: a desktop project saved on Windows may carry
    # backslashes, and the browser build runs on a POSIX filesystem
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def open_folder(workspace: Workspace, project_text: str, files: dict[str, bytes]) -> Project:
    """Replace a workspace from a desktop project folder the user picked.

    ``files`` maps each file's path relative to the folder holding the
    ``.multispy`` to its bytes. A desktop project names its photos and models
    by paths relative to that folder, so most match directly. One that does not
    -- an absolute path from another machine, or a photo that was moved -- is
    matched by file name when exactly one picked file has that name, and the
    project is rewritten to point at it. Anything still unmatched stays as it
    was, and the payload's per-image ``exists`` flags say which.
    """
    data = json.loads(project_text)
    by_rel = {k.replace("\\", "/").lstrip("/"): k for k in files}
    by_name: dict[str, list[str]] = {}
    for rel in by_rel:
        by_name.setdefault(_basename(rel).lower(), []).append(rel)

    wanted: dict[str, str] = {}  # rel path inside the workspace -> key in files

    def place(path: str | None) -> str | None:
        if not path:
            return path
        rel = path.replace("\\", "/")
        if rel.startswith("./"):
            rel = rel[2:]
        if rel in by_rel:
            wanted[rel] = by_rel[rel]
            return rel
        hits = by_name.get(_basename(path).lower(), [])
        if len(hits) == 1:
            wanted[hits[0]] = by_rel[hits[0]]
            return hits[0]
        return path

    for image in data.get("images", []):
        image["path"] = place(image.get("path"))
    templates = data.get("templates") or {}
    for template in templates.values() if isinstance(templates, dict) else templates:
        template["mesh_path"] = place(template.get("mesh_path"))

    # Meshes sitting in the folder's models/ come across whether or not a
    # template names one. A project is stocked by dropping CAD into that
    # folder, and a model nothing has named yet is precisely what the sensor
    # array goes looking for -- it matches CAD to a calibration file by part
    # number, so the useful models are the ones no template mentions.
    for rel in by_rel:
        low = rel.lower()
        if low.startswith("models/") or "/models/" in low:
            if Path(low).suffix in MESH_SUFFIXES:
                wanted.setdefault(rel, by_rel[rel])

    root = workspace.root
    if root.exists():
        for item in sorted(root.rglob("*"), reverse=True):
            item.unlink() if item.is_file() else item.rmdir()
    root.mkdir(parents=True, exist_ok=True)
    base = str(root.resolve())
    for rel, key in wanted.items():
        target = (root / rel).resolve()
        if not str(target).startswith(base):
            raise ValueError(f"refusing a file that escapes the project: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[key])

    project = Project.from_dict(data)
    project.path = root / "project.multispy"
    project.save()
    workspace.project = project
    workspace.display_cache.clear()
    workspace.mesh_cache.clear()
    workspace.last_report = None
    return project


def blank_workspace(root: str | Path = "/workspace", name: str = "untitled") -> Workspace:
    """An empty project in a fresh folder, ready to have photos dropped on it.

    Used by the browser build, where there is no projects directory to reopen
    from and every session starts clean. The folder is emptied first, so
    starting a new project does not inherit the previous one's photos.
    """
    root = Path(root)
    if root.exists():
        for item in sorted(root.rglob("*"), reverse=True):
            item.unlink() if item.is_file() else item.rmdir()
    root.mkdir(parents=True, exist_ok=True)
    project = Project(name=name, path=root / "project.multispy")
    project.groups["cam0"] = CameraGroup(id="cam0")
    return Workspace(project, root=root, autosave=True)
