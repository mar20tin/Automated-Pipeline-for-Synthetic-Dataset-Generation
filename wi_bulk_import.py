"""
wi_bulk_import.py  -  Stage 2.5a (Multi-Sim)
---------------------------------------------

Converts all scene files of one minute (output of BlenderActions.py) into
Wireless InSite .object files.

Each .object is written DIRECTLY into its per-frame project folder
    04_wireless_insite_raw/minute_<m>/EXPERIMENT<m>_<NNNNN>/EXPERIMENT<m>_<NNNNN>.object
and is NOT registered in the master .setup.

Master layout
-------------
The master contains ONLY the static environment (one active .object). The
frame objects contain ONLY the pedestrians and vehicles (DAE nodes with the
prefixes in project_config.WI_DYNAMIC_PREFIXES); wi_create_multisim.py adds
them to every per-frame project NEXT TO the environment (.setup feature +
geometry entry in both XMLs). The header (materials) of the environment
object is used for every frame object. An empty frame gets a 1 cm
placeholder triangle 1 cm below the lowest point of the environment, because
WI does not accept an object without faces (Cant be reached by rays).

Input format: COLLADA (.dae, project_config.SCENE_FORMAT = "dae"), parsed
with pycollada

Precondition (MANUAL, once)
---------------------------
1. WI GUI: create the project <PROJECT_ROOT>\\04_wireless_insite_raw\\_master\\_master.setup
   with the shifted environment (correctEnvironment_positive_placed) as the
   only geometry. Configure materials, study area, transmitter, receivers
   and ray parameters.
2. Save and close WI.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import project_config as cfg
from wi_utils import geometry_features, is_outdated, read_text_keep

# Content version of the generated frame objects (see process_minute):
#   "2" = dynamics only (pedestrians + vehicles), environment in the master
OBJECT_LAYOUT_VERSION = "2"


# ===========================================================================
# Triangle reader (lazy import of pycollada)
# ===========================================================================
def _read_triangles_dae(scene_path: Path, prefixes=None):
    """
    Iterator over the triangles of a DAE file (in world coordinates).

    prefixes: if given, only top-level scene nodes whose name/id starts with
    one of these prefixes are read (the pedestrians and vehicles).
    """

    try:
        from collada import Collada
    except ImportError:
        raise ImportError(
            "pycollada is not installed.\n"
            " -> run pip install pycollada"
        )

    col = Collada(str(scene_path), ignore=[])
    if col.scene is None:
        return

    # node.objects('geometry') returns BoundGeometry objects in which the node
    # transformations of the DAE hierarchy are already applied.
    def _bound_geometries():
        if prefixes is None:
            yield from col.scene.objects("geometry")
            return
        for node in col.scene.nodes:
            name = getattr(node, "id", None) or ""
            if node.xmlnode is not None:
                name = node.xmlnode.get("name") or name
            if name.startswith(tuple(prefixes)):
                yield from node.objects("geometry")

    for bound_geom in _bound_geometries():
        for prim in bound_geom.primitives():
            # Polylists have to be split into triangles first.
            try:
                tris = prim.triangleset()
            except AttributeError:
                tris = prim
            for tri in tris:
                verts = tri.vertices
                if len(verts) >= 3:
                    yield verts[:3]       # shape (3, 3)


# ===========================================================================
# Parse the .object template and write new .object files
# ===========================================================================
def parse_template(template_path: Path):
    """
    Reads the template .object file and splits it into header and footer.
    The header ends before the first 'begin_<structure_group>', the footer
    starts after the last 'end_<structure_group>'. The geometry goes in
    between.
    """

    content = read_text_keep(template_path)

    header_match = re.search(r"(?s)^(.*?)begin_<structure_group>", content)
    if not header_match:
        raise ValueError(f"Template is missing 'begin_<structure_group>': {template_path}")

    # Footer = everything after the LAST 'end_<structure_group>'.
    last_end = content.rfind("end_<structure_group>")
    if last_end < 0:
        raise ValueError(f"Template is missing 'end_<structure_group>': {template_path}")
    footer_tail = content[last_end + len("end_<structure_group>"):]

    header = (
        header_match.group(1)
        + "begin_<structure_group>\nbegin_<structure>\nbegin_<sub_structure>\n"
    )
    footer = (
        "end_<sub_structure>\nend_<structure>\nend_<structure_group>"
        + footer_tail
    )
    return header, footer


def _write_face(fh, tri) -> None:
    """
    One WI face block (triangle, material 0 of the header).
    """

    fh.write("begin_<face>\n")
    fh.write("Material 0\n")
    fh.write("nVertices 3\n")
    for v in tri:
        fh.write(f"{float(v[0]):.10f} {float(v[1]):.10f} {float(v[2]):.10f}\n")
    fh.write("end_<face>\n")


# Face blocks of an existing .object (vertex lines = 3 numbers)
_RE_FACE_BLOCK = re.compile(r"(?s)begin_<face>(.*?)end_<face>")
_RE_VERTEX = re.compile(r"(?m)^\s*(-?[\d.]+(?:[eE][-+]?\d+)?)\s+(-?[\d.]+(?:[eE][-+]?\d+)?)"
                        r"\s+(-?[\d.]+(?:[eE][-+]?\d+)?)\s*$")


def read_object_triangles(object_path: Path) -> list:
    """
    All faces of a WI .object as lists of (x, y, z) vertices.
    """

    text = object_path.read_text(encoding="utf-8", errors="ignore")
    faces = []
    for block in _RE_FACE_BLOCK.findall(text):
        verts = [tuple(float(c) for c in m) for m in _RE_VERTEX.findall(block)]
        if len(verts) >= 3:
            faces.append(verts)
    return faces


def convert_scene_to_object(scene_path: Path, output_path: Path,
                            header: str, footer: str, obj_name: str,
                            scene_format: str, prefixes=None,
                            placeholder=None) -> int:
    """
    Reads a scene file (.dae) and writes it in the WI .object format.
    Returns the number of triangles written (for diagnostics).

    scene_format: must be "dae" (kept as parameter for the callers).
    prefixes    : only DAE nodes with these name prefixes (see
                  _read_triangles_dae); None = all geometry.
    placeholder : list of triangles written if the scene yields NO triangle
                  (frame without pedestrians/vehicles) - WI rejects an object
                  without faces. The count returned is then 0.
    """

    if scene_format != "dae":
        raise ValueError(f"Unsupported SCENE_FORMAT: {scene_format!r} (only 'dae')")
    triangles = _read_triangles_dae(scene_path, prefixes)

    count = 0
    # Same encoding as read_text_keep(): the header comes from the
    # environment object and is written back byte for byte.
    with open(output_path, "w", encoding="utf-8", errors="surrogateescape") as f:
        # 1. Header with the patched object name
        fixed_header = re.sub(r"begin_<object>\s+\S+",
                              f"begin_<object> {obj_name}", header)
        f.write(fixed_header)

        # 2. Geometry: one face block per triangle
        for tri in triangles:
            _write_face(f, tri)
            count += 1
        if count == 0 and placeholder:
            for tri in placeholder:          # empty frame -> placeholder
                _write_face(f, tri)

        # 3. Footer
        f.write(footer)
    return count


# ===========================================================================
# Environment object + placeholder
# ===========================================================================
def find_environment_object(master_dir: Path, setup_path: Path):
    """
    Environment .object of the master = the active .object feature that is
    not a frame object (EXPERIMENT<m>_<n>). Its header (materials) is used
    for every frame object and its geometry entry is the template for adding
    the frame object in wi_create_multisim. Returns None if there is none
    (e.g. the environment is a .city) or if it is ambiguous.
    """

    if not setup_path.is_file():
        return None
    setup_text = setup_path.read_text(encoding="utf-8", errors="ignore")
    found = []
    for name, active in geometry_features(setup_text):
        stem = Path(name).stem
        if (active and name.lower().endswith(".object")
                and not cfg.is_frame_name(stem)):
            found.append(master_dir / name)
    return found[0] if len(found) == 1 else None


def placeholder_triangle(object_path: Path) -> list:
    """
    1 cm triangle 1 cm below the lowest vertex of `object_path` (the
    environment) at its min-x/min-y corner: below the ground, so no ray can
    reach it, but inside the scene bounds. Written into the object of a frame
    without any pedestrian or vehicle (WI rejects an object without faces).
    """

    verts = [v for face in read_object_triangles(object_path) for v in face]
    if not verts:
        raise ValueError(f"{object_path.name} contains no faces.")
    x0 = min(v[0] for v in verts)
    y0 = min(v[1] for v in verts)
    z0 = min(v[2] for v in verts) - 0.01
    return [[(x0, y0, z0), (x0 + 0.01, y0, z0), (x0, y0 + 0.01, z0)]]


# ===========================================================================
# Main flow per minute
# ===========================================================================
def process_minute(sim_min: int) -> int:
    """
    Converts all scene files of one minute. Returns the number of scene files
    found (0 = nothing to process; run_pipeline stops the minute).
    """

    start_time = time.time()
    fmt = cfg.SCENE_FORMAT.lower()
    print(f"\n=== Bulk-Import: Minute {sim_min}  (format={fmt}) ===")

    scene_dir    = cfg.BLENDER_SCENES_DIR / cfg.minute_folder_name(sim_min)
    master_dir   = cfg.MASTER_PROJECT_DIR        # ONE common master for all minutes
    master_setup = cfg.MASTER_SETUP_PATH

    if not scene_dir.is_dir():
        print(f"ERROR: scene folder missing: {scene_dir}")
        return 0
    if not master_setup.is_file():
        print(f"ERROR: master setup missing: {master_setup}")
        print(" Create the master project once manually in the WI GUI.")
        return 0

    # 1) Template = environment object of the master (header/materials)
    template_obj = find_environment_object(master_dir, master_setup)
    if template_obj is None or not template_obj.is_file():
        print(f"ERROR: no unique active environment .object in {master_setup}.")
        print(" The master must contain exactly ONE active .object (the environment).")
        return 0
    print(f" Template:    {template_obj.name} (header/material)")

    # 2) Extract header/footer; placeholder triangle for empty frames
    header, footer = parse_template(template_obj)
    placeholder = placeholder_triangle(template_obj)
    prefixes = tuple(cfg.WI_DYNAMIC_PREFIXES)

    # Objects written before the dynamics-only layout still contain the
    # environment and are newer than their scenes -> mtime alone would keep
    # them. A stamp per minute folder forces ONE regeneration after a layout
    # change (bump OBJECT_LAYOUT_VERSION whenever the object content changes).
    stamp = cfg.minute_dir(sim_min) / "_object_layout.txt"
    layout_changed = (not stamp.is_file()
                      or stamp.read_text().strip() != OBJECT_LAYOUT_VERSION)
    if layout_changed:
        print(" New layout:  all frame objects are regenerated once.")

    # 3) Collect all scene files of this minute
    scene_files = sorted(scene_dir.glob("*.{}".format(fmt)))   # *.dae
    print(f" Found:       {len(scene_files)} {fmt.upper()} file(s) in {scene_dir.name}")

    if not scene_files:
        print(f" NOTE: no *.{fmt} files found (did the Blender export of this minute run?).")
        return 0

    # 4) Convert - directly into the per-frame project folder.
    #    Regenerated if the scene or the environment (header/material source)
    #    is newer than the existing .object, or after a layout change: a
    #    re-scan reuses all objects, a re-exported scene regenerates them.
    converted_count = 0
    empty_count = 0
    for scene_path in scene_files:
        obj_name = scene_path.stem                       # 'EXPERIMENT2_00601'
        frame_dir = cfg.minute_dir(sim_min) / obj_name
        out_path = frame_dir / f"{obj_name}.object"

        if not (layout_changed or is_outdated(scene_path, out_path)
                or is_outdated(template_obj, out_path)):
            continue

        frame_dir.mkdir(parents=True, exist_ok=True)
        n_tris = convert_scene_to_object(scene_path, out_path, header, footer,
                                         obj_name, fmt, prefixes=prefixes,
                                         placeholder=placeholder)
        converted_count += 1
        empty_count += (n_tris == 0)
        if converted_count % 2 == 0:
            pct = 100.0 * converted_count / max(1, len(scene_files))
            print(f"\r    Progress: {pct:.1f}% {converted_count}/{len(scene_files)}", end="", flush=True)
    print()

    print(f" Converted:   {converted_count} new .object file(s), "
          f"{len(scene_files) - converted_count} up to date (reused)")
    if empty_count:
        print(f" NOTE:        {empty_count} frame(s) without pedestrian/vehicle "
              "-> placeholder triangle written.")
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(OBJECT_LAYOUT_VERSION + "\n")
    print(f"=== Minute {sim_min} done ({time.time()-start_time:.1f}s) ===")
    return len(scene_files)


def main() -> None:
    start, end = cfg.parse_cli_minute_range(
        "Stage 2.5a: convert the scene files (.dae) of a minute into WI "
        ".object files in the per-frame project folders.")
    for sim_min in range(start, end + 1):
        process_minute(sim_min)


if __name__ == "__main__":
    main()