"""
wi_change_material.py  -  optional, once per master project
-----------------------------------------------------------

Overwrites the material names and material properties (permittivity,
conductivity, layer thickness) in the geometry files of the WI master
project: all .city files and the environment .object (current master
layout).

This script is NOT used per frame, but per master project: run it once after
the master was created manually, if the materials set in the WI GUI were
still wrong. Automatically creates a .bak backup of every changed file.

The per-frame data follows automatically, because the changed master file is
newer than everything derived from it (wi_utils.is_outdated):
  * wi_bulk_import regenerates the frame objects (their header/materials are
    copied from the environment object),
  * wi_create_multisim copies the new environment into the frame projects,
  * reference_bpl.py re-runs the obstacle-free reference.
Minutes that were already ray-traced keep their old results until they are
processed again.

Location
--------
Processes recursively in the ONE common master
(project_config.MASTER_PROJECT_DIR):
    <PROJECT_ROOT>\\04_wireless_insite_raw\\_master\\**\\*.city
    <PROJECT_ROOT>\\04_wireless_insite_raw\\_master\\**\\*.object
Frame objects (EXPERIMENT<m>_<n>.object) of an old master are skipped.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import project_config as cfg
from wi_utils import read_text_keep, write_text_keep


# ===========================================================================
# Material parameters - adjust HERE if needed
# ===========================================================================
NEW_NAME     = "ITU Glass 28 GHz"
PERMITTIVITY = "6.270"        # epsilon_r
CONDUCTIVITY = "0.2287"       # S/m
THICKNESS    = "3.000e-03"    # m (3 mm)

# None = all materials.
# Important for an environment .object with several materials (e.g. ground
# and buildings): with None every material - also the ground - becomes
# NEW_NAME. The names are printed by a run with DRY_RUN = True.
MATERIALS_TO_CHANGE = None    # e.g. ["Concrete", "ITU Concrete 28 GHz"]

# True = only list the materials found per file, change nothing.
DRY_RUN = True


# One 'begin_<Material> <name> ... end_<Material>' block of a WI geometry file
# (.city and .object use the same material syntax).
RE_MATERIAL_BLOCK = re.compile(
    r"(?msi)^(?P<head>[ \t]*begin_<Material>)[ \t]+(?P<name>[^\n]*?)[ \t]*$"
    r"(?P<body>.*?)^(?P<tail>[ \t]*end_<Material>)")
# Lines inside a material block
# ([ \t] instead of \s: \s would also match the line break and swallow the
# newline before end_<Material>)
RE_BEGIN_LAYER = re.compile(r"(?mi)^([ \t]*begin_<DielectricLayer>)[ \t]+.*$")
RE_PERM  = re.compile(r"(?mi)^[ \t]*permittivity[ \t]+[0-9.+\-Ee]+[ \t]*$")
RE_COND  = re.compile(r"(?mi)^[ \t]*conductivity[ \t]+[0-9.+\-Ee]+[ \t]*$")
RE_THICK = re.compile(r"(?mi)^[ \t]*thickness[ \t]+[0-9.+\-Ee]+[ \t]*$")


def material_names(text: str) -> list:
    """
    Names of all material blocks of a geometry file (in file order).
    """

    return [m.group("name") for m in RE_MATERIAL_BLOCK.finditer(text)]


def _selected(name: str) -> bool:
    """
    True if the material `name` has to be changed (MATERIALS_TO_CHANGE).
    """

    if MATERIALS_TO_CHANGE is None:
        return True
    wanted = {n.strip().lower() for n in MATERIALS_TO_CHANGE}
    return name.strip().lower() in wanted


def patch_material_text(text: str) -> tuple[str, int]:
    """
    Updates name + 3 properties of every selected material block.
    Returns (new_text, number_of_changed_material_blocks).

    The properties are set inside EACH selected block, so a file with several
    selected materials does not end up with materials of the same name but
    different permittivity/conductivity/thickness.
    """

    changed = 0

    def _patch_block(m):
        nonlocal changed
        if not _selected(m.group("name")):
            return m.group(0)
        body = m.group("body")
        # 1) Rename the DielectricLayer(s) of this material
        body = RE_BEGIN_LAYER.sub(r"\1 " + NEW_NAME, body)
        # 2) Set the three property values
        body = RE_PERM.sub(f"permittivity {PERMITTIVITY}", body)
        body = RE_COND.sub(f"conductivity {CONDUCTIVITY}", body)
        body = RE_THICK.sub(f"thickness {THICKNESS}", body)
        new = f"{m.group('head')} {NEW_NAME}{body}{m.group('tail')}"
        if new != m.group(0):
            changed += 1
        return new

    return RE_MATERIAL_BLOCK.sub(_patch_block, text), changed


def _geometry_files(root: Path) -> list:
    """
    All .city files and all non-frame .object files under root (recursive).
    """

    files = sorted(root.rglob("*.city"))
    files += [p for p in sorted(root.rglob("*.object"))
              if not cfg.is_frame_name(p.stem)]
    return files


def process_folder(root: Path) -> int:
    """
    Processes all .city and environment .object files under root
    recursively. Returns the number of changed files.
    """

    if not root.is_dir():
        print(f"ERROR: folder missing: {root}")
        return 0

    files = _geometry_files(root)
    if not files:
        print(f" No .city/.object files in {root}.")
        return 0

    total_changed = 0
    for path in files:
        # read/write_text_keep: bytes that are not valid UTF-8 (e.g. a
        # Latin-1 character in a comment) are written back unchanged
        text = read_text_keep(path)
        names = material_names(text)
        if DRY_RUN:
            print(f" {path.name}: materials {names}")
            continue
        patched, n = patch_material_text(text)
        if n > 0:
            # Backup copy (created only once)
            bak = path.with_name(path.name + ".bak")
            if not bak.exists():
                shutil.copy2(path, bak)
            write_text_keep(path, patched)
            print(f" patched: {path.name} ({n} of {len(names)} material(s) changed)")
            total_changed += 1
        else:
            print(f" skip: {path.name} (nothing to change, materials {names})")
    return total_changed


def main() -> None:
    master = cfg.MASTER_PROJECT_DIR
    print(f"\n=== Material update - common master: {master} ===")
    if not master.is_dir():
        print(f"ERROR: master folder missing: {master}")
        print("Create the common WI master first (WI GUI).")
        return
    if DRY_RUN:
        print("DRY_RUN = True: only listing the materials, nothing is changed.")
    n = process_folder(master)
    print(f"Done: {n} file(s) changed.")


if __name__ == "__main__":
    main()
