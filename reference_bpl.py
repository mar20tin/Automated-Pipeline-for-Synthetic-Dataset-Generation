"""
reference_bpl.py  -  obstacle-free reference BPLs
--------------------------------------------------

The blockage labels (stage 4) compare, for every RX position, the RSS of ONE
reference beam pair link (BPL) over time. This reference has to be the BPL
that serves the UE when nothing is in the way.

This script produces that obstacle-free references:

  1. WI project <04_wireless_insite_raw>/_reference/REFERENCE.*
     = the master (environment only, no pedestrian or vehicle) with the same
     TX/RX, materials and ray settings as every frame
     (wi_create_multisim.create_reference_project).
  2. wibatch, once (old .p2m of the run are deleted first, so a failed run
     cannot leave a stale result behind).
  3. Stages 3a -> 3b -> 3c with the same code as the frames:
        <05_wi_postprocessing>/reference/path_data_reference_measSet<S>.mat
        <05_wi_postprocessing>/reference/pos/pos_<x>.mat
        <05_wi_postprocessing>/reference/bpl_table_reference_measSet<S>.mat
     blockage_detection.py reads the last file
     (project_config.BLOCKAGE_REFERENCE = "obstacle_free").

The result is rebuilt only if it is missing or older than any master file,
the beam patterns or project_config.py. wibatch itself is only re-run if the
MASTER changed (e.g. new TX/RX positions for a re-scan); a change in
project_config.py or the beam patterns (e.g. elevation windows) only repeats
the post-processing 3a-3c.

Usage
-----
    python reference_bpl.py            # build if outdated
    python reference_bpl.py --force    # always rebuild
    run_pipeline.py calls build_reference() before stage 4.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import project_config as cfg
from wi_utils import build_cell, save_mat


def reference_bpl_path() -> Path:
    """
    BPL table of the obstacle-free reference (read by blockage_detection).
    """

    return Path(cfg.REFERENCE_DIR) / "bpl_table_reference_measSet{}.mat".format(cfg.MEAS_SET)


def _master_sources() -> list:
    """
    Master files the ray tracing depends on (newer -> re-run wibatch).
    """

    master_dir = Path(cfg.MASTER_PROJECT_DIR)
    return [p for p in master_dir.iterdir()
            if p.is_file() and p.suffix.lower() in
            (".setup", ".xml", ".txrx", ".vw", ".object", ".city")]


def _sources() -> list:
    """
    Everything the reference table depends on (newer -> rebuild).
    """

    files = _master_sources() + [Path(cfg.RX_BEAM_FILE), Path(cfg.TX_BEAM_FILE),
                                 Path(cfg.__file__)]   # windows, RX_SEN, clamp, ...
    return [p for p in files if p.is_file()]


def _p2m_outdated(doa: Path, dod: Path) -> bool:
    """
    True if the reference .p2m are missing or older than the master.
    """

    if not doa.is_file() or not dod.is_file():
        return True
    t = min(doa.stat().st_mtime, dod.stat().st_mtime)
    return any(p.stat().st_mtime > t for p in _master_sources())


def is_reference_outdated() -> bool:
    out = reference_bpl_path()
    if not out.is_file():
        return True
    t_out = out.stat().st_mtime
    return any(p.stat().st_mtime > t_out for p in _sources())


def _run_wibatch(study_xml: Path) -> None:
    """
    Ray-traces the reference project once (same call as the PowerShell
    runner: wibatch -file <xml> -outdir <dir> -prefix <name>).
    """

    out_dir = study_xml.parent
    name = cfg.WI_REFERENCE_NAME
    run = "r{:03d}".format(cfg.P2M_RUN_SUFFIX)
    # Delete old output of this run first: otherwise a failed wibatch call
    # would leave the previous result in place and it would be used silently.
    for old in out_dir.glob("{}*.{}.p2m".format(name, run)):
        old.unlink()

    env = os.environ.copy()
    env.setdefault("REMCOMINC_LICENSE_FILE", cfg.WI_LICENSE)
    cmd = [str(cfg.WI_BATCH_EXE), "-file", str(study_xml),
           "-outdir", str(out_dir), "-prefix", name]
    print("  wibatch: " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(out_dir), env=env)
    if res.returncode != 0:
        print("WARNING: wibatch exit code {} (output is checked next).".format(
            res.returncode))


def build_reference(force: bool = False) -> Path:
    """
    Builds the obstacle-free reference BPL table if it is missing/outdated
    (or force=True). Returns its path. Raises RuntimeError on failure, so
    run_pipeline.py does not create labels from a missing reference.
    """

    # Late imports: the stage modules are only needed when (re)building.
    import beam_pair_link_evaluation as stage3c
    import calculate_bpl_data_wi as stage3b
    import prepare_wi_output as stage3a
    import wi_create_multisim

    out = reference_bpl_path()
    if not force and not is_reference_outdated():
        print("  Obstacle-free reference is up to date: {}".format(out))
        return out

    print("\n=== Obstacle-free reference ===")
    ref_dir = Path(cfg.REFERENCE_DIR)
    ref_dir.mkdir(parents=True, exist_ok=True)

    # 1) WI project from the master (environment only)
    study_xml = wi_create_multisim.create_reference_project()
    print("  WI project: {}".format(study_xml.parent))

    # 2) Ray tracing - only if the master changed (or forced)
    doa, dod = stage3a.p2m_pair(study_xml.parent, cfg.WI_REFERENCE_NAME)
    if force or _p2m_outdated(doa, dod):
        _run_wibatch(study_xml)
    else:
        print("  Ray tracing up to date (master unchanged) -> only 3a-3c.")

    # 3a) .p2m -> path data (same parser as the frames)
    if not doa.is_file() or not dod.is_file():
        raise RuntimeError("reference ray tracing produced no doa/dod .p2m in {} "
                           "(see wibatch output above)".format(study_xml.parent))
    path_file = ref_dir / "path_data_reference_measSet_{}.mat".format(cfg.MEAS_SET)
    save_mat(path_file, {"data_matrix": build_cell(stage3a.parse_p2m_pair(doa, dod))})

    # 3b) antenna patterns -> pos_<x>.mat (process_path_data removes the old
    #     files first, so the RX count of a previous master cannot leak into
    #     the new table)
    pos_dir = ref_dir / "pos"
    stage3b.process_path_data(path_file, pos_dir, stage3b.load_beam_patterns(),
                              verbose=False)

    # 3c) BPL tables
    bpl_table = stage3c.build_bpl_cell(pos_dir, verbose=True)
    if bpl_table is None:
        raise RuntimeError("no pos_*.mat for the reference in {}".format(pos_dir))
    save_mat(out, {"bpl_table": bpl_table})
    print("  Reference BPL table: {}  ({} RX positions)".format(out, bpl_table.shape[0]))
    return out


def main() -> int:
    try:
        build_reference(force="--force" in sys.argv)
    except Exception as exc:          # readable message for the CLI
        print("ERROR: {}".format(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
