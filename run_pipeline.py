"""
run_pipeline.py  -  One script that runs the automated pipeline:
Vissim-CSV -> Blensor -> WirelessInSite -> Postprocessing

Pipeline-behaviour
------------------
Blender runs in the background and produces the Scene-/LiDAR files for every
minute. As soon as one minute is done it writes a marker file in the folder.
This marker is polled and starts the Wireless InSite calculation of this minute,
while BlenSor produces the next minute.

Requirements (manually, one time)
---------------------------------
* '00_assets/correctEnvironment.dae'
* matching pedestrian/vehicle positions with environment
* matching BlenderActions.PipelineConfig (sensor position, orientation, ...)
* '04_wireless_insite_raw/_master/_master.setup' was created ONCE in the WI-GUI;
  transmitter/receiver coordinates consider the world-offset in BlenderActions
* the master contains ONLY the shifted environment (one active .object);
  pedestrians and vehicles are added per frame by wi_create_multisim.py

Call
----
    python run_pipeline.py                 # Standard: all steps
    python run_pipeline.py --skip-blender  # Blender isn't started;
                                           # uses existing _DONE.marker
    python run_pipeline.py --skip-postproc # only till Ray-Tracing
    python run_pipeline.py --skip-blockage # no blockage labels at the end
    python run_pipeline.py --rescan        # re-scan from a new sensor position
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import project_config as cfg


# ===========================================================================
# Configuration of the orchestrator itself
# ===========================================================================
POLL_INTERVAL_SECONDS = 5
SCRIPT_DIR = Path(__file__).resolve().parent


# ===========================================================================
# Helper functions
# ===========================================================================
def _print_header(text: str) -> None:
    line = "=" * 70
    print("\n" + line + "\n  " + text + "\n" + line)


def _print_step(text: str) -> None:
    print("\n>>> " + text)


def _marker_path(sim_min: int) -> Path:
    """
    Path to the Blender _DONE.marker of one minute.
    """

    return cfg.BLENDER_SCENES_DIR / cfg.minute_folder_name(sim_min) / "_DONE.marker"


def _failed_marker_path(sim_min: int) -> Path:
    """
    Path to the _FAILED.marker launch_blender.py writes for a failed minute.
    """

    return cfg.BLENDER_SCENES_DIR / cfg.minute_folder_name(sim_min) / "_FAILED.marker"


def _clean_old_markers() -> None:
    """
    Deletes old _DONE/_FAILED markers in the configured minute range, so a
    new run is neither triggered nor stopped by markers of an earlier run.
    """

    for m in range(cfg.START_MINUTE, cfg.END_MINUTE + 1):
        for mp in (_marker_path(m), _failed_marker_path(m)):
            if mp.exists():
                mp.unlink()
                print("Old marker deleted: {}".format(mp))


# Columns BlenderActions reads from the combined Vissim CSV
REQUIRED_CSV_COLUMNS = ("SIMSEC", "TYPE", "NO",
                        "COORDCENTX", "COORDCENTY", "COORDCENTZ")


def _check_vissim_csv(csv_path: Path) -> list:
    """
    Checks the combined Vissim CSV BEFORE Blender starts. Returns a list
    of problems (empty = OK).
    """

    import csv
    import io

    try:
        text = csv_path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        return ["Vissim-CSV is not valid UTF-8 (byte 0x{:02X} at offset {}): {}\n"
                " -> run 'python check_vissim_csv.py' and re-create the "
                "CSV with VissimParser.py".format(e.object[e.start], e.start, csv_path)]

    reader = csv.reader(io.StringIO(text))
    header = next(reader, [])
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in header]
    if missing:
        return ["Vissim-CSV is missing column(s) {}: {}".format(missing, csv_path)]

    i_sec = header.index("SIMSEC")
    minutes_found = set()
    for row in reader:
        if len(row) > i_sec and row[i_sec]:
            try:
                gf = cfg.global_frame_from_simsec(row[i_sec])
            except ValueError:
                continue
            minutes_found.add(cfg.minute_of_frame(gf))
    empty = [m for m in range(cfg.START_MINUTE, cfg.END_MINUTE + 1)
             if m not in minutes_found]
    if empty:
        return ["Vissim-CSV has no rows for minute(s) {} (data covers minutes "
                "{}..{}) - check START_MINUTE/END_MINUTE: {}".format(
                    empty, min(minutes_found, default="-"),
                    max(minutes_found, default="-"), csv_path)]
    return []


def _check_prerequisites() -> None:
    """
    Sanity-Checks before anything starts.
    """

    problems = []
    if not cfg.ENVIRONMENT_FILE.is_file():
        problems.append("Environment file not found: " + str(cfg.ENVIRONMENT_FILE))
    if not cfg.MASTER_SETUP_PATH.is_file():
        problems.append("WI-Master missing - create manually inside the WI-GUI: "
                        + str(cfg.MASTER_SETUP_PATH))
    else:
        # Master layout check (one active environment, compiled into the XMLs,
        # no frame objects)
        import wi_create_multisim
        if wi_create_multisim._load_master(verbose=False) is None:
            problems.append("WI-Master layout not usable (see message above): "
                            + str(cfg.MASTER_SETUP_PATH))
    if not cfg.BLENSOR_EXE.is_file():
        problems.append("BlenSor-Executable not found: " + str(cfg.BLENSOR_EXE))
    if not cfg.WI_BATCH_EXE.is_file():
        problems.append("wibatch.exe not found: " + str(cfg.WI_BATCH_EXE))
    csv = cfg.VISSIM_EXPORT_DIR / cfg.COMBINED_CSV_NAME
    if not csv.is_file():
        problems.append("Vissim-CSV not found - execute VissimParser.py first:"
                        + str(csv))
    else:
        problems.extend(_check_vissim_csv(csv))
    if problems:
        print("\nERRORS: Requirements not satisfied:")
        for p in problems:
            print("  - " + p)
        sys.exit(2)


# ===========================================================================
# Execute Blender as background process
# ===========================================================================
def start_blender_background(rescan: bool = False) -> subprocess.Popen:
    """
    Executes launch_blender.py headless as its own process. Returns Popen
    object to be monitored.

    If rescan=True, '--rescan' is given to launch_blender.py (and therefore
    BlenderActions.py): Existing scenes are scanned again with adapted sensor
    position without rebuilding the whole scene.
    """

    launcher = SCRIPT_DIR / "launch_blender.py"
    if not launcher.is_file():
        raise FileNotFoundError("launch_blender.py not found: " + str(launcher))

    cmd = [sys.executable, str(launcher)]
    if rescan:
        cmd.append("--rescan")
    print("Starting Blender in the background: " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(SCRIPT_DIR),
    )
    return proc


def wait_for_blender_marker(sim_min: int, blender_proc):
    """
    Wait till Blender has set the _DONE.marker for <sim_min>.

    Raises RuntimeError if launch_blender.py wrote a _FAILED.marker for this
    minute, if the Blender process ends before the marker exists, or - with
    --skip-blender (blender_proc is None) - if the marker does not exist at
    all, because then nothing would ever write it.
    """

    mp = _marker_path(sim_min)
    fp = _failed_marker_path(sim_min)
    # --skip-blender is set or minute already processed by Blender
    if mp.exists():
        return

    print("Waiting on Blender _DONE.marker for minute {} ({}) ...".format(sim_min, mp))
    while not mp.exists():
        # launch_blender.py marks a failed minute at once -> skip it now
        # instead of waiting until Blender has finished ALL later minutes.
        if fp.exists():
            raise RuntimeError("Blender failed for minute {}: {}".format(
                sim_min, fp.read_text(encoding="utf-8", errors="ignore").strip()))
        if blender_proc is None:
            raise RuntimeError(
                "no _DONE.marker for minute {} and Blender is not running "
                "(--skip-blender): run Blender for this minute first.".format(sim_min))
        ret = blender_proc.poll()
        if ret is not None:
            raise RuntimeError(
                "Blender quit (Exit {}) before the _DONE.marker for minute {} "
                "could be written.".format(ret, sim_min)
            )
        time.sleep(POLL_INTERVAL_SECONDS)
    print("-> _DONE.marker found. Minute {} can be processed further.".format(sim_min))


# ===========================================================================
# Execute PowerShell script from Python
# ===========================================================================
def run_powershell_raytracing(sim_min: int) -> None:
    """
    Calls wi_run_simulations.ps1 for one minute.
    """

    ps_script = SCRIPT_DIR / "wi_run_simulations.ps1"
    if not ps_script.is_file():
        raise FileNotFoundError("PowerShell-Script not found: " + str(ps_script))

    env = os.environ.copy()
    env["REMCOMINC_LICENSE_FILE"] = cfg.WI_LICENSE

    # Provide PowerShell with all variables
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", str(ps_script),
        "-Minute", str(sim_min),
        "-ProjectRoot", str(cfg.PROJECT_ROOT),
        "-StudyAreaName", cfg.WI_STUDY_AREA_NAME,
        "-FramesPerMinute", str(cfg.FRAMES_PER_MINUTE),
        "-FrameWidth", str(cfg.FRAME_NUMBER_WIDTH),
        "-WiBatch", str(cfg.WI_BATCH_EXE),
        "-LicenseServer", cfg.WI_LICENSE,
        "-MaxConcurrent", str(cfg.WI_PARALLEL_JOBS),
        "-RunSuffix", str(cfg.P2M_RUN_SUFFIX),
        "-FramePrefix", cfg.FRAME_NAME_PREFIX,
    ]

    print("Starting Ray-Tracing: " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env)
    if result.returncode == 2:
        print("WARNING: minute {}: some frames have no WI output "
              "(see _FAILED_minute_{}.txt)".format(sim_min, sim_min))
    elif result.returncode != 0:
        raise RuntimeError(
            "wi_run_simulations.ps1 for minute {} failed with exit code {}.".format(
                sim_min, result.returncode
            )
        )


# ===========================================================================
# Process one minute through the WI steps
# ===========================================================================
def process_minute_wi(sim_min: int, skip_postproc: bool) -> None:
    """
    Complete WI chain + post-processing for ONE minute, sequentially.

    Within a minute the order is mandatory (the voxel grids of step 2b are
    independent of WI and come first):
        voxelgrid -> bulk_import -> create_multisim -> raytracing
                  -> postproc(1) -> postproc(2) -> postproc(3)
    """

    _print_header("Minute {}: Process WI-steps".format(sim_min))
    t_start = time.time()

    # Late imports, so that an import error in a post-processing script does
    # not prevent the Blender start.
    import lidar_to_voxelgrid
    import wi_bulk_import
    import wi_create_multisim
    import prepare_wi_output
    import calculate_bpl_data_wi
    import beam_pair_link_evaluation

    # Step 2b is independent of WI - directly after Blender.
    _print_step("LiDAR -> 3D-Voxelgrid (Step 2b, ML-Input)")
    lidar_to_voxelgrid.process_minute(sim_min)
 
    # Stop the minute here if there is nothing to trace. Otherwise the
    # PowerShell runner would start (and retry) wibatch for every frame.
    _print_step("Bulk-Import (Step 2.5a)")
    if wi_bulk_import.process_minute(sim_min) == 0:
        raise RuntimeError("minute {}: no scene files / master not ready - "
                           "nothing to ray-trace (see bulk import output).".format(sim_min))

    _print_step("Create per-frame WI projects (Step 2.5b)")
    if not wi_create_multisim.process_minute(sim_min):
        raise RuntimeError("minute {}: no per-frame WI projects created "
                           "(see multisim output).".format(sim_min))
 
    _print_step("Ray-Tracing with wibatch (Step 2.5c, PowerShell)")
    run_powershell_raytracing(sim_min)

    if skip_postproc:
        print("\n-- Postprocessing skipped (--skip-postproc) --")
    else:
        _print_step("Postprocessing 1/3: .p2m -> .mat (Step 3a)")
        prepare_wi_output.process_minute(sim_min)

        _print_step("Postprocessing 2/3: apply antenna patterns (Step 3b)")
        calculate_bpl_data_wi.process_minute(sim_min)

        _print_step("Postprocessing 3/3: BPL tables (Step 3c)")
        beam_pair_link_evaluation.process_minute(sim_min)
 
    dt = time.time() - t_start
    print("\nMinute {} completed in {:.1f} s.".format(sim_min, dt))


# ===========================================================================
# Main program
# ===========================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-blender", action="store_true",
                        help="Don't start Blender - use existing _DONE.marker.")
    parser.add_argument("--skip-postproc", action="store_true",
                        help="Stop after Ray-Tracing (no prepare/calculate/eval).")
    parser.add_argument("--skip-blockage", action="store_true",
                        help="Don't execute Blockage-Detection.")
    parser.add_argument("--rescan", action="store_true",
                        help="Reuse existing Blender-Scenes and LiDAR "
                             "+ Re-calculate Wireless-InSite for new position "
                             "(rescan_positions in BlenderActions.PipelineConfig; "
                             "adapt the WI-Master '_master' to the new TX/RX "
                             "position first). Scene IS NOT rebuilt.")
    args = parser.parse_args()

    _print_header(
        "Pipeline-Run - Minutes {} to {} - Format {}".format(
            cfg.START_MINUTE, cfg.END_MINUTE, cfg.SCENE_FORMAT
        )
    )
    _check_prerequisites()

    # Re-scan mode
    # Important: a re-scan is NOT only LiDAR. For the new position, LiDAR AND
    # the complete Wireless InSite chain have to be recomputed (step3_bpl_matrix
    # is empty/outdated for the new position). Only the scene geometry (.dae)
    # is reused. The only difference to the normal run: Blender runs in re-scan
    # mode (the scene is not rebuilt, the LiDAR scans again). The WI,
    # post-processing and blockage stages then run as usual and write into
    # the EXISTING folders.
    #
    # REQUIREMENTS: the WI-Master '_master' was adapted to the new
    # TX/RX-Position.
    if args.rescan:
        _print_step("RE-SCAN active: scenes are reused; LiDAR + "
                    "Wireless-InSite are recalculated for the new position.")
        _print_step("REQUIREMENTS: WI-Master '_master' was adapted for the new "
                    "TX/RX-Position (if not, the old position is recalculated).")

    # 1) Start Blender in the background (Producer)
    blender_proc = None
    if not args.skip_blender:
        _print_step("Step 0: Clean up old _DONE/_FAILED.marker files")
        _clean_old_markers()
        _print_step("Step 1: Start Blender (Producer-Process){}".format(
            "  [RE-SCAN]" if args.rescan else ""))
        blender_proc = start_blender_background(rescan=args.rescan)
    else:
        _print_step("--skip-blender active: WI steps use existing _DONE.marker.")

    # 2) For every minute: wait and process WI-Steps (Consumer)
    failed_minutes = []
    try:
        for m in range(cfg.START_MINUTE, cfg.END_MINUTE + 1):
            try:
                wait_for_blender_marker(m, blender_proc)
                process_minute_wi(m, skip_postproc=args.skip_postproc)
            except Exception:
                print("\nERROR in Minute {}:".format(m))
                traceback.print_exc()
                failed_minutes.append(m)
                # Continue with next minute in case of an error.
                continue
    finally:
        # Let Blender finish if still running
        if blender_proc is not None:
            ret = blender_proc.poll()
            if ret is None:
                print("\nWaiting on Blender-Process ...")
                ret = blender_proc.wait()
            print("Blender finished with Exit-Code {}.".format(ret))

    # 3) Summarize Blockage-Detection for all minutes.
    #    Only works if the per-minute steps and postprocessing returned BPL
    #    tables (--skip-postproc prevents this).
    if args.skip_blockage:
        _print_step("--skip-blockage active: Blockage-Detection skipped.")
    elif args.skip_postproc:
        _print_step("--skip-postproc was active -> no BPL tables "
                    "-> Blockage-Detection skipped.")
    elif failed_minutes:
        _print_step("At least one minute failed "
                    "-> Blockage-Detection skipped (run it separately afterwards).")
    else:
        try:
            # Obstacle-free reference BPLs (one extra wibatch run; only
            # rebuilt if the master, the beam patterns or the config changed).
            if cfg.BLOCKAGE_REFERENCE == "obstacle_free":
                _print_step("Obstacle-free reference BPLs (reference_bpl.py)")
                import reference_bpl
                reference_bpl.build_reference()
            import blockage_detection
            blockage_detection.process_all_minutes(
                cfg.START_MINUTE, cfg.END_MINUTE)
        except Exception:
            print("\nERROR: Blockage-Detection returned Error:")
            traceback.print_exc()

    # 4) Summary
    _print_header("Pipeline finished")
    if failed_minutes:
        print("Failed Minutes: {}".format(failed_minutes))
        return 1
    print("All minutes completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
