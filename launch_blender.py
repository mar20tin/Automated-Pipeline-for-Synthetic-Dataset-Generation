"""
launch_blender.py
-----------------

Starts Blender 2.79 with Blensor plugin and runs BlenderActions.py

Two operating modes
-------------------
* HEADLESS, --jobs N (default BLENDER_PARALLEL_JOBS): per minute N Blender
  workers are started IN PARALLEL. Each worker imports the environment once
  and processes a disjoint round-robin share of the frames of this minute
  (scene export + LiDAR scan). Only when ALL workers of a minute have
  finished, THIS script writes the '_DONE.marker'. This keeps the
  producer/consumer coupling with run_pipeline.py: the WI chain processes
  minute m while Blender already produces minute m+1.
  A minute counts as done only if all workers exit with 0 AND the minute
  actually produced files. Otherwise a '_FAILED.marker' is written:
  run_pipeline.py skips that minute immediately instead of waiting until the
  whole Blender run has ended.

* --gui: ONE Blender process with user interface processes the minute range
  set in project_config in one go (for debugging; --minute/-s/-e are
  ignored). In this case BlenderActions.py writes the markers itself.

Usage (in a NORMAL Python console, not in Blender):
    python launch_blender.py                 # headless, BLENDER_PARALLEL_JOBS workers/minute
    python launch_blender.py --jobs 4        # 4 workers/minute
    python launch_blender.py --jobs 1        # headless, 1 worker/minute
    python launch_blender.py --gui           # one process with GUI (debug)
    python launch_blender.py --minute 1      # only minute 1
    python launch_blender.py -s 1 -e 3       # minutes 1..3
    python launch_blender.py --rescan        # re-scan the existing scenes
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import project_config as cfg


# Default number of parallel Blender workers; overwritten by --jobs
DEFAULT_JOBS = cfg.BLENDER_PARALLEL_JOBS


def _build_cmd(blender, script, gui, worker=None, rescan=False):
    """
    Builds the Blender command line.
    """

    cmd = [str(blender)]
    # Check to run without GUI (faster)
    if not gui:
        cmd.append("--background")
    cmd += ["--python-exit-code", "1", "--python", str(script)]
    tail = []
    if worker is not None:
        minute, idx, n = worker
        tail += ["--minute", str(minute),
                 "--worker-index", str(idx),
                 "--num-workers", str(n)]
    if rescan:
        tail += ["--rescan"]
    if tail:
        # Blender passes everything after '--' unchanged on to the script.
        cmd += ["--"] + tail
    return cmd


def _write_minute_marker(minute):
    """
    Writes the minute _DONE.marker that run_pipeline.py polls (and removes a
    _FAILED.marker of an earlier run).
    """

    marker_dir = cfg.BLENDER_SCENES_DIR / cfg.minute_folder_name(minute)
    marker_dir.mkdir(parents=True, exist_ok=True)
    (marker_dir / "_FAILED.marker").unlink(missing_ok=True)   # from an earlier run
    marker = marker_dir / "_DONE.marker"
    marker.touch()
    print("--- Minute {} done. All worker processes ready. Marker: {}".format(
        minute, marker))


def _write_failed_marker(minute, reason):
    """
    Tells run_pipeline.py right away that this minute will never get a
    _DONE.marker and only a _FAILED.marker. The reason is stored in the file
    for the log.
    """

    marker_dir = cfg.BLENDER_SCENES_DIR / cfg.minute_folder_name(minute)
    marker_dir.mkdir(parents=True, exist_ok=True)
    (marker_dir / "_FAILED.marker").write_text(reason + "\n", encoding="utf-8")
    print("--- Minute {} FAILED: {}".format(minute, reason))


def _count_new_outputs(minute, since, rescan):
    """
    Number of files this minute's run actually wrote. Exit code 0 of all
    workers is not enough - a minute without CSV rows (END_MINUTE beyond the
    simulation, truncated CSV) also ends with 0, but produces nothing, and the
    WI chain would then run on an empty minute.
    """

    if rescan:
        # The re-scan writes into 03_lidar_scans (rescan_tag = "") or into
        # 03_lidar_scans_<tag>.
        scan_root = cfg.LIDAR_SCANS_DIR
        folders = [d / cfg.minute_folder_name(minute)
                   for d in scan_root.parent.glob(scan_root.name + "*") if d.is_dir()]
        pattern = "*.pcd"
    else:
        folders = [cfg.BLENDER_SCENES_DIR / cfg.minute_folder_name(minute)]
        pattern = cfg.frame_glob(minute, "." + cfg.SCENE_FORMAT.lower())
    # 1 s tolerance for the file system timestamp resolution
    return sum(1 for folder in folders if folder.is_dir()
               for f in folder.glob(pattern) if f.stat().st_mtime >= since - 1.0)


def _run_gui(blender, script, cwd, env, rescan=False):
    """
    A single Blender process with GUI over the project_config range.
    BlenderActions writes the markers itself in this mode.
    """

    cmd = _build_cmd(blender, script, gui=True, worker=None, rescan=rescan)
    print("GUI single run over project_config.START_MINUTE..END_MINUTE "
          "({}..{}). BlenderActions writes the markers itself.".format(
              cfg.START_MINUTE, cfg.END_MINUTE))
    return subprocess.run(cmd, cwd=cwd, env=env).returncode


def _run_dispatch(blender, script, cwd, env, start_min, end_min, jobs, rescan=False):
    """
    Per minute 'jobs' Blender workers in parallel; the marker is written only
    after all of them have finished.
    """

    failed = []
    for m in range(start_min, end_min + 1):
        print("\n" + "=" * 64)
        print(" Minute {}: starting {} Blender workers in parallel (headless){}".format(
            m, jobs, "  [RE-SCAN]" if rescan else ""))
        print("=" * 64)

        t_minute = time.time()
        procs = []
        for k in range(jobs):
            cmd = _build_cmd(blender, script, gui=False, worker=(m, k, jobs),
                             rescan=rescan)
            procs.append(subprocess.Popen(cmd, cwd=cwd, env=env))

        # Wait for all workers of this minute and collect the exit codes.
        rets = [p.wait() for p in procs]
        bad = [k for k, r in enumerate(rets) if r != 0]
        if bad:
            print("ERROR: worker(s) {} in minute {} exited with != 0 (codes {}). "
                  "No _DONE.marker for this minute -> WI skips it.".format(
                      bad, m, rets))
            _write_failed_marker(m, "worker {} exit codes {}".format(bad, rets))
            failed.append(m)
            continue

        n_out = _count_new_outputs(m, t_minute, rescan)
        if n_out == 0:
            _write_failed_marker(
                m, "all workers exited with 0, but no {} was written "
                   "(no CSV rows / no scenes for this minute?)".format(
                       "point cloud" if rescan else "scene file"))
            failed.append(m)
            continue
        print("Minute {}: {} {} written.".format(
            m, n_out, "PCDs" if rescan else "scene files"))

        _write_minute_marker(m)

    if failed:
        print("\nFailed minutes (Blender): {}".format(failed))
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Starts BlenSor and executes BlenderActions.py.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--gui", action="store_true",
                        help="Blender with GUI, one process (Debug). "
                             "Processes the project_config minute range "
                             "(--minute/-s/-e are ignored).")
    parser.add_argument("-j", "--jobs", type=int, default=DEFAULT_JOBS,
                        help="Parallel Blender-workers per minute "
                             "(Default {}). Headless mode only.".format(DEFAULT_JOBS))
    parser.add_argument("-m", "--minute", type=int, default=None,
                        help="Only one specified minute")
    parser.add_argument("-s", "--start-minute", type=int, default=None,
                        help="Start-minute (overwrites project_config.START_MINUTE).")
    parser.add_argument("-e", "--end-minute", type=int, default=None,
                        help="End-minute (overwrites project_config.END_MINUTE).")
    parser.add_argument("--script", type=Path,
                        default=Path(__file__).resolve().parent / "BlenderActions.py",
                        help="Python file that Blender executes "
                             "(Default: BlenderActions.py in the same folder).")
    parser.add_argument("--rescan", action="store_true",
                        help="Scan the existing scenes again from a new sensor "
                             "position (RescanPipeline in BlenderActions).")
    args = parser.parse_args()

    blender = Path(cfg.BLENSOR_EXE)
    if not blender.is_file():
        print("ERROR: BlenSor-Executable not found:\n  {}".format(blender))
        print("Please adjust BLENSOR_EXE in project_config.py.")
        return 2

    script = args.script.resolve()
    if not script.is_file():
        print("ERROR: Blender-Script not found:\n  {}".format(script))
        return 2

    # Resolve minute range
    if args.minute is not None:
        start_min = end_min = args.minute
    else:
        start_min = args.start_minute if args.start_minute is not None else cfg.START_MINUTE
        end_min   = args.end_minute   if args.end_minute   is not None else cfg.END_MINUTE

    jobs = max(1, args.jobs)

    # Save script directory in cwd and environment variable
    cwd = str(script.parent)
    env = os.environ.copy()
    env["PIPELINE_DIR"] = cwd

    print("=" * 64)
    print("BlenSor:        {}".format(blender))
    print("Script:         {}".format(script.name))
    print("Work directory: {}".format(cwd))
    if args.gui:
        print("Mode:           GUI, 1 process (Debug){}".format(
            " [RE-SCAN]" if args.rescan else ""))
    else:
        print("Minutes:        {} to {}".format(start_min, end_min))
        print("Mode:           headless, {} worker/minute{}".format(
            jobs, " [RE-SCAN]" if args.rescan else ""))
    print("=" * 64)

    if args.gui:
        rc = _run_gui(blender, script, cwd, env, rescan=args.rescan)
    else:
        rc = _run_dispatch(blender, script, cwd, env, start_min, end_min, jobs,
                           rescan=args.rescan)

    print("\nDone." if rc == 0 else "\nCompleted with errors (Exit {}).".format(rc))
    return rc


if __name__ == "__main__":
    sys.exit(main())
