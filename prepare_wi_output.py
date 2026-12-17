"""
prepare_wi_output.py  -  Stage 3a
----------------------------------

Reads the WI .p2m files (.doa/.dod) that wibatch writes during the multi-sim
run (wi_run_simulations.ps1) directly into
    <PROJECT_ROOT>\\04_wireless_insite_raw\\minute_<m>\\EXPERIMENT<m>_<NNNNN>\\
and writes one .mat file per frame with the cell array `data_matrix`:
    data_matrix{rx_index} = ndarray (N_paths x 7)
        [rx_location, path_rank, az_DoA, el_DoA, az_DoD, el_DoD, power_dBm]

Column order = PreparingWIoutput_for_postprocessing.m: arrival angles (.doa,
RX side) in columns 3/4, departure angles (.dod, TX side) in columns 5/6.

Paths, minute range and naming comes from project_config.py.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import project_config as cfg
from wi_utils import build_cell, save_mat


SAVING_RESULTS = True


def _skip_header(file_handle, n_lines: int = 5) -> None:
    """
    Skips the first n lines of meta data in a p2m file.
    """

    for _ in range(n_lines):
        file_handle.readline()


def parse_p2m_pair(doa_path: Path, dod_path: Path) -> list:
    """
    Parses a DoA/DoD pair and returns a list of path matrices (one per RX
    position), sorted by received power in descending order.
    """

    with open(doa_path, "r") as fid_doa, open(dod_path, "r") as fid_dod:
        _skip_header(fid_doa, 5)
        _skip_header(fid_dod, 5)

        num_rx_points = int(fid_doa.readline().strip())
        _ = int(fid_dod.readline().strip())

        rx_data: list = []
        for _ in range(num_rx_points):
            doa_line = fid_doa.readline()
            dod_line = fid_dod.readline()
            if not doa_line or not dod_line:
                break

            rx_location, num_paths = (int(x) for x in doa_line.split()[:2])
            _, _ = (int(x) for x in dod_line.split()[:2])

            if num_paths == 0:
                rx_data.append(np.empty((0, 7)))
                continue

            paths = np.zeros((num_paths, 6), dtype=float)
            for n in range(num_paths):
                doa_vals = np.fromstring(fid_doa.readline(), sep=" ")
                dod_vals = np.fromstring(fid_dod.readline(), sep=" ")
                paths[n, :] = [doa_vals[1], doa_vals[2],
                               dod_vals[1], dod_vals[2],
                               doa_vals[3], n + 1]

            # Descending by power. kind="stable" keeps paths with EQUAL power
            # in file order
            order = np.argsort(-paths[:, 4], kind="stable")
            ranked = paths[order, :]

            # Same column order as the MATLAB step-1 files (see docstring).
            out = np.column_stack(
                [
                    np.full(num_paths, rx_location, dtype=float),
                    np.arange(1, num_paths + 1, dtype=float),
                    ranked[:, 0],   # az_DoA  (RX side)
                    ranked[:, 1],   # el_DoA
                    ranked[:, 2],   # az_DoD  (TX side)
                    ranked[:, 3],   # el_DoD
                    ranked[:, 4],   # power_dBm
                ]
            )
            rx_data.append(out)

    return rx_data


def p2m_pair(file_path: Path, prefix: str):
    """
    (doa, dod) .p2m paths of one WI project folder for the configured run.
    The run number is zero-padded to 3 digits (r002, r010). Shared with
    reference_bpl.py.
    """

    run = "r{:03d}".format(cfg.P2M_RUN_SUFFIX)
    return (file_path / f"{prefix}.doa.t001_01.{run}.p2m",
            file_path / f"{prefix}.dod.t001_01.{run}.p2m")


def process_frame(sim_min: int, m: int) -> str:
    """
    Processes ONE global frame m: reads the DoA/DoD .p2m pair and writes the
    path_data .mat. Returns a short status ('OK'/'MISS').

    If the .p2m pair is missing (wibatch failed for this frame), an existing
    path_data .mat of an EARLIER run is deleted. Otherwise stages 3b/3c would
    process that old file again (e.g. the rays of the previous TX position
    after a re-scan) and the frame would get wrong labels without any warning.
    """

    source_folder = cfg.minute_dir(sim_min)
    saving_path = cfg.STEP1_DIR / cfg.minute_folder_name(sim_min)

    prefix = cfg.experiment_name(sim_min, m)
    file_path = source_folder / prefix

    filename_doa, filename_dod = p2m_pair(file_path, prefix)
    out_file = saving_path / f"path_data_frame_{m}_measSet_{cfg.MEAS_SET}.mat"

    if not filename_doa.is_file() or not filename_dod.is_file():
        if SAVING_RESULTS:
            out_file.unlink(missing_ok=True)     # no stale result of an earlier run
        return f"MISS {m}"

    rx_data = parse_p2m_pair(filename_doa, filename_dod)

    if SAVING_RESULTS:
        saving_path.mkdir(parents=True, exist_ok=True)   # safe in parallel (exist_ok)
        save_mat(out_file, {"data_matrix": build_cell(rx_data)})

    return f"OK {m}"


# Parallel driver
# Same pattern as in wi_create_multisim.py: one ProcessPoolExecutor over the
# frames of a minute. Every frame is independent and writes its own file, so
# there are no write conflicts.
_POOL_MINUTE = None


def _init_worker(minute: int) -> None:
    global _POOL_MINUTE
    _POOL_MINUTE = minute


def _frame_worker(m: int) -> str:
    return process_frame(_POOL_MINUTE, m)


def process_minute(sim_min: int, jobs: int = None) -> None:
    """
    Processes all frames of one minute - in parallel if jobs > 1.

    jobs=None uses cfg.WI_PARALLEL_JOBS; jobs=1 forces the (old) sequential
    path, which is useful for debugging.
    """

    if jobs is None:
        jobs = cfg.WI_PARALLEL_JOBS

    saving_path = cfg.STEP1_DIR / cfg.minute_folder_name(sim_min)
    if SAVING_RESULTS:
        saving_path.mkdir(parents=True, exist_ok=True)

    frame_offset = (sim_min - 1) * cfg.FRAMES_PER_MINUTE
    frames = list(range(1 + frame_offset, cfg.FRAMES_PER_MINUTE + frame_offset + 1))
    n = len(frames)
    print(f"STARTING PROCESSING MINUTE {sim_min}  ({n} Frames, jobs={jobs})")

    ok = miss = 0

    if jobs and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs,
                                 initializer=_init_worker,
                                 initargs=(sim_min,)) as ex:
            for counter, res in enumerate(ex.map(_frame_worker, frames), start=1):
                if res.startswith("OK"):
                    ok += 1
                else:
                    miss += 1
                print(f"\r {(counter / n) * 100:.1f}%", end="", flush=True)
            print()

    else:
        for m in frames:
            res = process_frame(sim_min, m)
            if res.startswith("OK"):
                ok += 1
                print(f" Frame {m} saved.")
            else:
                miss += 1
                print(f"WARNING: frame {m}: .p2m missing. Skipped.")

    print(f"FINISHING PROCESSING MINUTE {sim_min}  ({ok} ok, {miss} missing)")


def main() -> None:
    import sys
    jobs = None
    if "--jobs" in sys.argv:
        i = sys.argv.index("--jobs")
        jobs = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    start, end = cfg.parse_cli_minute_range(
        "Stage 3a: process the WI .p2m outputs into path_data_*.mat. "
        "(--jobs N for parallel processes, default cfg.WI_PARALLEL_JOBS)")
    for sim_min in range(start, end + 1):
        process_minute(sim_min, jobs=jobs)


if __name__ == "__main__":
    main()
