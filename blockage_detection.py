"""
blockage_detection.py  -  Step 4 (generating blockage labels)
----------------------------------------------------------------

ORDER OF OPERATIONS (for each RX position):

   1) Load the BPL tables of stage 3 (STEP3_DIR) for ALL frames of all
      configured minutes - in chronological order.
   2) Determine the reference BPL per RX position (BLOCKAGE_REFERENCE):
      the BPL with the highest RSS of the obstacle-free reference
      (reference_bpl.py) or - as in the MATLAB template - of the first
      available frame.
   3) RSS history: for every frame and every RX position the RSS value of
      exactly this reference BPL is collected.
   4) Blockage label: True (blocked) if RSS == 0, RSS < RLF_threshold or
      RSS is NaN.
   5) One CSV (filename, blockage) per RX position in
      BLOCKAGE_LABELS_DIR/blockageLabelComplete_loc<N>_measSet<S>.csv.

Configuration in project_config.py (block 7c):
    BLOCKAGE_RLF_THRESHOLD_DBM      - default -82.6 dBm
    BLOCKAGE_LABELS_DIR             - output folder
    BLOCKAGE_N_BEST_BPL_TO_CHECK    - default 10 (top N as reference candidates)
    BLOCKAGE_N_BPL_TO_CONSIDER      - default 1 (the best one)
    BLOCKAGE_REFERENCE              - "obstacle_free" (default) or "first_frame"

IMPORTANT - call model:
   This stage needs ALL minutes together (RSS history over all frames; with
   "first_frame" also the reference of the first frame). Therefore there is
   no 'process_minute(m)' function - only 'process_all_minutes()', which the
   orchestrator calls once AT THE END.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import project_config as cfg
from wi_utils import load_mat, voxelgrid_names


# ===========================================================================
# Re-scan: tagged folder variants
# ===========================================================================
def _tagged(path: Path, tag: str) -> Path:
    """
    Appends '_<tag>' to the folder name - matching the re-scan scheme of
    BlenderActions (03_lidar_scans -> 03_lidar_scans_<tag>). Example:
    07_blockage_labels -> 07_blockage_labels_<tag>.
    """

    return path.parent / (path.name + "_" + tag)


# ===========================================================================
# Loading a .mat BPL table
# ===========================================================================
def load_bpl_table(mat_path: Path) -> list:
    """
    Loads 'bpl_table' from a stage 3 .mat file and returns a list with one
    entry per RX position (normally X_SIZE). Every entry is either:
       - a (rx_beams*4, tx_beams*4) matrix with RSS values in dBm, OR
       - None, if the cell in the MATLAB cell array was empty.
    """

    # Loaded via wi_utils.load_mat (squeeze_me=False).
    result = []
    for cell in load_mat(mat_path)["bpl_table"].ravel():
        arr = np.asarray(cell, dtype=float) if cell is not None else np.empty(0)
        # Empty MATLAB cell (no reception at this position) -> None
        result.append(arr if arr.size else None)
    return result


# ===========================================================================
# Extract best N BPLs from a BPL matrix
# ===========================================================================
def extract_best_bpls(bpl_matrix: np.ndarray, n_best: int) -> np.ndarray:
    """
    The n_best best BPLs (sorted by RSS) of an (n_rx*4, n_tx*4) BPL RSS matrix.

    Returns: (n_best, 3) array with the columns (rx_idx, tx_idx, rss_value) -
             rx_idx and tx_idx are 0-based (Python convention).
    """

    if bpl_matrix.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    flat = bpl_matrix.ravel()
    order = np.argsort(-flat)
    top = order[:n_best]
    rows, cols = np.unravel_index(top, bpl_matrix.shape)
    values = flat[top]
    return np.column_stack([rows, cols, values]).astype(np.float64)


# ===========================================================================
# Parallel-Workers for the RSS history
# ===========================================================================

_BD_REF = None      # reference_best (list per RX position)
_BD_XSIZE = 0
_BD_REFIDX = 0


def _init_bd_worker(reference_best, x_size, ref_idx) -> None:
    global _BD_REF, _BD_XSIZE, _BD_REFIDX
    _BD_REF = reference_best
    _BD_XSIZE = x_size
    _BD_REFIDX = ref_idx


def _rss_row_worker(item):
    """
    item = (frame_idx, mat_path_str) -> (frame_idx, rss_row[x_size]).
    """

    frame_idx, mat_path_str = item
    row = np.zeros(_BD_XSIZE, dtype=np.float64)
    tables = load_bpl_table(Path(mat_path_str))
    n_tables = len(tables)
    for rx_idx in range(min(_BD_XSIZE, n_tables)):
        ref = _BD_REF[rx_idx]
        if ref is None or ref.shape[0] <= _BD_REFIDX:
            continue
        target_rx = int(ref[_BD_REFIDX, 0])
        target_tx = int(ref[_BD_REFIDX, 1])
        mat = tables[rx_idx]
        if mat is not None:
            row[rx_idx] = mat[target_rx, target_tx]
    return frame_idx, row


# ===========================================================================
# Main process
# ===========================================================================
def process_all_minutes(start_minute: int = None, end_minute: int = None,
                        jobs: int = None, rescan: bool = False,
                        rescan_tag: str = None) -> None:
    """
    Turns a minute range into blockage labels.
    Without arguments: uses project_config.START_MINUTE..END_MINUTE.
    jobs=None uses cfg.WI_PARALLEL_JOBS for reading the BPL tables in
    parallel; jobs=1 reads sequentially.

    rescan=True enables the re-scan mode. By default (no tag) the EXISTING
    folders are still used. Only if a tag is set - rescan_tag or
    project_config.RESCAN_TAG - the tagged variants are used
    (<STEP3>_<tag>, <06_lidar_voxelgrid>_<tag>, <07_blockage_labels>_<tag>).
    """

    t_start = time.time()
    if start_minute is None: start_minute = cfg.START_MINUTE
    if end_minute   is None: end_minute   = cfg.END_MINUTE
    if jobs is None: jobs = cfg.WI_PARALLEL_JOBS

    rlf_threshold  = cfg.BLOCKAGE_RLF_THRESHOLD_DBM
    n_best_check   = cfg.BLOCKAGE_N_BEST_BPL_TO_CHECK
    n_bpl_consider = cfg.BLOCKAGE_N_BPL_TO_CONSIDER

    # Tagging is OPT-IN: tagged folders are only used if a tag is set
    # explicitly - via --rescan-tag <tag> OR project_config.RESCAN_TAG.
    # Without a tag --rescan also writes into the EXISTING default folders
    tag = rescan_tag if rescan_tag is not None else cfg.RESCAN_TAG
    use_tag = bool(tag)
    step3_dir     = _tagged(cfg.STEP3_DIR,           tag) if use_tag else cfg.STEP3_DIR
    voxelgrid_dir = _tagged(cfg.LIDAR_VOXELGRID_DIR, tag) if use_tag else cfg.LIDAR_VOXELGRID_DIR
    output_dir    = _tagged(cfg.BLOCKAGE_LABELS_DIR, tag) if use_tag else cfg.BLOCKAGE_LABELS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if rescan and use_tag:
        _mode = "  [RE-SCAN tag='{}']".format(tag)
    elif rescan:
        _mode = "  [RE-SCAN -> default folders]"
    else:
        _mode = ""

    print("\n=== Blockage Detection (Step 4){} ===".format(_mode))
    print(" Minutes:       {} to {}".format(start_minute, end_minute))
    print(" RLF-Threshold: {} dBm".format(rlf_threshold))
    
    if use_tag:
        print(" BPL-tables:    {}".format(step3_dir))
        print(" Voxelgrids:    {}".format(voxelgrid_dir))
    
    print(" Output:        {}".format(output_dir))

    # 1) Collect all (minute, frame, mat_path) in chronological order
    frame_list = []
    missing = 0
    
    for sim_min in range(start_minute, end_minute + 1):
        start_f, end_f = cfg.frame_range_for_minute(sim_min)
    
        for frame in range(start_f, end_f + 1):
            mat_name = "bpl_table_frame{}_measSet{}.mat".format(frame, cfg.MEAS_SET)
            mat_path = step3_dir / cfg.minute_folder_name(sim_min) / mat_name
    
            if mat_path.is_file():
                frame_list.append((sim_min, frame, mat_path))
            else:
                missing += 1

    if not frame_list:
        print("ERROR: No BPL-.mat-files found. Run step 3 first.")
        return

    n_frames = len(frame_list)
    print(" BPL-tables:  {} found ({} missing)".format(n_frames, missing))

    # 2) Reference BPL per RX position (project_config.BLOCKAGE_REFERENCE)
    #    "obstacle_free": strongest BPL of the obstacle-free ray tracing
    #                     (reference_bpl.py). Independent of START_MINUTE and
    #                     of any obstacle that happens to be present in one
    #                     frame.
    #    "first_frame":   strongest BPL of the first available frame
    ref_mode = cfg.BLOCKAGE_REFERENCE
    if ref_mode == "obstacle_free":
        from reference_bpl import reference_bpl_path
        ref_path = reference_bpl_path()
        if not ref_path.is_file():
            print("ERROR: obstacle-free reference missing: {}".format(ref_path))
            print("       Run 'python reference_bpl.py' (run_pipeline.py does this")
            print("       automatically) or set BLOCKAGE_REFERENCE = 'first_frame'.")
            return
        print(" Reference:     obstacle-free ray tracing ({})".format(ref_path.name))
    elif ref_mode == "first_frame":
        first_min, first_frame, ref_path = frame_list[0]
        print(" Reference-Frame:{} (Minute {}, Frame {})".format(
            ref_path.name, first_min, first_frame))
    else:
        raise ValueError("BLOCKAGE_REFERENCE must be 'obstacle_free' or "
                         "'first_frame', not {!r}".format(ref_mode))

    ref_tables = load_bpl_table(ref_path)
    x_size = len(ref_tables)
    print(" RX-positions:  {}".format(x_size))

    reference_best = []
    for rx_idx, mat in enumerate(ref_tables):
        if mat is None:
            reference_best.append(None)
        else:
            reference_best.append(extract_best_bpls(mat, n_best_check))

    n_with_ref = sum(1 for r in reference_best if r is not None)
    print(" With reference: {}/{} RX-positions".format(n_with_ref, x_size))

    # 3) Collect the RSS history over all frames (in parallel if jobs > 1)
    print(" Collecting RSS history ... (jobs={})".format(jobs))
    rss_history = np.zeros((n_frames, x_size), dtype=np.float64)
    ref_idx = n_bpl_consider - 1

    if jobs and jobs > 1:
        items = [(fi, str(mp)) for fi, (_sm, _fr, mp) in enumerate(frame_list)]
        done = 0
        with ProcessPoolExecutor(max_workers=jobs,
                                 initializer=_init_bd_worker,
                                 initargs=(reference_best, x_size, ref_idx)) as ex:
            for frame_idx, row in ex.map(_rss_row_worker, items):
                rss_history[frame_idx, :] = row
                done += 1
                print(f"\r {(done / n_frames) * 100:.1f}%", end="", flush=True)
            print()
    else:
        # Sequential path: same worker function as the parallel path (the
        # former copy of its body is gone), so both always give identical rows.
        _init_bd_worker(reference_best, x_size, ref_idx)
        for frame_idx, (sim_min, frame, mat_path) in enumerate(frame_list):
            _, rss_history[frame_idx, :] = _rss_row_worker((frame_idx, str(mat_path)))
            if frame_idx == 0 or (frame_idx + 1) % 200 == 0 or frame_idx == n_frames - 1:
                print("    [{:>5}/{}] {}".format(frame_idx + 1, n_frames, mat_path.name))

    # 4) Calculate blockage-labels
    #    From MATLAB-reference:
    #     - blocked = (RSS == 0) OR (RSS < RLF_Threshold) OR (RSS is NaN)
    blockage = (rss_history == 0.0) | (rss_history < rlf_threshold) | np.isnan(rss_history)

    _pct_zero  = 100.0 * np.mean(rss_history == 0.0)
    _pct_m174  = 100.0 * np.mean(rss_history == -174.0)
    _pct_valid = 100.0 * np.mean((rss_history > rlf_threshold) & (rss_history != 0.0))
    _pct_block = 100.0 * np.mean(blockage)
    print("rss_history-distribution across {} frames x {} RX-positions:".format(
        n_frames, x_size))
    print(f" = 0.0 (no BPL cell): {_pct_zero:5.1f} %")
    print(f" = -174 dBm (Noise Floor): {_pct_m174:5.1f} %")
    print(f" > {rlf_threshold} dBm (not blocked): {_pct_valid:5.1f} %")
    print(f" Overall blockage-rate:  {_pct_block:5.1f} %")
    if _pct_block > 99.0:
        print(" WARNING: almost all frames marked blocked - check stage 3b/3c.")
    if _pct_valid < 0.5:
        print(" WARNING: poor performance > RLF-threshold - check TX_TILT_DEG or reference-frame.")

    # 5) Write one CSV per RX position
    print("Writing CSVs ...")

    filenames = voxelgrid_names([(sm, fr) for sm, fr, _ in frame_list],
                                voxelgrid_dir)

    # Sanity check: does at least one RX position have a usable reference
    # (best reference BPL above the RLF threshold)? Otherwise all labels are 1.
    _n_ref_ok = sum(1 for r in reference_best
                    if r is not None and r.size > 0
                    and float(r[0, 2]) > rlf_threshold)
    if _n_ref_ok == 0:
        print("WARNING: NO RX-Position in the reference shows a RSS "
              "above the RLF-threshold.")
        print(" - All blockage-labels will have value 1 (blocked).")
        print(" - Possible reasons:")
        print("    - Reference-frame itself is completely blocked")
        print("      -> change reference or environment")
    else:
        print(f"Reference: {_n_ref_ok}/{x_size} RX-positions with RSS > "
              f"{rlf_threshold} dBm.")

    for rx_idx in range(x_size):
        loc_label = rx_idx + 1   # 1-based in the file name (as in MATLAB)
        out_csv = output_dir / "blockageLabelComplete_loc{}_measSet{}.csv".format(
            loc_label, cfg.MEAS_SET)

        n_blocked = int(blockage[:, rx_idx].sum())
        with open(out_csv, "w", encoding="utf-8") as fh:
            fh.write("filename,blockage\n")
            for fname, blocked in zip(filenames, blockage[:, rx_idx]):
                fh.write("{},{}\n".format(fname, int(bool(blocked))))

        if rx_idx < 3 or rx_idx == x_size - 1 or (rx_idx + 1) % 10 == 0:
            print("    loc{:>2}: {:>5}/{} blocked -> {}".format(
                loc_label, n_blocked, n_frames, out_csv.name))

    dt = time.time() - t_start
    print("=== Blockage Detection done: {} CSVs in {} ({:.1f}s) ===".format(
        x_size, output_dir, dt))


def main() -> None:
    import sys
    jobs = None
    if "--jobs" in sys.argv:
        i = sys.argv.index("--jobs")
        jobs = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]

    # Re-scan mode: tagged folders (new gNB/LiDAR position).
    rescan = False
    rescan_tag = None
    if "--rescan-tag" in sys.argv:
        i = sys.argv.index("--rescan-tag")
        rescan_tag = sys.argv[i + 1]
        rescan = True
        del sys.argv[i:i + 2]
    if "--rescan" in sys.argv:
        sys.argv.remove("--rescan")
        rescan = True

    start, end = cfg.parse_cli_minute_range(
        "Stage 4: create blockage labels from the BPL tables. "
        "(--jobs N for parallel reading, default cfg.WI_PARALLEL_JOBS; "
        "--rescan [--rescan-tag <tag>] for the re-scan folders)")
    process_all_minutes(start, end, jobs=jobs, rescan=rescan, rescan_tag=rescan_tag)


if __name__ == "__main__":
    main()