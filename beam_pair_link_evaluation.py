"""
beam_pair_link_evaluation.py  -  Step 3c
------------------------------------------

Python-equivalent for `beam_pair_link_evaluation.m`.

Reads the `meas_tuple` files generated in Step 3b (one per RX position
and frame), aggregates them per frame into a Beam-Pair-Link (BPL) table,
and saves it as `bpl_table` in a .mat file.

'bpl_table' is a cell array (N_RX x 1); each entry is a
(4*RX_NO_OF_BEAMS) x (4*TX_NO_OF_BEAMS) matrix of RSS values for the RX
turntable layer project_config.BPL_RX_TILT_DEG (default 0).

Export (one folder per minute):
    <STEP3_DIR>/minute_<m>/bpl_table_frame<global>_measSet<MEAS_SET>.mat

Paths and minute range are used from project_config.py.
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

from pathlib import Path

import numpy as np

import project_config as cfg
from wi_utils import build_cell, load_mat, save_mat


# Beam phi grid derived from the antenna parameters of the config
RX_PHI = np.arange(-180.0, 180.0, cfg.RX_STEP_SIZE)
TX_PHI = np.arange(-180.0, 180.0, cfg.TX_STEP_SIZE)

# Show the visualization at the end of the run? (needs --jobs 1)
SHOW_PLOTS = False

RE_POS_FILE = re.compile(r"pos_(\d+)\.mat")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _unwrap_struct(obj):
    """
    When loaded with scipy.io, `meas_tuple` comes back either as a dict, as a
    mat_struct or as a 1x1 ndarray wrapper around a mat_struct. This function
    unifies the access to a dict.
    """

    # 1) Unpack the wrapper array: scipy.io.loadmat with struct_as_record=False
    while isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
        obj = obj.item()
    # 2) Real struct form: a dict stays a dict
    if isinstance(obj, dict):
        return obj
    # 3) mat_struct with _fieldnames -> convert into a dict
    if hasattr(obj, "_fieldnames"):
        return {f: getattr(obj, f) for f in obj._fieldnames}
    # 4) Empty array: no reception -> empty dict, build_rss_table returns None
    if isinstance(obj, np.ndarray) and obj.size == 0:
        return {}
    raise TypeError(f"Unknown struct type: {type(obj)}")


def _as_1d(x) -> np.ndarray:
    """
    Forces a 1D shape, so masking as bool works.
    """

    return np.asarray(x).ravel()


def build_rss_table(meas_tuple: dict) -> Optional[np.ndarray]:
    """
    Creates the RSS table of one position from a `meas_tuple`
    (shape: 4*RX_NO_OF_BEAMS x 4*TX_NO_OF_BEAMS).

    Initialized with -174 dBm (noise floor). Per TX beam phi the RX turntable
    layer BPL_RX_TILT_DEG is extracted and stored as a column.
    Returns None if the `meas_tuple` contains no RSS.
    """

    rss_arr = _as_1d(meas_tuple.get("rss", np.array([])))
    if rss_arr.size == 0:
        return None

    # Wrap phi_tx into the range of TX_PHI ([-180, 180)), so that patterns
    # stored as 0..360 deg still match the grid.
    tx_phi_arr = (_as_1d(meas_tuple["phi_tx"]).astype(float) + 180.0) % 360.0 - 180.0
    rx_theta_arr = _as_1d(meas_tuple["theta_rx"]).astype(float)

    rss_table = np.full(
        (cfg.RX_NO_OF_BEAMS * 4, cfg.TX_NO_OF_BEAMS * 4), -174.0, dtype=float
    )

    # Computed ONCE per position (not inside the beam loop):
    #   theta0[i]       -> entry i belongs to the elevation layer 0
    #   tx_match[i, k]  -> entry i belongs to TX beam direction TX_PHI[k]
    # Tolerance instead of '==' so that rounding noise in tx_phis
    # (measrun.mat) cannot silently produce an all -174 table.
    theta0 = np.isclose(rx_theta_arr, cfg.BPL_RX_TILT_DEG)
    tx_match = np.isclose(tx_phi_arr[:, None], TX_PHI[None, :], atol=1e-6)
    if not tx_match.any():
        print(" WARNING: no phi_tx value matches the TX_PHI grid - check "
              "tx_phis in measrun.mat")

    for tx_beam_idx in range(TX_PHI.size):
        # Intersection: RX layer BPL_RX_TILT_DEG AND current TX beam phi
        rss_subset = rss_arr[theta0 & tx_match[:, tx_beam_idx]]

        # Take the first RX_PHI.size (= 4*RX_NO_OF_BEAMS) values
        n_take = min(RX_PHI.size, rss_subset.size)
        if n_take > 0:
            rss_table[:n_take, tx_beam_idx] = rss_subset[:n_take]

    return rss_table


# ---------------------------------------------------------------------------
# Main process
# ---------------------------------------------------------------------------
def process_frame(frame_idx: int, minute: int,
                  verbose: bool = True) -> Optional[np.ndarray]:
    """
    Processes one frame and returns the resulting cell array.

    verbose=False suppresses the per-frame output (parallel mode).
    """

    load_folder = (
        cfg.STEP2_DIR / cfg.minute_folder_name(minute)
        / f"Frame_{frame_idx}_measSet_{cfg.MEAS_SET}"
    )
    bpl_table = build_bpl_cell(load_folder, verbose)
    if bpl_table is None:
        return None

    # Output file name: bpl_table_frame<global>_measSet<MEAS_SET>.mat
    save_folder = cfg.STEP3_DIR / cfg.minute_folder_name(minute)
    save_folder.mkdir(parents=True, exist_ok=True)
    out_file = save_folder / f"bpl_table_frame{frame_idx}_measSet{cfg.MEAS_SET}.mat"
    save_mat(out_file, {"bpl_table": bpl_table})
    if verbose:
        print(f"Saved frame {frame_idx} -> {out_file.name}")

    return bpl_table


def build_bpl_cell(load_folder: Path, verbose: bool = True) -> Optional[np.ndarray]:
    """
    Path-independent core of stage 3c: all pos_<x>.mat in load_folder -> one
    (n_x, 1) cell array of BPL tables. Used for the frames (process_frame) and
    for the obstacle-free reference (reference_bpl.py). None if the folder
    holds no pos_<x>.mat.
    """

    bpl_items: list = []

    # Derive the actual number of RX positions from the existing pos_*.mat -
    # same as stage 3b. If the WI setup has e.g. only 16 receivers, stage 3b
    # writes only pos_1..pos_16.mat, and the bpl_table gets 16 entries instead
    # of X_SIZE entries with empty gaps. (Setting X_SIZE=16 in project_config.py
    # is the designed way - this was just a safety check before)
    pos_ids = []
    for p in load_folder.glob("pos_*.mat"):
        m = RE_POS_FILE.fullmatch(p.name)
        if m:
            pos_ids.append(int(m.group(1)))
    if not pos_ids:
        if verbose:
            print(f"WARNING: no pos_*.mat in {load_folder}.")
        return None
    n_x = max(pos_ids)
    if n_x != cfg.X_SIZE and verbose:
        print(f"NOTE: {n_x} pos_*.mat found (project_config "
              f"says X_SIZE={cfg.X_SIZE}). Using {n_x}.")

    for x_pos in range(1, n_x + 1):
        in_file = load_folder / f"pos_{x_pos}.mat"
        if not in_file.is_file():
            bpl_items.append(None)
            continue

        raw = load_mat(in_file)
        meas_tuple = _unwrap_struct(raw["meas_tuple"])
        bpl_items.append(build_rss_table(meas_tuple))

    return build_cell(bpl_items)


# ---------------------------------------------------------------------------
# Visualization (corresponds to the last block in the .m file)
# ---------------------------------------------------------------------------
def _checks_av_pos(table: np.ndarray, row_idx: int, col_idx: int) -> bool:
    """
    Checks whether a cell entry contains valid (non-NaN) data.
    """

    if not (0 <= row_idx < table.shape[0]) or not (0 <= col_idx < table.shape[1]):
        return False
    elem = table[row_idx, col_idx]
    if elem is None:
        return False
    arr = np.asarray(elem)
    if arr.size == 0:
        return False
    if np.all(np.isnan(arr)):
        return False
    return True


def plot_best_beams(bpl_table: np.ndarray) -> None:
    """
    Plots the best RX and TX beam IDs per position.
    """

    import matplotlib.pyplot as plt  # imported only when needed

    rxid_map = np.zeros(bpl_table.shape, dtype=int)
    txid_map = np.zeros(bpl_table.shape, dtype=int)

    for i in range(bpl_table.shape[0]):
        for j in range(bpl_table.shape[1]):
            if _checks_av_pos(bpl_table, i, j):
                temp = np.asarray(bpl_table[i, j])
                pos_row, pos_col = np.unravel_index(np.argmax(temp), temp.shape)
                # MATLAB is 1-based -> +1 for a consistent display
                rxid_map[i, j] = pos_row + 1
                txid_map[i, j] = pos_col + 1

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axes[0].imshow(np.rot90(rxid_map), cmap="turbo", aspect="auto")
    axes[0].set_title("Best RX beam ID")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(np.rot90(txid_map), cmap="turbo", aspect="auto")
    axes[1].set_title("Best TX beam ID")
    plt.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
# Parallel driver
# Per frame pos_*.mat files are read and one bpl_table is
# written.
_POOL_MINUTE = None


def _init_worker(minute: int) -> None:
    global _POOL_MINUTE
    _POOL_MINUTE = minute


def _frame_worker(w: int) -> str:
    # One call per frame
    got = process_frame(w, _POOL_MINUTE, verbose=False)
    return "OK" if got is not None else "MISS"


def process_minute(sim_min: int, jobs: int = None) -> Optional[np.ndarray]:
    """
    Processes all frames of one minute. Used by the orchestrator.

    jobs=None uses cfg.WI_PARALLEL_JOBS; jobs=1 runs sequentially and returns
    the last bpl_table - needed for SHOW_PLOTS.
    """

    if jobs is None:
        jobs = getattr(cfg, "WI_PARALLEL_JOBS", 1)

    frame_offset = (sim_min - 1) * cfg.FRAMES_PER_MINUTE
    frames = list(range(1 + frame_offset, cfg.FRAMES_PER_MINUTE + frame_offset + 1))
    n = len(frames)
    print(f"MINUTE {sim_min}: {n} Frames, jobs={jobs}")

    last_table: Optional[np.ndarray] = None
    if jobs and jobs > 1:
        ok = miss = 0
        with ProcessPoolExecutor(max_workers=jobs,
                                 initializer=_init_worker,
                                 initargs=(sim_min,)) as ex:
            for res in ex.map(_frame_worker, frames):
                if res == "OK":
                    ok += 1
                else:
                    miss += 1
                if (ok + miss) % 100 == 0 or (ok + miss) == n:
                    print(f" ... {ok + miss}/{n}  ({ok} ok, {miss} without pos files)")
    else:
        for w in frames:
            last_table = process_frame(w, sim_min)

    print(f"MINUTE {sim_min} PROCESSED COMPLETELY.")
    return last_table


def main() -> None:
    import sys
    jobs = None
    if "--jobs" in sys.argv:
        i = sys.argv.index("--jobs")
        jobs = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    start, end = cfg.parse_cli_minute_range(
        "Stage 3c: create one bpl_table .mat per frame. "
        "(--jobs N for parallel processes; SHOW_PLOTS needs --jobs 1)")
    last_table: Optional[np.ndarray] = None
    for minute in range(start, end + 1):
        last_table = process_minute(minute, jobs=jobs)

    if SHOW_PLOTS and last_table is not None:
        plot_best_beams(last_table)


if __name__ == "__main__":
    main()
