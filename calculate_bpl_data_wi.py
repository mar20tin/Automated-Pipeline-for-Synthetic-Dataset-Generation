"""
calculate_bpl_data_wi.py  -  Stage 3b
--------------------------------------

Applies the stored antenna beam patterns (TX 8x8 / RX 4x4) to the path data
created in stage 3a. Per frame and RX position this gives one `meas_tuple`
with all beam pair combinations including RSS and validity.

Output (one folder per minute):
    <STEP2_DIR>/minute_<m>/Frame_<global>_measSet_<MEAS_SET>/pos_<x>.mat

Paths, parameters and minute range come from project_config.py.

Diagnostics:
    python calculate_bpl_data_wi.py --diagnose                    # beam pattern structure
    python calculate_bpl_data_wi.py --diagnose-frames --minute M  # TX/RX elevations of stage 3a
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

import project_config as cfg
from wi_utils import (_unwrap_pattern, linear_beam_pattern_interpolation_1d,
                      linear_beam_pattern_interpolation_3d, load_mat, save_mat)


# Values below this level are set to -174 dBm ("no signal").
# Set in project_config.RSS_CLAMP_DBM (original value -78).
RSS_CLAMP_DBM = cfg.RSS_CLAMP_DBM


# ---------------------------------------------------------------------------
# Load the antenna patterns
# ---------------------------------------------------------------------------
def _resolve_pattern(d: dict, key: str) -> Any:
    """
    Helper: get `key` from a loaded .mat dict.
    """

    if key not in d:
        raise KeyError(f"Expected field '{key}' is missing in the measrun.mat file. "
                       f"Available fields: {list(d)}")
    return d[key]


def _squeeze_leading_singleton(arr) -> np.ndarray:
    """
    Removes leading/trailing singleton axes from an array loaded from MATLAB,
    so that the beam axis is always the first one.

    The MATLAB convention in the BPL code is asymmetric:
        A_tx has the shape (n_tx, ...)  - rows = beams
        A_rx has the shape (1, n_rx)    - columns = beams (row vector)
    scipy.io.loadmat keeps these shapes 1:1. So that the Python code can
    handle both cases the same way, the singleton axes are dropped here:
        (1, N)    -> (N,)
        (N, 1)    -> (N,)
        (1, N, M) -> (N, M)
        (N, M)    -> (N, M)  unchanged
    """

    arr = np.asarray(arr)
    # Drop leading singletons: (1, N, ...) -> (N, ...)
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    # Drop a column singleton: (N, 1) -> (N,)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr


def load_beam_patterns(verbose: bool = False) -> dict:
    """
    Loads the RX and TX beam patterns from the `measrun.mat` files.
    Expected in every file: A as well as <side>_phis, <side>_tt_angs, <side>_ids.

    verbose=True prints the raw structure of A_rx and A_tx, so the structure
    of the beam patterns can be checked without MATLAB.
    """

    rx = load_mat(cfg.RX_BEAM_FILE)
    tx = load_mat(cfg.TX_BEAM_FILE)

    A_rx_raw = _resolve_pattern(rx, "A")
    A_tx_raw = _resolve_pattern(tx, "A")

    if verbose:
        _describe_pattern("A_rx", A_rx_raw)
        _describe_pattern("A_tx", A_tx_raw)

    A_rx = _squeeze_leading_singleton(A_rx_raw)
    A_tx = _squeeze_leading_singleton(A_tx_raw)

    return {
        "A_rx": A_rx,
        "A_tx": A_tx,
        # Same patterns as plain float arrays, built ONCE here instead of being
        # unwrapped again in every get_beam_pair_RSS call:
        #   A_tx_f: (n_tx, 361)       one azimuth cut per TX beam
        #   A_rx_f: (n_rx, 181, 361)  elevation x azimuth per RX beam
        "A_tx_f": np.stack([_unwrap_pattern(a).ravel() for a in A_tx]),
        "A_rx_f": np.stack([_unwrap_pattern(a) for a in A_rx]),
        "rx_phis": np.asarray(_resolve_pattern(rx, "rx_phis")).ravel(),
        "rx_tt_angs": np.asarray(_resolve_pattern(rx, "rx_tt_angs")).ravel(),
        "rx_ids": np.asarray(_resolve_pattern(rx, "rx_ids")).ravel(),
        "tx_phis": np.asarray(_resolve_pattern(tx, "tx_phis")).ravel(),
        "tx_tt_angs": np.asarray(_resolve_pattern(tx, "tx_tt_angs")).ravel(),
        "tx_ids": np.asarray(_resolve_pattern(tx, "tx_ids")).ravel(),
        "rx_beam": "pencil",
        "tx_beam": "pencil",
    }


def _describe_pattern(name: str, arr) -> None:
    """
    Diagnostics: print what A_rx / A_tx actually contain.
    """

    a = np.asarray(arr)
    print(f"--- {name} ---")
    print(f" shape={a.shape}  dtype={a.dtype}  ndim={a.ndim}")
    if a.dtype == object and a.size > 0:
        # Struct array: describe the first element
        flat0 = a.flat[0]
        print(f" Element[0] type: {type(flat0).__name__}")
        if hasattr(flat0, "_fieldnames"):
            print(f" Element[0] MATLAB fields: {flat0._fieldnames}")
            for f in flat0._fieldnames[:8]:
                v = np.asarray(getattr(flat0, f))
                print(f"    .{f:<15s} shape={v.shape}  dtype={v.dtype}")
        elif isinstance(flat0, dict):
            print(f"  Element[0] dict-keys: {list(flat0)}")
        else:
            print(f"  Element[0] repr: {repr(flat0)[:120]}")
    else:
        print(f"  min={a.min()!r}  max={a.max()!r}  first 3 flat: {a.flat[:3]!r}")
    print("------------")


# ---------------------------------------------------------------------------
# Processing per RX position
# ---------------------------------------------------------------------------
def _empty_meas_tuple() -> dict:
    """
    Empty struct equivalent for positions without a received signal.
    """

    return {
        "rss": np.array([]),
        "rx_sensitivity": np.array([]),
        "p_tx": np.array([]),
        "phi_rx": np.array([]),
        "rx_tt_ang": np.array([]),
        "rx_beam_id": np.array([]),
        "rx_beam_type": np.array([], dtype=object),
        "theta_rx": np.array([]),
        "phi_tx": np.array([]),
        "tx_tt_ang": np.array([]),
        "tx_beam_id": np.array([]),
        "tx_beam_type": np.array([], dtype=object),
        "theta_tx": np.array([]),
        "is_valid": 0,
    }


def emulate_phased_array(relevant_ray: np.ndarray, patterns: dict) -> dict:
    """
    Computes the RSS for all (TX beam, RX beam, RX tilt) combinations of a
    single RX position.

    `relevant_ray` columns (MATLAB step-1 layout, see prepare_wi_output.py):
        [rx_loc, rank, az_DoA, el_DoA, az_DoD, el_DoD, power_dBm]

    Vectorised version of a former triple loop that called
    wi_utils.get_beam_pair_RSS() n_tx * n_rx * n_theta times (e.g. 64*16*3 = 3072
    calls per RX position).
    """

    # Received power per ray (dBm -> mW)
    power_mw = 10.0 ** ((relevant_ray[:, 6] + cfg.ANTENNA_GAINS) / 10.0)

    # Angle corrections:
    # - WI delivers the azimuth in [0, 360); the shift by -181 matches the
    #   internal convention of the pattern data.
    # - The elevation is mirrored: el_internal = 90 - el_WI (WI zenith angle).
    rx_az = relevant_ray[:, 2] - 181.0   # az_DoA -> rx_az
    rx_el = -relevant_ray[:, 3] + 90.0   # el_DoA -> rx_el
    tx_az = relevant_ray[:, 4] - 181.0   # az_DoD -> tx_az
    tx_el = -relevant_ray[:, 5] + 90.0   # el_DoD -> tx_el

    # Elevation windows from project_config
    tx_tilt      = cfg.TX_TILT_DEG
    tx_lo, tx_hi = cfg.tx_elevation_window()
    rx_halfwidth = cfg.RX_TILT_HALFWIDTH_DEG
    thetas = np.asarray(cfg.RX_TILTS_DEG, dtype=float)        # (n_t,)

    A_tx = patterns["A_tx_f"]                                 # (n_tx, 361)
    A_rx = patterns["A_rx_f"]                                 # (n_rx, 181, 361)
    n_tx, n_rx, n_t = A_tx.shape[0], A_rx.shape[0], thetas.size

    # 1) Ray masks (get_beam_pair_RSS: cut data to TX/RX elevation angle)
    #    m_tx[i]    : ray i inside the TX window [tilt - hw, tilt + hw]
    #    mask[t, i] : ray i inside the TX window AND the RX window of theta t
    m_tx = (tx_el >= tx_lo) & (tx_el <= tx_hi)
    mask = (m_tx[None, :]
            & (rx_el[None, :] >= thetas[:, None] - rx_halfwidth)
            & (rx_el[None, :] <= thetas[:, None] + rx_halfwidth))   # (n_t, n_rays)

    # 2) Antenna gains per ray
    g_tx = np.stack([linear_beam_pattern_interpolation_1d(A_tx[m], tx_az)
                     for m in range(n_tx)])                          # (n_tx, n_rays)
    g_rx = np.stack([[linear_beam_pattern_interpolation_3d(A_rx[n], rx_az, rx_el, t)
                      for t in thetas] for n in range(n_rx)])        # (n_rx, n_t, n_rays)
    
    # Rays outside the windows must not contribute.
    g_rx = np.where(mask[None, :, :], g_rx, 0.0)
    w = np.where(mask, power_mw[None, :], 0.0)                       # (n_t, n_rays)

    # 3) Power sum for all beam pairs and thetas at once (in mW).
    total_mw = np.einsum("ti,mi,nti->mnt", w, g_tx, g_rx)            # (n_tx, n_rx, n_t)

    # 4) Back to dBm + clamp
    with np.errstate(divide="ignore"):
        rss = 10.0 * np.log10(total_mw)
    rss[(total_mw <= 0.0) | (rss < RSS_CLAMP_DBM)] = -174.0
    #    No ray left in the windows of theta t -> NaN
    rss[:, :, ~mask.any(axis=1)] = np.nan
    #    Validity: RSS >= RX sensitivity (NaN compares False -> 0)
    valid = (rss >= cfg.RX_SEN).astype(int)

    M, N, T = (a.ravel() for a in np.meshgrid(np.arange(n_tx), np.arange(n_rx),
                                              np.arange(n_t), indexing="ij"))
    k = M.size
    return {
        "rss": rss.ravel(),
        "rx_sensitivity": np.full(k, cfg.RX_SEN, dtype=float),
        "p_tx": np.full(k, cfg.P_TX, dtype=float),
        "phi_rx": patterns["rx_phis"][N].astype(float),
        "rx_tt_ang": patterns["rx_tt_angs"][N].astype(float),
        "rx_beam_id": patterns["rx_ids"][N],
        "rx_beam_type": patterns["rx_beam"],
        "theta_rx": thetas[T],
        "phi_tx": patterns["tx_phis"][M].astype(float),
        "tx_tt_ang": patterns["tx_tt_angs"][M].astype(float),
        "tx_beam_id": patterns["tx_ids"][M],
        "tx_beam_type": patterns["tx_beam"],
        "theta_tx": np.full(k, tx_tilt, dtype=float),
        "is_valid": valid.ravel(),
    }


# ---------------------------------------------------------------------------
# Processing per frame and per minute
# ---------------------------------------------------------------------------
def _extract_path_data_cell(mat_dict: dict) -> np.ndarray:
    """
    Gets `data_matrix` from the .mat file as a uniform 2D object array.
    """

    data_matrix = mat_dict["data_matrix"]
    if data_matrix.ndim == 1:
        data_matrix = data_matrix.reshape(-1, 1)
    return data_matrix


def process_frame(frame_idx: int, minute: int, patterns: dict,
                  verbose: bool = True) -> bool:
    """
    Processes one frame; writes one pos_<x>.mat per RX position. Returns
    False if the stage 3a input of this frame is missing.

    verbose=False suppresses the per-RX output - important in parallel mode,
    where the workers would otherwise interleave tens of thousands of lines.
    """

    load_folder = cfg.STEP1_DIR / cfg.minute_folder_name(minute)
    # Output: minute_<m>/Frame_<global>_measSet_<X>/
    save_folder = (
        cfg.STEP2_DIR / cfg.minute_folder_name(minute)
        / f"Frame_{frame_idx}_measSet_{cfg.MEAS_SET}"
    )
    in_file = load_folder / f"path_data_frame_{frame_idx}_measSet_{cfg.MEAS_SET}.mat"
    return process_path_data(in_file, save_folder, patterns, verbose)


def process_path_data(in_file, save_folder, patterns: dict,
                      verbose: bool = True) -> bool:
    """
    Path-independent core of stage 3b: one path_data .mat (stage 3a) ->
    one pos_<x>.mat per RX position in save_folder. Used for the frames
    (process_frame) and for the obstacle-free reference (reference_bpl.py).
    Returns False if the input file is missing.
    """

    if save_folder.is_dir():
        for old in save_folder.glob("pos_*.mat"):
            old.unlink()

    if not in_file.is_file():
        if verbose:
            print(f"WARNING: {in_file} missing. Frame skipped.")
        return False
    # Output folder only once the input exists (no empty folders).
    save_folder.mkdir(parents=True, exist_ok=True)

    raw = load_mat(in_file)
    data_matrix = _extract_path_data_cell(raw)

    # WI may contain a different number of RX points per run. The ACTUAL size
    # of the stage 3a .mat is used, not cfg.X_SIZE/Y_SIZE
    n_x, n_y = data_matrix.shape[:2]
    if (n_x, n_y) != (cfg.X_SIZE, cfg.Y_SIZE) and verbose:
        print(f"NOTE: data_matrix is {n_x}x{n_y} (project_config "
              f"says {cfg.X_SIZE}x{cfg.Y_SIZE}). Using {n_x}x{n_y}.")

    for x_pos in range(n_x):
        for y_pos in range(n_y):
            rx_coords = (x_pos + 1, y_pos + 1)  # 1-based as in MATLAB

            cell_entry = data_matrix[x_pos, y_pos]
            relevant_ray = np.asarray(cell_entry)
            out_file = save_folder / f"pos_{rx_coords[0]}.mat"

            if relevant_ray.size == 0:
                if verbose:
                    print(f"    No data for RX position {rx_coords}.")
                save_mat(out_file, {"meas_tuple": _empty_meas_tuple()})
                continue

            if verbose:
                print(f"    RX position: {rx_coords[0]}, {rx_coords[1]}")
            meas_tuple = emulate_phased_array(relevant_ray, patterns)
            save_mat(out_file, {"meas_tuple": meas_tuple})
    return True


# Parallel driver
_POOL_PATTERNS = None
_POOL_MINUTE = None


def _init_worker(minute: int) -> None:
    global _POOL_PATTERNS, _POOL_MINUTE
    _POOL_MINUTE = minute
    _POOL_PATTERNS = load_beam_patterns()


def _frame_worker(w: int) -> str:
    # One call per frame (only one TX is supported, see project_config.N_TX).
    found = process_frame(w, _POOL_MINUTE, _POOL_PATTERNS, verbose=False)
    return f"OK {w}" if found else f"MISS {w}"


def process_minute(sim_min: int, patterns: dict = None, jobs: int = None) -> None:
    """
    Processes all frames of one minute. Called by the orchestrator
    (run_pipeline.py), but can also be used directly.

    jobs=None uses cfg.WI_PARALLEL_JOBS; jobs=1 forces the sequential path
    (then uses `patterns` if given, otherwise they are loaded once).
    """

    if jobs is None:
        jobs = cfg.WI_PARALLEL_JOBS

    frame_offset = (sim_min - 1) * cfg.FRAMES_PER_MINUTE
    frames = list(range(1 + frame_offset, cfg.FRAMES_PER_MINUTE + frame_offset + 1))
    n = len(frames)
    print(f"MINUTE {sim_min}: {n} Frames, jobs={jobs}")

    ok = miss = 0
    if jobs and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs,
                                 initializer=_init_worker,
                                 initargs=(sim_min,)) as ex:
            for res in ex.map(_frame_worker, frames):
                if res.startswith("OK"):
                    ok += 1
                else:
                    miss += 1
                print(f"\r {((ok + miss) / n) * 100:.1f}%", end="", flush=True)
            print()
    else:
        if patterns is None:
            patterns = load_beam_patterns()
        for w in frames:
            print(f"Processing frame {w}")
            if process_frame(w, sim_min, patterns):
                ok += 1
            else:
                miss += 1

    print(f"MINUTE {sim_min} COMPLETELY PROCESSED  ({ok} ok, {miss} without "
          f"stage 3a input).")


def main() -> None:
    # Catch --diagnose before the normal CLI parser, because the parser only
    # accepts --minute/--start-minute/--end-minute.
    import sys
    if "--diagnose" in sys.argv:
        print("=== Diagnostics: raw structure of the beam pattern files ===")
        print(f"  RX_BEAM_FILE = {cfg.RX_BEAM_FILE}")
        print(f"  TX_BEAM_FILE = {cfg.TX_BEAM_FILE}")
        patterns = load_beam_patterns(verbose=True)
        A_rx = patterns["A_rx"]; A_tx = patterns["A_tx"]
        print("\nAFTER _squeeze_leading_singleton:")
        print(f"  A_rx.shape = {A_rx.shape}   A_rx.dtype = {A_rx.dtype}")
        print(f"  A_tx.shape = {A_tx.shape}   A_tx.dtype = {A_tx.dtype}")
        n_tx = A_tx.shape[0]; n_rx = A_rx.shape[0]
        n_theta = len(cfg.RX_TILTS_DEG)
        print("\nCombinations per RX position:")
        print(f"  n_tx={n_tx}  n_rx={n_rx}  n_theta={n_theta}  "
              f"-> {n_tx*n_rx*n_theta} beam pair/tilt combinations "
              f"(-> meas_tuple.rss length = {n_tx*n_rx*n_theta})")
        print("\nExpected from the measrun.mat structure:")
        print(f"  RX: A={A_rx.shape[0]} = {cfg.RX_NO_OF_BEAMS} beams x "
              f"{A_rx.shape[0] // max(1, cfg.RX_NO_OF_BEAMS)} turntable pos.")
        print(f"  TX: A={A_tx.shape[0]} = {cfg.TX_NO_OF_BEAMS} beams x "
              f"{A_tx.shape[0] // max(1, cfg.TX_NO_OF_BEAMS)} turntable pos.")
        print(f"  All combinations: {A_tx.shape[0]*A_rx.shape[0]*n_theta} "
              f"(-> 3072 with 4 turntable positions each)")
        print()
        print("Filter values for get_beam_pair_RSS (original: -10 / 15 / 45):")
        print(f"  TX_TILT_DEG           = {cfg.TX_TILT_DEG}")
        print(f"  TX_TILT_HALFWIDTH_DEG = {cfg.TX_TILT_HALFWIDTH_DEG}")
        print(f"  RX_TILT_HALFWIDTH_DEG = {cfg.RX_TILT_HALFWIDTH_DEG}")
        return

    if "--diagnose-frames" in sys.argv:
        # Check empirically which TX_el/RX_el values actually occur in the
        # stage 3a output.
        import glob
        argv = sys.argv[:]
        argv.remove("--diagnose-frames")
        minute = int(argv[argv.index("--minute") + 1]) if "--minute" in argv else cfg.START_MINUTE
        print(f"=== Diagnostics: TX_el/RX_el of the stage 3a output (minute={minute}) ===")
        folder = cfg.STEP1_DIR / cfg.minute_folder_name(minute)
        files = sorted(glob.glob(str(folder / "path_data_frame_*.mat")))[:5]
        if not files:
            print(f"No stage 3a results in {folder}.")
            return
        print(f" {len(files)} frame(s) for the statistics.")
        tx_el_all, rx_el_all = [], []
        for f in files:
            d = load_mat(f).get("data_matrix")
            if d is None:
                continue
            for cell in np.asarray(d).flat:
                arr = np.asarray(cell)
                if arr.size == 0 or arr.ndim < 2 or arr.shape[1] < 7:
                    continue
                # Note: same order as in emulate_phased_array()
                #   index 5 = el_DoD (TX elevation), index 3 = el_DoA (RX elevation)
                #   (MATLAB step-1 layout, see prepare_wi_output.py)
                tx_el_all.append(-arr[:, 5] + 90.0)
                rx_el_all.append(-arr[:, 3] + 90.0)
        if not tx_el_all:
            print(" data_matrix empty.")
            return
        tx_el_all = np.concatenate(tx_el_all)
        rx_el_all = np.concatenate(rx_el_all)
        print(f"\n  TX_el (after -angle+90): {len(tx_el_all)} rays in total")
        print(f"    min/mean/median/max = "
              f"{tx_el_all.min():6.2f} / {tx_el_all.mean():6.2f} / "
              f"{np.median(tx_el_all):6.2f} / {tx_el_all.max():6.2f}")
        for lo, hi in [(-40,-30),(-30,-20),(-20,-10),(-10,0),(0,10),(10,20)]:
            n = np.sum((tx_el_all >= lo) & (tx_el_all < hi))
            bar = "#" * int(60 * n / len(tx_el_all))
            print(f"    [{lo:>4d}, {hi:>4d})  {n:>7d}  {bar}")
        print(f"\n  RX_el (after -angle+90): {len(rx_el_all)} rays in total")
        print(f"    min/mean/median/max = "
              f"{rx_el_all.min():6.2f} / {rx_el_all.mean():6.2f} / "
              f"{np.median(rx_el_all):6.2f} / {rx_el_all.max():6.2f}")
        print()
        print(f"  Current TX_TILT_DEG = {cfg.TX_TILT_DEG}")
        print(f"  Suggestion: TX_TILT_DEG = round(median(TX_el)) "
              f"= {int(round(np.median(tx_el_all)))}")
        return

    jobs = None
    if "--jobs" in sys.argv:
        i = sys.argv.index("--jobs")
        jobs = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    start, end = cfg.parse_cli_minute_range(
        "Stage 3b: apply the antenna patterns to the stage 3a outputs. "
        "(--jobs N for parallel processes, default cfg.WI_PARALLEL_JOBS)")
    patterns = load_beam_patterns()
    for minute in range(start, end + 1):
        process_minute(minute, patterns, jobs=jobs)


if __name__ == "__main__":
    main()