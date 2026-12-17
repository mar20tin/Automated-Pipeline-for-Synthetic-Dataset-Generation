"""
los_nlos_classification.py  -  Stage 3d (LoS/NLoS classification)
------------------------------------------------------------------

Determines for EVERY frame and EVERY receiver position whether the served
beam pair link (BPL) uses the direct line-of-sight path (LoS) or a
reflected/diffracted path (NLoS).

Basis: the interaction count from the WI 'paths' .p2m
=======================================================
Besides the DoA/DoD files, Wireless InSite writes a 'paths' file per frame
project
    <PROJECT_ROOT>/04_wireless_insite_raw/minute_<m>/EXPERIMENT<..>/
        EXPERIMENT<..>.paths.t<...>.r<...>.p2m
It contains one line per path
    <path number> <total interactions> <power(dBm)> <phase> <toa>
                  <arr theta> <arr phi> <dep theta> <dep phi>
followed by the interaction description (Tx-Rx, Tx-R-Rx, Tx-R-R-Rx, Tx-D-Rx, ...).

    total interactions == 0  ->  direct line-of-sight path            -> LoS
    total interactions >= 1  ->  reflection/diffraction/transmission  -> NLoS

"Served" BPL
------------
With pencil beams the max-RSS beam pair link locks onto the STRONGEST
arriving path. Therefore the strongest path is classified as the served
path - among the paths a beam pair can use at all: with
project_config.LOS_APPLY_ELEVATION_WINDOW = True only paths whose departure
elevation lies in the TX window and whose arrival elevation lies in the RX
window of BPL_RX_TILT_DEG count (cfg.tx_elevation_window /
cfg.rx_elevation_window, the same windows of stage 3b). A path outside
the windows gets no beam gain in the BPL tables, so it cannot be the served
path:
    * its interaction count == 0  -> served BPL is LoS   (LOS)
    * its interaction count >= 1  -> served BPL is NLoS  (NLOS)
    * no (usable) paths           -> no link             (NO_LINK)

Output
======
* One CSV per RX position (same filename keys as the voxel grids, so that
  the LoS and blockage labels match frame by frame):
      <out_dir>/losLabel_loc<N>_measSet<S>.csv columns: filename,los
      los in {1 = LoS, 0 = NLoS, -1 = no link}
* One detail CSV for analysis:
      <out_dir>/los_nlos_detail_measSet<S>.csv
      minute,frame,rx_loc,label,served_n_interactions,served_power_dBm,
      los_available,nlos_available,n_paths,n_in_window,los_in_window

Usage
=====
    python los_nlos_classification.py                 # all minutes from config
    python los_nlos_classification.py -m 3            # only minute 3
    python los_nlos_classification.py -s 1 -e 3       # minutes 1 to 3
    python los_nlos_classification.py --jobs 1        # sequential (mainly for debug)
    python los_nlos_classification.py --diagnose -m 3 --frame 1781   # show frame
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import project_config as cfg
from wi_utils import voxelgrid_names


# Label-Coding for the CSVs and ML.
LABEL_LOS = "LOS"
LABEL_NLOS = "NLOS"
LABEL_NO_LINK = "NO_LINK"
LABEL_TO_INT = {LABEL_LOS: 1, LABEL_NLOS: 0, LABEL_NO_LINK: -1}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}


# ===========================================================================
# Parser for the WI-'paths'-.p2m
# ===========================================================================
def parse_paths_p2m(paths_file: Path) -> list:
    """
    Reads a WI 'paths' .p2m and returns per RX point a list of paths as
    dicts {path, n_interactions, power_dBm, el_tx, el_rx}
    (el_* = elevation in deg, 90 - WI zenith angle).
    """

    lines = []
    with open(paths_file, "r") as fh:
        for raw in fh:
            s = raw.strip()
            if s and not s.startswith("#"):
                lines.append(s)

    n = len(lines)
    if n == 0:
        return []

    def _is_int(tok: str) -> bool:
        try:
            int(tok)
            return True
        except ValueError:
            return False

    def _is_path_summary(t: list) -> bool:
        # <pnum> <n_int> <power> ... -> >= 9 fields, first two are integers
        return len(t) >= 9 and _is_int(t[0]) and _is_int(t[1])

    def _is_rx_header(t: list) -> bool:
        # <rx_id> <n_paths> -> exactly two integer fields
        return len(t) == 2 and _is_int(t[0]) and _is_int(t[1])

    i = 0
    n_rx = int(lines[i].split()[0])
    i += 1

    per_rx = []
    for _ in range(n_rx):
        if i >= n:
            break
        hdr = lines[i].split()
        i += 1
        if len(hdr) < 2 or not _is_int(hdr[1]):
            # Unexpected format -> stop instead of crashing.
            break
        n_paths = int(hdr[1])

        # Skip the optional RX summary line (received_power, mean_toa,
        # delay_spread).
        if i < n:
            look = lines[i].split()
            if not _is_path_summary(look) and not _is_rx_header(look):
                i += 1

        plist = []
        for _p in range(n_paths):
            if i >= n:
                break
            summ = lines[i].split()
            i += 1
            if len(summ) < 3 or not _is_int(summ[1]):
                break  # format deviation -> continue with what was read so far
            n_int = int(summ[1])          # total interactions (without Tx/Rx)
            power = float(summ[2])
            # WI gives zenith angles (theta, 0 deg = up). Converted to
            # elevation exactly as in stage 3b: el = 90 - theta.
            try:
                el_rx = 90.0 - float(summ[5])     # arrival   (arr theta)
                el_tx = 90.0 - float(summ[7])     # departure (dep theta)
            except (IndexError, ValueError):
                el_rx = el_tx = float("nan")
            i += 1                        # interaction description (Tx-...-Rx)
            i += (n_int + 2)              # Tx + interactions + Rx coordinates
            plist.append({"path": int(summ[0]) if _is_int(summ[0]) else _p + 1,
                          "n_interactions": n_int, "power_dBm": power,
                          "el_tx": el_tx, "el_rx": el_rx})
        per_rx.append(plist)

    return per_rx


# ===========================================================================
# Classification of the Rx positions
# ===========================================================================
def in_elevation_window(path: dict) -> bool:
    """
    True if a beam pair can use this path: departure elevation inside the
    TX window AND arrival elevation inside the RX window of BPL_RX_TILT_DEG
    (project_config section 7a; identical to the ray masks of stage 3b).
    NaN angles (unparsable line) count as outside.
    """

    tx_lo, tx_hi = cfg.tx_elevation_window()
    rx_lo, rx_hi = cfg.rx_elevation_window()
    return (tx_lo <= path["el_tx"] <= tx_hi) and (rx_lo <= path["el_rx"] <= rx_hi)


def classify_receiver(path_list: list) -> dict:
    """
    Classifies the served BPL of ONE RX position based on its path list.

    Served path = strongest path among the USABLE paths (inside the elevation
    windows if cfg.LOS_APPLY_ELEVATION_WINDOW, otherwise all paths).

    Return (dict):
        label                  'LOS' | 'NLOS' | 'NO_LINK'
        served_n_interactions  interaction count of the served path (-1: none)
        served_power_dBm       power of the served path
        los_available          True, if one path has 0 interactions (any angle)
        nlos_available         True, if a path has >= 1 interactions (any angle)
        n_paths                number of paths
        n_in_window            number of paths inside the elevation windows
        los_in_window          True, if the LoS path lies inside the windows
                               (False + los_available = LoS exists, but the
                               beams cannot use it, e.g. UE close to the gNB)
    """

    usable = path_list
    if getattr(cfg, "LOS_APPLY_ELEVATION_WINDOW", True):
        usable = [p for p in path_list if in_elevation_window(p)]

    result = {
        "label": LABEL_NO_LINK,
        "served_n_interactions": -1,
        "served_power_dBm": float("nan"),
        "los_available": any(p["n_interactions"] == 0 for p in path_list),
        "nlos_available": any(p["n_interactions"] >= 1 for p in path_list),
        "n_paths": len(path_list),
        "n_in_window": sum(1 for p in path_list if in_elevation_window(p)),
        "los_in_window": any(p["n_interactions"] == 0 and in_elevation_window(p)
                             for p in path_list),
    }
    if not usable:
        return result

    strongest = max(usable, key=lambda p: p["power_dBm"])
    n_int = strongest["n_interactions"]
    result.update({
        "label": LABEL_LOS if n_int == 0 else LABEL_NLOS,
        "served_n_interactions": int(n_int),
        "served_power_dBm": float(strongest["power_dBm"]),
    })
    return result


# ===========================================================================
# Find the 'paths' .p2m of a frame
# ===========================================================================
def _find_paths_p2m(exp_dir: Path, prefix: str, run_suffix: int):
    """
    Finds the 'paths' .p2m in the experiment folder.

    Accepts dot OR underscore separators ('EXPERIMENT..paths.t...r002' or
    'EXPERIMENT.._paths_..._r002').
    """

    if not exp_dir.is_dir():
        return None
    cands = [p for p in exp_dir.glob(f"{prefix}*.p2m") if "paths" in p.name.lower()]
    if not cands:
        return None
    want = f"r{run_suffix:03d}"
    exact = [p for p in cands if want in p.name]
    if exact:
        return sorted(exact)[0]

    def _runnum(p):
        m = re.search(r"[._]r(\d+)", p.name)
        return int(m.group(1)) if m else -1

    return sorted(cands, key=_runnum)[-1]


def classify_frame(sim_min: int, global_frame: int, n_rx: int = None) -> list:
    """
    Classifies all RX points of ONE frame from its 'paths' .p2m.

    Returns a list of classify_receiver() dicts. If the file is missing, a
    list of NO_LINK entries (length n_rx or cfg.X_SIZE) is returned.
    """

    prefix = cfg.experiment_name(sim_min, global_frame)
    exp_dir = cfg.minute_dir(sim_min) / prefix

    def _no_link_list(k):
        return [classify_receiver([]) for _ in range(k)]

    paths_file = _find_paths_p2m(exp_dir, prefix, cfg.P2M_RUN_SUFFIX)
    if paths_file is None:
        return _no_link_list(n_rx if n_rx else cfg.X_SIZE)

    per_rx = parse_paths_p2m(paths_file)
    results = [classify_receiver(pl) for pl in per_rx]

    if n_rx is not None:
        if len(results) < n_rx:
            results += _no_link_list(n_rx - len(results))
        elif len(results) > n_rx:
            results = results[:n_rx]
    return results


# ===========================================================================
# Parallel workers (one frame per call)
# ===========================================================================
_NRX = None

def _init_worker(n_rx: int) -> None:
    global _NRX
    _NRX = n_rx


def _frame_worker(item):
    """
    item = (frame_idx, minute, global_frame) -> (frame_idx, per-RX tuples).
    """

    frame_idx, minute, global_frame = item
    res = classify_frame(minute, global_frame, n_rx=_NRX)
    compact = [
        (LABEL_TO_INT[r["label"]], r["served_n_interactions"],
         r["served_power_dBm"], int(r["los_available"]),
         int(r["nlos_available"]), r["n_paths"],
         r["n_in_window"], int(r["los_in_window"]))
        for r in res
    ]
    return frame_idx, compact


# ===========================================================================
# Main flow over all minutes
# ===========================================================================
def _resolve_out_dir(out_dir) -> Path:
    if out_dir is not None:
        return Path(out_dir)
    default = getattr(cfg, "LOS_LABELS_DIR", None)
    if default is not None:
        return Path(default)
    return cfg.BLOCKAGE_LABELS_DIR.parent / "los_nlos_labels"


def process_all_minutes(start_minute: int = None, end_minute: int = None,
                        jobs: int = None, out_dir=None) -> None:
    """
    Classifies every frame and every RX position in the minute range.
    """

    import time
    t_start = time.time()

    if start_minute is None: start_minute = cfg.START_MINUTE
    if end_minute is None:   end_minute = cfg.END_MINUTE
    if jobs is None:         jobs = getattr(cfg, "WI_PARALLEL_JOBS", 1)

    out_path = _resolve_out_dir(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("\n=== LoS/NLoS classification (stage 3d, interaction count) ===")
    print(f" Minutes: {start_minute} .. {end_minute}")
    if getattr(cfg, "LOS_APPLY_ELEVATION_WINDOW", True):
        print(" Windows: TX {} deg, RX {} deg (tilt {})".format(
            cfg.tx_elevation_window(), cfg.rx_elevation_window(), cfg.BPL_RX_TILT_DEG))
    print(f" Output:  {out_path}")
    print(f" jobs:    {jobs}")

    # 1) Build the chronological list of frames with a 'paths' file.
    frame_list = []
    missing = 0
    for sim_min in range(start_minute, end_minute + 1):
        start_f, end_f = cfg.frame_range_for_minute(sim_min)
        for frame in range(start_f, end_f + 1):
            prefix = cfg.experiment_name(sim_min, frame)
            exp_dir = cfg.minute_dir(sim_min) / prefix
            if _find_paths_p2m(exp_dir, prefix, cfg.P2M_RUN_SUFFIX) is not None:
                frame_list.append((sim_min, frame))
            else:
                missing += 1

    if not frame_list:
        print("ERROR: no 'paths' .p2m found. Does the WI study run with the "
              "paths output enabled? Check path/run/naming scheme.")
        return

    n_frames = len(frame_list)
    print(f" Frames:  {n_frames} with paths file ({missing} without)")

    # 2) Derive the number of RX points from the first frame.
    first_min, first_frame = frame_list[0]
    n_rx = len(classify_frame(first_min, first_frame))
    print(f" RX points: {n_rx}")
    if n_rx != cfg.X_SIZE:
        print(f"NOTE: paths file has {n_rx} RX points, project_config.X_SIZE={cfg.X_SIZE}. "
              f"{n_rx} loc CSVs are written.")

    # 3) Fill the result matrices (in parallel).
    labels = np.full((n_frames, n_rx), LABEL_TO_INT[LABEL_NO_LINK], dtype=int)
    served_int = np.full((n_frames, n_rx), -1, dtype=int)
    served_pow = np.full((n_frames, n_rx), np.nan, dtype=float)
    los_av = np.zeros((n_frames, n_rx), dtype=int)
    nlos_av = np.zeros((n_frames, n_rx), dtype=int)
    n_paths_m = np.zeros((n_frames, n_rx), dtype=int)
    n_win_m = np.zeros((n_frames, n_rx), dtype=int)
    los_win = np.zeros((n_frames, n_rx), dtype=int)

    items = [(fi, m, fr) for fi, (m, fr) in enumerate(frame_list)]

    def _store(frame_idx, compact):
        for rx, (lab, sint, sp, la, nla, npth, nwin, lwin) in enumerate(compact[:n_rx]):
            labels[frame_idx, rx] = lab
            served_int[frame_idx, rx] = sint
            served_pow[frame_idx, rx] = sp
            los_av[frame_idx, rx] = la
            nlos_av[frame_idx, rx] = nla
            n_paths_m[frame_idx, rx] = npth
            n_win_m[frame_idx, rx] = nwin
            los_win[frame_idx, rx] = lwin

    if jobs and jobs > 1:
        done = 0
        with ProcessPoolExecutor(max_workers=jobs,
                                 initializer=_init_worker,
                                 initargs=(n_rx,)) as ex:
            for frame_idx, compact in ex.map(_frame_worker, items):
                _store(frame_idx, compact)
                done += 1
                if done % 500 == 0 or done == n_frames:
                    print(f"    [{done:>5}/{n_frames}] classified")
    else:
        _init_worker(n_rx)
        for it in items:
            frame_idx, compact = _frame_worker(it)
            _store(frame_idx, compact)
            if (frame_idx + 1) % 500 == 0 or frame_idx == n_frames - 1:
                print(f"    [{frame_idx + 1:>5}/{n_frames}] classified")

    # 4) Print the distribution.
    total = labels.size
    n_los = int(np.sum(labels == LABEL_TO_INT[LABEL_LOS]))
    n_nlos = int(np.sum(labels == LABEL_TO_INT[LABEL_NLOS]))
    n_none = int(np.sum(labels == LABEL_TO_INT[LABEL_NO_LINK]))
    print("Served BPL over {} frames x {} RX = {} labels:".format(
        n_frames, n_rx, total))
    print(f" LoS      : {n_los:>8}  ({100.0 * n_los / total:5.1f} %)")
    print(f" NLoS     : {n_nlos:>8}  ({100.0 * n_nlos / total:5.1f} %)")
    print(f" no link  : {n_none:>8}  ({100.0 * n_none / total:5.1f} %)")
    print("Path presence (independent of the served path):")
    print(" (frame,RX) with an NLoS path: {:.1f} %".format(
        100.0 * np.mean(nlos_av == 1)))
    print("    (frame,RX) with a LoS path:   {:.1f} %".format(
        100.0 * np.mean(los_av == 1)))
    # LoS exists but lies outside the elevation windows -> the beams cannot
    # use it (typically UEs very close to the gNB, see project_config 7a).
    print("    (frame,RX) with LoS outside the windows: {:.1f} %".format(
        100.0 * np.mean((los_av == 1) & (los_win == 0))))

    # 5) One losLabel CSV per RX.
    print(" Writing CSVs ...")
    # Same voxelgrid keys as blockage_detection (shared helper in wi_utils)
    filenames = voxelgrid_names(frame_list)
    for rx in range(n_rx):
        loc_label = rx + 1
        out_csv = out_path / "losLabel_loc{}_measSet{}.csv".format(loc_label, cfg.MEAS_SET)
        with open(out_csv, "w", encoding="utf-8") as fh:
            fh.write("filename,los\n")
            for fname, lab in zip(filenames, labels[:, rx]):
                fh.write("{},{}\n".format(fname, int(lab)))
        if rx < 3 or rx == n_rx - 1 or (rx + 1) % 10 == 0:
            n_nlos_rx = int(np.sum(labels[:, rx] == LABEL_TO_INT[LABEL_NLOS]))
            print("    loc{:>2}: {:>5}/{} NLoS -> {}".format(
                loc_label, n_nlos_rx, n_frames, out_csv.name))

    # 6) Detail CSV.
    detail_csv = out_path / "los_nlos_detail_measSet{}.csv".format(cfg.MEAS_SET)
    with open(detail_csv, "w", encoding="utf-8") as fh:
        fh.write("minute,frame,rx_loc,label,served_n_interactions,"
                 "served_power_dBm,los_available,nlos_available,n_paths,"
                 "n_in_window,los_in_window\n")
        for fi, (m, fr) in enumerate(frame_list):
            for rx in range(n_rx):
                fh.write("{},{},{},{},{},{:.4f},{},{},{},{},{}\n".format(
                    m, fr, rx + 1, INT_TO_LABEL[int(labels[fi, rx])],
                    int(served_int[fi, rx]), served_pow[fi, rx],
                    int(los_av[fi, rx]), int(nlos_av[fi, rx]),
                    int(n_paths_m[fi, rx]), int(n_win_m[fi, rx]),
                    int(los_win[fi, rx])))
    print(f"    Detail: {detail_csv.name}")

    dt = time.time() - t_start
    print("=== LoS/NLoS classification done: {} CSVs in {} ({:.1f}s) ===".format(
        n_rx + 1, out_path, dt))


# ===========================================================================
# Diagnose: show one frame in detail
# ===========================================================================
def diagnose(sim_min: int, frame: int = None) -> None:
    if frame is None:
        frame, _ = cfg.frame_range_for_minute(sim_min)
    prefix = cfg.experiment_name(sim_min, frame)
    exp_dir = cfg.minute_dir(sim_min) / prefix
    pf = _find_paths_p2m(exp_dir, prefix, cfg.P2M_RUN_SUFFIX)
    print("=== Diagnostics LoS/NLoS: minute {}, frame {} ===".format(sim_min, frame))
    print(" Folder:     {}".format(exp_dir))
    print(" paths file: {}".format(pf.name if pf else None))
    if pf is None:
        print(" -> no paths .p2m found.")
        return
    res = classify_frame(sim_min, frame)
    n_los = sum(1 for r in res if r["label"] == LABEL_LOS)
    n_nlos = sum(1 for r in res if r["label"] == LABEL_NLOS)
    print(" RX points: {}  (served: {} LoS, {} NLoS)".format(len(res), n_los, n_nlos))
    print("  {:>3} {:>6} {:>7} {:>9} {:>12} {:>7} {:>9} {:>8}".format(
        "RX", "label", "n_int", "power", "nlos_avail", "paths", "in_window", "LoS_win"))
    for i, r in enumerate(res, start=1):
        print("  {:>3} {:>6} {:>7} {:>9.2f} {:>12} {:>7} {:>9} {:>8}".format(
            i, r["label"], r["served_n_interactions"], r["served_power_dBm"],
            str(bool(r["nlos_available"])), r["n_paths"], r["n_in_window"],
            str(bool(r["los_in_window"]))))


# ===========================================================================
# CLI
# ===========================================================================
def main() -> None:
    import sys

    if "--diagnose" in sys.argv:
        sys.argv.remove("--diagnose")
        frame = None
        if "--frame" in sys.argv:
            i = sys.argv.index("--frame")
            frame = int(sys.argv[i + 1])
            del sys.argv[i:i + 2]
        minute = cfg.START_MINUTE
        for flag in ("-m", "--minute"):
            if flag in sys.argv:
                i = sys.argv.index(flag)
                minute = int(sys.argv[i + 1])
                del sys.argv[i:i + 2]
        diagnose(minute, frame)
        return

    jobs = None
    if "--jobs" in sys.argv:
        i = sys.argv.index("--jobs")
        jobs = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]

    start, end = cfg.parse_cli_minute_range(
        "Stage 3d: classify the served BPL per frame and RX as LoS/NLoS "
        "(based on the interaction count of the WI paths .p2m). "
        "--diagnose [-m M --frame F] to inspect, --jobs N for parallel processes.")
    process_all_minutes(start, end, jobs=jobs)


if __name__ == "__main__":
    main()
