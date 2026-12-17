"""
wi_utils.py
-----------
Shared helpers of the WI stages: .mat I/O, .setup/.xml manipulation of the
WI projects, voxel grid file names and the Python scripts.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

import project_config as cfg


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def save_mat(filepath: str | Path, variables: dict) -> None:
    """
    Saves `variables` as a .mat file (suffix added if missing, folder created).
    """

    filepath = Path(filepath)
    if filepath.suffix.lower() != ".mat":
        filepath = filepath.with_suffix(".mat")
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # do_compression=True is useful for large cell arrays and fully compatible
    # with MATLAB. long_field_names allows field names longer than 31 characters.
    savemat(str(filepath), variables, do_compression=True, long_field_names=True)


def load_mat(filepath: str | Path) -> dict:
    """
    Loads a .mat file and returns it as a dict. MATLAB meta data (keys with a
    leading '__') is removed, so the payload can be iterated directly.
    """

    raw = loadmat(str(filepath), squeeze_me=False, struct_as_record=False)
    return {k: v for k, v in raw.items() if not k.startswith("__")}


def is_outdated(src: Path, dst: Path) -> bool:
    """
    True if `dst` is missing or older than `src`, i.e. it has to be
    (re)generated / (re)copied.

    Used by the WI stages (2.5a/2.5b) instead of a plain 'skip if dst exists':
      - re-scan: the Blender scenes (.dae) are NOT re-exported, so all
        .object files stay valid and are reused (no conversion, no copy).
      - normal Blender re-run (e.g. after a corrected Vissim CSV): the new
        .dae files are newer than the old .object files, so exactly those
        frames are regenerated instead of silently tracing the old geometry.
      - master geometry changed (e.g. wi_change_material.py): the per-frame
        copies are refreshed.
    shutil.copy2 keeps the modification time, so a fresh copy counts as
    up to date.
    """

    try:
        return src.stat().st_mtime > dst.stat().st_mtime
    except FileNotFoundError:
        return True


def read_text_keep(path: Path) -> str:
    """
    Reads a WI text file (.setup, .xml, .object, .city) as UTF-8. Bytes that
    are not valid UTF-8 are kept as surrogates (not dropped), so that
    write_text_keep() writes them back unchanged.
    """

    return Path(path).read_text(encoding="utf-8", errors="surrogateescape")


def write_text_keep(path: Path, text: str, crlf: bool = False) -> None:
    """
    Counterpart of read_text_keep(). crlf=False writes with the platform line
    ending (CRLF on Windows). crlf=True forces CRLF on every platform: the
    text is converted and written as bytes, because Windows text mode would
    turn the LF of every already converted CR LF into CR LF again (CR CR LF).
    """

    path = Path(path)
    if crlf:
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
        path.write_bytes(text.encode("utf-8", errors="surrogateescape"))
    else:
        path.write_text(text, encoding="utf-8", errors="surrogateescape")


def build_cell(items) -> np.ndarray:
    """
    List -> (N, 1) object array, which savemat writes as a MATLAB cell array.
    None entries become empty arrays (= empty cell in MATLAB).

    Shared by stage 3a (data_matrix) and stage 3c (bpl_table); previously each
    stage had its own copy (_build_cell_array / _build_cell).
    """

    out = np.empty((len(items), 1), dtype=object)
    for i, val in enumerate(items):
        out[i, 0] = val if val is not None else np.array([])
    return out


# ---------------------------------------------------------------------------
# Wireless InSite setup helpers (.setup feature blocks)
# ---------------------------------------------------------------------------
# One 'begin_<feature> ... end_<feature>' block of a .setup file
RE_FEATURE_BLOCK = re.compile(r"(begin_<feature>\s*.*?\nend_<feature>)",
                              flags=re.DOTALL | re.IGNORECASE)
# The 'active' / 'inactive' status line inside a feature block
RE_ACTIVE_LINE = re.compile(r"(?mi)^\s*(active|inactive)\s*$")


def geometry_features(setup_text: str) -> list:
    """
    [(filename, is_active), ...] of all .object/.city features of a .setup.
    Used by wi_bulk_import (environment object = header source) and
    wi_create_multisim (check that the environment is active).
    """

    out = []
    for m in RE_FEATURE_BLOCK.finditer(setup_text):
        block = m.group(1)
        fm = re.search(r"(?mi)^\s*filename\s+(?:\./)?(\S+\.(?:object|city))\s*$", block)
        if not fm:
            continue
        am = RE_ACTIVE_LINE.search(block)
        out.append((fm.group(1), bool(am) and am.group(1).lower() == "active"))
    return out


# ---------------------------------------------------------------------------
# Adding the frame object to the per-frame projects
# ---------------------------------------------------------------------------
# Materials are stored in the .object itself, so the entry carries nothing but
# the file name. The frame object is therefore added by duplicating the entry
# of the environment object and replacing the file name (structure taken from
# the WI 3.4.4 files of a previous run).
RE_XML_OBJECT_ENTRY = re.compile(
    r"(?P<indent>[ \t]*)<Geometry>\s*<remcom::rxapi::Object>.*?"
    r"</remcom::rxapi::Object>\s*</Geometry>",
    flags=re.DOTALL)


def xml_object_filenames(xml_text: str) -> list:
    """
    File names ('./x.object') of all <remcom::rxapi::Object> entries.
    """

    out = []
    for m in RE_XML_OBJECT_ENTRY.finditer(xml_text):
        fm = re.search(r'<remcom::rxapi::String Value="([^"]+\.object)"', m.group(0))
        if fm:
            out.append(fm.group(1))
    return out


def xml_add_object(xml_text: str, template_filename: str, new_filename: str) -> str:
    """
    Inserts a copy of the <Geometry> entry of `template_filename` (e.g. the
    environment './env.object') directly after it, with the file name replaced
    by `new_filename`. Applied once per GeometryList in which the template
    occurs. Raises ValueError if the template entry is not in the XML.
    """

    count = 0

    def _dup(m):
        nonlocal count
        block = m.group(0)
        if ('Value="{}"'.format(template_filename)) not in block:
            return block
        count += 1
        copy = block.replace('Value="{}"'.format(template_filename),
                             'Value="{}"'.format(new_filename))
        return block + "\n" + copy

    out = RE_XML_OBJECT_ENTRY.sub(_dup, xml_text)
    if count == 0:
        raise ValueError("geometry entry {!r} not found in XML".format(template_filename))
    return out


def setup_add_object_feature(setup_text: str, template_filename: str,
                             new_filename: str) -> str:
    """
    Adds an ACTIVE feature block for `new_filename` to a .setup by copying the
    feature block of `template_filename` (the environment), with a new feature
    number = FirstAvailableFeatureNumber (which is incremented). The .setup is
    what the WI GUI shows; wibatch itself only reads the XMLs.
    """

    tpl = None
    for m in RE_FEATURE_BLOCK.finditer(setup_text):
        if re.search(r"(?mi)^\s*filename\s+(?:\./)?" + re.escape(template_filename)
                     + r"\s*$", m.group(1)):
            tpl = m
            break
    if tpl is None:
        raise ValueError("feature {!r} not found in .setup".format(template_filename))

    ids = [int(x) for x in re.findall(r"(?mi)^\s*feature\s+(\d+)\s*$", setup_text)]
    fa = re.search(r"FirstAvailableFeatureNumber\s+(\d+)", setup_text)
    new_id = max([int(fa.group(1)) if fa else 0] + [i + 1 for i in ids] + [1])

    block = tpl.group(1)
    block = re.sub(r"(?mi)^(\s*feature\s+)\d+(\s*)$",
                   lambda g: g.group(1) + str(new_id) + g.group(2), block, count=1)
    block = re.sub(r"(?mi)^(\s*filename\s+(?:\./)?)" + re.escape(template_filename)
                   + r"(\s*)$",
                   lambda g: g.group(1) + new_filename + g.group(2), block, count=1)
    block = RE_ACTIVE_LINE.sub("active", block, count=1)

    out = setup_text[:tpl.end(1)] + "\n" + block + setup_text[tpl.end(1):]
    if fa:
        out = re.sub(r"FirstAvailableFeatureNumber\s+\d+",
                     "FirstAvailableFeatureNumber {}".format(new_id + 1), out, count=1)
    return out


# ---------------------------------------------------------------------------
# Voxelgrid file names (shared by blockage_detection.py and
# los_nlos_classification.py, so both label sets use identical keys)
# ---------------------------------------------------------------------------
def voxelgrid_names(frames, vg_root=None) -> list:
    """
    frames : iterable of (minute, global_frame)
    vg_root: voxelgrid root folder (default cfg.LIDAR_VOXELGRID_DIR; blockage
             detection passes the tagged folder in re-scan mode)

    Returns the voxelgrid .txt file name for every frame, in the same order.
    """

    vg_root = Path(vg_root) if vg_root is not None else cfg.LIDAR_VOXELGRID_DIR
    cache = {}
    out = []
    for sm, fr in frames:
        if sm not in cache:
            names = {}
            d = vg_root / cfg.minute_folder_name(sm)
            if d.is_dir():
                for p in sorted(d.glob("scan_*_cam_*.txt")):
                    # 'scan_<exp>_cam_<...>.txt' -> '<exp>'
                    exp_name = p.name[len("scan_"):p.name.index("_cam_")]
                    names.setdefault(exp_name, p.name)
            cache[sm] = names
        exp = cfg.experiment_name(sm, fr)
        out.append(cache[sm].get(exp, "scan_{}_cam_100000.txt".format(exp)))
    return out

# ---------------------------------------------------------------------------
# Antenna interpolation (Python version of linear_beam_pattern_interpolation.m)
# ---------------------------------------------------------------------------
def _lbpi_azimuth_indices(phi: np.ndarray) -> tuple:
    """
    Computes the interpolation indices and weights for the azimuth lookup.

    Original MATLAB (linear_beam_pattern_interpolation.m):
      - the pattern vector is 1x361, MATLAB index 1..361 == phi -180..180 deg
      - for phi + 181 it interpolates linearly between floor and floor + 1
      - wrap-around for indices outside 1..361 with +/-360

    Returns 0-based Python indices.
    """

    phi = np.asarray(phi, dtype=float)
    idx_frac = phi + 181.0
    min_1 = np.floor(idx_frac).astype(int)         # MATLAB 1-based
    max_1 = min_1 + 1
    w_max = idx_frac - min_1                       # (0..1)
    w_min = 1.0 - w_max

    # Wrap-around exactly as in the original
    max_1 = np.where(max_1 >= 362, max_1 - 360, max_1)
    max_1 = np.where(max_1 <= 0,   max_1 + 360, max_1)
    min_1 = np.where(min_1 >= 362, min_1 - 360, min_1)
    min_1 = np.where(min_1 <= 0,   min_1 + 360, min_1)

    return (min_1 - 1), (max_1 - 1), w_min, w_max


def linear_beam_pattern_interpolation_1d(pattern_1d: np.ndarray,
                                          phi: np.ndarray) -> np.ndarray:
    """
    TX case: pattern_1d shape (361,). Vectorized over phi.
    """

    min_0, max_0, w_min, w_max = _lbpi_azimuth_indices(phi)
    return w_min * pattern_1d[min_0] + w_max * pattern_1d[max_0]


def linear_beam_pattern_interpolation_3d(pattern_2d: np.ndarray,
                                         phi: np.ndarray,
                                         rx_el: np.ndarray,
                                         rx_elevation_turntable: float) -> np.ndarray:
    """
    RX case: pattern_2d shape (181, 361). Rows = elevation, columns = azimuth.
    Original MATLAB: pattern_3d(91 - round(rx_el) + RX_tt, :)  (1-based)
    """

    pattern_2d = np.asarray(pattern_2d, dtype=float)
    rx_el = np.asarray(rx_el, dtype=float)

    # Select the elevation row per ray
    rx_el_i = np.round(rx_el).astype(int)
    row_1 = 91 - rx_el_i + int(round(rx_elevation_turntable))   # MATLAB 1-based
    row_1 = np.clip(row_1, 1, pattern_2d.shape[0])
    row_0 = row_1 - 1                                            # -> 0-based

    # Fancy indexing: take the matching row for every ray -> (n_rays, 361)
    selected = pattern_2d[row_0, :]

    # Azimuth interpolation within the selected rows
    min_0, max_0, w_min, w_max = _lbpi_azimuth_indices(phi)
    n = len(phi)
    ray_idx = np.arange(n)
    vals_min = selected[ray_idx, min_0]
    vals_max = selected[ray_idx, max_0]
    return w_min * vals_min + w_max * vals_max


# ---------------------------------------------------------------------------
# Beam pair RSS (port of get_beam_pair_RSS.m, Simon Haeger 2020)
# ---------------------------------------------------------------------------
def _unwrap_pattern(p):
    """
    Takes one pattern element of A_rx (object array). Some .mat files wrap it
    in an additional (1,1) ndarray - this is removed here.
    """

    while isinstance(p, np.ndarray) and p.dtype == object and p.size == 1:
        p = p.item()
    return np.asarray(p, dtype=float)


def get_beam_pair_RSS(
    TX_pattern,                    # 1D (361,) - one row of A_tx
    RX_pattern,                    # 2D (181, 361) - one cell of A_rx
    TX_az: np.ndarray,
    RX_az: np.ndarray,
    TX_el: np.ndarray,
    RX_el: np.ndarray,
    RSS_values: np.ndarray,        # in dBm
    rx_sensitivity: float,         # in dBm
    RX_elevation_turntable: float, # theta, degrees
    tx_tilt_deg: float = -10.0,    # TX tilt center (MATLAB original: -10)
    tx_tilt_halfwidth_deg: float = 15.0,   # MATLAB original: 15
    rx_tilt_halfwidth_deg: float = 45.0,   # MATLAB original: 45
):
    """
    Python version of get_beam_pair_RSS.m. Not used by the pipeline (stage 3b
    uses the vectorised emulate_phased_array);
    kept as reference implementation (used for testing verify_c3.py against).

    Steps:
      1) Keep only rays with TX elevation in [tx_tilt-hw, tx_tilt+hw]
         and RX elevation in [tt-hw, tt+hw]
      2) Antenna gains per ray via linear interpolation
      3) RSS_mW = sum_i(RSS_i_mW * gain_tx_i * gain_rx_i)
      4) Back to dBm; below cfg.RSS_CLAMP_DBM (-78 dBm) -> -174 (noise floor);
         below rx_sensitivity -> validity = 0

    Returns (rss_dBm, validity in {0, 1}).
    """

    RSS_values = np.asarray(RSS_values, dtype=float)
    if RSS_values.size == 0:
        return float("nan"), 0

    TX_az = np.asarray(TX_az, dtype=float)
    RX_az = np.asarray(RX_az, dtype=float)
    TX_el = np.asarray(TX_el, dtype=float)
    RX_el = np.asarray(RX_el, dtype=float)

    # dBm -> mW
    rss_mw = np.power(10.0, RSS_values / 10.0)

    # Filter 1: TX elevation window (original was [-25, +5] = -10 +/- 15)
    m1 = (TX_el >= tx_tilt_deg - tx_tilt_halfwidth_deg) & \
         (TX_el <= tx_tilt_deg + tx_tilt_halfwidth_deg)
    TX_az = TX_az[m1]; RX_az = RX_az[m1]
    TX_el = TX_el[m1]; RX_el = RX_el[m1]
    rss_mw = rss_mw[m1]

    # Filter 2: RX elevation window around the turntable angle (original: +/- 45)
    m2 = (RX_el >= RX_elevation_turntable - rx_tilt_halfwidth_deg) & \
         (RX_el <= RX_elevation_turntable + rx_tilt_halfwidth_deg)
    TX_az = TX_az[m2]; RX_az = RX_az[m2]
    TX_el = TX_el[m2]; RX_el = RX_el[m2]
    rss_mw = rss_mw[m2]

    if rss_mw.size == 0:
        return float("nan"), 0

    # Antenna gains (linear domain, vectorized over all remaining rays)
    tx_pat = _unwrap_pattern(TX_pattern)
    rx_pat = _unwrap_pattern(RX_pattern)

    # TX pattern is 1D (361,), RX pattern is 2D (181, 361)
    if tx_pat.ndim > 1:
        tx_pat = tx_pat.ravel()      # fallback, if (1, 361) was passed
    if rx_pat.ndim != 2:
        raise ValueError("RX_pattern must be 2D (181, 361), got: {}".format(rx_pat.shape))

    gain_tx = linear_beam_pattern_interpolation_1d(tx_pat, TX_az)
    gain_rx = linear_beam_pattern_interpolation_3d(rx_pat, RX_az, RX_el, RX_elevation_turntable)

    # Sum of the contributions in mW
    total_mw = float(np.sum(rss_mw * gain_tx * gain_rx))

    if total_mw <= 0.0:
        # log10(0) = -Inf; the original then takes the < -78 branch and gives -174
        rss_dBm = -174.0
        validity = 0
        if rss_dBm >= rx_sensitivity:
            validity = 1
        return rss_dBm, validity

    rss_dBm = 10.0 * np.log10(total_mw)

    # Noise floor: clamp values below RSS_CLAMP_DBM to -174
    if rss_dBm < cfg.RSS_CLAMP_DBM:
        rss_dBm = -174.0

    # Valid if at or above the RX sensitivity
    validity = 1 if rss_dBm >= rx_sensitivity else 0

    return float(rss_dBm), validity