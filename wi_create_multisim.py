"""
wi_create_multisim.py  -  Stage 2.5b (Multi-Sim)
-------------------------------------------------

From the common master WI project (ONLY the environment, see
wi_bulk_import.py) one WI project is created PER FRAME:
    EXPERIMENT<m>_<NNNNN>/
        EXPERIMENT<m>_<NNNNN>.setup            (environment + frame object active)
        EXPERIMENT<m>_<NNNNN>.<StudyArea>.xml
        EXPERIMENT<m>_<NNNNN>.X3DGeometry.xml
        EXPERIMENT<m>_<NNNNN>.txrx
        EXPERIMENT<m>_<NNNNN>.vw
        EXPERIMENT<m>_<NNNNN>.object           (written by wi_bulk_import.py,
                                                pedestrians + vehicles only)
        <environment>.object / .city           (copy of the master environment)

The frame object is ADDED next to the environment:
  * .setup: copy of the environment feature block with the frame object's
    file name, a new feature number and state 'active' (what the GUI shows),
  * <StudyArea>.xml and X3DGeometry.xml: copy of the environment's
    <Geometry><remcom::rxapi::Object> entry with the frame object's file name
    (what wibatch traces; see wi_utils.xml_add_object).
Frames without an .object (no scene exported) get no project at all, so
wibatch skips them instead of failing on them.

create_reference_project() builds the obstacle-free reference project
(the master as it is = environment only) for the blockage reference.

These folders are located DIRECTLY in <PROJECT_ROOT>\\04_wireless_insite_raw\\
minute_<m>\\ - so wibatch.exe later writes the .p2m files exactly where
prepare_wi_output.py looks for them.

Parallelized with a ProcessPoolExecutor (WI_PARALLEL_JOBS workers).
"""

from __future__ import annotations

import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import project_config as cfg

from wi_utils import (RE_FEATURE_BLOCK, geometry_features, is_outdated,
                      read_text_keep, setup_add_object_feature,
                      write_text_keep, xml_add_object, xml_object_filenames)


# ===========================================================================
# Regex patterns for the setup format
# ===========================================================================
# Every frame object written by the pipeline (EXPERIMENT<m>_<n>.object) -
# deliberately across ALL minutes: the master is shared by all minutes
RE_FRAME_OBJECT = re.compile(
    r"(?mi)^\s*filename\s+(?:.*[\\/])?" + cfg.FRAME_NAME_PATTERN + r"\.object\s*$"
)
# Transmitter input power in the study-area XML:
#   <Transmitter> ... <InputPower><remcom::rxapi::Double Value="0"/></InputPower>
RE_TX_INPUT_POWER = re.compile(
    r'<InputPower>\s*<remcom::rxapi::Double Value="([-+0-9.eE]+)"')
# 'filename ./<name>' lines of a .setup (geometry files to provide per frame)
RE_FILENAME = re.compile(r"(?mi)^\s*filename\s+(?:\./)?([^\s/\\]+)\s*$")


# ===========================================================================
# Setup file manipulation
# ===========================================================================
def _strip_frame_features(text: str) -> str:
    """
    Removes all frame features (EXPERIMENT<m>_<n>.object) from a .setup text
    - an old master may still contain one feature per frame from the former
    bulk import. Non-frame features (the environment) stay unchanged.
    """

    out_parts: list[str] = []
    last = 0
    for m in RE_FEATURE_BLOCK.finditer(text):
        out_parts.append(text[last:m.start(1)])
        last = m.end(1)
        if not RE_FRAME_OBJECT.search(m.group(1)):
            out_parts.append(m.group(1))
    out_parts.append(text[last:])
    return "".join(out_parts)


def frame_setup(master_setup: str, env_object: str, frame_object: str) -> str:
    """
    Per-frame .setup: master without old frame features + one ACTIVE
    feature for the frame object (copied from the environment feature).
    """

    return setup_add_object_feature(_strip_frame_features(master_setup),
                                    env_object, frame_object)


def frame_xml(master_xml: str, env_xml_ref: str, frame_object: str) -> str:
    """
    Per-frame XML: the environment's geometry entry duplicated for the
    frame object ('./EXPERIMENT<m>_<n>.object').
    """

    return xml_add_object(master_xml, env_xml_ref, "./" + frame_object)


# ===========================================================================
# Worker (runs in the process pool)
# ===========================================================================
_TEMPLATE_CACHE = {}  # filled via _init_worker()


def _init_worker(payload: dict) -> None:
    """
    Called once per worker process, caches the shared data.
    """

    global _TEMPLATE_CACHE
    _TEMPLATE_CACHE = payload


def _process_frame(global_frame: int) -> str:
    """
    Processes a single frame in the worker process. Returns a status line
    starting with OK / WARN / MISS.
    """

    p = _TEMPLATE_CACHE
    minute       = p["minute"]
    setup_text   = p["setup_text"]
    xml_text     = p["xml_text"]
    x3d_text     = p["x3d_text"]
    txrx_path    = Path(p["txrx_path"])  if p["txrx_path"]  else None
    vw_path      = Path(p["vw_path"])    if p["vw_path"]    else None
    master_dir   = Path(p["master_dir"])
    minute_dir   = Path(p["minute_dir"])
    env_object   = p["env_object"]
    env_xml_ref  = p["env_xml_ref"]      # same, as written in the XMLs ('./...')
    master_stem  = p["master_stem"]      # e.g. '_master'
    study_area   = p["study_area"]

    # Target names for this frame
    exp_name = cfg.experiment_name(minute, global_frame)
    target_object_filename = exp_name + ".object"
    target_folder = minute_dir / exp_name

    # No frame object -> no scene was exported for this frame
    if not (target_folder / target_object_filename).is_file():
        return f"MISS {exp_name} (no {target_object_filename} -> no project)"

    # 1) per-Frame .setup: environment + frame object, both active
    patched_setup = frame_setup(setup_text, env_object, target_object_filename)
    # Replace the project name in the setup-internal paths
    patched_setup = patched_setup.replace(master_stem + ".", exp_name + ".")
    write_text_keep(target_folder / f"{exp_name}.setup", patched_setup)

    # 2) per-Frame Study-Area-XML: project name (output prefix, database,
    #    cache file) + geometry entry of the frame object next to the environment
    if xml_text:
        patched_xml = frame_xml(xml_text.replace(master_stem, exp_name),
                                env_xml_ref, target_object_filename)
        write_text_keep(target_folder / f"{exp_name}.{study_area}.xml", patched_xml,
                        crlf=True)

    # 3) per-Frame X3DGeometry.xml (cache job, same geometry list)
    if x3d_text:
        patched_x3d = frame_xml(x3d_text.replace(master_stem, exp_name),
                                env_xml_ref, target_object_filename)
        write_text_keep(target_folder / f"{exp_name}.X3DGeometry.xml", patched_x3d,
                        crlf=True)

    # 4) txrx and vw: copied unchanged under the frame name
    if txrx_path and txrx_path.is_file():
        out = target_folder / f"{exp_name}.txrx"
        shutil.copy2(str(txrx_path), str(out))
    if vw_path and vw_path.is_file():
        out = target_folder / f"{exp_name}.vw"
        shutil.copy2(str(vw_path), str(out))

    # 5) Geometry files referenced by the per-frame setup. WI looks for
    #    'filename ./xyz.<ext>' relative to the setup working directory.
    geom_extensions = {".object", ".city"}
    referenced = sorted(set(RE_FILENAME.findall(patched_setup)))

    missing = []
    for ref_name in referenced:
        if Path(ref_name).suffix.lower() not in geom_extensions:
            continue
        dst = target_folder / ref_name
        if ref_name == target_object_filename:
            continue                     # checked at the top of this function
        src = master_dir / ref_name
        if not src.is_file():
            missing.append(ref_name)
        elif is_outdated(src, dst):
            shutil.copy2(str(src), str(dst))

    if missing:
        return f"WARN {exp_name} (geometry files missing: {missing})"
    return f"OK   {exp_name}"


# ===========================================================================
# Main flow per minute
# ===========================================================================
def _load_master(verbose: bool = True):
    """
    Reads the master companion files and checks the master layout.
    Returns a dict with the texts/paths, or None after printing the problem.

    Checked once here (instead of failing in every worker):
      * the master contains exactly ONE active environment .object and no
        frame object (pedestrians/vehicles never belong into the master),
      * the environment is compiled into the study XMLs (only ACTIVE features
        are - activating it only in a per-frame .setup would not help, the
        XMLs are written by the WI GUI when the master is saved).
    """

    master_dir   = cfg.MASTER_PROJECT_DIR        # ONE common master
    master_setup = cfg.MASTER_SETUP_PATH
    study_area   = cfg.WI_STUDY_AREA_NAME

    if not master_setup.is_file():
        print(f"ERROR: {master_setup} not found.")
        return None

    master_stem = master_setup.stem  # usually '_master'
    setup_text = read_text_keep(master_setup)

    xml_tpl = master_dir / f"{master_stem}.{study_area}.xml"
    if not xml_tpl.is_file():
        print(f"ERROR: study area XML missing: {xml_tpl}")
        return None
    xml_text = read_text_keep(xml_tpl)
    x3d_tpl = master_dir / f"{master_stem}.X3DGeometry.xml"
    x3d_text = read_text_keep(x3d_tpl) if x3d_tpl.is_file() else ""

    # Environment = active .object feature that is not a frame object
    env = [n for n, a in geometry_features(setup_text)
           if a and n.lower().endswith(".object")
           and not cfg.is_frame_name(Path(n).stem)]
    if len(env) != 1:
        print(f"ERROR: the master must contain exactly ONE active environment .object, "
              f"found: {env or 'none'}.")
        print("       Check in the WI GUI (environment active) and save.")
        return None
    env_object = env[0]

    # Geometry entries the GUI compiled into the XMLs
    xml_refs = xml_object_filenames(xml_text)
    env_refs = [r for r in xml_refs if Path(r).name == env_object]
    frame_refs = [r for r in xml_refs if cfg.is_frame_name(Path(r).stem)]
    if not env_refs:
        print(f"ERROR: '{env_object}' is not in {xml_tpl.name}. Activate the")
        print("       environment in the WI GUI and save the master.")
        return None
    if frame_refs:
        print(f"ERROR: {xml_tpl.name} still contains frame objects {frame_refs}.")
        print("       Deactivate/remove them in the master and save - otherwise")
        print("       they would be traced in EVERY frame.")
        return None
    if x3d_text and env_refs[0] not in xml_object_filenames(x3d_text):
        print(f"ERROR: '{env_object}' missing in {x3d_tpl.name} (save the master again).")
        return None

    # Transmit power: stage 3b - like calculate_bpl_data_WI.m - uses the
    # received powers from WI as they are (Power_dBm = power + antenna_gains);
    # P_TX = 20 is only stored as metadata in meas_tuple.p_tx. The transmit
    # power therefore has to be set IN WIRELESS INSITE (transmitter "Input
    # power").
    tx_powers = sorted({float(v) for v in RE_TX_INPUT_POWER.findall(xml_text)})
    if not tx_powers:
        print(f"WARNING: no transmitter InputPower found in {xml_tpl.name}.")
    elif any(abs(pw - cfg.P_TX) > 1e-6 for pw in tx_powers):
        print(f"ERROR: transmitter power in the master = {tx_powers} dBm, "
              f"project_config.P_TX = {cfg.P_TX} dBm.")
        print(" Set the transmitter 'Input power' to P_TX in the WI GUI and")
        print(" save the master (or adjust P_TX). Stage 3b does not add")
        print(" P_TX - like calculate_bpl_data_WI.m.")
        return None

    if verbose:
        print(f" Master:       {master_stem}.setup")
        print(f" Environment:  {env_object}  (active, in the master)")
        print(" Per frame:    + EXPERIMENT<m>_<n>.object (pedestrians/vehicles)")

    txrx_tpl = master_dir / f"{master_stem}.txrx"
    vw_tpl   = master_dir / f"{master_stem}.vw"
    return {
        "setup_text": setup_text,
        "xml_text": xml_text,
        "x3d_text": x3d_text,
        "txrx_path": str(txrx_tpl) if txrx_tpl.is_file() else None,
        "vw_path":   str(vw_tpl)   if vw_tpl.is_file()   else None,
        "master_dir": str(master_dir),
        "env_object": env_object,
        "env_xml_ref": env_refs[0],
        "master_stem": master_stem,
        "study_area": study_area,
    }


def process_minute(sim_min: int) -> bool:
    """
    Creates the per-frame projects of one minute. Returns False if the
    master is not usable (run_pipeline then stops this minute).
    """

    print(f"\n=== Multi-Sim Setup: Minute {sim_min} ===")

    master = _load_master()
    if master is None:
        return False

    # Frame range of this minute
    start_frame, end_frame = cfg.frame_range_for_minute(sim_min)
    n_frames = end_frame - start_frame + 1
    print(f" Frames:       {start_frame} .. {end_frame}  ({n_frames} frames)")
    print(f" Parallel:     {cfg.WI_PARALLEL_JOBS} workers")

    # Worker payload (copied into every process)
    payload = dict(master, minute=sim_min, minute_dir=str(cfg.minute_dir(sim_min)))

    start_time = time.time()
    ok = warn = miss = 0
    with ProcessPoolExecutor(max_workers=cfg.WI_PARALLEL_JOBS,
                             initializer=_init_worker,
                             initargs=(payload,)) as ex:
        for res in ex.map(_process_frame, range(start_frame, end_frame + 1),
                          chunksize=10):
            if res.startswith("OK"):
                ok += 1
            elif res.startswith("MISS"):
                miss += 1                # frame without scene -> no project
            else:
                warn += 1
                print(f"  {res}")
            if (ok + warn + miss) % 100 == 0:
                print(f"  ... {ok + warn + miss}/{n_frames}")

    print(f" Done: {ok} OK, {warn} warning(s), {miss} without frame object "
          f"({time.time()-start_time:.1f}s)")
    if ok == 0:
        print("ERROR: not a single frame project was created.")
        return False
    return True


def create_reference_project() -> Path:
    """
    Obstacle-free reference project in cfg.WI_REFERENCE_DIR:
    master .setup/XMLs/.txrx/.vw renamed to cfg.WI_REFERENCE_NAME
    """

    master = _load_master(verbose=False)
    if master is None:
        raise RuntimeError("master not usable - see messages above")

    name = cfg.WI_REFERENCE_NAME
    master_stem = master["master_stem"]
    out_dir = Path(cfg.WI_REFERENCE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    setup = _strip_frame_features(master["setup_text"])
    setup = setup.replace(master_stem + ".", name + ".")
    write_text_keep(out_dir / f"{name}.setup", setup)

    study_xml = out_dir / f"{name}.{master['study_area']}.xml"
    write_text_keep(study_xml, master["xml_text"].replace(master_stem, name), crlf=True)
    if master["x3d_text"]:
        write_text_keep(out_dir / f"{name}.X3DGeometry.xml",
                        master["x3d_text"].replace(master_stem, name), crlf=True)
    for key, ext in (("txrx_path", ".txrx"), ("vw_path", ".vw")):
        if master[key]:
            shutil.copy2(master[key], str(out_dir / f"{name}{ext}"))

    # Geometry: the environment, refreshed if the master file is newer
    master_dir = Path(master["master_dir"])
    for ref_name in sorted(set(RE_FILENAME.findall(setup))):
        if Path(ref_name).suffix.lower() in (".object", ".city"):
            src, dst = master_dir / ref_name, out_dir / ref_name
            if not src.is_file():
                raise FileNotFoundError(f"master geometry missing: {src}")
            if is_outdated(src, dst):
                shutil.copy2(str(src), str(dst))
    return study_xml


def main() -> None:
    for sim_min in range(cfg.START_MINUTE, cfg.END_MINUTE + 1):
        process_minute(sim_min)


if __name__ == "__main__":
    main()
