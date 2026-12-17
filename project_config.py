"""
project_config.py
"""

import math
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# 1) Base-folder for the pipeline
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(r"C:\Users\Martin\Documents\Pipeline_submit")

# ---------------------------------------------------------------------------
# 2) Time and Frame parameter
# ---------------------------------------------------------------------------
FPS = 10 # Vissim trajectory rate
SECONDS_PER_MINUTE = 60 # obviously ;)
SIM_DURATION_MINUTES = 30 # max simulation duration

FRAMES_PER_MINUTE = FPS * SECONDS_PER_MINUTE
TOTAL_FRAMES = SIM_DURATION_MINUTES * FRAMES_PER_MINUTE
FRAME_NUMBER_WIDTH = len(str(TOTAL_FRAMES))

# ---------------------------------------------------------------------------
# 3) Designated time frame to be computed
# ---------------------------------------------------------------------------
START_MINUTE = 1
END_MINUTE = 2

# ---------------------------------------------------------------------------
# 4) File format of the scene
# ---------------------------------------------------------------------------
SCENE_FORMAT = "dae"

# ---------------------------------------------------------------------------
# 4b) Geographic scaling factor
# ---------------------------------------------------------------------------
# The dynamic objects (Vissim) and the static environment may lie in slightly
# differently projected coordinate systems. The horizontal scaling factor
# between both is cos(latitude): when longitudes are projected to meters, the
# east-west distance shrinks with cos(lat), because the meridians converge
# towards the poles.
#
# Change latitude for different simulation location
# Calculate factor (Cologne: cos(50.938361 deg) ~= 0.630156).
LOCATION_LATITUDE_DEG = 50.938361

# COORD_SCALE = math.cos(math.radians(LOCATION_LATITUDE_DEG))
COORD_SCALE = 1.0 # currently NOT applied

# ---------------------------------------------------------------------------
# 5) Folder structure
# ---------------------------------------------------------------------------
ASSETS_DIR          = PROJECT_ROOT / "00_assets"
VISSIM_EXPORT_DIR   = PROJECT_ROOT / "01_vissim_export"
BLENDER_SCENES_DIR  = PROJECT_ROOT / "02_blender_scenes"
LIDAR_SCANS_DIR     = PROJECT_ROOT / "03_lidar_scans"
WI_RAW_INPUT_DIR    = PROJECT_ROOT / "04_wireless_insite_raw"
WI_POST_DIR         = PROJECT_ROOT / "05_wi_postprocessing"
STEP1_DIR           = WI_POST_DIR  / "step1_matlab_read_files"
STEP2_DIR           = WI_POST_DIR  / "step2_antenna_pattern"
STEP3_DIR           = WI_POST_DIR  / "step3_bpl_matrix"
LIDAR_VOXELGRID_DIR = PROJECT_ROOT / "06_lidar_voxelgrid"

# ---------------------------------------------------------------------------
# Static imports
# ---------------------------------------------------------------------------
ENVIRONMENT_FILE    = ASSETS_DIR / "correctEnvironment.dae"
RX_BEAM_FILE        = ASSETS_DIR / "beam_patterns" / "beam_patterns_RX_pencil"  / "4x4_4beams_22.5step"  / "measrun.mat"
TX_BEAM_FILE        = ASSETS_DIR / "beam_patterns" / "beam_patterns_TX_pencil"  / "8x8_16beams_5.625step" / "measrun.mat"

COMBINED_CSV_NAME = "4_combined_by_timestep.csv"

# Vissim raw trajectory files read by VissimParser.py.
VISSIM_VEHICLE_FILE    = None
VISSIM_PEDESTRIAN_FILE = None
# Text encoding of the Vissim raw files. Undecodable bytes are replaced (only
# the numeric columns are used).
VISSIM_INPUT_ENCODING  = "utf-8"

# ---------------------------------------------------------------------------
# 6) Measurement set / p2m suffix
# ---------------------------------------------------------------------------
# Run number of the WI .p2m output files (r002 in '..._r002.p2m').
# MEAS_SET = P2M_RUN_SUFFIX - 1 is the measurement-set index in the file names
# of the post-processing stages (..._measSet<MEAS_SET>...).
P2M_RUN_SUFFIX = 2
MEAS_SET = P2M_RUN_SUFFIX - 1

# ---------------------------------------------------------------------------
# 7) Receiver- and geometry-parameters
# ---------------------------------------------------------------------------
RX_NO_OF_BEAMS = 4
RX_STEP_SIZE = 22.5
TX_NO_OF_BEAMS = 16
TX_STEP_SIZE = 5.625

assert TX_NO_OF_BEAMS * 4 * TX_STEP_SIZE == 360, "TX beam count / step size inconsistent"
assert RX_NO_OF_BEAMS * 4 * RX_STEP_SIZE == 360, "RX beam count / step size inconsistent"

X_SIZE = 39 # Number of RX locations
Y_SIZE = 1
# Number of transmitters. Only ONE TX is supported: the .p2m names (t001),
# the folder names and the BPL tables carry no TX index.
N_TX = 1
assert N_TX == 1, "only one transmitter (t001) is supported by stages 3a-4"

# Transmit power [dBm]. Must equal the transmitter 'Input power' in the WI
# master: stage 3b (like calculate_bpl_data_WI.m) does not add it, it only
# stores it as meta data; wi_create_multisim stops on a mismatch.
P_TX = 20
RX_SEN = -68
ANTENNA_GAINS = 0
RX_TILTS_DEG = (-30, 0, 30)

# Beam pair RSS values below this level are set to -174 dBm ("no signal"),
# if RSS < -78 -> -174.
RSS_CLAMP_DBM = -78.0

# ---------------------------------------------------------------------------
# 7a) Elevation windows of the beam patterns (stages 3b, 3c, 3d)
# ---------------------------------------------------------------------------
# The measured antenna patterns (measrun.mat) are azimuth cuts. A ray only
# receives beam gain if its elevation lies inside the window of the array
# (get_beam_pair_RSS.m); rays outside get NO gain. In Wireless InSite the TX
# is effectively isotropic, so these windows are the ONLY place where the
# antenna down-tilt is modelled - they describe the antenna mounting, not
# the LiDAR tilt. Elevation = 90 deg - WI zenith angle (negative = downwards).
#
#   TX window: [TX_TILT_DEG - TX_TILT_HALFWIDTH_DEG, TX_TILT_DEG + TX_TILT_HALFWIDTH_DEG]
#              original: -10 +/- 15 deg -> [-25, +5] deg departure elevation
#   RX window: [tilt - RX_TILT_HALFWIDTH_DEG, tilt + RX_TILT_HALFWIDTH_DEG]
#              for every RX turntable tilt in RX_TILTS_DEG (stage 3b)
TX_TILT_DEG           = -10.0    # center of the TX elevation filter
TX_TILT_HALFWIDTH_DEG =  15.0    # half width (filter: [tilt - hw, tilt + hw])
RX_TILT_HALFWIDTH_DEG =  45.0    # half width of the RX filter (tilt +/- hw)

# RX turntable tilt (one of RX_TILTS_DEG) whose layer is used for the BPL
# tables and, for the served-path selection of the LoS/NLoS labels (stage 3d).
BPL_RX_TILT_DEG = 0.0
assert BPL_RX_TILT_DEG in RX_TILTS_DEG, "BPL_RX_TILT_DEG must be one of RX_TILTS_DEG"

# Stage 3d: only paths inside both windows can be served by a beam pair.
# True = the 'served' path is the strongest path INSIDE the windows (same
# rule as the BPL tables)
# False = strongest path overall
LOS_APPLY_ELEVATION_WINDOW = True


def tx_elevation_window():
    """
    (min, max) departure elevation [deg] that receives TX beam gain.
    """

    return (TX_TILT_DEG - TX_TILT_HALFWIDTH_DEG, TX_TILT_DEG + TX_TILT_HALFWIDTH_DEG)


def rx_elevation_window(rx_tilt_deg=None):
    """
    (min, max) arrival elevation [deg] that receives RX beam gain for one
    turntable tilt (default: BPL_RX_TILT_DEG).
    """

    if rx_tilt_deg is None:
        rx_tilt_deg = BPL_RX_TILT_DEG
    return (rx_tilt_deg - RX_TILT_HALFWIDTH_DEG, rx_tilt_deg + RX_TILT_HALFWIDTH_DEG)


# ---------------------------------------------------------------------------
# 7b) LiDAR-Voxelgrid-Parameters (Stage 2b)
# ---------------------------------------------------------------------------
# For every frame a binary 3D-voxel-grid is created based on the .pcd files
# and saved as .txt in LIDAR_VOXELGRID_DIR/minute_<m>/.
#
# Important geometry:
# PCD points are within the LiDAR sensor coordinate system with the sensor
# at (0, 0, 0). Therefore grid must be positioned at ground level, not at
# LiDAR level, else it would just extend 1 m above and below the sensor

# User parameters (adjust here)
VOXEL_LIDAR_HEIGHT       = 5.0     # [m]  Height of the LiDAR above ground
                                   # (must match the sensor z in BlenderActions)
VOXEL_GRANULARITY        = 1.0     # [m]  Edge length of each voxel
VOXEL_HORIZONTAL_EXTENT  = 200.0   # [m]  Edge length of study area
VOXEL_VERTICAL_EXTENT    = 2.0     # [m]  Height of the study area
VOXEL_GROUND_OFFSET      = 0.05    # [m]  Height above Z=0 the grid starts
                                   # (prevents voxels blocked by the ground)

# Box-size: (horizontal, vertical, horizontal)
VOXEL_BOX_SIZE = (VOXEL_HORIZONTAL_EXTENT,
                  VOXEL_VERTICAL_EXTENT,
                  VOXEL_HORIZONTAL_EXTENT)

# ---------------------------------------------------------------------------
# World Y-up correction for the mode "none" (removing the
# sensor tilt). Ignored in the default mode "deterministic".
# ---------------------------------------------------------------------------
# Without the deterministic correction the Blensor PCD is in the LOCAL sensor
# frame. With a tilted sensor the local Y axis is not exactly world-up - a
# measured tilt of ~10 deg (ground falls towards -Z) is typical. Without a
# correction, distant ground points end up higher in the visualization than
# close ones, and distant pedestrians slip out of the 2 m high voxel box.
#
# Recommended workflow (mode "none" only):
#   SENSOR_ROTATION_DEG = None
#   VOXEL_FLIP_X/Z = only set to True if the scene still looks mirrored
#                    laterally or in depth after the auto alignment.
SENSOR_ROTATION_DEG      = None    # (rx, ry, rz) in degrees as fallback, or None
VOXEL_FLIP_X             = False   # negate the X column (mirror left/right)
VOXEL_FLIP_Z             = False   # negate the Z column (mirror front/back)

# Vertical center of the grid in the LiDAR sensor coordinate system.
# Assumption: PCD Y points UP (positive Y = higher than the sensor).
# So the ground is at Y = -VOXEL_LIDAR_HEIGHT, and the grid center moves up
# by (GROUND_OFFSET + VERTICAL_EXTENT/2).
# If the visualization shows the grid "above" instead of "below" the sensor,
# invert the sign.
_voxel_vertical_origin = (-VOXEL_LIDAR_HEIGHT
                          + VOXEL_GROUND_OFFSET
                          + VOXEL_VERTICAL_EXTENT / 2.0)

# ---------------------------------------------------------------------------
# Ground/tilt correction: mode
# ---------------------------------------------------------------------------
# "deterministic": BlenderActions scans with the ROTATION of the exact sensor
#                  pose as world_transformation, so the points are
#                  sensor-centered and world-aligned. lidar_to_voxelgrid only
#                  maps Z-up -> Y-up. No guessing - ground exactly flat, real
#                  terrain kept, consistent frame by frame. RECOMMENDED.
#                  Needs no run_meta.json.
# "none":          no correction.
GROUND_ALIGN_MODE = "deterministic"


# Origin of the voxel grid: horizontally centered on the LiDAR, vertically
# at the ground.
VOXEL_ORIGIN = (0.0, _voxel_vertical_origin, 0.0)

# List of voxel grid centers, if several grids per frame are wanted
# (e.g. one per receiver position).
VOXEL_CENTERS = [VOXEL_ORIGIN]

# Mirror the y axis (mode "none" only). In the current Blensor
# output the Y axis already points up (positive Y = higher than the sensor,
# negative Y = lower); so NO flip is needed. If a setup ever delivers it
# differently (ground at positive Y), set this to True AND invert the sign in
# _voxel_vertical_origin.
VOXEL_FLIP_Y = False

# Additionally to the .txt create a visualization (format see below).
# Single PCDs can also be visualized ad hoc:
#   python lidar_to_voxelgrid.py --visualize <path/to/scan.pcd>
VOXEL_VISUALIZE = True

# Format of the visualization in batch mode
#   "matlab" -> .mat + .m  (interactive in MATLAB, with pan/tilt/zoom)
#   "png"    -> static snapshot
#   "both"   -> both
VOXEL_VISUALIZE_FORMAT = "matlab"

# Blensor writes TWO point clouds per scan: '<scan>00000.pcd' (ideal) and
# '<scan>_noisy00000.pcd' (with the sensor noise model). The labels and
# voxelgrid_names() use the ideal scan.
# False = voxelize only the ideal scans
# True = also voxelize the noisy scans.
VOXEL_INCLUDE_NOISY_PCD = False

# Parallel processes for the voxelization. Stage 2b runs WHILE Blender
# (BLENDER_PARALLEL_JOBS workers) produces the next minute, so this is kept
# well below the CPU count. 1 = sequential (debugging).
VOXEL_PARALLEL_JOBS = 10

# Element order of the flat voxel grid .txt (grid shape (h1, h2, vertical)):
#   "F": column-major, the first axis varies fastest - identical to MATLAB's
#        grid(:) - files interchangeable with the MATLAB output.
#   "C": row-major (NumPy default), the vertical axis varies fastest.
# The ML data loader has to reshape the line with the SAME order.
VOXEL_FLATTEN_ORDER = "F"
assert VOXEL_FLATTEN_ORDER in ("F", "C"), "VOXEL_FLATTEN_ORDER must be 'F' or 'C'"


# ---------------------------------------------------------------------------
# 7c) Blockage-Detection-Parameters (Stage 4)
# ---------------------------------------------------------------------------
# Output folder for the blockage labels (one CSV per RX position).
BLOCKAGE_LABELS_DIR = PROJECT_ROOT / "07_blockage_labels"

# RLF threshold in dBm. Frames below this RSS value (or with RSS == 0) count
# as blocked. -82.6 is the mmWave default value of the MATLAB template
BLOCKAGE_RLF_THRESHOLD_DBM = -82.6

# How many of the best BPLs per RX are extracted from the reference?
BLOCKAGE_N_BEST_BPL_TO_CHECK = 10
# Which of them is observed? 1 = the best (default), 2 = the second best, ...
BLOCKAGE_N_BPL_TO_CONSIDER = 1

# Reference ("serving") BPL per RX position:
#   "obstacle_free": strongest BPL of an obstacle-free ray tracing of the
#                    environment only (reference_bpl.py).
#   "first_frame":   strongest BPL of the first available frame
BLOCKAGE_REFERENCE = "obstacle_free"

# Optional tag of a re-scan (blockage_detection.py only): with a tag the
# folders <STEP3_DIR>_<tag>, <06_lidar_voxelgrid>_<tag> and
# <07_blockage_labels>_<tag> are used. None = the default folders. Can also be
# set per call with 'blockage_detection.py --rescan-tag <tag>'.
RESCAN_TAG = None

# ---------------------------------------------------------------------------
# 8) Wireless InSite setup
# ---------------------------------------------------------------------------
WI_BATCH_EXE = Path(r"C:\Program Files\Remcom\Wireless InSite 3.4.4\bin\calc\wibatch.exe")
WI_LICENSE = "25000@bowie"
WI_STUDY_AREA_NAME = "x3d"
WI_MASTER_PROJECT_NAME = "_master"
# On Windows a ProcessPoolExecutor accepts at most 61 workers
WI_PARALLEL_JOBS = 30

# Master layout: the master contains ONLY the static environment (one
# active .object). The frame objects EXPERIMENT<m>_<n>.object contain ONLY the
# pedestrians and vehicles; wi_create_multisim adds them to every per-frame
# project next to the environment (.setup feature + geometry entry in the
# study-area XMLs) -> environment and dynamic objects are both active.
WI_DYNAMIC_PREFIXES = ("pedestrian_", "vehicle_")

# Obstacle-free reference (BLOCKAGE_REFERENCE = "obstacle_free"):
# WI project = master (environment only, no pedestrians or vehicles),
# ray-traced once; post-processed like a frame.
WI_REFERENCE_NAME = "REFERENCE"
WI_REFERENCE_DIR  = WI_RAW_INPUT_DIR / "_reference"
REFERENCE_DIR     = WI_POST_DIR / "reference"


# ===========================================================================
# 9) BlenSor setup
# ===========================================================================
# Path to the Blender-Executable INSIDE the Blensor-Installation
BLENSOR_EXE = Path(r"C:\Users\Martin\Downloads\Blensor-1.0.18-Blender-2.79-Winx64\blender.exe")

BLENDER_PARALLEL_JOBS = 10


# ===========================================================================
# 10) Naming helper for consistent frame and folder naming scheme
# ===========================================================================
# Every per-frame file and folder is named '<FRAME_NAME_PREFIX><minute>_<NNNNN>'
# (scenes, WI objects and projects, p2m, scans, voxel grids). This is the ONLY
# place where the scheme is defined; all stages use the helpers below.
# wi_run_simulations.ps1 receives the prefix from run_pipeline.py.
FRAME_NAME_PREFIX = "EXPERIMENT"
# Regular expression of a frame name (without file extension)
FRAME_NAME_PATTERN = re.escape(FRAME_NAME_PREFIX) + r"\d+_\d+"


def is_frame_name(stem):
    """
    True if `stem` (file or folder name without extension) is a frame name
    like 'EXPERIMENT2_00601'.
    """

    return re.fullmatch(FRAME_NAME_PATTERN, stem) is not None


def frame_glob(minute="*", suffix=""):
    """
    Glob pattern of the frame names of one minute (default: all minutes),
    e.g. frame_glob(2, ".dae") -> 'EXPERIMENT2_*.dae'.
    """

    return "{}{}_*{}".format(FRAME_NAME_PREFIX, minute, suffix)


def frame_number_str(global_frame):
    """
    Global frame-number as zero-padded string (width = FRAME_NUMBER_WIDTH).
    """

    return str(int(global_frame)).zfill(FRAME_NUMBER_WIDTH)


def minute_of_frame(global_frame):
    """
    Calculates the minute for a global Frame-Number.
    """

    return (int(global_frame) - 1) // FRAMES_PER_MINUTE + 1


def frame_in_minute(global_frame):
    """
    Frame-Number inside one Minute (between 1 and FRAMES_PER_MINUTE).
    """

    return (int(global_frame) - 1) % FRAMES_PER_MINUTE + 1


def global_frame_from_simsec(simsec):
    """
    Vissim-simulation second -> global Frame-Number.
    """

    return int(round(float(simsec) * FPS))


def experiment_name(minute, global_frame):
    """
    Builds experiment name 'EXPERIMENT<minute>_<NNNNN>'.
    """

    return "{}{}_{}".format(FRAME_NAME_PREFIX, int(minute), frame_number_str(global_frame))


def minute_folder_name(minute):
    """
    Builds minute name 'minute_<N>'.
    """

    return "minute_{}".format(int(minute))


# Multi-sim specific helpers
def minute_dir(minute):
    """
    Path to minute folder inside 04_wireless_insite_raw/.
    """

    return WI_RAW_INPUT_DIR / minute_folder_name(minute)


def master_project_dir():
    """
    Path to one common WI-Master project folder.
    """

    return WI_RAW_INPUT_DIR / WI_MASTER_PROJECT_NAME

# Also as constant
MASTER_PROJECT_DIR = master_project_dir()


def master_setup_path():
    """
    Path to the WI-Master setup-file.
    """

    return master_project_dir() / (WI_MASTER_PROJECT_NAME + ".setup")

# Also as constant
MASTER_SETUP_PATH  = master_setup_path()


def experiment_dir(minute, global_frame):
    """
    Path to the per-frame WI project/output folder.
    """

    return minute_dir(minute) / experiment_name(minute, global_frame)


def frame_range_for_minute(minute):
    """
    (start_frame, end_frame) - global frames of the given minute.
    """

    start = (int(minute) - 1) * FRAMES_PER_MINUTE + 1
    end = int(minute) * FRAMES_PER_MINUTE
    return start, end


# ===========================================================================
# 11) CLI helper - so that every stage can be started on its own
# ===========================================================================
def parse_cli_minute_range(description=""):
    """
    Reads from sys.argv:
        --minute N           -> processes exactly minute N (start=end=N)
        --start-minute N     -> overrides START_MINUTE
        --end-minute M       -> overrides END_MINUTE
    Without arguments: uses START_MINUTE..END_MINUTE from this file.

    Returns (start, end). Used in the main() of a stage, so that
    `python <stage>.py --minute 1` processes "only minute 1".
    """

    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument("-m", "--minute", type=int, default=None,
                   help="Process exactly this one minute "
                        "(short for --start-minute N --end-minute N).")
    p.add_argument("-s", "--start-minute", type=int, default=None,
                   help="Start minute (otherwise project_config.START_MINUTE).")
    p.add_argument("-e", "--end-minute", type=int, default=None,
                   help="End minute (otherwise project_config.END_MINUTE).")
    args = p.parse_args()

    if args.minute is not None:
        return args.minute, args.minute
    s = args.start_minute if args.start_minute is not None else START_MINUTE
    e = args.end_minute   if args.end_minute   is not None else END_MINUTE
    return s, e