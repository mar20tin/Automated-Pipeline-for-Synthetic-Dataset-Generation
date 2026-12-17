# Pipeline usage

This document describes how the pipeline needs to be set up and run. The steps are listed in the order in which they have to be carried out.

## 1 Overview

For every frame of the traffic simulation, the pipeline produces two data sets that belong together:

1. a LiDAR scan of the scene, converted into a voxelgrid (ML input)
2. a ray tracing of the same scene at 28 GHz, converted into beam pair link (BPL) tables and labels (ML target).

The processing chain is:

| Stage | Script | Tool | Result |
|---|---|---|---|
| 1 | `VissimParser.py` | Python | combined trajectory CSV |
| 2 | `launch_blender.py` -> `BlenderActions.py` | Blender 2.79 / BlenSor | scene file (.dae) and LiDAR scan (.pcd) per frame |
| 2b | `lidar_to_voxelgrid.py` | Python | voxelgrid (.txt) per frame |
| 2.5a | `wi_bulk_import.py` | Python | Wireless InSite object (.object) per frame |
| 2.5b | `wi_create_multisim.py` | Python | Wireless InSite project per frame |
| 2.5c | `wi_run_simulations.ps1` | PowerShell / wibatch | ray tracing results (.p2m) per frame |
| 3a | `prepare_wi_output.py` | Python | path data (.mat) per frame |
| 3b | `calculate_bpl_data_wi.py` | Python | RSS of all beam pairs per RX position |
| 3c | `beam_pair_link_evaluation.py` | Python | BPL table per frame |
| 3d | `los_nlos_classification.py` | Python | LoS/NLoS labels |
| 4 | `reference_bpl.py`, `blockage_detection.py` | Python / wibatch | blockage labels |

`run_pipeline.py` runs stages 2 to 4 automatically, except stage 3d. Blender works as producer in the background: as soon as all frames of one minute are exported and scanned, it writes a `_DONE.marker`, and the Wireless InSite chain processes this minute while Blender already works on the next one.

The time axis is divided into minutes. With `FPS = 10` one minute contains 600 frames. The frames are numbered globally (minute 1: frames 1 to 600, minute 2: frames 601 to 1200, and so on) and named `EXPERIMENT<minute>_<frame>`, e.g. `EXPERIMENT2_00601`.

## 2 Requirements

The pipeline runs on Windows only, as Wireless InSite (`wibatch.exe`) and the PowerShell script are Windows tools.

- Wireless InSite 3.4.4 with `wibatch.exe` and access to a license server
- BlenSor 1.0.18 (Blender 2.79, Python 3.5 inside Blender)
- Python 3.8 or newer with `numpy`, `scipy`, `pandas`, `pycollada` and `matplotlib`
- PTV Vissim for the traffic simulation
- the measured beam patterns `measrun.mat` for TX and RX (paths in `project_config.py`, section "Static imports")

All Python scripts are started in a normal Python console from the pipeline folder, not inside Blender.

> [!Note]
> The pipeline and its data should be on a local drive of the computer that runs it.
> Drives that were connected via USB repeatedly experienced corrupted files!

## 3 Folder structure

All paths are derived from `PROJECT_ROOT` in `project_config.py`:

```
<PROJECT_ROOT>
├── 00_assets                  environment file, beam patterns
├── 01_vissim_export           Vissim raw files and combined CSV
├── 02_blender_scenes          minute_<m>/EXPERIMENT<m>_<NNNNN>.dae, _DONE/_FAILED markers
├── 03_lidar_scans             minute_<m>/scan_*.pcd, run_meta.json
├── 04_wireless_insite_raw     _master, _reference, minute_<m>/EXPERIMENT<m>_<NNNNN>/
├── 05_wi_postprocessing       step1_matlab_read_files, step2_antenna_pattern, step3_bpl_matrix, reference
├── 06_lidar_voxelgrid         minute_<m>/scan_*.txt (ML input)
├── 07_blockage_labels         blockageLabelComplete_loc<N>_measSet<S>.csv
└── los_nlos_labels            losLabel_loc<N>_measSet<S>.csv
```

The folders are created by the scripts. Only `00_assets` and `01_vissim_export` have to be filled by hand.

## 4 Preparation of the environment

The environment is the static geometry of the scenario (buildings, ground, street furniture). It is used twice: Blender scans it with the LiDAR, and Wireless InSite traces the rays in it.

1. The environment must contain a ground surface. Without it the ray tracing has no ground reflections and the LiDAR scans have no ground points. The ground should lie at z = 0, because Blender places all pedestrians and vehicles with their base at z = 0 (`use_z_coordinates = False` in `BlenderActions.py`), and the voxelgrid assumes the ground at `VOXEL_LIDAR_HEIGHT` below the sensor.
2. The environment and the Vissim network must use the same coordinate system, so that the Vissim positions of the pedestrians and vehicles fit the environment without any conversion. The scaling with cos(latitude) (`LOCATION_LATITUDE_DEG`) is currently disabled in `BlenderActions.ObjectPlacer.place_row` (`scale = 1`).
3. Import the environment into Wireless InSite and remove all invalid faces there. Faces that Wireless InSite rejects could otherwise cause errors when the shifted environment is imported into the master project.
4. Save the cleaned geometry as COLLADA file `00_assets/correctEnvironment.dae` (`ENVIRONMENT_FILE` in `project_config.py`).

> [!Note]
> The environment may contain negative coordinates. The shift into the positive quadrant, which avoids problems with negative coordinates in Wireless InSite, is done by the code in section 7.

## 5 Traffic simulation in PTV Vissim

1. Run the simulation in Vissim with a resolution of 0.1 s and export the trajectories (10 Hz, `FPS` in `project_config.py`).
2. The vehicle file (.fzp) needs the attributes `SIMSEC`, `NO`, `COORDFRONTX/Y/Z`, `COORDREARX/Y/Z`, `ORIENTATIONANGLE`, `HEIGHT`, `WIDTH` and `LENGTH`, with the header line starting with `$VEHICLE:`.
3. The pedestrian file (.pp) needs `SIMSEC`, `NO`, `COORDCENTX/Y/Z`, `COORDFRONTX/Y/Z` and `COORDREARX/Y/Z`, with the header line starting with `$PEDESTRIAN:`.
4. Copy both files into `01_vissim_export`. If the folder contains exactly one .fzp and one .pp file, they are found automatically. Otherwise set `VISSIM_VEHICLE_FILE` and `VISSIM_PEDESTRIAN_FILE` in `project_config.py`, or pass the paths on the command line.
5. Create the combined CSV:

   ```
   python VissimParser.py
   python VissimParser.py --vehicle traj.fzp --pedestrian traj.pp
   ```

   The result is `01_vissim_export/4_combined_by_timestep.csv` (UTF-8), sorted by `SIMSEC`, `TYPE` and `NO`. The center of a vehicle is the middle between its front and rear coordinates.
6. Optionally, check the CSV for invalid UTF-8 bytes: `python check_vissim_csv.py`. `run_pipeline.py` carries out the same check before Blender starts and also verifies that every minute from `START_MINUTE` to `END_MINUTE` contains data.

## 6 Configuration

### 6.1 `project_config.py`

| Section | Parameter | Meaning |
|---|---|---|
| 1 | `PROJECT_ROOT` | base folder of all data |
| 3 | `START_MINUTE`, `END_MINUTE` | minutes that are processed |
| 4b | `LOCATION_LATITUDE_DEG` | latitude of the scenario (only for the disabled cos(lat) scaling) |
| 5 and "Static imports" | folder names, `ENVIRONMENT_FILE`, `RX_BEAM_FILE`, `TX_BEAM_FILE` | input files |
| 6 | `P2M_RUN_SUFFIX` | number after "r" in the Wireless InSite output names (e.g. `r002`), see section 8 |
| 7 | `RX_NO_OF_BEAMS`, `TX_NO_OF_BEAMS`, step sizes | beam codebooks of the measured patterns |
| 7 | `X_SIZE` | number of receiver points in Wireless InSite |
| 7 | `P_TX` | transmit power in dBm, must equal the transmitter input power in Wireless InSite |
| 7 | `RX_SEN`, `RX_TILTS_DEG` | RX sensitivity and turntable tilts of the RX patterns |
| 7a | `TX_TILT_DEG`, `TX_TILT_HALFWIDTH_DEG`, `RX_TILT_HALFWIDTH_DEG`, `BPL_RX_TILT_DEG` | elevation windows of the beam patterns (antenna down-tilt) |
| 7b | `VOXEL_LIDAR_HEIGHT`, `VOXEL_GRANULARITY`, `VOXEL_HORIZONTAL_EXTENT`, `VOXEL_VERTICAL_EXTENT`, `VOXEL_GROUND_OFFSET` | size and position of the voxelgrid |
| 7b | `GROUND_ALIGN_MODE` | ground correction of the scans, `"deterministic"` is recommended |
| 7b | `VOXEL_INCLUDE_NOISY_PCD`, `VOXEL_VISUALIZE`, `VOXEL_PARALLEL_JOBS` | voxelization options |
| 7b | `VOXEL_FLATTEN_ORDER` | element order of the voxelgrid .txt: `"F"` = column-major like MATLAB (default), `"C"` = row-major; the ML data loader must use the same order |
| 7c | `BLOCKAGE_RLF_THRESHOLD_DBM`, `BLOCKAGE_REFERENCE` | blockage threshold (-82.6 dBm) and reference BPL |
| 8 | `WI_BATCH_EXE`, `WI_LICENSE`, `WI_STUDY_AREA_NAME`, `WI_PARALLEL_JOBS` | Wireless InSite path and number of parallel ray tracing jobs (also the worker count of the Python stages; at most 61 on Windows) |
| 9 | `BLENSOR_EXE`, `BLENDER_PARALLEL_JOBS` | BlenSor path and number of parallel Blender workers per minute |
| 10 | `FRAME_NAME_PREFIX` | prefix of all per-frame names (`EXPERIMENT`); the naming scheme is defined only here |

> [!Note]
> `VOXEL_LIDAR_HEIGHT` is set by hand and must equal the height of the LiDAR above the ground. With the ground at z = 0 this is the z value of the sensor position in `BlenderActions.py`.

### 6.2 `BlenderActions.py` (class `PipelineConfig`)

- `sensor_positions`: position of the LiDAR (gNB) in the original, unshifted coordinates of the environment. The world offset of section 7 is added internally.
- `sensor_rotation_deg`: orientation of the LiDAR. A tilted sensor is allowed: in the `"deterministic"` mode the full sensor rotation is passed to BlenSor, so the points are aligned to the world axes and the ground lies flat in the voxelgrid.
- `lidar_*`: scan parameters (rotation speed, angle resolution, maximum distance, start and end angle).
- `pedestrian_*`, `default_vehicle_*`: size of the pedestrian cylinders and the default vehicle boxes. Vehicles use `LENGTH`, `WIDTH` and `HEIGHT` from Vissim if available.
- `rescan_positions`, `rescan_tag`, `rescan_world_offset`: settings of the re-scan, see section 11.

## 7 Shifting the environment into the positive quadrant

Wireless InSite has problems with negative coordinates (especially the setting of transmitters and receivers as the first one must be at position (0, 0, 0) for further processing). Blender therefore computes a world offset from the bounding box of the environment, so that all vertices have x, y >= 0, and shifts the environment by this offset. The same offset is added to every pedestrian, every vehicle and the LiDAR position, so all objects keep their relative positions. The height is not shifted.

The shifted environment is written as `00_assets/correctEnvironment_positive_placed.dae`. It is needed for the Wireless InSite master project, so Blender has to run once before the master exists:

```
python launch_blender.py --minute <START_MINUTE>
```

The Blender output prints the offset ("environment shifted by (...)"), and `03_lidar_scans/run_meta.json` stores it as `world_offset`. This value is needed in the next section to place the transmitter.

The scenes and scans of this first run are created again by `run_pipeline.py` later.

## 8 Wireless InSite master project

All per-frame projects are copies of one master project, which contains only the static environment. Pedestrians and vehicles are never part of the master; they are added per frame by `wi_create_multisim.py`.

1. Create the project `04_wireless_insite_raw/_master/_master.setup` in the Wireless InSite GUI.
2. Import `correctEnvironment_positive_placed.dae` as the only geometry. In the saved master it has to be exactly one active .object file.
3. Set the materials. For many objects the script `wi_change_material.py` can replace the material properties afterwards (see section 13).
4. Create the study area with the name of `WI_STUDY_AREA_NAME` (default `x3d`). Its XML file is then `_master.x3d.xml`.
5. Place the transmitter at the gNB position in shifted coordinates, i.e. the position from `sensor_positions` plus `world_offset`. Set its input power to `P_TX` (20 dBm). The beam patterns are applied later in stage 3b, and the elevation windows of section 7a model the antenna tilt.
6. Place the receiver points. Their number must equal `X_SIZE`, and their order defines the location numbers `loc1`, `loc2`, ... of the label files.
7. Enable the outputs paths, direction of arrival and direction of departure. Stage 3a reads the DoA/DoD files, stage 3d the paths file.
8. Check that `P2M_RUN_SUFFIX` matches the number after "r" in the output names (`<name>.doa.t001_01.r002.p2m` corresponds to `P2M_RUN_SUFFIX = 2`). Only one transmitter (t001) is supported.
9. Save the project and close Wireless InSite.

`run_pipeline.py` checks the master before anything starts: exactly one active environment object, the environment present in the study area XML, no frame objects in the XML, and a transmitter input power equal to `P_TX`. A failed check stops the pipeline and reports the problem.

> [!Note]
> The first transmitter and receiver of each set must be positioned at (0, 0, *) as Wireless InSite calculates the position of the other transmitters and receivers based on the position of the first one. Otherwise the positions do not match the coordinate system of the environment.

## 9 Running the pipeline

```
python run_pipeline.py
```

| Option | Effect |
|---|---|
| `--skip-blender` | Blender is not started; the existing `_DONE.marker` files and scenes are used |
| `--skip-postproc` | stops after the ray tracing (no stages 3a to 4) |
| `--skip-blockage` | no blockage labels at the end |
| `--rescan` | re-scan from a new sensor position, see section 11 |

The run proceeds as follows:

1. The environment file, the master project, BlenSor, `wibatch.exe` and the Vissim CSV are checked.
2. In stage 2, `launch_blender.py` starts `BLENDER_PARALLEL_JOBS` headless Blender workers per minute. Each worker imports and shifts the environment, places the pedestrians and vehicles of its share of the frames, exports them as `02_blender_scenes/minute_<m>/EXPERIMENT<m>_<NNNNN>.dae` and scans the full scene (environment and dynamic objects) with the LiDAR. Only the pedestrians and vehicles are exported, because the environment is already part of the master. A frame without any pedestrian or vehicle gets an empty scene file. When all workers of a minute have finished and scene files exist, `_DONE.marker` is written; otherwise `_FAILED.marker`, and the minute is skipped.
3. In stage 2b, each scan is converted into a binary voxelgrid of 200 m x 2 m x 200 m with 1 m voxels, starting 5 cm above the ground. It is stored as one line of 0/1 values in `06_lidar_voxelgrid/minute_<m>/`, with the vertical axis last. BlenSor writes an ideal and a noisy scan; only the ideal scans are voxelized unless `VOXEL_INCLUDE_NOISY_PCD = True`.
4. In stage 2.5a, every scene file is converted into `EXPERIMENT<m>_<NNNNN>.object` in its per-frame folder. The materials are taken from the environment object of the master. An empty frame gets a 1 cm placeholder triangle below the lowest point of the environment, because Wireless InSite does not accept an object without faces; no ray can reach it. Existing objects are reused if neither the scene nor the environment has changed.
5. In stage 2.5b, the master is copied for every frame with an object into `04_wireless_insite_raw/minute_<m>/EXPERIMENT<m>_<NNNNN>/`, and the frame object is added next to the environment (both active).
6. In stage 2.5c, `wi_run_simulations.ps1` runs `wibatch.exe` for every frame, with up to `WI_PARALLEL_JOBS` jobs at the same time. The old .p2m files of the run are deleted beforehand, and a frame only counts as successful if new DoA and DoD files exist. Failed frames are repeated sequentially (`RetryPasses`, default 2). Frames that still fail are listed in `_FAILED_minute_<m>.txt`, frames without a project in `_NOXML_minute_<m>.txt`.
7. In the post-processing, the .p2m files are read into path data (3a), the measured beam patterns and the elevation windows are applied to every ray to obtain the RSS of all beam pairs and RX tilts per RX position (3b), and the RSS values of the RX layer `BPL_RX_TILT_DEG` are collected into one BPL table per frame (3c).
8. In stage 4, after all minutes, `reference_bpl.py` ray-traces the master once without pedestrians and vehicles and determines the strongest BPL of every RX position in the obstacle-free environment. `blockage_detection.py` then follows the RSS of this reference BPL over all frames. A frame is labelled as blocked if the RSS is below `BLOCKAGE_RLF_THRESHOLD_DBM`, equal to 0 or not a number. The reference is only computed again if the master, the beam patterns or `project_config.py` have changed. Stage 4 is skipped if any minute has failed.

> [!Note]
> An error in one minute does not stop the run. The remaining minutes are processed, and the failed ones are listed at the end.

## 10 LoS/NLoS labels (stage 3d)

Stage 3d is not part of `run_pipeline.py` and can be started separately after the ray tracing:

```
python los_nlos_classification.py
python los_nlos_classification.py --diagnose -m 3 --frame 1781
```

For every frame and RX position, the strongest path that a beam pair can use (inside the elevation windows) is classified by its number of interactions from the paths file: 0 interactions equals LoS, one or more equals NLoS, and no usable path equals "no link". The labels are written to `los_nlos_labels/losLabel_loc<N>_measSet<S>.csv` (1 = LoS, 0 = NLoS, -1 = no link), together with a detail CSV for the analysis.

## 11 Re-scan from a new sensor position

A re-scan reuses the exported scenes and computes the LiDAR scans and the complete Wireless InSite chain for a new gNB position. The scenes are not built again.

1. Set `rescan_positions` in `BlenderActions.py` (original coordinates).
2. Move the transmitter in the master project to the new position (shifted coordinates) and save the master.
3. Adjust `VOXEL_LIDAR_HEIGHT` if the sensor height has changed.
4. Run `python run_pipeline.py --rescan`.

With `rescan_tag = ""` the results are written into the existing folders and overwrite those of the previous position. A tag (`03_lidar_scans_<tag>`) is only supported by the Blender part, not by the voxelgrid and Wireless InSite stages, so `run_pipeline.py --rescan` should be used without a tag.

> [!Warning]
> Copy any existing results to a different folder if they should be saved. Otherwise they are overridden during re-scan!

## 12 Running single stages

Every stage can be started on its own, e.g. to repeat a failed minute. Most stages accept `-m <minute>` or `-s <start> -e <end>`; without these options they use `START_MINUTE` to `END_MINUTE`. `--jobs 1` runs a stage sequentially, which is useful for debugging.

```
python launch_blender.py --minute 2          # one minute, headless
python launch_blender.py --gui               # one Blender process with GUI (debugging)
python lidar_to_voxelgrid.py                 # minute range from project_config.py
python lidar_to_voxelgrid.py --visualize <scan.pcd>
python wi_bulk_import.py --minute 2
python wi_create_multisim.py                 # minute range from project_config.py
powershell -File wi_run_simulations.ps1 -Minute 2 -ProjectRoot <PROJECT_ROOT>
python prepare_wi_output.py -m 2
python calculate_bpl_data_wi.py -m 2
python beam_pair_link_evaluation.py -m 2
python reference_bpl.py [--force]
python blockage_detection.py
```

When `wi_run_simulations.ps1` is started by hand, the parameters that `run_pipeline.py` normally passes (`-ProjectRoot`, `-StudyAreaName`, `-FramesPerMinute`, `-FrameWidth`, `-FramePrefix`, `-WiBatch`, `-LicenseServer`, `-MaxConcurrent`, `-RunSuffix`) have to be checked, because the defaults in the script do not come from `project_config.py`. `-Sequential` runs one wibatch process at a time.

Diagnostic options:

- `python calculate_bpl_data_wi.py --diagnose` prints the structure of the beam pattern files.
- `python calculate_bpl_data_wi.py --diagnose-frames --minute 2` shows the distribution of the TX and RX elevation angles of the rays, which helps to choose the elevation windows of section 7a.

## 13 Auxiliary scripts

- `wi_change_material.py` replaces the material name and properties (permittivity, conductivity, thickness) in the .city files and the environment object of the master. `MATERIALS_TO_CHANGE` restricts the change to certain material names, so that e.g. the ground is not changed as well; `DRY_RUN = True` only lists the materials. A backup (.bak) is created for every changed file.
- `check_vissim_csv.py` lists the lines of the combined CSV that are not valid UTF-8.
- `verify_3b.py` compares the vectorized stage 3b with the original loop implementation on one real frame.

## 14 Output files for the ML model

| Data | Location | Content |
|---|---|---|
| Voxelgrid | `06_lidar_voxelgrid/minute_<m>/scan_EXPERIMENT<m>_<NNNNN>_cam_100000.txt` | one line of 0/1 values, order (horizontal, horizontal, vertical) |
| Blockage label | `07_blockage_labels/blockageLabelComplete_loc<N>_measSet<S>.csv` | columns `filename,blockage` (1 = blocked) |
| LoS/NLoS label | `los_nlos_labels/losLabel_loc<N>_measSet<S>.csv` | columns `filename,los` |
| BPL table | `05_wi_postprocessing/step3_bpl_matrix/minute_<m>/bpl_table_frame<n>_measSet<S>.mat` | RSS of all beam pairs per RX position |

The column `filename` of both label files contains the file name of the voxelgrid, so every label row can be matched directly with its ML input. There is one label file per RX position.

## 15 Troubleshooting

| Message or symptom | Cause and solution |
|---|---|
| `Vissim-CSV is not valid UTF-8` | The CSV was changed by another program. Run `check_vissim_csv.py` and create the CSV again with `VissimParser.py`. |
| `Vissim-CSV has no rows for minute(s) ...` | `START_MINUTE`/`END_MINUTE` lie outside the simulated time. |
| `WI-Master layout not usable` | The master does not contain exactly one active environment, the environment is missing in the XML, or frame objects are still in it. Correct it in the GUI and save the master again. |
| `transmitter power in the master = ...` | Set the transmitter input power to `P_TX` or adjust `P_TX`. |
| `_FAILED.marker` of a minute | A Blender worker crashed, or the minute contains no frames. The reason is stored in the marker file. |
| Frames in `_FAILED_minute_<m>.txt` | wibatch produced no DoA/DoD output for these frames. Frequent reason with many parallel jobs: license contention. Reduce `WI_PARALLEL_JOBS` or check the available licenses. |
| Frames in `_NOXML_minute_<m>.txt` | No per-frame project exists, because the frame has no scene file or the bulk import failed. |
| Almost all frames labelled as blocked | Check the elevation windows (`calculate_bpl_data_wi.py --diagnose-frames`), the transmitter position and the reference BPLs. |
