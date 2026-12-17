"""
BlenderActions.py
-------------------------------------------
Runs INSIDE Blender 2.79 with Blensor (Python 3.5).
ORDER OF OPERATIONS (important for consistent coordinates):
  1) Import environment (in original/WI coordinates, possibly negative)
  2) Compute world offset from environment + shift environment to positive xy
  3) Bake the shift into the vertices (transform_apply)
  4) Save the shifted environment as a separate file
  5) Apply world offset to sensor position
  6) Per frame: dynamic objects are placed at their Vissim coordinates and
     shifted by the world offset - so they are in the same coordinate space as
     the already shifted environment (the cos(lat) scaling is currently
     disabled, see ObjectPlacer.place_row).
  7) Per frame export: ONLY the pedestrians and vehicles are exported.
"""

import os
import csv
import math
import sys
from collections import defaultdict

import bpy
import blensor
from mathutils import Vector

pipeline_dir = os.environ.get("PIPELINE_DIR")

if not pipeline_dir:
    try:
        pipeline_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        # __file__ is not set e.g. when the script runs from the Blender text
        # editor - then the working directory is used.
        pipeline_dir = os.getcwd()

if pipeline_dir and pipeline_dir not in sys.path:
    sys.path.insert(0, pipeline_dir)

import project_config as cfg

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class PipelineConfig(object):
    """
    Central place for all configurable parameters of this script.
    """

    # Get paths from project_config.py (VISSIM_EXPORT_DIR, ENVIRONMENT_FILE, etc.)
    csv_path         = str(cfg.VISSIM_EXPORT_DIR / cfg.COMBINED_CSV_NAME)
    environment_path = str(cfg.ENVIRONMENT_FILE)
    scene_export_dir = str(cfg.BLENDER_SCENES_DIR)
    lidar_scan_dir   = str(cfg.LIDAR_SCANS_DIR)

    scene_format = cfg.SCENE_FORMAT  # only "dae" (COLLADA) is supported

    # What to do in this Blender run:
    export_scenes = True   # per-frame scene file for WirelessInSite
    run_lidar     = True   # LiDAR scans per frame

    # World-Offset
    # The environment (.dae) can have negative coordinates, which
    # WirelessInSite does not like. If True, the minimum point of the
    # environment in xy is calculated and the NEGATIVE offset is added to
    # the environment - so everything lies in the positive quadrant.
    # The same offset is applied to every placed pedestrian/vehicle AND to
    # the LiDAR sensor position.
    shift_to_positive_quadrant = True

    # Naming: 'correctEnvironment.dae' -> 'correctEnvironment_positive_placed.dae'
    # If true, the shifted environment is additionally saved as a separate
    # file next to the original.
    save_shifted_environment = True

    # Vissim coordinate scaling
    # Horizontal scaling factor for COORDCENTX/COORDCENTY of the Vissim CSV.
    vissim_coord_scale = cfg.COORD_SCALE

    # Pedestrian/vehicle parameters
    use_z_coordinates      = False
    pedestrian_height      = 1.8
    pedestrian_radius      = 0.3
    default_vehicle_length = 4.5
    default_vehicle_width  = 2.0
    default_vehicle_height = 1.5
    orientation_offset_deg = 0.0

    # Tx and Rx positions
    # IMPORTANT: These positions are in ORIGINAL (unshifted) coordinates. The
    # world offset is applied internally to ensure the sensors are placed at the
    # same physical location as the shifted environment.
    sensor_positions    = [(-583.30042, 8.45001, 5.0)]
    sensor_rotation_deg = (-90.0, 180.0, 180.0) # TODO: check angle; old: 35 

    # LiDAR-Scan-Parameters
    lidar_rotation_speed   = 5.0
    lidar_fps              = 24
    lidar_angle_resolution = 0.1
    lidar_max_distance     = 150.0
    lidar_start_angle      = 0.0
    lidar_end_angle        = 360.0

    # Ground tilt correction mode for the LiDAR scan. Options: see
    # project_config.GROUND_ALIGN_MODE.
    # With "deterministic", scan_advanced gets the ROTATION part of the sensor
    # pose as world_transformation (see LidarScanner.scan_frame): the points
    # stay centered on the sensor but are aligned to the world axes (Z-up,
    # ground flat, real terrain kept). lidar_to_voxelgrid then only maps
    # Z-up -> Y-up (no SVD-based ground fit).
    ground_align_mode = cfg.GROUND_ALIGN_MODE

    # Re-scan of existing scenes (new sensor position)
    # Scans the already exported scene files again WITHOUT rebuilding the
    # scenes (no Vissim parsing, placement or export). Only the sensor is moved
    # to a new position. Activated via the CLI option '--rescan'.
    # The environment is imported ONCE (and shifted like in the normal run);
    # per frame only the dynamic objects of the exported scene are added. Old
    # exports that still contain the environment work as well (their
    # environment copy is discarded on import).
    #   rescan_source_dir : folder with the exported scenes (default: scene_export_dir)
    #   rescan_positions  : NEW sensor positions (ORIGINAL coordinates, like sensor_positions)
    #   rescan_tag        : suffix for the output folder (03_lidar_scans_<tag>).
    #                       Empty "" -> the scans are written into the EXISTING
    #                       folder 03_lidar_scans and overwrite the scans of the
    #                       normal run.
    rescan_source_dir = str(cfg.BLENDER_SCENES_DIR)
    rescan_positions  = [(-348.54871, -80.07548, 3.0)]     # <-- set the new gNB/LiDAR position here
    rescan_tag        = ""
    # Optional manual world offset. None -> automatic (run_meta.json, otherwise
    # recomputed from the original environment). Only set it if it is known.
    rescan_world_offset = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _deselect_all():
    bpy.ops.object.select_all(action="DESELECT")


def _ensure_dir(path):
    # exist_ok=True makes this safe to call from multiple parallel Blender
    # workers (race condition).
    if path:
        os.makedirs(path, exist_ok=True)


def _write_done_marker(scene_export_dir, minute):
    """
    Writes the minute _DONE.marker that run_pipeline.py polls. Used only in
    the GUI mode (one Blender process for the whole minute range); in the
    worker mode launch_blender.py writes the marker after ALL workers of the
    minute have finished.
    """

    marker_dir = os.path.join(scene_export_dir, cfg.minute_folder_name(minute))
    _ensure_dir(marker_dir)
    marker = os.path.join(marker_dir, "_DONE.marker")
    with open(marker, "w"):
        pass
    print("Minute {} done. Marker written: {}".format(minute, marker))


# Minimal COLLADA file without geometry. Written for a frame without any
# pedestrian or vehicle, so that every frame still has a scene file:
# wi_bulk_import then writes a placeholder triangle into the frame
# object (an .object without faces is not accepted by WI), and the re-scan
# imports nothing for this frame.
_EMPTY_DAE = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">\n'
    '  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>\n'
    '  <library_visual_scenes><visual_scene id="Scene" name="Scene"/></library_visual_scenes>\n'
    '  <scene><instance_visual_scene url="#Scene"/></scene>\n'
    '</COLLADA>\n'
)

def _float_or(row, key, default):
    """
    float(row[key]), or `default` if the CSV has no such column or the cell
    is empty (VissimParser leaves missing vehicle dimensions empty).
    """

    value = row.get(key)
    if value is None or str(value).strip() == "":
        return float(default)
    return float(value)


def _shifted_env_path(env_path):
    """
    correctEnvironment.dae -> correctEnvironment_positive_placed.dae
    """

    base, ext = os.path.splitext(env_path)
    return base + "_positive_placed" + ext


# ---------------------------------------------------------------------------
# Trajectory loader
# ---------------------------------------------------------------------------
class TrajectoryLoader(object):
    """
    Reads the combined-by-timestep CSV into a ``{simsec: [row, ...]}`` dict.
    """

    def __init__(self, csv_path):
        self.csv_path = csv_path

    def load(self, keep_minute=None):
        """
        Reads the combined-by-timestep CSV into a ``{simsec: [row, ...]}`` dict.

        If ``keep_minute`` is set (worker mode), only rows for the specified
        minute are loaded. This saves memory and load time for each of the
        parallel Blender workers, as they don't all need to keep the entire
        trajectory CSV in RAM.
        """

        frames = defaultdict(list)
        print("Reading trajectories: {}".format(self.csv_path))
        try:
            with open(self.csv_path, mode="r", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh, delimiter=",")
                for row in reader:
                    if not row.get("SIMSEC"):
                        continue
                    sec = float(row["SIMSEC"])
                    if keep_minute is not None:
                        gf = cfg.global_frame_from_simsec(sec)
                        if cfg.minute_of_frame(gf) != keep_minute:
                            continue
                    frames[sec].append(row)
        except UnicodeDecodeError as e:
            raise RuntimeError(
                "Vissim CSV is not valid UTF-8: {} ({}). Run "
                "'python check_vissim_csv.py' and re-create the CSV with "
                "VissimParser.py.".format(self.csv_path, e))
        
        print(" -> {} timesteps loaded.{}".format(
            len(frames),
            "" if keep_minute is None else " (only minute {})".format(keep_minute)))
        return frames


# ---------------------------------------------------------------------------
# Scene manager
# ---------------------------------------------------------------------------
def _write_run_meta(scan_dir, world_offset, cam_prefix, n_sensors):
    """
    Writes run_meta.json (World-Offset + exact sensor world matrices) next to
    the scans. The re-scan reads the World-Offset from it; the sensor matrices
    are stored for documentation (lidar_to_voxelgrid does not need them in the
    "deterministic" mode).
    """

    import json
    _ensure_dir(scan_dir)
    try:
        bpy.context.scene.update()   # update matrix_world (Blender 2.79)
    except Exception:
        pass
    sensors = {}
    for idx in range(1, n_sensors + 1):
        cam = bpy.data.objects.get("{}{}".format(cam_prefix, idx))
        if cam is not None:
            sensors[str(idx)] = [list(row) for row in cam.matrix_world]
    meta = {"world_offset": list(world_offset), "sensors": sensors}
    path = os.path.join(scan_dir, "run_meta.json")
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(" -> run_meta written: {}".format(path))


class SceneManager(object):
    """
    Manages the Blender scene state across frames.

    Responsible for importing the environment, computing the world offset,
    shifting the environment, and optionally exporting it. Stores the world
    offset in self.world_offset so that ObjectPlacer and LidarScanner can access it.

    Note: This class is tightly coupled to Blender 2.79 APIs and may require updates for newer Blender versions.
    """

    # Same prefixes as wi_bulk_import (project_config.WI_DYNAMIC_PREFIXES),
    # so the exporter, the re-scan and the .object conversion agree on what
    # a dynamic object is.
    DYNAMIC_PREFIXES = tuple(cfg.WI_DYNAMIC_PREFIXES)

    def __init__(self):
        self.environment_names = set()
        self.world_offset = (0.0, 0.0, 0.0)

    # Step 1: Clear scene (Blender start, or re-scan)
    def clear_all(self):
        """
        Wipe the Blender scene completely (used once at startup).
        """

        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()

    # Step 2: Import environment (original coordinates)
    def import_environment(self, path):
        """
        Import the static environment in its ORIGINAL coordinates.
        """

        if not os.path.exists(path):
            raise FileNotFoundError("Environment file not found: {}".format(path))

        ext = os.path.splitext(path)[1].lower()
        if ext != ".dae":
            raise ValueError("Unsupported environment format: {} (only .dae)".format(ext))
        print("Importing environment: {}".format(path))

        pre_existing = {obj.name for obj in bpy.data.objects}
        bpy.ops.wm.collada_import(filepath=path)

        self.environment_names = {
            obj.name for obj in bpy.data.objects
            if obj.name not in pre_existing
        }
        print(" -> {} environment object(s) imported.".format(
            len(self.environment_names)))
        self._clear_environment_parents()

    def _clear_environment_parents(self):
        """
        A DAE with a node hierarchy is imported as parented objects. The world
        offset is added to the location of EVERY environment object, so a
        child would be shifted twice (its own offset + the parent's). The
        parent links are therefore removed right after the import, keeping
        the world transform; afterwards every environment object is a root
        object. A flat DAE (no hierarchy) is left untouched.
        """

        children = [bpy.data.objects[name] for name in self.environment_names
                    if bpy.data.objects[name].parent is not None]
        if not children:
            return
        _deselect_all()
        for obj in children:
            obj.select = True
        bpy.context.scene.objects.active = children[0]
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        print(" -> parent links of {} environment object(s) cleared "
              "(world transform kept).".format(len(children)))

    # Step 3: Compute world offset + shift environment to positive xy
    def compute_and_apply_world_offset(self):
        """
        Calculates the world offset so that after shifting, ALL environment vertices
        have xy >= 0. Shifts the environment accordingly and bakes the shift into
        the vertices (to ensure no transformations are lost during later export).
        
        Stores the applied offset in self.world_offset so that ObjectPlacer and
        LidarScanner can also use it.
        """

        self.world_offset = self._compute_positive_offset()

        offset_x, offset_y, offset_z = self.world_offset
        if (offset_x, offset_y, offset_z) == (0.0, 0.0, 0.0):
            print(" -> environment already in positive quadrant (no shift).")
            return

        # 1) Apply the shift as obj.location
        self._add_offset_to_env_locations(self.world_offset)
        # 2) Bake the shift into the vertices - afterwards obj.location is
        #    (0, 0, 0) again, but the vertices are shifted.
        self._apply_location_to_env_mesh()

        print(" -> environment shifted by ({:.3f}, {:.3f}, {:.3f}) and baked into vertices.".format(
            offset_x, offset_y, offset_z))

    def _compute_positive_offset(self):
        """
        Calculates the offset (offset_x, offset_y, 0) from the environment's bounding box.
        """

        min_x = float("inf")
        min_y = float("inf")

        for obj in bpy.data.objects:
            if obj.name not in self.environment_names or obj.type != "MESH":
                continue
            for v in obj.bound_box:
                # Blender 2.79: matrix * vector (no @)
                world_v = obj.matrix_world * Vector(v)
                if world_v.x < min_x:
                    min_x = world_v.x
                if world_v.y < min_y:
                    min_y = world_v.y

        if min_x == float("inf"):
            return (0.0, 0.0, 0.0)

        offset_x = -min_x if min_x < 0 else 0.0
        offset_y = -min_y if min_y < 0 else 0.0
        offset_z = 0.0
        return (offset_x, offset_y, offset_z)

    def apply_known_world_offset(self, offset):
        """
        Shift the imported environment by an ALREADY KNOWN world offset
        (re-scan: offset of the original run from run_meta.json) and bake it
        into the vertices - identical result to compute_and_apply_world_offset()
        in the normal run, so the LiDAR sees the same environment.
        """

        self.world_offset = tuple(offset)
        if tuple(offset) == (0.0, 0.0, 0.0):
            return
        self._add_offset_to_env_locations(offset)
        self._apply_location_to_env_mesh()

    def _add_offset_to_env_locations(self, offset):
        offset_x, offset_y, offset_z = offset
        for obj in bpy.data.objects:
            if obj.name in self.environment_names:
                obj.location.x += offset_x
                obj.location.y += offset_y
                obj.location.z += offset_z

    def _apply_location_to_env_mesh(self):
        """
        Saves the obj.location shift into the mesh vertices. Ensures that the
        shift is present in the exported .dae file.
        """

        _deselect_all()
        active_set = False
        for obj in bpy.data.objects:
            if obj.name in self.environment_names and obj.type == "MESH":
                obj.select = True
                if not active_set:
                    bpy.context.scene.objects.active = obj
                    active_set = True
        if active_set:
            bpy.ops.object.transform_apply(
                location=True, rotation=False, scale=False
            )

    # Step 4 (optional): save shifted environment as a separate file (for WI master setup)
    def export_environment(self, output_path):
        """
        Export the shifted environment as a separate file - useful
        for the manual WI-Master-Setup (no matching necessary).
        """

        ext = os.path.splitext(output_path)[1].lower()
        if ext != ".dae":
            raise ValueError("Unsupported environment export format: {} (only .dae)".format(ext))
        _ensure_dir(os.path.dirname(output_path))

        _deselect_all()
        for obj in bpy.data.objects:
            if obj.name in self.environment_names and obj.type == "MESH":
                obj.select = True

        bpy.ops.wm.collada_export(filepath=output_path, selected=True)

        print(" -> shifted environment saved to: {}".format(output_path))

    # Per-Frame: manage dynamic objects (pedestrians + vehicles)
    def clear_dynamic_objects(self):
        """
        Delete every object created for the current frame.
        """

        _deselect_all()
        for obj in bpy.data.objects:
            if obj.name.startswith(self.DYNAMIC_PREFIXES):
                obj.select = True
        bpy.ops.object.delete()

    def select_dynamic_meshes(self):
        """
        Select ONLY the pedestrian/vehicle meshes for the per-frame export.
        The environment is part of the WI master, so exporting it again in
        every frame would make WI trace it twice. Returns the number of
        selected objects.
        """

        _deselect_all()
        n = 0
        for obj in bpy.data.objects:
            if obj.type == "MESH" and obj.name.startswith(self.DYNAMIC_PREFIXES):
                obj.select = True
                n += 1
        return n

    def import_dynamic_scene(self, path):
        """
        Re-scan: import one exported frame scene and keep only its dynamic
        objects. Old exports also contain the (already shifted) environment;
        that copy is deleted, because the environment is imported once at the
        start of the re-scan. Returns the number of dynamic objects kept.
        """

        ext = os.path.splitext(path)[1].lower()
        if ext != ".dae":
            raise ValueError("Unsupported scene format: {} (only .dae)".format(ext))
        pre_existing = {obj.name for obj in bpy.data.objects}
        bpy.ops.wm.collada_import(filepath=path)
        new_objs = [o for o in bpy.data.objects if o.name not in pre_existing]
        _deselect_all()
        n_drop = 0
        for obj in new_objs:
            if not obj.name.startswith(self.DYNAMIC_PREFIXES):
                obj.select = True
                n_drop += 1
        if n_drop:
            bpy.ops.object.delete()
        return len(new_objs) - n_drop


# ---------------------------------------------------------------------------
# Object placer  -  Step 6 (per frame): scaling + world offset + placement
# ---------------------------------------------------------------------------
class ObjectPlacer(object):
    """
    Spawns one dynamic Blender object per CSV row.

    Sequence of operations per point (matching the environment shift):
        1) Scale Vissim coords by cos(lat) (only horizontal xy; currently
           disabled, scale = 1).
        2) Add world offset (same value as for the environment).
        3) Place object at the resulting position.
    """


    def __init__(self, config, scene_manager):
        self.cfg = config
        self.scene = scene_manager   # provides world_offset

    def place_row(self, row):
        obj_type = row.get("TYPE")
        sec      = float(row["SIMSEC"])
        obj_id   = int(float(row.get("NO", 0)))

        # Vissim coordinates -> WI coordinate system (cos(lat) scaling).
        # The height z is NOT scaled by cos(lat) - vertical distances do
        # not depend on the latitude.
        # TODO: check whether the cos(lat) scaling is needed and set it in
        # project_config.py.
        scale = self.cfg.vissim_coord_scale
        x = float(row.get("COORDCENTX", 0)) * scale
        y = float(row.get("COORDCENTY", 0)) * scale
        z = float(row.get("COORDCENTZ", 0))

        # 2) Add the world offset (same value that shifts the environment).
        offset_x, offset_y, offset_z = self.scene.world_offset
        x += offset_x
        y += offset_y
        z += offset_z

        z_base = z if self.cfg.use_z_coordinates else 0.0

        if obj_type == "Pedestrian":
            name = "pedestrian_{:03d}_{:.2f}".format(obj_id, sec)
            return self._add_pedestrian(name, x, y, z_base)

        if obj_type == "Vehicle":
            name    = "vehicle_{:03d}_{:.2f}".format(obj_id, sec)
            length  = _float_or(row, "LENGTH", self.cfg.default_vehicle_length)
            width   = _float_or(row, "WIDTH",  self.cfg.default_vehicle_width)
            height  = _float_or(row, "HEIGHT", self.cfg.default_vehicle_height)
            rot_deg = (_float_or(row, "ORIENTATIONANGLE", 0.0) + self.cfg.orientation_offset_deg)
            return self._add_vehicle(name, x, y, z_base, length, width, height, rot_deg)

        return None

    def _add_pedestrian(self, name, x, y, z_base):
        height = self.cfg.pedestrian_height
        bpy.ops.mesh.primitive_cylinder_add(
            vertices = 16,
            radius = self.cfg.pedestrian_radius,
            depth = height,
            location = (x, y, z_base + height / 2.0),
        )
        obj = bpy.context.object
        obj.name = name
        obj.data.name = name
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        return obj

    def _add_vehicle(self, name, x, y, z_base, length, width, height, rot_deg):
        bpy.ops.mesh.primitive_cube_add(
            radius = 0.5,
            location = (x, y, z_base + height / 2.0),
            rotation = (0.0, 0.0, math.radians(rot_deg)),
        )
        obj = bpy.context.object
        obj.name = name
        obj.data.name = name
        obj.scale = (length, width, height)
        # Bake the scale into the vertices, so the exported mesh has the real
        # vehicle size without relying on the object transform
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        return obj


# ---------------------------------------------------------------------------
# Scene exporter
# ---------------------------------------------------------------------------
class SceneExporter(object):
    """
    Writes the DYNAMIC objects (pedestrians + vehicles) of one frame as a
    single .dae file. The environment is not exported per frame, it is part
    of the WI master.

    Per-Minute-Layout: <output_dir>/minute_<m>/EXPERIMENT<m>_<NNNNN>.dae
    """

    def __init__(self, output_dir, fmt="dae"):
        self.output_dir = output_dir
        self.fmt = fmt.lower()
        if self.fmt != "dae":
            raise ValueError("Unsupported scene format: {} (only 'dae' accepted!)".format(fmt))
        _ensure_dir(output_dir)

    def export(self, scene_manager, minute, basename):
        n_dyn = scene_manager.select_dynamic_meshes()

        minute_dir = os.path.join(self.output_dir, cfg.minute_folder_name(minute))
        _ensure_dir(minute_dir)

        path = os.path.join(minute_dir, "{}.{}".format(basename, self.fmt))

        if n_dyn == 0:
            # No pedestrian/vehicle in this frame: write an empty scene file
            # instead of calling the exporter with an empty selection.
            with open(path, "w") as fh:
                fh.write(_EMPTY_DAE)
            return path

        bpy.ops.wm.collada_export(filepath=path, selected=True)
        return path


# ---------------------------------------------------------------------------
# LiDAR scanner  -  Step 5: Sensor with world offset placement
# ---------------------------------------------------------------------------
class LidarScanner(object):
    """
    Creates one camera per sensor position and runs Blensor scans.

    Sensor-positions are in ORIGINAL coordinates; the world offset is applied
    internally so that the sensors are physically at the same location as the
    shifted environment.

    Per-Minute-Layout: <lidar_scan_dir>/minute_<m>/scan_EXPERIMENT<m>_<NNNNN>_cam_<i>.pcd
    """

    def __init__(self, config, scene_manager,
                 base_camera_name="Camera", prefix="Camera_copy_"):
        self.cfg = config
        self.scene = scene_manager
        self.base_camera_name = base_camera_name
        self.prefix = prefix
        _ensure_dir(config.lidar_scan_dir)

    def _get_or_create_base_camera(self):
        cam = bpy.data.objects.get(self.base_camera_name)
        if cam is not None:
            return cam
        bpy.ops.object.camera_add(location=(0.0, 0.0, 0.0))
        cam = bpy.context.object
        cam.name = self.base_camera_name
        print(" -> Base camera '{}' created.".format(self.base_camera_name))
        return cam

    def setup_sensors(self):
        """
        Spawn one camera copy per configured position (offset applied).
        """

        base = self._get_or_create_base_camera()
        rot = tuple(math.radians(a) for a in self.cfg.sensor_rotation_deg)
        offset_x, offset_y, offset_z = self.scene.world_offset

        for i, coord in enumerate(self.cfg.sensor_positions, start=1):
            cam = base.copy()
            cam.data = base.data.copy()
            cam.name = "{}{}".format(self.prefix, i)
            bpy.context.scene.objects.link(cam)
            shifted = (coord[0] + offset_x, coord[1] + offset_y, coord[2] + offset_z)
            cam.location = shifted
            cam.rotation_euler = rot
            print(" -> sensor {} at original {} -> shifted {}".format(
                i, tuple(coord), shifted))

        # Blender 2.79 does not update matrix_world right after setting
        # location/rotation_euler. Blensor casts the rays from the sensor's
        # world matrix, so without this update the first scan would use a
        # stale pose (e.g. the origin).
        bpy.context.scene.update()
        print(" -> {} sensor camera(s) ready.".format(
            len(self.cfg.sensor_positions)))

    def remove_sensors(self):
        for obj in list(bpy.data.objects):
            if obj.name.startswith(self.prefix) or obj.name == self.base_camera_name:
                bpy.data.objects.remove(obj, do_unlink=True)

    def scan_frame(self, minute, basename):
        minute_dir = os.path.join(self.cfg.lidar_scan_dir,
                                  cfg.minute_folder_name(minute))
        _ensure_dir(minute_dir)

        for idx in range(1, len(self.cfg.sensor_positions) + 1):
            cam_name = "{}{}".format(self.prefix, idx)
            cam = bpy.data.objects.get(cam_name)
            if cam is None:
                print("WARNING: sensor '{}' missing, skipping.".format(cam_name))
                continue

            bpy.context.scene.camera = cam
            out = os.path.join(
                minute_dir,
                "scan_{}_cam_{}.pcd".format(basename, idx),
                
            )
            evd_path = os.path.join(
                minute_dir,
                "scan_{}_cam_{}".format(basename, idx),
                
            )
            scan_kwargs = dict(
                rotation_speed          = self.cfg.lidar_rotation_speed,
                simulation_fps          = self.cfg.lidar_fps,
                angle_resolution        = self.cfg.lidar_angle_resolution,
                max_distance            = self.cfg.lidar_max_distance,
                evd_file                = out,
                start_angle             = self.cfg.lidar_start_angle,
                end_angle               = self.cfg.lidar_end_angle,
                add_blender_mesh        = False,
                add_noisy_blender_mesh  = False,
            )
            # Deterministic ground/tilt correction with the exact sensor pose,
            if self.cfg.ground_align_mode == "deterministic":
                rot_only = cam.rotation_euler.to_matrix().to_4x4()  # no translation
                scan_kwargs["world_transformation"] = rot_only
            blensor.blendodyne.scan_advanced(cam, **scan_kwargs)
            # Blensor may write an additional file without extension next to
            # the .pcd; the pipeline does not use it.
            if os.path.exists(evd_path):
                os.remove(evd_path)
            print("[Done] {}".format(out))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
class SimulationPipeline(object):
    """
    End-to-end: env load + offset + per-frame placement + export + LiDAR scan.
    """

    def __init__(self, config, worker_ctx=None):
        self.cfg        = config
        self.worker_ctx = worker_ctx
        self.scene      = SceneManager()
        self.placer     = ObjectPlacer(config, self.scene)
        self.exporter   = (SceneExporter(config.scene_export_dir, config.scene_format)
                            if config.export_scenes else None)
        self.scanner    = LidarScanner(config, self.scene) if config.run_lidar else None

    def run(self):
        w_current = self.worker_ctx
        target_minute = w_current["minute"]       if w_current is not None else None
        worker_index  = w_current["worker_index"] if w_current is not None else 0
        num_workers   = w_current["num_workers"]  if w_current is not None else 1

        # In worker mode only the target minute is loaded
        frames = TrajectoryLoader(self.cfg.csv_path).load(keep_minute=target_minute)

        # =================================================================
        # PHASE 1 - static setup (once)
        # =================================================================
        print("\n=== Phase 1: static Setup ===")

        print("\n[Step 1] Clear Blender-Scene ...")
        self.scene.clear_all()

        print("\n[Step 2] Import environment (original coordinates) ...")
        self.scene.import_environment(self.cfg.environment_path)

        print("\n[Step 3] Determine World offset + environment shift to positive xy ...")
        if self.cfg.shift_to_positive_quadrant:
            self.scene.compute_and_apply_world_offset()
        else:
            print(" (skipped - shift_to_positive_quadrant=False)")

        # The shifted environment is only written by ONE process: in legacy mode the
        # only one, in parallel mode exclusively Worker 0. Otherwise, multiple workers
        # would write the same file simultaneously (race condition / corruption).
        is_export_worker = (w_current is None) or (worker_index == 0)
        if self.cfg.save_shifted_environment and is_export_worker:
            print("\n[Step 4] Save shifted environment as separate file ...")
            self.scene.export_environment(_shifted_env_path(self.cfg.environment_path))
        elif self.cfg.save_shifted_environment:
            print("\n[Step 4] skipped - only Worker 0 writes the shifted environment.")

        if self.scanner is not None:
            print("\n[Step 5] Place LiDAR-Sensor(s) with the same World-Offset ...")
            self.scanner.setup_sensors()
            # Save sensor pose + World-Offset once (export worker only); the
            # re-scan reads the World-Offset from it.
            if is_export_worker:
                _write_run_meta(self.cfg.lidar_scan_dir, self.scene.world_offset,
                                self.scanner.prefix, len(self.cfg.sensor_positions))

        # =================================================================
        # PHASE 2 - per frame
        # =================================================================
        print("\n=== Phase 2: per-Frame (minute {} to {}) ===".format(
            cfg.START_MINUTE, cfg.END_MINUTE))
        print(" Per frame: place pedestrians/vehicles (Vissim coordinates + World-Offset), export, scan\n")

        current_minute = None
        processed_any = False

        # Frame selection
        selected = []
        idx_in_minute = 0
        for sec in sorted(frames.keys()):
            global_frame = cfg.global_frame_from_simsec(sec)
            minute       = cfg.minute_of_frame(global_frame)

            if w_current is None:
                if minute < cfg.START_MINUTE or minute > cfg.END_MINUTE:
                    continue
            else:
                if minute != target_minute:
                    continue
                take = (idx_in_minute % num_workers) == worker_index
                idx_in_minute += 1
                if not take:
                    continue

            selected.append((sec, global_frame, minute))

        if w_current is not None:
            print(" -> Worker {}/{}: {} Frame(s) from minute {} to process.".format(
                worker_index, num_workers, len(selected), target_minute))

        # Processing
        for sec, global_frame, minute in selected:
            # A change of minute is only possible in legacy mode (a worker
            # handles exactly one minute) -> write the marker of the PREVIOUS
            # minute there.
            if w_current is None and current_minute is not None and minute != current_minute:
                _write_done_marker(self.cfg.scene_export_dir, current_minute)
            current_minute = minute

            basename = cfg.experiment_name(minute, global_frame)
            print("\n[frame] {} (SIMSEC {:.2f})".format(basename, sec))

            # [Step 6] place dynamic objects (Vissim coordinates + world offset, see ObjectPlacer)
            for row in frames[sec]:
                self.placer.place_row(row)

            if self.exporter is not None:
                self.exporter.export(self.scene, minute, basename)

            if self.scanner is not None:
                self.scanner.scan_frame(minute, basename)

            self.scene.clear_dynamic_objects()
            processed_any = True

        # Marker: only in single mode this process writes it itself. In worker
        # mode NO single worker may write the marker - it has only processed a
        # part of the minute. The dispatcher (launch_blender.py) writes the
        # _DONE.marker once ALL workers of the minute have finished.
        if w_current is None and processed_any and current_minute is not None:
            _write_done_marker(self.cfg.scene_export_dir, current_minute)

        # =================================================================
        # Cleanup
        # =================================================================
        if self.scanner is not None:
            self.scanner.remove_sensors()
        print("\n=== Pipeline finished successfully ===")


# ---------------------------------------------------------------------------
# Re-scan: uses the already existing scenes (.dae) and scans them from a new
# sensor position. The environment is imported once from ENVIRONMENT_FILE and
# shifted by the world offset of the original run.
# ---------------------------------------------------------------------------
class RescanPipeline(object):
    """
    Uses the already exported scene files (dynamic objects per frame, already
    shifted) and scans them from a new sensor position. The environment is
    imported once from ENVIRONMENT_FILE and shifted by the world offset of the
    original run.

    Precondition: a normal run has exported the scenes. Its world offset is
    taken from run_meta.json (or recomputed, see _resolve_world_offset). The
    new sensor position is shifted by the same world offset, so it matches
    the shifted geometry.
    """


    def __init__(self, config, worker_ctx=None):
        self.cfg = config
        self.worker_ctx = worker_ctx
        self.scene = SceneManager()
        self.scanner = LidarScanner(config, self.scene)

    def _resolve_world_offset(self):
        """
        Determines the world offset of the original run (the exported .dae
        files are already shifted by it). Order:
          1) manual override cfg.rescan_world_offset (if set),
          2) run_meta.json (written by the normal run),
          3) recomputed from the ORIGINAL environment
        """

        import json
        # 1) explicit override in config
        ov = self.cfg.rescan_world_offset
        if ov is not None:
            print(" World-Offset: manually set {}".format(tuple(ov)))
            return (float(ov[0]), float(ov[1]), float(ov[2]))

        # 2) run_meta.json
        meta_path = os.path.join(str(cfg.LIDAR_SCANS_DIR), "run_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                # Key as written by _write_run_meta (lower case)
                off = json.load(fh).get("world_offset", [0.0, 0.0, 0.0])
            print(" World-Offset: from run_meta.json {}".format(tuple(off)))
            return (float(off[0]), float(off[1]), float(off[2]))

        # 3) recompute from the original environment (like the original run)
        if not self.cfg.shift_to_positive_quadrant:
            print(" World-Offset: (0,0,0) (shift_to_positive_quadrant=False)")
            return (0.0, 0.0, 0.0)
        print(" World-Offset: run_meta.json missing -> recomputing from the "
              "original environment ({}) ...".format(self.cfg.environment_path))
        self.scene.clear_all()
        self.scene.import_environment(self.cfg.environment_path)
        offset = self.scene._compute_positive_offset()
        self.scene.clear_all()
        print(" World-Offset: calculated {}".format(tuple(offset)))
        return (float(offset[0]), float(offset[1]), float(offset[2]))

    def run(self):
        import glob
        w_current = self.worker_ctx
        target_minute = w_current["minute"]       if w_current is not None else None
        worker_index  = w_current["worker_index"] if w_current is not None else 0
        num_workers   = w_current["num_workers"]  if w_current is not None else 1

        # World offset of the original run: the exported .dae files are already
        # shifted by it, so it is reused and NOT derived from the current scene.
        offset = self._resolve_world_offset()
        self.scene.world_offset = offset

        print("\n========== Re-Scan ==========")
        print(" Source (.dae): {}".format(self.cfg.rescan_source_dir))
        print(" World-Offset:  {}".format(offset))
        print(" New Position:  {}".format(self.cfg.sensor_positions))
        print(" Output:        {}".format(self.cfg.lidar_scan_dir))

        src_root = self.cfg.rescan_source_dir
        fmt = self.cfg.scene_format
        minutes = ([target_minute] if w_current is not None
                   else range(cfg.START_MINUTE, cfg.END_MINUTE + 1))

        # Environment ONCE: the per-frame scenes contain only the dynamic
        # objects. Same import + same offset as the original run, so the
        # static geometry the LiDAR sees is identical.
        self.scene.clear_all()
        self.scene.import_environment(self.cfg.environment_path)
        self.scene.apply_known_world_offset(offset)
        # Sensor(s) at the NEW position (+ original offset); placed once.
        self.scanner.setup_sensors()
        # Write run_meta with the NEW sensor pose (once, worker 0 only), so it
        # documents the position the scans in lidar_scan_dir were taken from.
        if w_current is None or worker_index == 0:
            _write_run_meta(self.cfg.lidar_scan_dir, offset,
                            self.scanner.prefix, len(self.cfg.sensor_positions))

        idx_in_minute = 0
        for minute in minutes:
            minute_dir = os.path.join(src_root, cfg.minute_folder_name(minute))
            if not os.path.isdir(minute_dir):
                print("(no scenes for minute {} - skipped)".format(minute))
                continue
            pattern = os.path.join(minute_dir, cfg.frame_glob(minute, "." + fmt))
            n_scanned = 0
            for dae in sorted(glob.glob(pattern)):
                # Worker round robin
                if w_current is not None:
                    take = (idx_in_minute % num_workers) == worker_index
                    idx_in_minute += 1
                    if not take:
                        continue

                basename = os.path.splitext(os.path.basename(dae))[0]
                print("\n[rescan] {}".format(basename))
                # Load the already shifted dynamic objects - NO additional offset.
                self.scene.import_dynamic_scene(dae)
                self.scanner.scan_frame(minute, basename)
                self.scene.clear_dynamic_objects()
                n_scanned += 1

            # In the single mode (one process, no dispatcher) nobody
            # else writes the minute marker -> run_pipeline.py would wait
            # forever. In the worker mode launch_blender.py writes it.
            if w_current is None and n_scanned > 0:
                _write_done_marker(self.cfg.scene_export_dir, minute)

        self.scanner.remove_sensors()
        print("\n=== Re-Scan finished successfully ===")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _parse_worker_args():
    """
    Reads the arguments AFTER the '--' separator that Blender passes on to
    the script (``blender ... --python BlenderActions.py - [--rescan]
    --minute M --worker-index K --num-workers N``).

    Without '--minute' the script runs in single mode (complete START..END
    range, writes the markers itself).
    """

    argv = sys.argv
    if "--" not in argv:
        return {"mode": "normal", "ctx": None}
    tail = argv[argv.index("--") + 1:]
    import argparse
    p = argparse.ArgumentParser(prog="BlenderActions")
    p.add_argument("--rescan", action="store_true",
                   help="rescan mode: use existing .dae scenes and scan them from a new sensor position")
    p.add_argument("--minute", type=int, default=None)
    p.add_argument("--worker-index", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    a = p.parse_args(tail)
    ctx = None
    if a.minute is not None:
        ctx = {"minute": a.minute,
               "worker_index": a.worker_index,
               "num_workers": a.num_workers}
    return {"mode": "rescan" if a.rescan else "normal", "ctx": ctx}


if __name__ == "__main__":
    _cli = _parse_worker_args()
    if _cli["mode"] == "rescan":
        # Re-scan configuration: new sensor position(s) and, if rescan_tag is
        # set, a separate output folder.
        _cfg = PipelineConfig()
        _cfg.sensor_positions = _cfg.rescan_positions
        # Without a tag the scans go into the EXISTING folder (03_lidar_scans)
        # and overwrite the scans of the normal run; with a tag into the
        # separate folder 03_lidar_scans_<tag>.
        if _cfg.rescan_tag:
            _cfg.lidar_scan_dir = "{}_{}".format(str(cfg.LIDAR_SCANS_DIR), _cfg.rescan_tag)
        RescanPipeline(_cfg, worker_ctx=_cli["ctx"]).run()
    else:
        SimulationPipeline(PipelineConfig(), worker_ctx=_cli["ctx"]).run()
