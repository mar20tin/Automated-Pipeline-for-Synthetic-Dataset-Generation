"""
lidar_to_voxelgrid.py  -  Stage 2b (LiDAR post-processing)
----------------------------------------------------------

Converts the per-frame Blensor .pcd scans from '03_lidar_scans/minute_<m>/'
into 3D voxel grids and saves them as flat 0/1 .txt files. These voxel grids
are the input for the downstream ML model.

Optionally the script also writes a visualization per voxel grid (interactive
MATLAB .mat + .m: point cloud in blue, occupied voxels as red,
semi-transparent cubes), see VOXEL_VISUALIZE / VOXEL_VISUALIZE_FORMAT.

ORDER OF OPERATIONS
   1. Read the PCD and bring it into the pipeline frame (Y up, sensor at the
      origin), see align_points() and project_config.GROUND_ALIGN_MODE.
   2. Sort the points into the 3D voxel grid - VOXEL_BOX_SIZE (default
      200 x 2 x 200 m) with VOXEL_GRANULARITY (default 1 m), centered on
      VOXEL_ORIGIN (in sensor coordinates).
   3. Write the visualization. (optional)
   4. Permute the axes so that the vertical dimension moves to the back:
      (h1, vertical, h2) -> (h1, h2, vertical). The ML model expects this
      order.
   5. Save it flat as a '0 1 0 0 ...' .txt file.

Usage
-----
    python lidar_to_voxelgrid.py                       # process all minutes
    python lidar_to_voxelgrid.py --visualize <path>    # visualize a single PCD only
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import project_config as cfg


# ===========================================================================
# PCD-Reader (ASCII)
# ===========================================================================
def read_pcd_xyz(pcd_path: Path, flip_y: bool = True) -> np.ndarray:
    """
    Reads the x/y/z columns of a PCD file. Returns an (N, 3) array.

    The file is read in one go; the data block is parsed in C with
    np.fromstring (faster than one float() call per value). If
    the data block is not a clean table (incomplete rows, stray tokens), the
    more forgiving line-by-line parser is used instead.
    """

    empty = np.empty((0, 3), dtype=np.float64)
    with open(pcd_path, "r", encoding="utf-8", errors="ignore") as fh:
        text = fh.read()

    # Parse the header up to 'DATA <type>'
    fields = None
    pos = 0
    data_start = None
    while pos < len(text):
        nl = text.find("\n", pos)
        nl = len(text) if nl < 0 else nl
        line_stripped = text[pos:nl].strip()
        pos = nl + 1
        if not line_stripped:
            continue
        upper = line_stripped.upper()
        if upper.startswith("FIELDS"):
            fields = line_stripped.split()[1:]
        elif upper.startswith("DATA"):
            if "ascii" not in line_stripped.lower():
                raise ValueError(
                    "PCD {} is not ASCII-encoded (only ASCII is supported).".format(pcd_path)
                )
            data_start = pos
            break
    if fields is None or data_start is None:
        return empty
    try:
        idx = [fields.index("x"), fields.index("y"), fields.index("z")]
    except ValueError:
        raise ValueError("PCD {} has no x/y/z fields.".format(pcd_path))
    n_fields = len(fields)
    rest = text[data_start:]

    # Fast path (in C): whole data block at once
    try:
        with warnings.catch_warnings():
            # numpy warns (instead of raising) if it stops at a bad token
            warnings.simplefilter("ignore", DeprecationWarning)
            values = np.fromstring(rest, dtype=np.float64, sep=" ")
    except (ValueError, AttributeError):
        values = np.empty(0)
    # Only if the value count matches "rows x fields" exactly, i.e. every row
    # is complete and numpy did not stop early at a bad token.
    n_rows = rest.count("\n") + (1 if rest and not rest.endswith("\n") else 0)
    if values.size and values.size == n_rows * n_fields:
        xyz = values.reshape(-1, n_fields)[:, idx]
    else:
        # Slow path: tolerant against incomplete rows / bad tokens
        rows = []
        for line in rest.splitlines():
            parts = line.split()
            if len(parts) < n_fields:
                continue
            try:
                rows.append([float(parts[i]) for i in idx])
            except (ValueError, IndexError):
                continue
        if not rows:
            return empty
        xyz = np.asarray(rows, dtype=np.float64)

    xyz = xyz[~np.isnan(xyz).any(axis=1)]                  # NaN filter
    if flip_y:
        xyz[:, 1] = -xyz[:, 1]
    return np.ascontiguousarray(xyz) if xyz.size else empty


# ===========================================================================
# World Y-up correction (removing the sensor tilt)
# ===========================================================================


def apply_axis_flips(xyz: np.ndarray,
                     flip_x: bool = False,
                     flip_y: bool = False,
                     flip_z: bool = False) -> np.ndarray:
    """
    Sign inversion of single columns. Pure mirroring - not for the tilt
    correction, but for left/right or front/back problems that remain AFTER
    the ground plane correction.
    """

    if flip_x:
        xyz = xyz.copy()
        xyz[:, 0] = -xyz[:, 0]
    if flip_y:
        if not flip_x:
            xyz = xyz.copy()
        xyz[:, 1] = -xyz[:, 1]
    if flip_z:
        if not (flip_x or flip_y):
            xyz = xyz.copy()
        xyz[:, 2] = -xyz[:, 2]
    return xyz


# Euler-based fallback, in case SENSOR_ROTATION_DEG is set manually instead
# of using the auto alignment (mode "none" only).
def world_align_pointcloud(xyz: np.ndarray, sensor_rotation_deg) -> np.ndarray:
    """
    Manual sensor rotation as fallback (mode "none" only).

    sensor_rotation_deg: tuple (rx, ry, rz) in degrees (Euler XYZ intrinsic) or None.
    """

    if sensor_rotation_deg is None:
        return xyz
    from scipy.spatial.transform import Rotation
    rot = tuple(float(v) for v in sensor_rotation_deg)
    R_sensor      = Rotation.from_euler("XYZ", rot,  degrees=True).as_matrix()
    R_zup_to_yup  = Rotation.from_euler("x",   -90,  degrees=True).as_matrix()
    R_total       = R_zup_to_yup @ R_sensor
    return np.asarray(xyz, dtype=np.float64) @ R_total.T


# ===========================================================================
# Deterministic ground/tilt correction (recommended)
# ===========================================================================
def deterministic_align(xyz_world: np.ndarray) -> np.ndarray:
    """
    Deterministic ground correction.

    Precondition: Blensor scanned with world_transformation = ROTATION ONLY
    of the sensor pose (see BlenderActions.LidarScanner.scan_frame). So the
    points are already SENSOR-CENTERED (sensor at the origin) and aligned to
    the world (ground flat, Blender Z-up). Only the axis mapping remains

        Z-up (Blender) -> Y-up (pipeline):   (x, y, z) -> (x, z, -y)

    No sensor position is subtracted and no sensor pose is needed. Result:
    sensor at the origin, Y = vertical, ground flat at Y = -sensor height -
    matching VOXEL_ORIGIN.
    """

    xyz = np.asarray(xyz_world, dtype=np.float64)
    out = np.empty_like(xyz)
    out[:, 0] = xyz[:, 0]
    out[:, 1] = xyz[:, 2]
    out[:, 2] = -xyz[:, 1]
    return out


GROUND_ALIGN_MODES = ("deterministic", "none")


def align_points(pcd_path: Path,
                 ground_mode: str,
                 flip_y: bool = False,
                 flip_x: bool = False,
                 flip_z: bool = False,
                 sensor_rotation_deg=None,
                 verbose: bool = False) -> np.ndarray:
    """
    Read a PCD and bring it into the pipeline frame (Y up, sensor at origin).

    This is the ONLY place where the ground/tilt correction is chosen.

    ground_mode = project_config.GROUND_ALIGN_MODE:
      "deterministic": Blensor already applied the sensor rotation (rotation-
                       only world_transformation)
      "none":          read with flip_y + axis flips, no further correction.

    """

    if ground_mode not in GROUND_ALIGN_MODES:
        raise ValueError("Unknown GROUND_ALIGN_MODE {!r}, expected one of {}".format(
            ground_mode, GROUND_ALIGN_MODES))

    if ground_mode == "deterministic":
        return deterministic_align(read_pcd_xyz(pcd_path, flip_y=False))

    xyz = read_pcd_xyz(pcd_path, flip_y=flip_y)
    xyz = apply_axis_flips(xyz, flip_x=flip_x, flip_y=False, flip_z=flip_z)
    if sensor_rotation_deg is not None:
        xyz = world_align_pointcloud(xyz, sensor_rotation_deg)
    return xyz


# ===========================================================================
# Voxelization - identical to the MATLAB function voxelizeFixedGrid()
# ===========================================================================
def voxelize_fixed_grid(xyz: np.ndarray,
                        voxel_size,
                        box_size,
                        origin) -> np.ndarray:
    """
    Binary 3D voxel grid of a point cloud.

    Parameters
    ----------
    xyz        : (N, 3) points in the LiDAR/sensor coordinate system.
    voxel_size : float or (vx, vy, vz)
    box_size   : (Lx, Ly, Lz) in meters
    origin     : (cx, cy, cz) - center of the box in the same coordinate system

    Returns
    -------
    grid : bool array (nx, ny, nz)
    """

    if np.isscalar(voxel_size):
        voxel_size = np.array([voxel_size] * 3, dtype=np.float64)
    voxel_size = np.asarray(voxel_size, dtype=np.float64).ravel()
    box_size   = np.asarray(box_size,   dtype=np.float64).ravel()
    origin     = np.asarray(origin,     dtype=np.float64).ravel()

    assert voxel_size.size == 3 and np.all(voxel_size > 0)
    assert box_size.size   == 3 and np.all(box_size   > 0)
    assert origin.size     == 3

    nxyz = np.ceil(box_size / voxel_size).astype(np.int64)
    box_aligned = nxyz * voxel_size
    half = box_aligned / 2.0
    mins = origin - half
    maxs = origin + half

    nx, ny, nz = int(nxyz[0]), int(nxyz[1]), int(nxyz[2])
    grid = np.zeros((nx, ny, nz), dtype=bool)

    if xyz.size == 0:
        return grid

    x = xyz[:, 0]; y = xyz[:, 1]; z = xyz[:, 2]
    inside = ((x >= mins[0]) & (x < maxs[0]) &
              (y >= mins[1]) & (y < maxs[1]) &
              (z >= mins[2]) & (z < maxs[2]))
    if not np.any(inside):
        return grid

    xi = x[inside]; yi = y[inside]; zi = z[inside]
    ix = np.clip(((xi - mins[0]) / voxel_size[0]).astype(np.int64), 0, nx - 1)
    iy = np.clip(((yi - mins[1]) / voxel_size[1]).astype(np.int64), 0, ny - 1)
    iz = np.clip(((zi - mins[2]) / voxel_size[2]).astype(np.int64), 0, nz - 1)
    grid[ix, iy, iz] = True
    return grid


def save_voxel_grid_flat_txt(filename: Path, grid: np.ndarray,
                             order: str = "F") -> None:
    """
    Saves the voxel grid as one line of 0/1, separated by spaces.

    order = project_config.VOXEL_FLATTEN_ORDER: "F" = column-major like
    MATLAB's grid(:) (first axis varies fastest), "C" = row-major.
    """

    flat = grid.ravel(order=order).astype(np.int8)
    np.savetxt(str(filename), flat.reshape(1, -1), fmt="%d")


# ===========================================================================
# Visualization
# ===========================================================================
def visualize_voxel_grid(xyz: np.ndarray,
                         grid: np.ndarray,
                         voxel_size,
                         box_size,
                         origin,
                         output_path: Path,
                         title: str = None,
                         max_voxels_as_cubes: int = 2500) -> None:
    """
    Saves a PNG visualization in MATLAB style:
       - point cloud (inside the voxel box) as blue points
       - occupied voxels as red, semi-transparent cubes

    'grid' must be in the NON-permuted form (nx, ny, nz), so that the axes
    match the xyz point cloud.

    Axis convention in the image
    ----------------------------
    In the code Y is the vertical world axis. matplotlib shows the Z axis
    upwards by default. To keep the ground at the bottom of the image, the
    data is ROTATED by +90 deg around X for the display, exactly like in the
    generated MATLAB script:  (x, y, z) -> (x, -z, y).  A plain swap of the
    Y and Z columns would mirror the scene (determinant -1). The tick labels
    of the matplotlib Y axis are negated, so they show the real Z values.

    With very many occupied voxels (> max_voxels_as_cubes), faster scatter
    rendering is used instead.
    """

    # Lazy import - matplotlib is only needed for the visualization.
    import matplotlib
    matplotlib.use("Agg")  # headless backend, no display needed
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    vs = np.atleast_1d(np.asarray(voxel_size, dtype=float)).ravel()
    if vs.size == 1:
        vs = np.repeat(vs, 3)
    box = np.asarray(box_size, dtype=float).ravel()
    org = np.asarray(origin,   dtype=float).ravel()
    half = box / 2.0
    mins = org - half
    maxs = org + half

    from matplotlib.ticker import FuncFormatter

    # Display rotation (x, y, z) -> (x, -z, y): proper rotation (det +1), our
    # vertical Y axis ends up in matplotlib Z (top of the image).
    def _to_display(a):
        a = np.asarray(a, dtype=float)
        return np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    # 1) Point cloud (only points inside the box are shown)
    n_points_in_box = 0
    if len(xyz) > 0:
        in_box = ((xyz[:, 0] >= mins[0]) & (xyz[:, 0] < maxs[0]) &
                  (xyz[:, 1] >= mins[1]) & (xyz[:, 1] < maxs[1]) &
                  (xyz[:, 2] >= mins[2]) & (xyz[:, 2] < maxs[2]))
        xyz_in = xyz[in_box]
        n_points_in_box = len(xyz_in)
        if n_points_in_box > 0:
            xyz_disp = _to_display(xyz_in)
            ax.scatter(xyz_disp[:, 0], xyz_disp[:, 1], xyz_disp[:, 2],
                       s=2, c=[(0.1, 0.4, 0.9)], alpha=0.5,
                       label="points in box: {}".format(n_points_in_box))

    # 2) Occupied voxels
    occupied = np.argwhere(grid)
    n_occ = len(occupied)
    if n_occ > 0:
        if n_occ <= max_voxels_as_cubes:
            # Real cubes (MATLAB style) - faces rotated with _to_display
            faces = _voxel_faces(occupied, mins, vs)
            faces_disp = _to_display(np.asarray(faces)).tolist()
            poly = Poly3DCollection(
                faces_disp,
                facecolor=(0.9, 0.2, 0.1, 0.15),
                edgecolor=(0.5, 0.1, 0.05, 0.4),
                linewidth=0.3,
            )
            ax.add_collection3d(poly)
            ax.scatter([], [], [],
                       c=[(0.9, 0.2, 0.1)],
                       label="occupied voxels: {} (cubes)".format(n_occ))
        else:
            # Fallback: faster scatter
            cs = mins + (occupied + 0.5) * vs
            cs_disp = _to_display(cs)
            ax.scatter(cs_disp[:, 0], cs_disp[:, 1], cs_disp[:, 2],
                       s=15, c=[(0.9, 0.2, 0.1)], alpha=0.5, marker="s",
                       label="occupied voxels: {} (scatter)".format(n_occ))

    # Axis labels reflect the rotation: matplotlib Z shows our Y, matplotlib Y
    # shows -Z (tick labels negated -> real Z values).
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Z [m]")
    # (0.0 - v instead of -v, so the zero tick reads "0" and not "-0")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: "{:g}".format(0.0 - v)))
    ax.set_zlabel("Y [m]  (vertical, ground at the bottom)")

    # Exaggerate the vertical axis for the display, otherwise the image is
    # completely flat and unreadable for boxes like 200x200x2 m. The
    # exaggeration factor is noted in the title.
    horiz_extent = max(box[0], box[2])
    vert_extent = max(box[1], 1e-6)
    exaggeration = max(1.0, horiz_extent / vert_extent / 10.0)
    title_text = title or "Voxel grid vs point cloud"
    if exaggeration > 1.5:
        title_text += "\n(Y axis exaggerated {:.0f}x)".format(exaggeration)
    ax.set_title(title_text)

    # Limits rotated as well: matplotlib Y = -world Z, matplotlib Z = world Y
    ax.set_xlim([mins[0], maxs[0]])
    ax.set_ylim([-maxs[2], -mins[2]])
    ax.set_zlim([mins[1], maxs[1]])

    try:
        ax.set_box_aspect((box[0], box[2], box[1] * exaggeration))
    except (AttributeError, TypeError):
        pass

    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=100, bbox_inches="tight")
    plt.close(fig)


def _voxel_faces(occupied_indices: np.ndarray,
                 mins: np.ndarray,
                 vs: np.ndarray) -> list:
    """
    Creates the polygon faces for all occupied voxels (6 faces per cube).
    """

    faces = []
    dx, dy, dz = vs[0] / 2.0, vs[1] / 2.0, vs[2] / 2.0
    for ix, iy, iz in occupied_indices:
        cx = mins[0] + (ix + 0.5) * vs[0]
        cy = mins[1] + (iy + 0.5) * vs[1]
        cz = mins[2] + (iz + 0.5) * vs[2]
        p = [
            (cx - dx, cy - dy, cz - dz), (cx + dx, cy - dy, cz - dz),
            (cx + dx, cy + dy, cz - dz), (cx - dx, cy + dy, cz - dz),
            (cx - dx, cy - dy, cz + dz), (cx + dx, cy - dy, cz + dz),
            (cx + dx, cy + dy, cz + dz), (cx - dx, cy + dy, cz + dz),
        ]
        # 6 faces of a cube (4 corners each)
        faces.extend([
            [p[0], p[1], p[2], p[3]],   # z = min
            [p[4], p[5], p[6], p[7]],   # z = max
            [p[0], p[1], p[5], p[4]],   # y = min
            [p[2], p[3], p[7], p[6]],   # y = max
            [p[0], p[3], p[7], p[4]],   # x = min
            [p[1], p[2], p[6], p[5]],   # x = max
        ])
    return faces


# ===========================================================================
# Interactive MATLAB visualization (.mat + .m)
# ===========================================================================
def _generate_cube_mesh(occupied_indices: np.ndarray,
                        mins: np.ndarray,
                        vs: np.ndarray):
    """
    Vectorized creation of one combined cube mesh for ALL occupied voxels,
    suitable for a single MATLAB `patch` call.

    Returns
    -------
    vertices : (n*8, 3) float64
    faces    : (n*6, 4) int32 - 1-based (MATLAB convention)
    """

    n = len(occupied_indices)
    if n == 0:
        return (np.empty((0, 3), dtype=np.float64),
                np.empty((0, 4), dtype=np.int32))

    mins_r = np.asarray(mins, dtype=np.float64).reshape(1, 3)
    vs_r   = np.asarray(vs,   dtype=np.float64).reshape(1, 3)
    half   = vs_r / 2.0

    # Voxel centers (n, 3)
    centers = mins_r + (occupied_indices.astype(np.float64) + 0.5) * vs_r

    # 8 corner offsets, multiplied by half (8, 3)
    offsets = np.array([
        [-1, -1, -1], [+1, -1, -1], [+1, +1, -1], [-1, +1, -1],
        [-1, -1, +1], [+1, -1, +1], [+1, +1, +1], [-1, +1, +1],
    ], dtype=np.float64) * half  # (8, 3) via broadcasting

    # Vertices: (n, 8, 3) -> (n*8, 3)
    vertices = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)

    # 6 faces per cube as 0-based local indices (6, 4)
    face_template = np.array([
        [0, 1, 2, 3],   # z=min
        [4, 5, 6, 7],   # z=max
        [0, 1, 5, 4],   # y=min
        [2, 3, 7, 6],   # y=max
        [0, 3, 7, 4],   # x=min
        [1, 2, 6, 5],   # x=max
    ], dtype=np.int32)

    # Global 1-based indices
    cube_offset = (np.arange(n, dtype=np.int32) * 8)         # (n,)
    faces = (face_template[None, :, :]
             + cube_offset[:, None, None]
             + 1).reshape(-1, 4).astype(np.int32)
    return vertices, faces


def _generate_matlab_script(mat_filename: str, title: str) -> str:
    """
    Creates the text of the accompanying MATLAB script.
    """

    # MATLAB uses '' as escape for '
    title_escaped = title.replace("'", "''")
    template = r"""
% Auto-generated MATLAB script for interactive LiDAR voxel-grid visualization.
% Generated by lidar_to_voxelgrid.py.
%
% Visual representation:
%   * light-grey points = COMPLETE LiDAR scan
%   * blue points       = subset that falls INSIDE a voxel box
%   * red cubes         = OCCUPIED voxels
%   * orange wireframe  = bounding box of the voxel grid

clear; 
close all;

% Load the .mat sitting next to this script
script_dir = fileparts(mfilename('fullpath'));
data = load(fullfile(script_dir, '__MAT_FILENAME__'));

% Display rotation (NOT a permutation!)
% -------------------------------------
% Our Y is the vertical world axis. MATLAB shows Z "up" by default.
% -> rotate around X by +90 deg for the display: (x, y, z) -> (x, -z, y)

rot = @(M) [M(:,1), -M(:,3), M(:,2)];

xyz_all_disp  = rot(data.xyz_all);
xyz_in_disp   = rot(data.xyz_in_box);
vertices_disp = rot(data.cube_vertices);

% Box corners in natural (X, Y_vert, Z) order
x_min = data.origin(1) - data.box_size(1)/2;
x_max = data.origin(1) + data.box_size(1)/2;
y_min = data.origin(2) - data.box_size(2)/2;   % vertical
y_max = data.origin(2) + data.box_size(2)/2;
z_min = data.origin(3) - data.box_size(3)/2;
z_max = data.origin(3) + data.box_size(3)/2;
box_corners_native = [
    x_min, y_min, z_min;
    x_max, y_min, z_min;
    x_max, y_min, z_max;
    x_min, y_min, z_max;
    x_min, y_max, z_min;
    x_max, y_max, z_min;
    x_max, y_max, z_max;
    x_min, y_max, z_max ];
box_corners = rot(box_corners_native);

figure('Name', '__TITLE__', 'Color', 'w', 'Position', [100 100 1100 800]);
hold on; grid on; box on;

h_all = [];
h_inbox = [];
h_edges = [];
h_voxels = [];

% Step 1: complete point cloud
if ~isempty(xyz_all_disp)
    h_all = scatter3(xyz_all_disp(:,1), xyz_all_disp(:,2), xyz_all_disp(:,3), ...
             1, [0.6 0.6 0.7], 'filled', ...
             'MarkerFaceAlpha', 0.25, 'MarkerEdgeColor', 'none');
end

% Step 2: points inside the voxel box
if ~isempty(xyz_in_disp)
    h_inbox = scatter3(xyz_in_disp(:,1), xyz_in_disp(:,2), xyz_in_disp(:,3), ...
             5, [0.1 0.4 0.9], 'filled', ...
             'MarkerFaceAlpha', 0.55, 'MarkerEdgeColor', 'none');
end

% Step 3: voxel-box wireframe
box_edges = [1 2; 2 3; 3 4; 4 1;   % bottom face (y = y_min)
             5 6; 6 7; 7 8; 8 5;   % top face    (y = y_max)
             1 5; 2 6; 3 7; 4 8];  % vertical edges
for k = 1:size(box_edges, 1)
    h = line(box_corners(box_edges(k,:), 1), ...
         box_corners(box_edges(k,:), 2), ...
         box_corners(box_edges(k,:), 3), ...
         'Color', [0.85 0.45 0.05], 'LineWidth', 1.5);
    if isempty(h_edges)
        h_edges = h;
    end
end

% Step 4: occupied voxels
if ~isempty(vertices_disp) && ~isempty(data.cube_faces)
    h_voxels = patch('Vertices', vertices_disp, ...
          'Faces',    double(data.cube_faces), ...
          'FaceColor', [0.9 0.2 0.1], 'FaceAlpha', 0.18, ...
          'EdgeColor', [0.8 0.1 0.05], 'EdgeAlpha', 0.4, ...
          'LineWidth', 0.3);
end

% Axis labels
xlabel('X [m]', 'Interpreter', 'none');
ylabel('Z [m]', 'Interpreter', 'none');
zlabel('Y [m]', 'Interpreter', 'none');

subtitle_str = sprintf( ...
    'Voxelgrid Size = %g x %g x %g m, Voxel Size = %g m^3, %d occupied Voxels', ...
    data.box_size(1), data.box_size(2), data.box_size(3), ...
    data.voxel_size, double(data.n_voxels_occupied));
title({'__TITLE__', subtitle_str}, 'Interpreter', 'none');

% Initial view: show everything (context + box). Uncomment to zoom into
% the voxel box only:
% xlim([x_min, x_max]); ylim([-z_max, -z_min]); zlim([y_min, y_max]);

% Vertical exaggeration so a 200 x 200 x 2 m box does not look flat.
% Change the divisor in exag (20) if needed - smaller = stronger exaggeration.
horiz = max(data.box_size(1), data.box_size(3));
vert  = max(data.box_size(2), 1e-6);
exag  = max(1, horiz / vert / 20);
daspect([1, 1, 1/exag]);

rotate3d on;         % allow PTZ
axis vis3d;          % preserve aspect during rotation
view(3);             % default 3D viewpoint
lighting none;

% Legend
legend([h_all, h_inbox, h_edges, h_voxels], {'all points (context)', 'points in box', 'voxel-box edges', 'occupied voxels'}, ...
       'Location', 'southeast', 'FontSize', 14, 'Interpreter', 'none');
"""
    return (template
            .replace("__MAT_FILENAME__", mat_filename)
            .replace("__TITLE__", title_escaped))


def visualize_voxel_grid_matlab(xyz: np.ndarray,
                                grid: np.ndarray,
                                voxel_size,
                                box_size,
                                origin,
                                output_basepath: Path,
                                title: str = None) -> None:
    """
    Creates an interactive MATLAB-Visualization in two files
        - output_basepath.mat   - raw data
        - output_basepath.m     - script for loading and plotting .mat file

    Open the .m file inside MATLAB and press 'Run'. Pan/Tilt/Zoom are available
    as standard MATLAB tools.
    """

    from scipy.io import savemat

    vs = np.atleast_1d(np.asarray(voxel_size, dtype=float)).ravel()
    if vs.size == 1:
        vs = np.repeat(vs, 3)
    box = np.asarray(box_size, dtype=float).ravel()
    org = np.asarray(origin,   dtype=float).ravel()
    half = box / 2.0
    mins = org - half
    maxs = org + half

    # Restrict the point cloud to the box
    if len(xyz) > 0:
        in_box = ((xyz[:, 0] >= mins[0]) & (xyz[:, 0] < maxs[0]) &
                  (xyz[:, 1] >= mins[1]) & (xyz[:, 1] < maxs[1]) &
                  (xyz[:, 2] >= mins[2]) & (xyz[:, 2] < maxs[2]))
        xyz_in = np.asarray(xyz[in_box], dtype=np.float64)
    else:
        xyz_in = np.empty((0, 3), dtype=np.float64)

    # Occupied voxels -> cube mesh
    occupied = np.argwhere(grid)
    cube_v, cube_f = _generate_cube_mesh(occupied, mins, vs)

    output_basepath = Path(output_basepath)
    output_basepath.parent.mkdir(parents=True, exist_ok=True)
    mat_path = output_basepath.with_suffix(".mat")
    m_path   = output_basepath.with_suffix(".m")

    # MATLAB variable names must be valid; all names below are valid
    savemat(str(mat_path), {
        "xyz_all":           np.asarray(xyz, dtype=np.float64),
        "xyz_in_box":        xyz_in,
        "cube_vertices":     cube_v,
        "cube_faces":        cube_f,
        "voxel_size":        float(vs[0]),
        "box_size":          box,
        "origin":            org,
        "n_points_in_box":   np.int32(len(xyz_in)),
        "n_points_total":    np.int32(len(xyz)),
        "n_voxels_occupied": np.int32(len(occupied)),
    }, do_compression=True)

    m_text = _generate_matlab_script(mat_path.name, title or output_basepath.stem)
    m_path.write_text(m_text, encoding="utf-8")


# ===========================================================================
# Workflow per frame and per minute
# ===========================================================================
def process_pcd(pcd_path: Path,
                output_path: Path,
                voxel_size,
                box_size,
                center,
                flip_y: bool,
                visualize: bool = False,
                visualize_format: str = "matlab",
                sensor_rotation_deg=None,
                flip_x: bool = False,
                flip_z: bool = False,
                ground_mode: str = "deterministic",
                flatten_order: str = "F") -> tuple:
    """
    One PCD: read, correct, voxelize, optionally visualize, save.

    Ground/tilt correction (ground_mode, see align_points):
       "deterministic": the PCD is sensor-centered and world-aligned (Blensor
                        rotation-only world_transformation);
                        deterministic_align() only maps Z-up -> Y-up.
       "none":          read + axis flips, no further correction.
    flatten_order: element order of the .txt (project_config.VOXEL_FLATTEN_ORDER).

    visualize_format: "matlab" (default, interactive -> .mat + .m),
                      "png"    (static snapshot),
                      "both"   (both).

    Returns (n_points_read, n_voxels_occupied).
    """

    # Ground/tilt correction: shared helper (same code path as --visualize)
    xyz = align_points(pcd_path, ground_mode, flip_y=flip_y,
                       flip_x=flip_x, flip_z=flip_z,
                       sensor_rotation_deg=sensor_rotation_deg)
    grid = voxelize_fixed_grid(xyz, voxel_size, box_size, center)

    # Visualization BEFORE the permutation (on the non-permuted grid).
    if visualize:
        base = Path(output_path).with_suffix("")
        if visualize_format in ("png", "both"):
            visualize_voxel_grid(xyz, grid, voxel_size, box_size, center,
                                 base.with_suffix(".png"),
                                 title=base.stem)
        if visualize_format in ("matlab", "both"):
            visualize_voxel_grid_matlab(xyz, grid, voxel_size, box_size, center,
                                        base, title=base.stem)

    # MATLAB: grid_yz = permute(grid, [1 3 2])  - numpy: transpose(0, 2, 1).
    # Background: VOXEL_BOX_SIZE = (Lx_h, Ly_vert, Lz_h). After the swap the
    # vertical axis is last -> (h1, h2, vertical), as the ML model expects.
    grid_permuted = np.transpose(grid, (0, 2, 1))
    save_voxel_grid_flat_txt(output_path, grid_permuted, order=flatten_order)
    return xyz.shape[0], int(grid.sum())


# Parallel worker
_VOXEL_SETTINGS = None


def _init_voxel_worker(settings: dict) -> None:
    """
    Called once per worker process; stores the voxel settings.
    """

    global _VOXEL_SETTINGS
    _VOXEL_SETTINGS = settings


def _voxel_worker(task):
    """
    One PCD -> one voxelgrid .txt per center.
    task = (pcd_path, out_dir). Returns (pcd name, files written, points,
    occupied voxels of the last center) for the progress output.
    """

    st = _VOXEL_SETTINGS
    pcd = Path(task[0])
    out_dir = Path(task[1])
    base = pcd.stem
    n_pts = n_occ = 0
    centers = st["centers"]
    for c_idx, center in enumerate(centers, start=1):
        if len(centers) > 1:
            out_name = "{}_center{}.txt".format(base, c_idx)
        else:
            out_name = "{}.txt".format(base)
        n_pts, n_occ = process_pcd(pcd, out_dir / out_name,
                                   st["voxel_size"], st["box_size"], center,
                                   st["flip_y"],
                                   visualize=st["visualize"],
                                   visualize_format=st["vis_format"],
                                   sensor_rotation_deg=st["sensor_rot"],
                                   flip_x=st["flip_x"],
                                   flip_z=st["flip_z"],
                                   ground_mode=st["ground_mode"],
                                   flatten_order=st["flatten_order"])
    return pcd.name, len(centers), n_pts, n_occ


def _report_progress(i, n, name, n_pts, n_occ) -> None:
    if i == 1 or i % 100 == 0 or i == n:
        print("    [{:>5}/{}] {}  ({} points, {} blocked voxels)".format(
            i, n, name, n_pts, n_occ))


def process_minute(sim_min: int) -> None:
    """
    Converts all .pcd scans of one minute into voxel grids.
    """

    t_start = time.time()

    pcd_dir = cfg.LIDAR_SCANS_DIR / cfg.minute_folder_name(sim_min)
    out_dir = cfg.LIDAR_VOXELGRID_DIR / cfg.minute_folder_name(sim_min)

    print("\n=== LiDAR -> Voxelgrid: Minute {} ===".format(sim_min))
    if not pcd_dir.is_dir():
        print("ERROR: LiDAR folder missing: {}".format(pcd_dir))
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    pcd_files = sorted(pcd_dir.glob("*.pcd"))
    # Blensor writes an ideal AND a '_noisy' PCD per scan. Unless enabled in
    # the config, only the ideal scans are voxelized (half the run time).
    if not cfg.VOXEL_INCLUDE_NOISY_PCD:
        pcd_files = [p for p in pcd_files if "_noisy" not in p.name]
    if not pcd_files:
        print(" No .pcd files in {}.".format(pcd_dir))
        return

    voxel_size = cfg.VOXEL_GRANULARITY
    box_size   = cfg.VOXEL_BOX_SIZE
    centers    = cfg.VOXEL_CENTERS
    flip_y     = cfg.VOXEL_FLIP_Y
    visualize  = cfg.VOXEL_VISUALIZE
    vis_format = cfg.VOXEL_VISUALIZE_FORMAT
    sensor_rot = cfg.SENSOR_ROTATION_DEG
    flip_x     = cfg.VOXEL_FLIP_X
    flip_z     = cfg.VOXEL_FLIP_Z

    # Ground/tilt correction mode.
    #   "deterministic": points come sensor-centered + world-aligned out of
    #                    Blensor (rotation-only world_transformation), only
    #                    Z-up -> Y-up follows.
    ground_mode = cfg.GROUND_ALIGN_MODE
    print("Ground-Correction: {}".format(ground_mode))

    print("{} PCDs, Granularity {} m, Box {} m, {} center(s), Visualization={}".format(
        len(pcd_files), voxel_size, tuple(box_size), len(centers),
        "{} ({})".format(visualize, vis_format) if visualize else False))
    if visualize:
        print("(Visualization active - may slow down the run.)")

    # The scans are independent -> one task per PCD in a process pool.
    # All settings go to the workers ONCE via the initializer; a task is only
    # (pcd_path, out_dir). Each task writes its own .txt.
    settings = dict(voxel_size=voxel_size, box_size=box_size, centers=centers,
                    flip_y=flip_y, visualize=visualize, vis_format=vis_format,
                    sensor_rot=sensor_rot, flip_x=flip_x, flip_z=flip_z,
                    ground_mode=ground_mode,
                    flatten_order=cfg.VOXEL_FLATTEN_ORDER)
    jobs = max(1, int(cfg.VOXEL_PARALLEL_JOBS))
    tasks = [(str(pcd), str(out_dir)) for pcd in pcd_files]
    print("Parallel jobs: {}".format(jobs))

    n_done = 0
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_voxel_worker,
                                 initargs=(settings,)) as ex:
            results = ex.map(_voxel_worker, tasks, chunksize=8)
            for i, (name, n_files, n_pts, n_occ) in enumerate(results, start=1):
                n_done += n_files
                _report_progress(i, len(tasks), name, n_pts, n_occ)
    else:
        _init_voxel_worker(settings)
        for i, task in enumerate(tasks, start=1):
            name, n_files, n_pts, n_occ = _voxel_worker(task)
            n_done += n_files
            _report_progress(i, len(tasks), name, n_pts, n_occ)

    dt = time.time() - t_start
    print("=== Minute {}: {} Voxelgrids calculated in {:.1f}s ({}) ===".format(
        sim_min, n_done, dt, out_dir))


# ===========================================================================
# Standalone visualization of a single PCD (CLI)
# ===========================================================================
def visualize_single_pcd(pcd_path_str: str,
                         out_dir_str: str = None,
                         visualize_format: str = "matlab") -> int:
    """
    CLI mode: creates the visualization(s) for a single PCD file.

    Per VOXEL_CENTERS entry:
      * visualize_format='matlab' -> .mat + .m  (interactive in MATLAB)
      * visualize_format='png'    -> .png       (static snapshot)
      * visualize_format='both'   -> both
    """

    pcd_path = Path(pcd_path_str).resolve()
    if not pcd_path.is_file():
        print("ERROR: PCD not found: {}".format(pcd_path))
        return 1

    # Same alignment as the batch run: GROUND_ALIGN_MODE decides.
    ground_mode = cfg.GROUND_ALIGN_MODE
    xyz = align_points(pcd_path, ground_mode,
                       flip_y=cfg.VOXEL_FLIP_Y,
                       flip_x=cfg.VOXEL_FLIP_X,
                       flip_z=cfg.VOXEL_FLIP_Z,
                       sensor_rotation_deg=cfg.SENSOR_ROTATION_DEG,
                       verbose=True)
    print("PCD: {}  ({} points, ground correction: {})".format(
        pcd_path.name, len(xyz), ground_mode))

    voxel_size = cfg.VOXEL_GRANULARITY
    box_size   = cfg.VOXEL_BOX_SIZE

    out_dir = Path(out_dir_str) if out_dir_str else pcd_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for c_idx, center in enumerate(cfg.VOXEL_CENTERS, start=1):
        grid = voxelize_fixed_grid(xyz, voxel_size, box_size, center)
        n_occ = int(grid.sum())

        suffix = "_center{}".format(c_idx) if len(cfg.VOXEL_CENTERS) > 1 else ""
        base = out_dir / "{}{}_voxel".format(pcd_path.stem, suffix)
        title = "{}{}".format(pcd_path.stem, suffix)

        if visualize_format in ("png", "both"):
            png_path = base.with_suffix(".png")
            visualize_voxel_grid(xyz, grid, voxel_size, box_size, center,
                                 png_path, title=title)
            print(" -> {}  ({} occupied voxels)".format(png_path, n_occ))

        if visualize_format in ("matlab", "both"):
            visualize_voxel_grid_matlab(xyz, grid, voxel_size, box_size,
                                        center, base, title=title)
            print(" -> {}.mat + {}.m  ({} occupied voxels, open in MATLAB)".format(
                base, base, n_occ))

    return 0


# ===========================================================================
# Entry point
# ===========================================================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description="LiDAR-PCD -> 3D-Voxelgrid (+ optional interactive Visualization).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--visualize", metavar="PCD",
        help="Instead of processing the minutes: voxelize and visualize ONLY "
             "this one PCD file (for debugging / inspection).",
    )
    parser.add_argument(
        "--format", choices=["matlab", "png", "both"], default="matlab",
        help="Format of the visualization (with --visualize). matlab "
             "(default) writes a .mat + .m for interactive navigation in "
             "MATLAB; png writes a static snapshot; both = both.",
    )
    parser.add_argument(
        "--out-dir", metavar="DIR",
        help="(together with --visualize) output folder. "
             "Default: the folder of the PCD.",
    )
    args = parser.parse_args()

    if args.visualize:
        return visualize_single_pcd(args.visualize, args.out_dir,
                                    visualize_format=args.format)

    for sim_min in range(cfg.START_MINUTE, cfg.END_MINUTE + 1):
        process_minute(sim_min)
    return 0


if __name__ == "__main__":
    sys.exit(main())
