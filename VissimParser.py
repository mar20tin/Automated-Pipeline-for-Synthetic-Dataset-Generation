"""
Vissim Trajectory Parser
========================

Imports PTV Vissim vehicle and pedestrian trajectory files (.fzp / .pp),
normalises them into pandas DataFrames and exports CSV views that can be
processed.

Paths and encodings come from project_config.py, so the combined CSV
always lands where BlenderActions.py and run_pipeline.py read it:
    output : VISSIM_EXPORT_DIR / COMBINED_CSV_NAME   (UTF-8)
    input  : VISSIM_VEHICLE_FILE / VISSIM_PEDESTRIAN_FILE, or --vehicle /
             --pedestrian, or the only *.fzp / *.pp in VISSIM_EXPORT_DIR;
             asks only if none of these is unique.

Usage
-----
    python VissimParser.py
    python VissimParser.py --vehicle traj.fzp --pedestrian traj.pp
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd

import project_config as cfg


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ParserConfig:
    """
    Set output paths and formatting options for CSV exports.

    Defaults come from project_config. 'encoding' is used for READING
    the Vissim files, 'output_encoding' for WRITING the CSVs; BlenderActions
    reads the combined CSV strictly as UTF-8, so the output stays UTF-8.
    """

    output_dir: Path = field(default_factory=lambda: Path(cfg.VISSIM_EXPORT_DIR))
    combined_name: str = cfg.COMBINED_CSV_NAME
    encoding: str = cfg.VISSIM_INPUT_ENCODING
    output_encoding: str = "utf-8"
    csv_separator: str = ","


# ---------------------------------------------------------------------------
# File reader
# ---------------------------------------------------------------------------
class VissimFileReader:
    """
    Reads a single Vissim trajectory file with a header prefix.
    """

    @staticmethod
    def _detect_encoding(file_path: Path, default: str) -> str:
        """
        UTF-16 files start with a byte-order mark; everything else is read
        with the configured encoding. (The NUL stripping below suggests that
        UTF-16 exports occurred: read as UTF-8 they contain a NUL after
        every character.)
        """

        with open(file_path, "rb") as fh:
            bom = fh.read(4)
        if bom.startswith((b"\xff\xfe", b"\xfe\xff")):
            return "utf-16"
        if bom.startswith(b"\xef\xbb\xbf"):
            return "utf-8-sig"
        return default

    @staticmethod
    def read(file_path: Path, data_prefix: str,
             encoding: str = "utf-8") -> pd.DataFrame:
        """
        Locate the header row starting with ``data_prefix`` (e.g. ``$VEHICLE:``),
        parse the semicolon-separated columns and convert numeric values.

        Undecodable bytes are replaced instead of aborting the import: only the
        numeric data columns are used, and a stray byte in a comment line of
        the Vissim header must not stop the export.
        """

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        enc = VissimFileReader._detect_encoding(file_path, encoding)
        with open(file_path, "r", encoding=enc, errors="replace") as fh:
            lines = fh.readlines()

        header: List[str] = []
        data_start = 0
        for i, line in enumerate(lines):
            if line.startswith(data_prefix):
                header = line.strip().replace(data_prefix, "").split(";")
                data_start = i + 1
                break

        if not header:
            raise ValueError(
                f"Header prefix '{data_prefix}' not found in {file_path}"
            )

        # Parse data rows, stripping NUL/whitespace/CR artefacts
        rows = [
            [val.strip("\x00\r\n\t ") for val in line.split(";")]
            for line in lines[data_start:]
            if line.strip()
        ]
        df = pd.DataFrame(rows, columns=header)

        # Numeric conversion of the columns that are completely numeric; the
        # columns the pipeline uses are converted value by value afterwards
        # (VissimTrajectoryParser._clean_numeric), so a single empty value
        # does not leave a whole column as text.
        for col in df.columns:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().all():
                df[col] = converted

        return df


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
class VissimTrajectoryParser:
    """
    Parse and export Vissim trajectory data for vehicles and pedestrians.
    """

    VEHICLE_COLS = [
        "SIMSEC", "NO",
        "COORDFRONTX", "COORDFRONTY", "COORDFRONTZ",
        "COORDREARX",  "COORDREARY",  "COORDREARZ",
        "ORIENTATIONANGLE", "HEIGHT", "WIDTH", "LENGTH",
    ]
    PEDESTRIAN_COLS = [
        "SIMSEC", "NO",
        "COORDCENTX",  "COORDCENTY",  "COORDCENTZ",
        "COORDFRONTX", "COORDFRONTY", "COORDFRONTZ",
        "COORDREARX",  "COORDREARY",  "COORDREARZ",
    ]
    COMBINED_COLS = [
        "SIMSEC", "TYPE", "NO",
        "COORDCENTX",  "COORDCENTY",  "COORDCENTZ",
        "COORDFRONTX", "COORDFRONTY", "COORDFRONTZ",
        "COORDREARX",  "COORDREARY",  "COORDREARZ",
        "ORIENTATIONANGLE", "HEIGHT", "WIDTH", "LENGTH",
    ]

    # Rows without a valid value in these columns cannot be placed in the
    # scene and are dropped. Missing vehicle dimensions / orientation are
    # written as empty cells; BlenderActions then uses its default values.
    VEHICLE_REQUIRED = [
        "SIMSEC", "NO",
        "COORDFRONTX", "COORDFRONTY", "COORDFRONTZ",
        "COORDREARX",  "COORDREARY",  "COORDREARZ",
    ]
    PEDESTRIAN_REQUIRED = [
        "SIMSEC", "NO", "COORDCENTX", "COORDCENTY", "COORDCENTZ",
    ]

    def __init__(self, config: Optional[ParserConfig] = None) -> None:
        self.config = config or ParserConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.df_vehicles: Optional[pd.DataFrame] = None
        self.df_pedestrians: Optional[pd.DataFrame] = None

    def load(self, vehicle_file: Path, pedestrian_file: Path) -> None:
        """
        Load both source files into memory.
        """

        enc = self.config.encoding
        print("Loading vehicle data...")
        self.df_vehicles = VissimFileReader.read(vehicle_file, "$VEHICLE:", enc)
        print("Loading pedestrian data...")
        self.df_pedestrians = VissimFileReader.read(pedestrian_file, "$PEDESTRIAN:", enc)
        self.df_vehicles = self._clean_numeric(
            self.df_vehicles, self.VEHICLE_COLS, self.VEHICLE_REQUIRED, "vehicle")
        self.df_pedestrians = self._clean_numeric(
            self.df_pedestrians, self.PEDESTRIAN_COLS, self.PEDESTRIAN_REQUIRED,
            "pedestrian")
        print(
            f"Loaded {len(self.df_vehicles)} vehicle rows, "
            f"{len(self.df_pedestrians)} pedestrian rows.\n"
        )

    @staticmethod
    def _clean_numeric(df: pd.DataFrame, cols: List[str], required: List[str],
                       label: str) -> pd.DataFrame:
        """
        Converts the used columns value by value to numbers (empty or
        non-numeric values -> NaN) and drops the rows with NaN in a required
        column. Without this, one empty value leaves the whole column as text:
        the vehicle centre computation fails, or Blender crashes on float("").
        """

        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{label} file is missing column(s) {missing}")
        df = df.copy()
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = df[required].isna().any(axis=1)
        if bad.any():
            print(f"WARNING: {int(bad.sum())} {label} row(s) without a valid "
                  f"time/ID/position dropped (empty or non-numeric value).")
            df = df[~bad].reset_index(drop=True)
        optional = [c for c in cols if c not in required]
        n_opt = int(df[optional].isna().any(axis=1).sum()) if optional else 0
        if n_opt:
            print(f"NOTE: {n_opt} {label} row(s) with an empty value in "
                  f"{optional} - left empty in the CSV (BlenderActions uses its "
                  f"default vehicle size/orientation for empty cells).")
        return df

    def _ensure_loaded(self) -> None:
        if self.df_vehicles is None or self.df_pedestrians is None:
            raise RuntimeError("Data not loaded, call load().")

    def _save(self, df: pd.DataFrame, filename: str) -> Path:
        path = self.config.output_dir / filename
        df.to_csv(path, index=False, sep=self.config.csv_separator,
                  encoding=self.config.output_encoding)
        print(f" -> {path.name}")
        return path

    def _build_combined(self) -> pd.DataFrame:
        """
        Merge vehicle and pedestrian frames into a single table.
        """

        df_veh = self.df_vehicles[self.VEHICLE_COLS].copy()
        df_veh["TYPE"] = "Vehicle"

        # Vehicles get no center from Vissim - use midpoint of front and rear
        df_veh["COORDCENTX"] = (df_veh["COORDFRONTX"] + df_veh["COORDREARX"]) / 2.0
        df_veh["COORDCENTY"] = (df_veh["COORDFRONTY"] + df_veh["COORDREARY"]) / 2.0
        df_veh["COORDCENTZ"] = (df_veh["COORDFRONTZ"] + df_veh["COORDREARZ"]) / 2.0

        df_ped = self.df_pedestrians[self.PEDESTRIAN_COLS].copy()
        df_ped["TYPE"] = "Pedestrian"
        # Pad vehicle-only columns with zero for pedestrians
        for col in ("ORIENTATIONANGLE", "HEIGHT", "WIDTH", "LENGTH"):
            df_ped[col] = 0.0

        return pd.concat([df_veh, df_ped], ignore_index=True)[self.COMBINED_COLS]

    # Individual exports
    def export_raw(self) -> None:
        """
        Table 1: Export both source files verbatim as CSV.
        """
         
        self._ensure_loaded()
        self._save(self.df_vehicles,    "1_vehicles_all_columns.csv")
        self._save(self.df_pedestrians, "1_pedestrians_all_columns.csv")

    def export_vehicle_subset(self) -> pd.DataFrame:
        """
        Table 2: Export vehicle file as CSV.
        """

        self._ensure_loaded()
        df = self.df_vehicles[self.VEHICLE_COLS].copy()
        self._save(df, "2_vehicles_coordinates.csv")
        return df

    def export_pedestrian_subset(self) -> pd.DataFrame:
        """
        Table 3: Export pedestrian file as CSV.
        """

        self._ensure_loaded()
        df = self.df_pedestrians[self.PEDESTRIAN_COLS].copy()
        self._save(df, "3_pedestrians_coordinates.csv")
        return df

    def export_combined_by_timestep(self) -> pd.DataFrame:
        """
        Table 4: Export both files merged, ordered by SIMSEC, TYPE, NO.
        This is the file used by BlenderActions.py (Blender/BlenSor).
        """

        self._ensure_loaded()
        df = self._build_combined().sort_values(["SIMSEC", "TYPE", "NO"])
        # Name from project_config.COMBINED_CSV_NAME (was hard-coded)
        self._save(df, self.config.combined_name)
        return df

    def export_all(self) -> None:
        """
        Run every exporter in sequence.
        """

        # Choose the exports you want to run
        # Only the combined CSV is the only one used by BlenderActions.py

        # self.export_raw()
        # self.export_vehicle_subset()
        # self.export_pedestrian_subset()
        self.export_combined_by_timestep()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _clean(raw: str) -> Path:
    """
    Remove quotes and whitespace from drag-and-drop CLI input.
    """

    return Path(raw.strip(" '\""))


def _resolve_input(cli_value, cfg_value, pattern: str, label: str) -> Path:
    """
    Input file: CLI argument > project_config > the only <pattern> file
    in VISSIM_EXPORT_DIR > ask.
    """

    if cli_value:
        return _clean(cli_value)
    if cfg_value:
        return Path(cfg_value)
    candidates = sorted(Path(cfg.VISSIM_EXPORT_DIR).glob(pattern))
    if len(candidates) == 1:
        print(f"{label}: {candidates[0]}  (found in VISSIM_EXPORT_DIR)")
        return candidates[0]
    return _clean(input(f"Path to {label} ({pattern}): "))


def main() -> None:
    ap = argparse.ArgumentParser(description="Vissim .fzp/.pp -> combined CSV "
                                             "(paths from project_config.py).")
    ap.add_argument("--vehicle", help="vehicle trajectory file (.fzp)")
    ap.add_argument("--pedestrian", help="pedestrian trajectory file (.pp)")
    args = ap.parse_args()

    print("=== Vissim Trajectory Parser ===")
    veh = _resolve_input(args.vehicle, cfg.VISSIM_VEHICLE_FILE,
                         "*.fzp", "vehicle file")
    ped = _resolve_input(args.pedestrian, cfg.VISSIM_PEDESTRIAN_FILE,
                         "*.pp", "pedestrian file")

    config = ParserConfig()
    parser = VissimTrajectoryParser(config)

    try:
        parser.load(veh, ped)
        print("Exporting CSV tables...")
        parser.export_all()
        print(f"\nAll exports written to: {config.output_dir.resolve()}")
    except Exception as exc:
        print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
