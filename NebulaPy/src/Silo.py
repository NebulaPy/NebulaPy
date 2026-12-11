"""Discovery and time-based batching of PION silo files."""

from __future__ import annotations

from numbers import Integral, Real
from pathlib import Path
import re

import astropy.units as unit
from pypion.ReadData import ReadData
from pypion.SiloHeader_data import OpenData

from NebulaPy.src.LoggingConfig import NebulaError, get_logger


logger = get_logger(__name__)


class Silo:
    """Organize uniform or nested-grid silo files into simulation snapshots."""

    _TIME_UNITS = {
        "s": unit.s,
        "sec": unit.s,
        "second": unit.s,
        "seconds": unit.s,
        "min": unit.min,
        "minute": unit.min,
        "minutes": unit.min,
        "h": unit.h,
        "hr": unit.h,
        "hour": unit.h,
        "hours": unit.h,
        "d": unit.day,
        "day": unit.day,
        "days": unit.day,
        "yr": unit.yr,
        "year": unit.yr,
        "years": unit.yr,
        "kyr": unit.kyr,
        "myr": unit.Myr,
        "gyr": unit.Gyr,
    }
    # PION snapshot file names, <filebase>[_levelLL]_GGGG.NNNNNNNN.silo:
    # LL the grid level (only in the old nested-grid layout, one set of files
    # per level), GGGG the file group (PMPIO; 0000 in serial runs), NNNNNNNN
    # the step.  Since PION 3.0.0-dev.2 (header 'silo_format' 2) one set of
    # files holds every level, so nested-grid files have no _levelLL.
    _FILE_NAME = re.compile(
        r"^(?P<base>.+?)(?:_level(?P<level>\d{2}))?"
        r"_(?P<group>\d{4})\.(?P<step>\d+)\.silo$"
    )

    @classmethod
    def _time_unit(cls, time_unit):
        """Return an Astropy time unit and its preferred display label."""
        if time_unit is None:
            return unit.s, "sec"

        key = str(time_unit).strip().lower()
        selected_unit = cls._TIME_UNITS.get(key)
        if selected_unit is None:
            supported = "sec, min, hour, day, yr, kyr, Myr, Gyr"
            raise NebulaError(
                f"Unsupported time unit '{time_unit}'. Supported units: {supported}"
            )

        display_labels = {"myr": "Myr", "gyr": "Gyr"}
        return selected_unit, display_labels.get(key, key)

    @staticmethod
    def _validate_inputs(directory, filebase, start_time, finish_time, out_frequency):
        if not isinstance(directory, (str, Path)):
            raise NebulaError("directory must be a path-like string")
        if not isinstance(filebase, str) or not filebase.strip():
            raise NebulaError("filebase must be a non-empty string")

        for name, value in (("start_time", start_time), ("finish_time", finish_time)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Real)
            ):
                raise NebulaError(f"{name} must be a real number or None")

        if (
            start_time is not None
            and finish_time is not None
            and start_time > finish_time
        ):
            raise NebulaError(
                "start_time must be smaller than or equal to finish_time"
            )

        if out_frequency is not None and (
            isinstance(out_frequency, bool)
            or not isinstance(out_frequency, Integral)
            or out_frequency <= 0
        ):
            raise NebulaError(
                "out_frequency must be a positive integer or None"
            )

    @staticmethod
    def _simulation_time(silo_set, coordinate_system):
        """Read one snapshot time in seconds."""
        data = ReadData([str(path) for path in silo_set])
        try:
            readers = {
                1: data.get_3Darray,
                2: data.get_2Darray,
                3: data.get_1Darray,
            }
            reader = readers.get(coordinate_system)
            if reader is None:
                raise NebulaError(
                    f"Unsupported coordinate-system identifier: {coordinate_system}"
                )
            return float((reader("Density")["sim_time"] * unit.s).value)
        finally:
            data.close()

    @staticmethod
    def _header_details(all_silos):
        """Read grid metadata once from the silo collection."""
        header = OpenData([str(path) for path in all_silos])
        try:
            header.db.SetDir("/header")
            coordinate_system = int(header.db.GetVar("coord_sys"))
            level_count = int(header.db.GetVar("grid_nlevels"))
        finally:
            header.close()

        if level_count < 1:
            raise NebulaError(
                f"Invalid number of grid levels in silo header: {level_count}"
            )
        if coordinate_system not in {1, 2, 3}:
            raise NebulaError(
                f"Unsupported coordinate-system identifier: {coordinate_system}"
            )
        return coordinate_system, level_count

    @classmethod
    def _snapshot_index(cls, all_silos, filebase):
        """Find the snapshots of a run in its file names.

        Returns ``{step: {level: path}}``.  A snapshot in the old nested-grid
        layout (one set of files per level, ``_levelLL`` in the name) has one
        file per level; one written by PION 3.0.0-dev.2 or later (or on a
        uniform grid) has one file, under level None.  A run restarted with a
        newer PION can have both.  Only file group 0000 is listed: pypion opens
        a snapshot's other groups from it.
        """
        snapshots = {}
        for path in all_silos:
            match = cls._FILE_NAME.match(path.name)
            if (
                match is None
                or match.group("base") != filebase
                or match.group("group") != "0000"
            ):
                continue
            step = match.group("step")
            level = match.group("level")
            level = None if level is None else int(level)
            files = snapshots.setdefault(step, {})
            if level in files or (files and (level is None) != (None in files)):
                raise NebulaError(f"Duplicate silo files for step {step}")
            files[level] = path
        return snapshots

    @staticmethod
    def _sample_snapshots(snapshots, out_frequency):
        """Apply output frequency while retaining the first and final snapshots."""
        if out_frequency is None or len(snapshots) <= 1:
            return snapshots

        indices = set(range(0, len(snapshots), out_frequency))
        indices.add(len(snapshots) - 1)
        return [snapshots[index] for index in sorted(indices)]

    @classmethod
    def batch(
        cls,
        directory,
        filebase,
        start_time=None,
        finish_time=None,
        time_unit=None,
        out_frequency=None,
    ):
        """Return silo files grouped by time and nested-grid level.

        Supported time scales include seconds, minutes, hours, days, years,
        kiloyears (kyr), megayears (Myr), and gigayears (Gyr).
        """
        cls._validate_inputs(
            directory,
            filebase,
            start_time,
            finish_time,
            out_frequency,
        )
        selected_unit, display_unit = cls._time_unit(time_unit)
        seconds_per_unit = selected_unit.to(unit.s)
        start_seconds = (
            start_time * seconds_per_unit if start_time is not None else None
        )
        finish_seconds = (
            finish_time * seconds_per_unit if finish_time is not None else None
        )

        root = Path(directory).expanduser()
        if not root.is_dir():
            raise NebulaError(f"Silo directory does not exist: {root}")

        filename_prefix = f"{filebase}_"
        all_silos = sorted(
            path
            for path in root.iterdir()
            if path.is_file()
            and path.suffix == ".silo"
            and path.name.startswith(filename_prefix)
        )
        snapshot_files = cls._snapshot_index(all_silos, filebase)
        if not snapshot_files:
            raise NebulaError(
                f"No '{filebase}' silo files found in '{root}'"
            )

        first = snapshot_files[min(snapshot_files)]
        coordinate_system, level_count = cls._header_details(
            [first[None] if None in first else first[min(first)]]
        )
        logger.info("Batching silo files into time instances")
        logger.info(
            "Grid: %s",
            "uniform" if level_count == 1 else f"nested with {level_count} levels",
        )
        logger.debug(
            "Batch selection: directory=%s, filebase=%s, files=%s, start=%s %s, "
            "finish=%s %s, frequency=%s",
            root,
            filebase,
            len(all_silos),
            start_time,
            display_unit,
            finish_time,
            display_unit,
            out_frequency,
        )

        candidates = []
        for step in sorted(snapshot_files):
            files = snapshot_files[step]
            if None in files:
                # one set of files for all levels
                candidates.append(([files[None]], step))
                continue
            if level_count == 1:
                candidates.append(([files[min(files)]], step))
                continue
            # old layout: one file per level
            if 0 not in files:
                continue
            missing = [lev for lev in range(level_count) if lev not in files]
            if missing:
                raise NebulaError(
                    f"Missing silo file for level {missing[0]} step {step}"
                )
            candidates.append(([files[lev] for lev in range(level_count)], step))
        if not candidates:
            raise NebulaError(f"No complete '{filebase}' snapshots found in '{root}'")

        timed_snapshots = [
            (cls._simulation_time(snapshot[:1], coordinate_system), snapshot, instant)
            for snapshot, instant in candidates
        ]
        timed_snapshots.sort(key=lambda item: item[0])
        simulation_start = timed_snapshots[0][0]
        simulation_finish = timed_snapshots[-1][0]

        if finish_seconds is not None and finish_seconds > simulation_finish:
            logger.warning(
                f"Specified finish time {float(finish_time):.3f} {display_unit} "
                f"exceeds the simulation walltime "
                f"{simulation_finish / seconds_per_unit:.3f} {display_unit}"
            )

        selected = [
            item
            for item in timed_snapshots
            if (start_seconds is None or item[0] >= start_seconds)
            and (finish_seconds is None or item[0] <= finish_seconds)
        ]
        if not selected:
            raise NebulaError(
                "No silo files found in the specified time range; "
                "check the selection criteria"
            )

        selected = cls._sample_snapshots(selected, out_frequency)

        snapshots = [[str(path) for path in snapshot] for _, snapshot, _ in selected]

        selected_start = selected[0][0] / seconds_per_unit
        selected_finish = selected[-1][0] / seconds_per_unit
        logger.info(
            "Batched %s time instances spanning %.3f–%.3f %s",
            len(snapshots),
            selected_start,
            selected_finish,
            display_unit,
        )
        logger.debug(
            "Simulation coverage: %.3f–%.3f %s",
            simulation_start / seconds_per_unit,
            simulation_finish / seconds_per_unit,
            display_unit,
        )
        return snapshots
