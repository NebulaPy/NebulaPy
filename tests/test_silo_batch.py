"""Snapshot discovery in Silo.batch for both PION file layouts.

Old nested-grid layout: one set of files per level,
``<base>_levelLL_GGGG.NNNNNNNN.silo``.  PION 3.0.0-dev.2 and later
(header ``silo_format`` 2): one set of files per snapshot for all levels,
``<base>_GGGG.NNNNNNNN.silo``.  GGGG is the file group; only group 0000 is
returned, pypion opens the others from it.

The files here are empty: the header and the simulation time are patched.
"""

import pytest

from NebulaPy.src.LoggingConfig import NebulaError
from NebulaPy.src.Silo import Silo


def _touch(directory, names):
    for name in names:
        (directory / name).write_bytes(b"")


@pytest.fixture
def fake_silo(monkeypatch):
    """Patch the header (levels) and the snapshot time (from the step)."""

    def use(levels, coordinate_system=2):
        monkeypatch.setattr(
            Silo,
            "_header_details",
            classmethod(lambda cls, files: (coordinate_system, levels)),
        )
        monkeypatch.setattr(
            Silo,
            "_simulation_time",
            staticmethod(
                lambda files, coord: float(str(files[0]).rsplit(".", 2)[1])
            ),
        )

    return use


def _names(snapshots):
    return [[path.rsplit("/", 1)[1] for path in snap] for snap in snapshots]


def test_one_file_per_snapshot(tmp_path, fake_silo):
    fake_silo(levels=4)
    _touch(tmp_path, [
        "run_0000.00000000.silo",
        "run_0001.00000000.silo",  # second file group: not listed
        "run_0000.00000010.silo",
        "run_0001.00000010.silo",
        "run_other_0000.00000005.silo",  # another run with a longer name
        "run.txt",
    ])
    snaps = Silo.batch(tmp_path, "run")
    assert _names(snaps) == [
        ["run_0000.00000000.silo"],
        ["run_0000.00000010.silo"],
    ]


def test_one_set_of_files_per_level(tmp_path, fake_silo):
    fake_silo(levels=2)
    _touch(tmp_path, [
        f"run_level{lev:02d}_{grp:04d}.{step:08d}.silo"
        for lev in range(2) for grp in range(2) for step in (0, 10)
    ])
    snaps = Silo.batch(tmp_path, "run")
    assert _names(snaps) == [
        ["run_level00_0000.00000000.silo", "run_level01_0000.00000000.silo"],
        ["run_level00_0000.00000010.silo", "run_level01_0000.00000010.silo"],
    ]


def test_old_and_new_layouts_in_one_directory(tmp_path, fake_silo):
    """A run restarted with a newer PION has both layouts."""
    fake_silo(levels=2)
    _touch(tmp_path, [
        "run_level00_0000.00000000.silo",
        "run_level01_0000.00000000.silo",
        "run_0000.00000020.silo",
    ])
    snaps = Silo.batch(tmp_path, "run")
    assert _names(snaps) == [
        ["run_level00_0000.00000000.silo", "run_level01_0000.00000000.silo"],
        ["run_0000.00000020.silo"],
    ]


def test_uniform_grid(tmp_path, fake_silo):
    fake_silo(levels=1)
    _touch(tmp_path, ["run_0000.00000000.silo", "run_0000.00000100.silo"])
    snaps = Silo.batch(tmp_path, "run", start_time=50)
    assert _names(snaps) == [["run_0000.00000100.silo"]]


def test_missing_level(tmp_path, fake_silo):
    fake_silo(levels=3)
    _touch(tmp_path, [
        "run_level00_0000.00000000.silo",
        "run_level01_0000.00000000.silo",
    ])
    with pytest.raises(NebulaError, match="Missing silo file for level 2"):
        Silo.batch(tmp_path, "run")


def test_no_files(tmp_path, fake_silo):
    fake_silo(levels=1)
    _touch(tmp_path, ["other_0000.00000000.silo"])
    with pytest.raises(NebulaError, match="No 'run' silo files"):
        Silo.batch(tmp_path, "run")
