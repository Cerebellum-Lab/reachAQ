"""DCS and animal files are written atomically (B6-14)."""
import os
import stat

import pytest

from reachaq.core import Offset3DTuple
from reachaq.core.animal.animal_subject import AnimalSubject
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig


def _dcs(x):
    return DiamondTriangleOffsetConfig(
        used_position=Offset3DTuple(x, 4.5, 6.5), measured_offset=Offset3DTuple(4.7, -34.0, -8.4),
        diamond_coord=Offset3DTuple(0, 0, 0), raw_diamond_coord=Offset3DTuple(3.6, -19.3, 0.7),
        version=DiamondTriangleOffsetConfig.current_config_version)


def test_a_dcs_save_that_fails_leaves_the_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "diamond_triangle_offset.yaml"
    _dcs(7.0).to_file(path)
    before = path.read_bytes()

    def refuse(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError):
        _dcs(8.0).to_file(path)
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["diamond_triangle_offset.yaml"]
    assert DiamondTriangleOffsetConfig.from_file(path).used_position.x == 7.0


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_an_animal_save_keeps_the_files_permissions(tmp_path):
    path = tmp_path / "animal1.json"
    AnimalSubject(name="animal1").to_file(path)
    os.chmod(path, 0o644)
    AnimalSubject(name="animal1").to_file(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert AnimalSubject.from_file(path).name == "animal1"


def test_a_file_written_in_steps_replaces_the_old_one_only_when_complete(tmp_path):
    # B9-14: the reach-event h5 was written with mode="w" then appended to, in
    # place, so a failure part way left a file readers took as complete.
    import pandas as pd
    import pytest

    from reachaq.core.atomic_file import written_then_renamed

    path = tmp_path / "reach.h5"
    pd.DataFrame({"a": [1]}).to_hdf(path, key="reach", mode="w")

    with pytest.raises(RuntimeError):
        with written_then_renamed(path) as staged:
            pd.DataFrame({"a": [2]}).to_hdf(staged, key="reach", mode="w")
            raise RuntimeError("failed before the second key")

    assert pd.read_hdf(path, "reach")["a"].tolist() == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reach.h5"]

    with written_then_renamed(path) as staged:
        pd.DataFrame({"a": [3]}).to_hdf(staged, key="reach", mode="w")
        pd.DataFrame({"b": [4]}).to_hdf(staged, key="pellet", mode="a")

    assert pd.read_hdf(path, "reach")["a"].tolist() == [3]
    assert pd.read_hdf(path, "pellet")["b"].tolist() == [4]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reach.h5"]
