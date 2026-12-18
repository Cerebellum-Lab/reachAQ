"""The system configuration is saved atomically, and a load keeps a backup.

save_file opened system_configuration.yaml with "w", which empties it, and then
wrote: a full disk, a crash or a power cut part way left a cut-off file, and the
next start ran unconfigured. load_yaml_file(save_backup=True) made no backup
(audit B6-03).
"""

import errno
import os
import stat
from pathlib import Path

import pytest

from reachaq.core.configuration.system_configuration import SystemConfiguration


def _saved(tmp_path, **hardware) -> Path:
    configuration = SystemConfiguration()
    for name, value in hardware.items():
        setattr(configuration.hardware, name, value)
    path = SystemConfiguration.make_default_yaml_config_path(tmp_path)
    configuration.save_file(path, as_yaml=True)
    return path


def _leftovers(directory: Path):
    return sorted(path.name for path in directory.iterdir() if path.name.endswith(".tmp"))


def test_a_save_that_fails_part_way_leaves_the_last_file_whole(tmp_path, monkeypatch):
    path = _saved(tmp_path)
    before = path.read_bytes()
    changed = SystemConfiguration.load_yaml_file(path)
    changed.hardware.rehome_after_can_failure = False

    writes = []
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", _disk_full(Path.open, writes))
        with pytest.raises(OSError):
            changed.save_file(path, as_yaml=True)

    assert writes, "the save never wrote"
    assert path.read_bytes() == before
    assert SystemConfiguration.load_yaml_file(path).hardware.rehome_after_can_failure is True
    assert _leftovers(tmp_path) == []


def _disk_full(real_open, writes):
    """A Path.open whose files opened for writing take half of each write, then raise ENOSPC."""

    def open_(path, mode="r", *args, **kwargs):
        stream = real_open(path, mode, *args, **kwargs)
        if "w" not in mode:
            return stream
        real_write = stream.write

        def write(text):
            writes.append(path)
            real_write(text[:len(text) // 2])
            stream.flush()
            raise OSError(errno.ENOSPC, "No space left on device")

        stream.write = write
        return stream

    return open_


def test_a_save_replaces_the_file_and_leaves_nothing_behind(tmp_path):
    path = _saved(tmp_path)
    changed = SystemConfiguration.load_yaml_file(path)
    changed.hardware.rehome_after_can_failure = False

    changed.save_file(path, as_yaml=True)

    assert SystemConfiguration.load_yaml_file(path).hardware.rehome_after_can_failure is False
    assert _leftovers(tmp_path) == []


def test_a_json_save_is_atomic_too(tmp_path, monkeypatch):
    base = tmp_path / "system_configuration"
    SystemConfiguration().save_file(base, as_json=True)
    json_path = base.with_suffix(".json")
    before = json_path.read_bytes()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", _disk_full(Path.open, []))
        with pytest.raises(OSError):
            SystemConfiguration().save_file(base, as_json=True)

    assert json_path.read_bytes() == before
    assert _leftovers(tmp_path) == []


def test_a_load_with_save_backup_keeps_a_copy_of_the_file_it_loaded(tmp_path):
    path = _saved(tmp_path, rehome_after_can_failure=False)

    SystemConfiguration.load_yaml_file(path, save_backup=True)

    backup = path.with_name(path.name + ".bak")
    assert backup.read_bytes() == path.read_bytes()
    assert SystemConfiguration.load_yaml_file(backup).hardware.rehome_after_can_failure is False


def test_a_load_without_save_backup_writes_nothing(tmp_path):
    path = _saved(tmp_path)

    SystemConfiguration.load_yaml_file(path)

    assert sorted(item.name for item in tmp_path.iterdir()) == [path.name]


def test_a_file_that_fails_to_load_does_not_replace_the_backup(tmp_path):
    path = _saved(tmp_path, rehome_after_can_failure=False)
    SystemConfiguration.load_yaml_file(path, save_backup=True)
    backup = path.with_name(path.name + ".bak")
    good = backup.read_bytes()
    path.write_text("!SystemConfiguration {version: 60, cameras: [")

    with pytest.raises(Exception):
        SystemConfiguration.load_yaml_file(path, save_backup=True)

    assert backup.read_bytes() == good


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_a_save_keeps_the_permissions_of_the_file_it_replaces(tmp_path):
    # christielab10's file is mode 777; a replace must not narrow it to the umask.
    path = _saved(tmp_path)
    os.chmod(path, 0o777)
    SystemConfiguration.load_yaml_file(path).save_file(path, as_yaml=True)
    assert stat.S_IMODE(path.stat().st_mode) == 0o777
