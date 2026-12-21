import errno
import os

import pytest

from reachaq.app.model import atomic_session_io
from reachaq.app.model.atomic_session_io import atomic_publish_file, fsync_file


def test_an_interrupted_sibling_write_leaves_no_temporary_file(tmp_path):
    # KeyboardInterrupt is not an Exception, so the hidden .tmp stayed (B5-27).
    target = tmp_path / "out.json"

    def write(path):
        path.write_text("partial", encoding="utf-8")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        atomic_publish_file(target, write)

    assert list(tmp_path.iterdir()) == []


def test_a_directory_fsync_failure_after_publishing_is_not_a_failed_write(tmp_path, monkeypatch, caplog):
    # The file was already in place; reporting the write as failed was wrong (B5-27).
    target = tmp_path / "out.json"

    def fail(path):
        raise OSError(errno.EIO, "directory fsync failed")

    monkeypatch.setattr(atomic_session_io, "fsync_directory", fail)

    assert atomic_publish_file(target, lambda path: path.write_text("{}", encoding="utf-8")) == target
    assert target.read_text(encoding="utf-8") == "{}"
    assert "directory fsync failed" in caplog.text


def test_fsync_file_uses_a_writable_handle_on_windows(tmp_path, monkeypatch):
    # Windows refuses os.fsync on a read-only handle (EBADF), so every atomic
    # write failed there (B5-28).
    fcntl = pytest.importorskip("fcntl")
    path = tmp_path / "file.bin"
    path.write_bytes(b"x")
    modes = []
    # Only around the call: pytest itself builds paths from os.name when it
    # reports a failure.
    with monkeypatch.context() as patch:
        patch.setattr(atomic_session_io.os, "name", "nt")
        patch.setattr(
            atomic_session_io.os, "fsync",
            lambda fd: modes.append(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE),
        )
        fsync_file(path)

    assert modes == [os.O_RDWR]
