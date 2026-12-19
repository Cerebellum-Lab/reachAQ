"""Write a small file so that a failure part way leaves the previous one whole."""

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Union
from uuid import uuid4


def write_atomically(path: Path, content: Union[str, bytes],
                     validate: Optional[Callable[[Path], Any]] = None) -> None:
    """Write `content` to `path` so that a failure part way leaves the previous file whole.

    The steps of app.model.atomic_session_io.atomic_publish_file, which core
    does not import: a temporary file beside the target, fsync, an optional
    check of what was written, os.replace, then fsync of the directory.
    """
    staged = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with staged.open("wb" if isinstance(content, bytes) else "w") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        if validate is not None:
            validate(staged)
        try:
            # Keep the replaced file's permissions; a new file would take the umask's.
            os.chmod(staged, path.stat().st_mode & 0o7777)
        except FileNotFoundError:
            pass
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        except OSError:
            pass  # some file systems refuse a directory fsync; the replace has happened
        finally:
            os.close(descriptor)


@contextmanager
def written_then_renamed(path: Union[str, Path]) -> Iterator[str]:
    """Yield a temporary path beside `path`; rename it onto `path` when the block ends.

    For files written by a library in several steps (pandas HDF5 keys, a
    pickle): a failure part way removes the temporary file and leaves the
    previous `path`, if any, whole, so a reader never takes a truncated file
    for a complete one.
    """
    path = Path(path)
    staged = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield str(staged)
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
