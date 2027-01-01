"""Safe writing of result files."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


@contextmanager
def write_complete(path: Path) -> Iterator[BinaryIO]:
    """Open a file that appears under its name only once it is completely written.

    Interrupted runs continue with the files that exist, so an existing file must be complete.
    """
    path = Path(path)
    unfinished = path.with_name(path.name + ".tmp")
    with open(unfinished, "wb") as file:
        yield file
    unfinished.replace(path)
