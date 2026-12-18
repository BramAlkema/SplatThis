"""Atomic file publication used by the binary and XML exporters."""

from __future__ import annotations

import gzip
import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def atomic_output_path(output_path: str | Path) -> Iterator[Path]:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else 0o644
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        yield temporary
        with temporary.open("rb+") as stream:
            os.fsync(stream.fileno())
        temporary.chmod(mode)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(
    output_path: str | Path, content: str, *, encoding: str = "utf-8"
) -> None:
    with atomic_output_path(output_path) as temporary:
        temporary.write_text(content, encoding=encoding)


def write_svg_text(output_path: str | Path, content: str) -> None:
    """Write plain SVG or reproducible gzip according to the final suffix."""
    if Path(output_path).suffix.lower() == ".svgz":
        with atomic_output_path(output_path) as temporary:
            temporary.write_bytes(
                gzip.compress(content.encode("utf-8"), compresslevel=9, mtime=0)
            )
    else:
        atomic_write_text(output_path, content)


def read_svg_bytes(path: str | Path) -> bytes:
    source = Path(path)
    if source.suffix.lower() == ".svgz":
        with gzip.open(source, "rb") as stream:
            return stream.read()
    return source.read_bytes()
