#!/usr/bin/env python3
"""Build the tracked chameleon as an EPUB reader-compatibility fixture."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "docs" / "corpus" / "svg" / "chameleon.svg"
COVER = REPO / "docs" / "corpus" / "src" / "chameleon.png"
DEFAULT_OUTPUT = REPO / "tmp" / "chameleon-hover-test.epub"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--no-hover-probe",
        action="store_true",
        help="omit the whole-artwork hover/touch motion probe",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="require EPUBCheck and validate the resulting book",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sys.path.insert(0, str(REPO / "src"))
    from splatthis.epub_export import save_svg_file_as_epub

    output = args.output.resolve()
    save_svg_file_as_epub(
        SOURCE,
        output,
        cover_image_path=COVER,
        title="Chameleon",
        subtitle="A SplatThis EPUB test",
        hover_probe=not args.no_hover_probe,
    )
    if args.check:
        checker = shutil.which("epubcheck")
        if checker is None:
            print("error: --check requires EPUBCheck", file=sys.stderr)
            return 2
        completed = subprocess.run([checker, str(output)], check=False)
        if completed.returncode:
            return completed.returncode
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
