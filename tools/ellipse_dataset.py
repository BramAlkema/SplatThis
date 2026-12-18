"""Verify and unpack only the numbered photographs from Berkeley's BSDS500 archive."""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

from PIL import Image

from splatthis.storage import atomic_output_path

ARCHIVE_SHA256 = "97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e"
SPLITS = {"train": 200, "val": 100, "test": 200}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(archive, root):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected BSDS500 archive hash")
    images = {k: {} for k in SPLITS}
    seen = set()
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            match = re.fullmatch(
                r"BSR/BSDS500/data/images/(train|val|test)/(\d+\.jpg)", member.name
            )
            if not match or not member.isfile():
                continue
            split, name = match.groups()
            data = source.extractfile(member).read()
            checksum = hashlib.sha256(data).hexdigest()
            if checksum in seen or name in images[split]:
                raise ValueError(f"Duplicate BSDS500 image {name}")
            seen.add(checksum)
            dest = root / split / name
            if dest.exists():
                if digest(dest) != checksum:
                    raise ValueError(f"Refusing to overwrite {dest}")
            else:
                with atomic_output_path(dest) as tmp:
                    tmp.write_bytes(data)
                    with Image.open(tmp) as im:
                        im.verify()
            images[split][name] = checksum
    if {k: len(v) for k, v in images.items()} != SPLITS:
        raise ValueError("Incomplete BSDS500 archive")
    with atomic_output_path(root / "split.json") as tmp:
        tmp.write_text(json.dumps(images, indent=2, sort_keys=True) + "\n")
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = unpack(args.archive, args.output)
    print({k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
