"""Identify Apple Silicon before importing the optional MLX runtime."""

import platform
import subprocess
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def apple_chip() -> str:
    """Return the chip family, or an empty string on unsupported or restricted hosts."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return ""
    # Even importing mlx.core can produce a Metal shutdown error in a sandbox.
    try:
        brand = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    fields = brand.split()
    return fields[1] if len(fields) >= 2 and fields[0] == "Apple" else ""
