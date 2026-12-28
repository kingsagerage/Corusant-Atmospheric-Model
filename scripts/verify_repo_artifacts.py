#!/usr/bin/env python3
"""Verify SHA-256 report manifests and conservation provenance across saved results."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from coruscant_atmos.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["verify-results", *sys.argv[1:]]))
