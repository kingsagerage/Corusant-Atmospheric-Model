#!/usr/bin/env python3
"""Run a short, conservation-verified local NumPy simulation."""

from __future__ import annotations

import sys

from coruscant_atmos.cli import main

if __name__ == "__main__":
    sys.exit(main(["simulate", *sys.argv[1:]]))
