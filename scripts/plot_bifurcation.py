#!/usr/bin/env python3
"""Generate the Physics V2 water_low vs central bifurcation trajectory figure."""

from __future__ import annotations

import sys

from coruscant_atmos.cli import main

if __name__ == "__main__":
    sys.exit(main(["plot", *sys.argv[1:]]))
