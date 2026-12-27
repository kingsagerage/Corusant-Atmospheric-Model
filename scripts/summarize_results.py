#!/usr/bin/env python3
"""Summarize saved century simulation results and flag ecumenopolis bifurcations."""

from __future__ import annotations

import sys

from coruscant_atmos.cli import main

if __name__ == "__main__":
    sys.exit(main(["summarize", *sys.argv[1:]]))
