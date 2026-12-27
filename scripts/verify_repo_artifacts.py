#!/usr/bin/env python3
"""Verify SHA-256 report manifests and conservation provenance across saved results."""

from __future__ import annotations

import sys

from coruscant_atmos.cli import main

if __name__ == "__main__":
    sys.exit(main(["verify-results", *sys.argv[1:]]))
