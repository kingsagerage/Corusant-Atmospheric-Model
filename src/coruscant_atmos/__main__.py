"""Allow running the CLI via ``python -m coruscant_atmos``."""

import sys

from coruscant_atmos.cli import main

if __name__ == "__main__":
    sys.exit(main())
