"""Allow ``python -m stopless`` as an alias for the ``stopless`` console script."""

from __future__ import annotations

import sys

from stopless.cli import main

if __name__ == "__main__":
    sys.exit(main())
