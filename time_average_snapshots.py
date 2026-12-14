"""Compatibility entry point for python -m analysis.single.time_average."""

import sys
import analysis.single.time_average as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
