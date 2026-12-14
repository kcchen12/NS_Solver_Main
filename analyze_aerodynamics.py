"""Compatibility entry point for python -m analysis.single.aerodynamics."""

import sys
import analysis.single.aerodynamics as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
