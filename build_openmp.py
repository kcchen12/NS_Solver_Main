"""Compatibility entry point for python -m tools.build_openmp."""

import sys
import tools.build_openmp as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
