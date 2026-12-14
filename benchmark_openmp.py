"""Compatibility entry point for python -m benchmarks.openmp."""

import sys
import benchmarks.openmp as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
