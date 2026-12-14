"""Compatibility entry point for python -m benchmarks.pressure."""

import sys
import benchmarks.pressure as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
