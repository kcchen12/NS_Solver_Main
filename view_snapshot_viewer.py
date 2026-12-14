"""Compatibility entry point for python -m analysis.visualization.viewer."""

import sys
import analysis.visualization.viewer as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
