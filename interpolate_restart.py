"""Compatibility entry point for python -m tools.interpolate_restart."""

import sys
import tools.interpolate_restart as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
