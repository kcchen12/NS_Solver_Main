"""Compatibility entry point for python -m tools.pre_generate_grid."""

import sys
import tools.pre_generate_grid as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
