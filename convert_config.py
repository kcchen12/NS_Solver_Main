"""Compatibility entry point for python -m tools.convert_config."""

import sys
import tools.convert_config as implementation


if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
