"""Process settings shared by the simulation CLI and benchmark workers."""

import os

AVAILABLE_CPUS = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                  else getattr(os, "process_cpu_count", os.cpu_count)())


def configure_thread_environment():
    """Set limits before importing NumPy, SciPy or the OpenMP runtime."""
    for name in ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "GOTO_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["OMP_MAX_ACTIVE_LEVELS"] = "1"


def requested_threads(threads=None):
    value = os.environ.get("OMP_NUM_THREADS", "1") if threads is None else threads
    if not str(value).isdecimal() or not 1 <= int(value) <= 2147483647:
        raise ValueError("OpenMP requires a single positive integer thread count")
    return int(value)
