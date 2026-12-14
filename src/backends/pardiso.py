"""Optional Intel oneMKL PARDISO binding for the existing real CSR system."""

import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache, partial
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from weakref import finalize

import numpy as np

from src.backends.threading_config import AVAILABLE_CPUS, requested_threads


_analysis_lock = Lock()
_integer = ct.c_longlong  # pardiso_64 has a fixed integer ABI.
_integer_ptr = ct.POINTER(_integer)
_real_ptr = ct.POINTER(ct.c_double)


class PardisoUnavailable(RuntimeError):
    """The optional oneMKL runtime could not be loaded."""


def _load_runtime():
    configured = os.environ.get("NS_MKL_LIBRARY")
    return _runtime_for(configured)


@lru_cache(maxsize=None)
def _runtime_for(configured):
    if configured:
        candidates = [str(Path(configured).expanduser().resolve())]
    elif os.name == "nt":
        candidates = ["mkl_rt.2.dll", "mkl_rt.dll"]
    else:
        candidates = [find_library("mkl_rt"), "libmkl_rt.so.2", "libmkl_rt.so"]

    for name in filter(None, dict.fromkeys(candidates)):
        dll_directory = None
        try:
            if os.name == "nt" and configured:
                dll_directory = os.add_dll_directory(str(Path(name).parent))
            runtime = ct.CDLL(name)
            runtime.pardiso_64.argtypes = (
                [ct.POINTER(ct.c_void_p)] + [_integer_ptr] * 5 + [_real_ptr]
                + [_integer_ptr] * 6 + [_real_ptr] * 2 + [_integer_ptr]
            )
            runtime.pardiso_64.restype = None
            runtime.MKL_Set_Num_Threads_Local.argtypes = [ct.c_int]
            runtime.MKL_Set_Num_Threads_Local.restype = ct.c_int
            runtime.MKL_Get_Max_Threads.argtypes = []
            runtime.MKL_Get_Max_Threads.restype = ct.c_int
            # The runtime can load its component DLLs lazily during a phase.
            runtime.dll_directory = dll_directory
            return runtime
        except (OSError, AttributeError) as exc:
            if dll_directory is not None:
                dll_directory.close()
            last_error = exc
    raise PardisoUnavailable(
        "oneMKL PARDISO is unavailable. Install or load the threaded oneMKL runtime "
        "and set NS_MKL_LIBRARY to the full path of mkl_rt if needed."
    ) from last_error


def _run_phase(runtime, threads, handle, values, rows, columns, permutation, options,
               phase, rhs=None, solution=None):
    maximum_factors, matrix_number, matrix_type = _integer(1), _integer(1), _integer(11)
    phase_code, size = _integer(phase), _integer(rows.size - 1)
    rhs_count, message_level, error = _integer(1), _integer(0), _integer()
    previous = runtime.MKL_Set_Num_Threads_Local(threads)
    try:
        if phase == 11 and runtime.MKL_Get_Max_Threads() != threads:
            raise PardisoUnavailable(
                f"oneMKL did not accept {threads} pressure threads; use a threaded "
                "runtime and check the process thread limits"
            )
        runtime.pardiso_64(
            handle, maximum_factors, matrix_number, matrix_type, phase_code, size,
            values.ctypes.data_as(_real_ptr), rows.ctypes.data_as(_integer_ptr),
            columns.ctypes.data_as(_integer_ptr), permutation, rhs_count, options,
            message_level, rhs.ctypes.data_as(_real_ptr) if rhs is not None else None,
            solution.ctypes.data_as(_real_ptr) if solution is not None else None, error,
        )
    finally:
        runtime.MKL_Set_Num_Threads_Local(previous)
    if error.value:
        raise RuntimeError(f"oneMKL PARDISO phase {phase} failed with error {error.value}")


class PardisoFactor:
    """Own one in-core factorization. Each call solves exactly one RHS."""

    def __init__(self, matrix, threads=None):
        self.threads = requested_threads(threads)
        layer = os.environ.get("MKL_THREADING_LAYER", "").upper()
        if layer in {"SEQUENTIAL", "TBB"}:
            raise ValueError("PARDISO pressure threading requires an OpenMP oneMKL threading layer")
        if AVAILABLE_CPUS is not None and self.threads > AVAILABLE_CPUS:
            raise ValueError(f"{self.threads} pressure threads exceeds {AVAILABLE_CPUS} allowed CPUs")
        limit = os.environ.get("OMP_THREAD_LIMIT", "")
        if limit.isdecimal() and 0 < int(limit) < self.threads:
            raise ValueError(f"{self.threads} pressure threads exceeds OMP_THREAD_LIMIT={limit}")

        runtime = _load_runtime()
        handle = (ct.c_void_p * 64)()
        options = (_integer * 64)()
        options[0] = 1     # Explicit options, independent of the interface layer.
        options[1] = 2     # METIS nested dissection.
        options[7] = 2     # Allow up to two iterative refinement steps.
        options[9] = 13    # Perturbation exponent for real nonsymmetric LU.
        options[10] = 1    # Scaling.
        options[12] = 1    # Weighted matching.
        options[24] = 0    # In-core partitioning for a single right-hand side.
        options[34] = 1    # SciPy CSR uses zero-based indexing.

        # The original matrix is already sorted CSR. Keep it alive for refinement.
        self._phase = partial(
            _run_phase, runtime, self.threads, handle, matrix.data,
            np.asarray(matrix.indptr, dtype=np.int64),
            np.asarray(matrix.indices, dtype=np.int64), (_integer * 1)(), options,
        )
        self._lock = Lock()
        self._release = finalize(self, self._phase, -1)
        try:
            with _analysis_lock:
                start = perf_counter()
                self._phase(11)
                self.analysis_s = perf_counter() - start
            start = perf_counter()
            self._phase(22)
            self.factor_s = perf_counter() - start
        except BaseException:
            try:
                self.close()
            except (RuntimeError, OSError):
                pass
            raise
        self.reported_memory_mib = max(options[14], options[15] + options[16]) / 1024

    def __call__(self, rhs):
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("the PARDISO factorization has been closed")
            solution = np.empty_like(rhs)
            self._phase(33, rhs, solution)
            return solution

    def close(self):
        with self._lock:
            self._release()
