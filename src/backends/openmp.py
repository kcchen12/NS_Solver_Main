"""Optional native OpenMP backend for the existing fractional-step solver."""

import ctypes
import os
from pathlib import Path

import numpy as np

from src.solver.boundary import BCType, FarfieldMode
from src.solver.ibm import ImmersedBoundary
from src.solver import FractionalStepSolver
from src.backends.threading_config import AVAILABLE_CPUS, requested_threads


LIBRARY_PATH = Path(os.environ.get("NS_OPENMP_LIBRARY", Path(__file__).resolve().parents[1] / (
    "_openmp_native.dll" if os.name == "nt" else "_openmp_native.so"
))).resolve()
class OpenMPKernels:
    def __init__(self, threads=None):
        self.threads = requested_threads(threads)
        if AVAILABLE_CPUS is not None and self.threads > AVAILABLE_CPUS:
            raise ValueError(f"requested {self.threads} OpenMP threads for {AVAILABLE_CPUS} allowed CPUs")
        try:
            # CDLL releases the GIL for every native call.
            dll_dir = os.environ.get("NS_OPENMP_DLL_DIR") if os.name == "nt" else None
            if dll_dir:
                with os.add_dll_directory(dll_dir):
                    lib = ctypes.CDLL(str(LIBRARY_PATH))
            else:
                lib = ctypes.CDLL(str(LIBRARY_PATH))
        except OSError as exc:
            raise RuntimeError(f"cannot load {LIBRARY_PATH.name}; run python build_openmp.py "
                               "and make the compiler's OpenMP runtime available") from exc
        integer, real = ctypes.c_int, ctypes.c_double
        c_array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C", "ALIGNED"))
        f_array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("F", "ALIGNED"))
        lib.ns_team_size.argtypes = [integer]
        lib.ns_team_size.restype = integer
        self.team_size = lib.ns_team_size(self.threads)
        if self.team_size != self.threads:
            raise RuntimeError(f"OpenMP formed a team of {self.team_size} for {self.threads} requested threads")
        lib.ns_momentum_stage.argtypes = (
            [integer] * 4 + [real] * 2 + [c_array] * 12 + [integer] * 4 + [real] * 2
        )
        lib.ns_pressure_rhs.argtypes = [integer] * 3 + [real] + [c_array] * 4 + [f_array]
        lib.ns_correct.argtypes = [integer] * 3 + [real] + [c_array] * 2 + [f_array] + [c_array] * 3
        pointer = ctypes.c_void_p
        strides = [ctypes.c_ssize_t] * 2
        lib.ns_circle.argtypes = [integer] * 3 + [c_array] * 2 + [real] * 4 + [pointer] * 2
        lib.ns_integrate_force.argtypes = (
            [integer] * 3 + [c_array] * 2 + ([pointer] + strides) * 3 + [c_array]
        )
        lib.ns_apply_target.argtypes = [integer] * 3 + [real] + [c_array] * 3 + [pointer] * 2
        for name in ("ns_momentum_stage", "ns_pressure_rhs", "ns_correct",
                     "ns_circle", "ns_integrate_force", "ns_apply_target"):
            getattr(lib, name).restype = None
        self.lib = lib


def _ghost_mode(face, bc):
    if face == BCType.WALL:
        return 1
    if face == BCType.INFLOW or (face == BCType.FARFIELD and
                                str(bc.farfield_mode).lower() == FarfieldMode.DIRICHLET):
        return 2
    return 0


class OpenMPFractionalStepSolver(FractionalStepSolver):
    def __init__(self, grid, bc, nu, ibm=None, *, threads=None, kernels=None,
                 pressure_backend="scipy", pressure_threads=None):
        if grid.is_3d:
            raise ValueError("the OpenMP backend requires a 2D grid")
        self.kernels = OpenMPKernels(threads) if kernels is None else kernels
        super().__init__(grid, bc, nu, ibm, pressure_backend=pressure_backend,
                         pressure_threads=(self.kernels.threads if pressure_threads is None
                                           else pressure_threads))
        self._native_dims = (grid.nx, grid.ny, self.kernels.threads)
        self._native_spacing = (grid.dx_cells, grid.dy_cells, grid.dxc, grid.dyc,
                                np.diff(grid.xc_with_ghost), np.diff(grid.yc_with_ghost))
        self._stage_buffers = [(np.empty_like(self.u), np.empty_like(self.v)) for _ in range(2)]
        self._rhs_buffer = np.empty(self.p.shape, dtype=np.float64, order="F")

    def _advance_momentum(self, prepare, dt):
        self.u = np.require(self.u, dtype=np.float64, requirements=("C", "A", "W"))
        self.v = np.require(self.v, dtype=np.float64, requirements=("C", "A", "W"))
        for field, shape in ((self.u, self.grid.u_shape), (self.v, self.grid.v_shape)):
            if field.shape != shape:
                raise ValueError(f"velocity shape {field.shape} does not match {shape}")
        base_u, base_v = self.u, self.v
        u, v = base_u, base_v
        bc = self.bc
        ghost_modes = [_ghost_mode(face, bc) for face in (bc.left, bc.right, bc.bottom, bc.top)]
        final = (np.empty_like(base_u), np.empty_like(base_v))
        for stage, (next_u, next_v) in enumerate((*self._stage_buffers, final)):
            prepare(u, v)
            self.kernels.lib.ns_momentum_stage(
                *self._native_dims, stage, dt, self.nu, u, v, base_u, base_v,
                next_u, next_v, *self._native_spacing, *ghost_modes, bc.u_inf, bc.v_inf,
            )
            u, v = next_u, next_v
        return u, v

    def _pressure_rhs(self, u, v, dt):
        self.kernels.lib.ns_pressure_rhs(*self._native_dims, dt, u, v,
                                         *self._native_spacing[:2], self._rhs_buffer)
        return self._rhs_buffer

    def _correct_fields(self, u, v, phi, dt):
        # Keep the serial solver's in-place public pressure update on restart
        # arrays that are not contiguous in C order.
        if (self.p.shape != self.grid.p_shape or self.p.dtype != np.float64 or
                not self.p.flags.c_contiguous or not self.p.flags.aligned or
                not self.p.flags.writeable):
            return super()._correct_fields(u, v, phi, dt)
        self.kernels.lib.ns_correct(*self._native_dims, dt, u, v,
                                    np.require(phi, requirements=("F", "A")),
                                    self._dxc[:, 0], self._dyc[0, :], self.p)


class OpenMPImmersedBoundary(ImmersedBoundary):
    """Keep body ordering and motion in Python and parallelize face work."""

    def __init__(self, grid, kernels):
        super().__init__(grid)
        self.kernels = kernels

    def _circle(self, x, y, cx, cy, radius, width=None):
        out = np.empty(x.shape, dtype=bool if width is None else np.float64)
        mask_out, weight_out = (out.ctypes.data, None) if width is None else (None, out.ctypes.data)
        self.kernels.lib.ns_circle(
            *x.shape, self.kernels.threads, np.ascontiguousarray(x[:, 0]),
            np.ascontiguousarray(y[0, :]), cx, cy, radius,
            0.0 if width is None else max(float(width), np.finfo(float).eps),
            mask_out, weight_out,
        )
        return out

    def _circle_mask(self, x_coords, y_coords, cx, cy, radius):
        return self._circle(x_coords, y_coords, cx, cy, radius)

    def _circle_force_weight(self, x_coords, y_coords, cx, cy, radius, transition_width):
        return self._circle(x_coords, y_coords, cx, cy, radius, transition_width)

    def _integrate_moving_face_force(self, velocity, target, measure, weight, arm=None):
        if velocity.dtype != np.float64 or not velocity.flags.c_contiguous or not velocity.flags.aligned:
            return super()._integrate_moving_face_force(velocity, target, measure, weight, arm)
        inputs = [np.broadcast_to(np.require(value, dtype=np.float64, requirements=("A",)),
                                  velocity.shape)
                  if value is not None else None for value in (target, measure, arm)]
        views = []
        for arr in inputs:
            views.extend((None, 0, 0) if arr is None else
                         (arr.ctypes.data, *(stride // arr.itemsize for stride in arr.strides)))
        result = np.empty(2)
        self.kernels.lib.ns_integrate_force(
            *velocity.shape, self.kernels.threads, velocity, weight, *views, result,
        )
        return float(result[0]), float(result[1]) if arm is not None else None

    def _apply_weighted_targets(self, u, v, u_target, v_target, u_weight, v_weight,
                                u_mask, v_mask, dt, return_face_forcing):
        if any(field.dtype != np.float64 or not field.flags.c_contiguous or
               not field.flags.aligned or not field.flags.writeable
               for field in (u, v)):
            return super()._apply_weighted_targets(
                u, v, u_target, v_target, u_weight, v_weight, u_mask, v_mask,
                dt, return_face_forcing,
            )
        results = []
        for field, target, weight, mask in ((u, u_target, u_weight, u_mask),
                                             (v, v_target, v_weight, v_mask)):
            forcing = np.empty_like(field) if return_face_forcing else None
            self.kernels.lib.ns_apply_target(
                *field.shape, self.kernels.threads, dt if dt is not None else 0.0,
                field, target, weight, mask.ctypes.data,
                forcing.ctypes.data if forcing is not None else None,
            )
            results.append(forcing)
        return tuple(results)
