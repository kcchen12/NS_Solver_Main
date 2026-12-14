"""Compatibility imports for src.solver.boundary."""

from src.solver.boundary import (
    BCType,
    WallSlipMode,
    OutflowMode,
    FarfieldMode,
    BoundaryConfig,
    _is_free_slip,
    _is_farfield_dirichlet,
    _wall_normal_velocity,
    _outflow_convective_speed,
    _ghost_no_slip,
    _is_pressure_dirichlet,
    apply_velocity_bc,
    apply_post_correction_bc,
    apply_pressure_bc,
)
