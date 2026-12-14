"""Select the flow and immersed-boundary implementation once per run."""

from dataclasses import dataclass

from src.solver import FractionalStepSolver
from src.solver.ibm import ImmersedBoundary


@dataclass
class FlowBackend:
    solver_type: type
    ibm_type: type
    kernels: object | None
    stage: str

    def boundary(self, grid):
        if self.ibm_type is ImmersedBoundary:
            return self.ibm_type(grid)
        return self.ibm_type(grid, self.kernels)

    def solver(self, grid, bc, nu, ibm, args):
        options = {"kernels": self.kernels} if self.kernels is not None else {}
        return self.solver_type(
            grid, bc, nu, ibm=ibm,
            pressure_backend=getattr(args, "pressure_backend", "scipy"),
            pressure_threads=getattr(args, "pressure_threads", None), **options,
        )


def select_backend(args, size):
    kernels = None
    openmp_stage = getattr(args, "openmp_stage", "full")
    solver_type = FractionalStepSolver
    ibm_type = ImmersedBoundary
    pressure_backend = getattr(args, "pressure_backend", "scipy")
    if pressure_backend == "pardiso" and size != 1:
        raise ValueError("run the PARDISO backend in a single process")
    if getattr(args, "backend", "numpy") == "openmp":
        if size != 1:
            raise ValueError("run the OpenMP backend in a single process")
        from src.backends.openmp import OpenMPFractionalStepSolver, OpenMPKernels, OpenMPImmersedBoundary
        kernels = OpenMPKernels(getattr(args, "threads", None))
        solver_type = OpenMPFractionalStepSolver
        if openmp_stage == "full":
            ibm_type = OpenMPImmersedBoundary

    return FlowBackend(solver_type, ibm_type, kernels, openmp_stage)
