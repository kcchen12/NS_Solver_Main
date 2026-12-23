"""
Immersed boundary method (IBM) — direct forcing approach.

Theory
------
The immersed boundary method represents solid geometry *inside* the
computational domain by adding a body-force term f to the momentum
equations:

    ∂u/∂t + (u·∇)u = -∇p + ν∇²u + f

where f is chosen to enforce the desired velocity (typically zero) at
solid-body points.

Direct-forcing approach
~~~~~~~~~~~~~~~~~~~~~~~
At each time step, after computing the intermediate velocity u*, we
correct it so that solid-body points match the prescribed velocity:

    u*[solid] = u_body[solid]

This is equivalent to an infinite forcing that drives u to u_body
instantaneously.  While first-order in time at the boundary, it is
simple to implement, robust, and widely used in the literature
(Mohd-Yusof 1997, Fadlun et al. 2000).

Geometry
--------
Solid regions are specified as level-set / mask arrays:

    mask_u[i,j] = 1  if x-face (xf[i], yc[j]) is inside solid
    mask_v[i,j] = 1  if y-face (xc[i], yf[j]) is inside solid

Helper methods allow adding:
    - Circular cylinders
    - Symmetric NACA 00xx airfoils
    - Rectangular blocks
    - Arbitrary masks (load from array)
"""

import numpy as np

from src.solver.grid import CartesianGrid
from src.geometry.motion import RotatingCircleSpec, TranslatingCircleSpec
from src.geometry.shapes import FaceMasks, Pose, Shape
from src.geometry.structure import FreeYCircleSpec


class ImmersedBoundary(FaceMasks):
    """
    Manages solid-body masks for the IBM direct-forcing approach.

    Parameters
    ----------
    grid : CartesianGrid
    """

    def __init__(self, grid: CartesianGrid):
        self.grid = grid
        self.airfoil = None
        self.airfoil_moment = 0.
        # Binary masks: 1 = solid, 0 = fluid
        self.mask_u = np.zeros(grid.u_shape, dtype=bool)
        self.mask_v = np.zeros(grid.v_shape, dtype=bool)
        self._u_x = np.broadcast_to(grid.xf[:, np.newaxis], grid.u_shape)
        self._u_y = np.broadcast_to(grid.yc[np.newaxis, :], grid.u_shape)
        self._v_x = np.broadcast_to(grid.xc[:, np.newaxis], grid.v_shape)
        self._v_y = np.broadcast_to(grid.yf[np.newaxis, :], grid.v_shape)
        self._u_face_measure = np.broadcast_to(
            grid.dy_cells[np.newaxis, :], grid.u_shape
        )
        self._v_face_measure = np.broadcast_to(
            grid.dx_cells[:, np.newaxis], grid.v_shape
        )
        u_width = np.empty(grid.nx + 1, dtype=float)
        u_width[0] = 0.5 * grid.dx_cells[0]
        u_width[-1] = 0.5 * grid.dx_cells[-1]
        if grid.nx > 1:
            u_width[1:-1] = 0.5 * (grid.dx_cells[:-1] + grid.dx_cells[1:])
        v_height = np.empty(grid.ny + 1, dtype=float)
        v_height[0] = 0.5 * grid.dy_cells[0]
        v_height[-1] = 0.5 * grid.dy_cells[-1]
        if grid.ny > 1:
            v_height[1:-1] = 0.5 * (grid.dy_cells[:-1] + grid.dy_cells[1:])
        self._u_control_area = (
            u_width[:, np.newaxis] * grid.dy_cells[np.newaxis, :]
        )
        self._v_control_area = (
            grid.dx_cells[:, np.newaxis] * v_height[np.newaxis, :]
        )
        self._force_regularization_width = max(
            float(np.median(grid.dx_cells)),
            float(np.median(grid.dy_cells)),
            np.finfo(float).eps,
        )
        self._base_mask_u = np.zeros(grid.u_shape, dtype=bool)
        self._base_mask_v = np.zeros(grid.v_shape, dtype=bool)
        self.rotating_circles: list[RotatingCircleSpec] = []
        self.translating_circles: list[TranslatingCircleSpec] = []
        self.free_y_circles: list[FreeYCircleSpec] = []

    def update_airfoil(self, time):
        """The closed profile is the sole prescribed body in this configuration."""
        foil = self.airfoil
        self.mask_u, self.mask_v = self.body_masks(foil.shape, foil.pose(time))
        if not self.mask_u.any() or not self.mask_v.any():
            raise ValueError("airfoil unresolved on staggered grid")
        if (self.mask_u[[0, -1]].any() or self.mask_v[:, [0, -1]].any()):
            raise ValueError("airfoil intersects domain boundary")

    def body_masks(self, shape: Shape, pose: Pose):
        return (self.mask_at(shape, pose, self._u_x, self._u_y),
                self.mask_at(shape, pose, self._v_x, self._v_y))

    def add_shape(self, shape: Shape, pose: Pose):
        """Register a stationary body on both staggered face grids."""
        self.add_mask(*self.body_masks(shape, pose))

    def _free_body_force_weights(
        self,
        spec: FreeYCircleSpec,
    ) -> tuple[np.ndarray, np.ndarray]:
        cx, cy = spec.center()
        if spec.shape == "circle":
            return (
                self._circle_force_weight(
                    self._u_x,
                    self._u_y,
                    cx,
                    cy,
                    spec.radius,
                    self._force_regularization_width,
                ),
                self._circle_force_weight(
                    self._v_x,
                    self._v_y,
                    cx,
                    cy,
                    spec.radius,
                    self._force_regularization_width,
                ),
            )
        return spec.mask_u.astype(float), spec.mask_v.astype(float)

    # ------------------------------------------------------------------
    # Geometry builders
    # ------------------------------------------------------------------

    def add_circle(self, cx: float, cy: float, radius: float,
                   u_body: float = 0.0, v_body: float = 0.0) -> None:
        """
        Mark all MAC faces inside a circular cylinder as solid.

        Parameters
        ----------
        cx, cy : float
            Centre of the cylinder in physical coordinates.
        radius : float
            Cylinder radius.
        u_body, v_body : float
            Prescribed velocity on the body surface (0 for stationary wall).
        """
        del u_body, v_body
        self.add_shape(Shape("circle", radius), Pose(cx, cy))

    def add_circle_with_top_indent(
        self,
        cx: float,
        cy: float,
        radius: float,
        indent_width: float,
        indent_depth: float,
        u_body: float = 0.0,
        v_body: float = 0.0,
    ) -> None:
        """
        Mark a circular body with a rectangular cut-out at the top as solid.

        The indent is centered at x=cx and removes the region
        [cx-indent_width/2, cx+indent_width/2] x [cy+radius-indent_depth, cy+radius].
        """
        del u_body, v_body
        if radius <= 0.0:
            raise ValueError("radius must be positive")
        if indent_width <= 0.0 or indent_depth <= 0.0:
            raise ValueError("indent_width and indent_depth must be positive")
        if indent_width >= 2.0 * radius:
            raise ValueError("indent_width must be smaller than the cylinder diameter")
        if indent_depth >= 2.0 * radius:
            raise ValueError("indent_depth must be smaller than the cylinder diameter")

        self.add_shape(Shape("circle-with-top-indent", radius, indent_width, indent_depth), Pose(cx, cy))

    def add_naca_00xx_airfoil(
        self,
        cx: float,
        cy: float,
        chord: float,
        thickness_ratio: float = 0.12,
        angle_deg: float = 0.0,
        u_body: float = 0.0,
        v_body: float = 0.0,
    ) -> None:
        """Mark a symmetric NACA 00xx airfoil as a stationary solid body."""
        del u_body, v_body
        if chord <= 0.0:
            raise ValueError("chord must be positive")
        if thickness_ratio <= 0.0:
            raise ValueError("thickness_ratio must be positive")

        mask_u = self._naca_00xx_mask(
            self._u_x,
            self._u_y,
            cx,
            cy,
            chord,
            thickness_ratio,
            angle_deg,
        )
        mask_v = self._naca_00xx_mask(
            self._v_x,
            self._v_y,
            cx,
            cy,
            chord,
            thickness_ratio,
            angle_deg,
        )
        self._base_mask_u |= mask_u
        self._base_mask_v |= mask_v
        self.mask_u |= mask_u
        self.mask_v |= mask_v

    def add_polygon(
        self,
        cx: float,
        cy: float,
        points: np.ndarray,
        angle_deg: float = 0.0,
        u_body: float = 0.0,
        v_body: float = 0.0,
    ) -> None:
        """Mark a user-defined polygon bluff body as a stationary solid body."""
        del u_body, v_body
        polygon = np.asarray(points, dtype=float)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
            raise ValueError("polygon points must be an Nx2 array with N >= 3")
        mask_u = self._polygon_mask(
            self._u_x,
            self._u_y,
            cx,
            cy,
            polygon,
            angle_deg,
        )
        mask_v = self._polygon_mask(
            self._v_x,
            self._v_y,
            cx,
            cy,
            polygon,
            angle_deg,
        )
        self._base_mask_u |= mask_u
        self._base_mask_v |= mask_v
        self.mask_u |= mask_u
        self.mask_v |= mask_v

    def add_rotating_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        omega_amplitude: float,
        frequency: float,
        phase: float = 0.0,
    ) -> None:
        """Add a circular cylinder with sinusoidal back-and-forth rotation.

        The imposed angular velocity is

            omega(t) = omega_amplitude * sin(2*pi*frequency*t + phase)

        with tangential wall velocity

            u = -omega(t) * (y - cy)
            v =  omega(t) * (x - cx)
        """
        mask_u = self._circle_mask(self._u_x, self._u_y, cx, cy, radius)
        mask_v = self._circle_mask(self._v_x, self._v_y, cx, cy, radius)

        self._base_mask_u |= mask_u
        self._base_mask_v |= mask_v
        self.mask_u |= mask_u
        self.mask_v |= mask_v
        self.rotating_circles.append(
            RotatingCircleSpec(
                cx=float(cx),
                cy=float(cy),
                radius=float(radius),
                omega_amplitude=float(omega_amplitude),
                frequency=float(frequency),
                phase=float(phase),
                mask_u=mask_u,
                mask_v=mask_v,
                u_y_offset=self._u_y[mask_u] - float(cy),
                v_x_offset=self._v_x[mask_v] - float(cx),
            )
        )

    def add_constant_rotating_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        omega: float,
    ) -> None:
        """Add a circular cylinder with constant one-direction rotation.

        The imposed angular velocity is

            omega(t) = omega

        with tangential wall velocity

            u = -omega * (y - cy)
            v =  omega * (x - cx)
        """
        self.add_rotating_circle(
            cx=cx,
            cy=cy,
            radius=radius,
            omega_amplitude=float(omega),
            frequency=0.0,
            phase=0.5 * np.pi,
        )

    def add_translating_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        amplitude_x: float,
        amplitude_y: float,
        frequency: float,
        phase: float = 0.0,
    ) -> None:
        """Add a non-rotating circular cylinder with sinusoidal translation.

        The center follows

            x_c(t) = cx + amplitude_x * sin(2*pi*frequency*t + phase)
            y_c(t) = cy + amplitude_y * sin(2*pi*frequency*t + phase)

        and the imposed wall velocity is the matching rigid-body
        translational velocity.
        """
        if radius <= 0.0:
            raise ValueError("radius must be positive")
        if frequency < 0.0:
            raise ValueError("frequency must be non-negative")
        mask_u = self._circle_mask(self._u_x, self._u_y, cx, cy, radius)
        mask_v = self._circle_mask(self._v_x, self._v_y, cx, cy, radius)
        self.mask_u = self._base_mask_u | mask_u
        self.mask_v = self._base_mask_v | mask_v
        self.translating_circles.append(
            TranslatingCircleSpec(
                cx=float(cx),
                cy=float(cy),
                radius=float(radius),
                amplitude_x=float(amplitude_x),
                amplitude_y=float(amplitude_y),
                frequency=float(frequency),
                phase=float(phase),
                mask_u=mask_u,
                mask_v=mask_v,
            )
        )

    def add_free_y_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        mass: float = 100.0,
        damping: float = 5.0,
        stiffness: float = 20.0,
        initial_velocity_y: float = 0.0,
        force_relaxation: float = 0.05,
        max_displacement: float | None = None,
        max_speed: float = 0.25,
        free_x: bool = False,
        free_y: bool = True,
        initial_velocity_x: float = 0.0,
        release_time_x: float = 0.0,
        release_time_y: float = 0.0,
        free_theta: bool = False,
        inertia: float = 10.0,
        angular_damping: float = 1.0,
        angular_stiffness: float = 5.0,
        initial_angle: float = 0.0,
        initial_angular_velocity: float = 0.0,
        moment_relaxation: float = 0.05,
        max_angle: float = np.pi / 4.0,
        max_angular_speed: float = 1.0,
        shape: str = "circle",
        indent_width: float = 0.0,
        indent_depth: float = 0.0,
        chord: float = -1.0,
        thickness_ratio: float = 0.12,
        angle_offset: float = 0.0,
        polygon_points: np.ndarray | None = None,
    ) -> None:
        """Add a bluff body with free spring-mass-damper motion.

        Each enabled direction follows a spring-mass-damper model driven by
        the matching computed IBM force:

            mass*x'' + damping*x' + stiffness*(x - cx) = F_x
            mass*y'' + damping*y' + stiffness*(y - cy) = F_y
            inertia*theta'' + angular_damping*theta'
                + angular_stiffness*theta = M_z
        """
        if radius <= 0.0:
            raise ValueError("radius must be positive")
        if not free_x and not free_y and not free_theta:
            raise ValueError("at least one free direction must be enabled")
        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if damping < 0.0:
            raise ValueError("damping must be non-negative")
        if stiffness < 0.0:
            raise ValueError("stiffness must be non-negative")
        if force_relaxation <= 0.0 or force_relaxation > 1.0:
            raise ValueError("force_relaxation must be in (0, 1]")
        if max_displacement is None:
            max_displacement = 0.5 * float(radius)
        if max_displacement <= 0.0:
            raise ValueError("max_displacement must be positive")
        if not np.isfinite(max_speed) and not np.isinf(max_speed):
            raise ValueError("max_speed must be finite or inf")
        if max_speed <= 0.0:
            raise ValueError("max_speed must be positive or inf")
        if release_time_x < 0.0:
            raise ValueError("release_time_x must be non-negative")
        if release_time_y < 0.0:
            raise ValueError("release_time_y must be non-negative")
        if inertia <= 0.0:
            raise ValueError("inertia must be positive")
        if angular_damping < 0.0:
            raise ValueError("angular_damping must be non-negative")
        if angular_stiffness < 0.0:
            raise ValueError("angular_stiffness must be non-negative")
        if moment_relaxation <= 0.0 or moment_relaxation > 1.0:
            raise ValueError("moment_relaxation must be in (0, 1]")
        if max_angle <= 0.0:
            raise ValueError("max_angle must be positive")
        if max_angular_speed <= 0.0:
            raise ValueError("max_angular_speed must be positive")
        shape = str(shape).strip().lower()
        if shape not in {
            "circle",
            "circle-with-top-indent",
            "square",
            "airfoil",
            "polygon",
        }:
            raise ValueError(f"unsupported free body shape: {shape}")
        if shape == "circle-with-top-indent":
            if indent_width <= 0.0 or indent_depth <= 0.0:
                raise ValueError("indent_width and indent_depth must be positive")
            if indent_width >= 2.0 * radius:
                raise ValueError("indent_width must be smaller than the body diameter")
            if indent_depth >= 2.0 * radius:
                raise ValueError("indent_depth must be smaller than the body diameter")
        if shape == "airfoil":
            if chord <= 0.0:
                chord = 2.0 * float(radius)
            if thickness_ratio <= 0.0:
                raise ValueError("thickness_ratio must be positive")
        else:
            chord = 2.0 * float(radius) if chord <= 0.0 else float(chord)
        if shape == "polygon":
            polygon = np.asarray(polygon_points, dtype=float)
            if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
                raise ValueError("polygon_points must be an Nx2 array with N >= 3")
        else:
            polygon = np.zeros((0, 2), dtype=float)

        spec = FreeYCircleSpec(
            cx0=float(cx),
            cy0=float(cy),
            radius=float(radius),
            mass=float(mass),
            damping=float(damping),
            stiffness=float(stiffness),
            force_relaxation=float(force_relaxation),
            max_displacement=float(max_displacement),
            max_speed=float(max_speed),
            inertia=float(inertia),
            angular_damping=float(angular_damping),
            angular_stiffness=float(angular_stiffness),
            moment_relaxation=float(moment_relaxation),
            max_angle=float(max_angle),
            max_angular_speed=float(max_angular_speed),
            x=float(cx),
            y=float(cy),
            velocity_x=float(initial_velocity_x if release_time_x <= 0.0 else 0.0),
            velocity_y=float(initial_velocity_y if release_time_y <= 0.0 else 0.0),
            initial_velocity_x=float(initial_velocity_x),
            initial_velocity_y=float(initial_velocity_y),
            release_time_x=float(release_time_x),
            release_time_y=float(release_time_y),
            released_x=bool(release_time_x <= 0.0),
            released_y=bool(release_time_y <= 0.0),
            angle=float(initial_angle),
            angular_velocity=float(initial_angular_velocity),
            free_x=bool(free_x),
            free_y=bool(free_y),
            free_theta=bool(free_theta),
            shape=shape,
            indent_width=float(indent_width),
            indent_depth=float(indent_depth),
            chord=float(chord),
            thickness_ratio=float(thickness_ratio),
            angle_offset=float(angle_offset),
            polygon_points=polygon,
            mask_u=np.zeros(self.grid.u_shape, dtype=bool),
            mask_v=np.zeros(self.grid.v_shape, dtype=bool),
        )
        mask_u, mask_v = self.body_masks(spec.geometry, spec.pose())
        spec.mask_u = mask_u
        spec.mask_v = mask_v
        self.mask_u |= mask_u
        self.mask_v |= mask_v
        self.free_y_circles.append(spec)

    def add_rectangle(self, x0: float, x1: float,
                      y0: float, y1: float,
                      u_body: float = 0.0, v_body: float = 0.0) -> None:
        """
        Mark all MAC faces inside axis-aligned rectangle [x0,x1]×[y0,y1].
        """
        del u_body, v_body
        self.add_mask(*self._rectangle_masks(x0, x1, y0, y1))

    def add_mask(self, mask_u: np.ndarray, mask_v: np.ndarray) -> None:
        """
        Directly supply boolean masks for u and v faces.
        """
        if mask_u.shape != self.grid.u_shape:
            raise ValueError(
                f"mask_u must have shape {self.grid.u_shape}, got {mask_u.shape}"
            )
        if mask_v.shape != self.grid.v_shape:
            raise ValueError(
                f"mask_v must have shape {self.grid.v_shape}, got {mask_v.shape}"
            )
        self._base_mask_u |= mask_u
        self._base_mask_v |= mask_v
        self.mask_u |= mask_u
        self.mask_v |= mask_v

    def _refresh_moving_circles(self, time: float) -> None:
        moving_circles = [*self.translating_circles, *self.free_y_circles]
        if not moving_circles:
            return
        self.mask_u = self._base_mask_u.copy()
        self.mask_v = self._base_mask_v.copy()
        for spec in moving_circles:
            spec.mask_u, spec.mask_v = self.body_masks(spec.geometry, spec.pose(time))
            self.mask_u |= spec.mask_u
            self.mask_v |= spec.mask_v

    def _integrate_moving_face_force(self, velocity, target, measure, weight, arm=None):
        force = (velocity - target) * measure * weight
        return float(np.sum(force)), None if arm is None else float(np.sum(arm * force))

    def _apply_weighted_targets(self, u, v, u_target, v_target, u_weight, v_weight,
                                u_mask, v_mask, dt, return_face_forcing):
        forcing_u = np.zeros_like(u) if return_face_forcing else None
        forcing_v = np.zeros_like(v) if return_face_forcing else None
        if return_face_forcing and dt is not None and dt > 0.0:
            forcing_u[u_mask] = u_weight[u_mask] * (u_target[u_mask] - u[u_mask]) / dt
            forcing_v[v_mask] = v_weight[v_mask] * (v_target[v_mask] - v[v_mask]) / dt
        u[u_mask] += u_weight[u_mask] * (u_target[u_mask] - u[u_mask])
        v[v_mask] += v_weight[v_mask] * (v_target[v_mask] - v[v_mask])
        return forcing_u, forcing_v

    def _compute_moving_circle_force(
        self,
        u: np.ndarray,
        v: np.ndarray,
        time: float,
        dt: float,
        rho: float,
    ) -> tuple[float, float]:
        force_x = 0.0
        force_y = 0.0
        for spec in [*self.translating_circles, *self.free_y_circles]:
            cx, cy = spec.center(time)
            if isinstance(spec, FreeYCircleSpec):
                weight_u, weight_v = self._free_body_force_weights(spec)
                u_body_field, v_body_field = spec.boundary_velocity(self._u_y, self._v_x, time)
                raw_force_x, moment_u = self._integrate_moving_face_force(
                    u, u_body_field, self._u_face_measure, weight_u, -(self._u_y - cy)
                )
                raw_force_y, moment_v = self._integrate_moving_face_force(
                    v, v_body_field, self._v_face_measure, weight_v, self._v_x - cx
                )
                spec.record_force(rho * raw_force_x / dt, rho * raw_force_y / dt)
                spec.record_moment(rho * (moment_u + moment_v) / dt)
            else:
                weight_u = self._circle_force_weight(
                    self._u_x,
                    self._u_y,
                    cx,
                    cy,
                    spec.radius,
                    self._force_regularization_width,
                )
                weight_v = self._circle_force_weight(
                    self._v_x,
                    self._v_y,
                    cx,
                    cy,
                    spec.radius,
                    self._force_regularization_width,
                )
                u_body_t, v_body_t = spec.velocity(time)
                raw_force_x, _ = self._integrate_moving_face_force(
                    u, u_body_t, self._u_face_measure, weight_u
                )
                raw_force_y, _ = self._integrate_moving_face_force(
                    v, v_body_t, self._v_face_measure, weight_v
                )
            force_x += raw_force_x
            force_y += raw_force_y
        return rho * force_x / dt, rho * force_y / dt

    def advance_free_y_circles(self, dt: float, time: float = 0.0) -> None:
        """Advance free cylinders using their latest IBM forces."""
        if dt <= 0.0:
            return
        for spec in self.free_y_circles:
            spec.advance(
                spec.last_force_x,
                spec.last_force_y,
                spec.last_moment_z,
                dt,
                time=time,
            )
        self._refresh_moving_circles(0.0)

    def restore_first_free_y_circle_state(
        self,
        metadata: dict,
        time: float = 0.0,
    ) -> bool:
        """Restore the primary free body from snapshot metadata."""
        return self.restore_free_y_circle_state(0, metadata, time=time)

    def restore_free_y_circle_state(
        self, index: int, metadata: dict, time: float = 0.0,
    ) -> bool:
        """Restore one free body using its individual snapshot metadata."""
        if index >= len(self.free_y_circles):
            return False
        spec = self.free_y_circles[index]

        def _optional_float(key: str) -> float | None:
            if key not in metadata:
                return None
            value = float(metadata[key])
            if not np.isfinite(value):
                raise FloatingPointError(f"snapshot metadata {key!r} is not finite")
            return value

        center_x = _optional_float("cylinder_center_x")
        center_y = _optional_float("cylinder_center_y")
        displacement_x = _optional_float("cylinder_free_x_displacement")
        displacement_y = _optional_float("cylinder_free_y_displacement")

        if center_x is not None:
            spec.x = center_x
        elif displacement_x is not None:
            spec.x = float(spec.cx0 + displacement_x)

        if center_y is not None:
            spec.y = center_y
        elif displacement_y is not None:
            spec.y = float(spec.cy0 + displacement_y)

        force_x_key = "cylinder_free_force_x" if "cylinder_free_force_x" in metadata else "ibm_force_x"
        force_y_key = "cylinder_free_force_y" if "cylinder_free_force_y" in metadata else "ibm_force_y"
        for metadata_key, attr_name in (
            ("cylinder_free_x_velocity", "velocity_x"),
            ("cylinder_free_y_velocity", "velocity_y"),
            ("cylinder_free_theta_angle", "angle"),
            ("cylinder_free_theta_angular_velocity", "angular_velocity"),
            (force_x_key, "last_force_x"),
            (force_y_key, "last_force_y"),
            ("ibm_moment_z", "last_moment_z"),
        ):
            value = _optional_float(metadata_key)
            if value is not None:
                setattr(spec, attr_name, value)

        spec.released_x = bool(spec.released_x or float(time) >= spec.release_time_x)
        spec.released_y = bool(spec.released_y or float(time) >= spec.release_time_y)
        self._refresh_moving_circles(time)
        return True

    def first_free_y_circle_state(self, time: float = 0.0) -> dict | None:
        return self.free_y_circle_state(0, time=time)

    def free_y_circle_state(self, index: int, time: float = 0.0) -> dict | None:
        """Return an individual free body's state without combining body loads."""
        if index >= len(self.free_y_circles):
            return None
        spec = self.free_y_circles[index]
        return {
            "center_x": float(spec.x),
            "center_y": float(spec.y),
            "reference_x": float(spec.cx0),
            "reference_y": float(spec.cy0),
            "velocity_x": float(spec.velocity_x),
            "velocity_y": float(spec.velocity_y),
            "active_x": bool(spec.x_active(time)),
            "active_y": bool(spec.y_active(time)),
            "displacement_x": float(spec.x - spec.cx0),
            "displacement_y": float(spec.y - spec.cy0),
            "angle": float(spec.angle),
            "angular_velocity": float(spec.angular_velocity),
            "free_x": bool(spec.free_x),
            "free_y": bool(spec.free_y),
            "free_theta": bool(spec.free_theta),
            "shape": spec.shape,
            "mass": float(spec.mass),
            "damping": float(spec.damping),
            "stiffness": float(spec.stiffness),
            "inertia": float(spec.inertia),
            "angular_damping": float(spec.angular_damping),
            "angular_stiffness": float(spec.angular_stiffness),
            "force_relaxation": float(spec.force_relaxation),
            "moment_relaxation": float(spec.moment_relaxation),
            "release_time_x": float(spec.release_time_x),
            "release_time_y": float(spec.release_time_y),
            "max_displacement": float(spec.max_displacement),
            "max_speed": float(spec.max_speed),
            "max_angle": float(spec.max_angle),
            "max_angular_speed": float(spec.max_angular_speed),
            "last_force_x": float(spec.last_force_x),
            "last_force_y": float(spec.last_force_y),
            "last_moment_z": float(spec.last_moment_z),
        }

    # ------------------------------------------------------------------
    # Forcing
    # ------------------------------------------------------------------

    def apply(self, u: np.ndarray, v: np.ndarray,
              u_body: float = 0.0, v_body: float = 0.0,
              dt: float = None, rho: float = 1.0,
              return_face_forcing: bool = False,
              time: float = 0.0):
        """
        Apply direct forcing **in-place**: set solid-face velocities to the
        prescribed body velocity (default: 0 for stationary body).

        Call this *after* computing the intermediate velocity u* and
        *before* the pressure-correction step.
        """
        force_x = 0.0
        force_y = 0.0
        forcing_u = None
        forcing_v = None
        if self.airfoil is not None:
            self.update_airfoil(time)
            mu, mv = self.mask_u, self.mask_v
            ut, vt = self.airfoil.velocity(time, self._u_y[mu], self._v_x[mv])
            slot = self.airfoil.actuator
            if slot.amplitude:
                jet_u, jet_v = slot.faces(self.airfoil, time, self.grid)
                if slot.strength(time) and not (jet_u[mu].any() or jet_v[mv].any()):
                    raise ValueError("unresolved actuator")
                ut += jet_u[mu]
                vt += jet_v[mv]
            if dt is not None and dt > 0:
                du, dv = (ut-u[mu])/dt, (vt-v[mv])/dt
                fx = -rho*du*self._u_control_area[mu]
                fy = -rho*dv*self._v_control_area[mv]
                force_x, force_y = float(fx.sum()), float(fy.sum())
                y = self.airfoil.state(time)[0]
                self.airfoil_moment = float((fy*(self._v_x[mv]-self.airfoil.x)).sum()
                                            - (fx*(self._u_y[mu]-y)).sum())
            u[mu], v[mv] = ut, vt
            if return_face_forcing:
                forcing_u, forcing_v = np.zeros_like(u), np.zeros_like(v)
                if dt is not None and dt > 0:
                    forcing_u[mu], forcing_v[mv] = du, dv
                return force_x, force_y, forcing_u, forcing_v
            return force_x, force_y

        self._refresh_moving_circles(time)
        enforce_u_mask = self.mask_u
        enforce_v_mask = self.mask_v

        has_moving_body = bool(
            self.translating_circles or self.free_y_circles or self.rotating_circles
        )
        if not has_moving_body:
            u_body = float(u_body)
            v_body = float(v_body)
            if dt is not None and dt > 0.0:
                force_x = (
                    rho
                    * float(
                        np.sum(
                            (u[enforce_u_mask] - u_body)
                            * self._u_face_measure[enforce_u_mask]
                        )
                    )
                    / dt
                )
                force_y = (
                    rho
                    * float(
                        np.sum(
                            (v[enforce_v_mask] - v_body)
                            * self._v_face_measure[enforce_v_mask]
                        )
                    )
                    / dt
                )
                if return_face_forcing:
                    forcing_u = np.zeros_like(u)
                    forcing_v = np.zeros_like(v)
                    forcing_u[enforce_u_mask] = (u_body - u[enforce_u_mask]) / dt
                    forcing_v[enforce_v_mask] = (v_body - v[enforce_v_mask]) / dt
            elif return_face_forcing:
                forcing_u = np.zeros_like(u)
                forcing_v = np.zeros_like(v)

            u[enforce_u_mask] = u_body
            v[enforce_v_mask] = v_body
            if return_face_forcing:
                return force_x, force_y, forcing_u, forcing_v
            return force_x, force_y

        u_target = np.full_like(u, float(u_body))
        v_target = np.full_like(v, float(v_body))
        u_weight = self._base_mask_u.astype(float)
        v_weight = self._base_mask_v.astype(float)

        if self.translating_circles or self.free_y_circles:
            enforce_u_mask = self._base_mask_u.copy()
            enforce_v_mask = self._base_mask_v.copy()
            for spec in [*self.translating_circles, *self.free_y_circles]:
                if isinstance(spec, FreeYCircleSpec):
                    weight_u, weight_v = self._free_body_force_weights(spec)
                    u_body_field, v_body_field = spec.boundary_velocity(self._u_y, self._v_x, time)
                    moving_u = weight_u > 0.0
                    moving_v = weight_v > 0.0
                    u_target[moving_u] = u_body_field[moving_u]
                    v_target[moving_v] = v_body_field[moving_v]
                    u_weight = np.maximum(u_weight, weight_u)
                    v_weight = np.maximum(v_weight, weight_v)
                    enforce_u_mask |= moving_u
                    enforce_v_mask |= moving_v
                else:
                    cx, cy = spec.center(time)
                    weight_u = self._circle_force_weight(
                        self._u_x,
                        self._u_y,
                        cx,
                        cy,
                        spec.radius,
                        self._force_regularization_width,
                    )
                    weight_v = self._circle_force_weight(
                        self._v_x,
                        self._v_y,
                        cx,
                        cy,
                        spec.radius,
                        self._force_regularization_width,
                    )
                    u_body_t, v_body_t = spec.velocity(time)
                    moving_u = weight_u > 0.0
                    moving_v = weight_v > 0.0
                    u_target[moving_u] = u_body_t
                    v_target[moving_v] = v_body_t
                    u_weight = np.maximum(u_weight, weight_u)
                    v_weight = np.maximum(v_weight, weight_v)
                    enforce_u_mask |= moving_u
                    enforce_v_mask |= moving_v

        if self.rotating_circles:
            for spec in self.rotating_circles:
                omega = spec.angular_velocity(time)
                u_target[spec.mask_u] = -omega * spec.u_y_offset
                v_target[spec.mask_v] = omega * spec.v_x_offset
                u_weight[spec.mask_u] = 1.0
                v_weight[spec.mask_v] = 1.0
                enforce_u_mask |= spec.mask_u
                enforce_v_mask |= spec.mask_v

        if dt is not None and dt > 0.0:
            if self.translating_circles or self.free_y_circles:
                force_x, force_y = self._compute_moving_circle_force(
                    u,
                    v,
                    time=time,
                    dt=dt,
                    rho=rho,
                )
                # Keep the reported total inclusive of fixed bodies in mixed
                # fixed/moving configurations. Per-free-body loads above stay
                # local to each moving body's mask/weights.
                force_x += rho * float(np.sum(
                    (u[self._base_mask_u] - float(u_body))
                    * self._u_face_measure[self._base_mask_u]
                )) / dt
                force_y += rho * float(np.sum(
                    (v[self._base_mask_v] - float(v_body))
                    * self._v_face_measure[self._base_mask_v]
                )) / dt
            else:
                force_x = (
                    rho
                    * float(
                        np.sum(
                            (u[enforce_u_mask] - u_target[enforce_u_mask])
                            * self._u_face_measure[enforce_u_mask]
                        )
                    )
                    / dt
                )
                force_y = (
                    rho
                    * float(
                        np.sum(
                            (v[enforce_v_mask] - v_target[enforce_v_mask])
                            * self._v_face_measure[enforce_v_mask]
                        )
                    )
                    / dt
                )
        forcing_u, forcing_v = self._apply_weighted_targets(
            u, v, u_target, v_target, u_weight, v_weight, enforce_u_mask, enforce_v_mask,
            dt, return_face_forcing,
        )
        if return_face_forcing:
            return force_x, force_y, forcing_u, forcing_v
        return force_x, force_y

    @property
    def has_solid(self) -> bool:
        """True if any solid cells are defined."""
        return bool(self.mask_u.any() or self.mask_v.any())
