"""Free translational and angular response to integrated loads."""

from dataclasses import dataclass

import numpy as np

from .shapes import Pose, Shape


@dataclass
class FreeYCircleSpec:
    cx0: float
    cy0: float
    radius: float
    mass: float
    damping: float
    stiffness: float
    force_relaxation: float
    max_displacement: float
    max_speed: float
    inertia: float
    angular_damping: float
    angular_stiffness: float
    moment_relaxation: float
    max_angle: float
    max_angular_speed: float
    x: float
    y: float
    velocity_x: float
    velocity_y: float
    initial_velocity_x: float
    initial_velocity_y: float
    release_time_x: float
    release_time_y: float
    released_x: bool
    released_y: bool
    angle: float
    angular_velocity: float
    free_x: bool
    free_y: bool
    free_theta: bool
    shape: str
    indent_width: float
    indent_depth: float
    chord: float
    thickness_ratio: float
    angle_offset: float
    polygon_points: np.ndarray
    mask_u: np.ndarray
    mask_v: np.ndarray
    last_force_x: float = 0.0
    last_force_y: float = 0.0
    last_moment_z: float = 0.0

    @property
    def geometry(self):
        return Shape(self.shape, self.radius, self.indent_width, self.indent_depth,
                     self.chord, self.thickness_ratio, self.polygon_points)

    def pose(self, time=0.0):
        return Pose(*self.center(time), self.body_angle_deg())

    def boundary_velocity(self, u_y, v_x, time):
        return self.u_velocity_at(u_y, time), self.v_velocity_at(v_x, time)

    def center(self, time: float = 0.0) -> tuple[float, float]:
        del time
        return float(self.x), float(self.y)

    def x_active(self, time: float = 0.0) -> bool:
        return bool(self.free_x and float(time) >= self.release_time_x)

    def y_active(self, time: float = 0.0) -> bool:
        return bool(self.free_y and float(time) >= self.release_time_y)

    def velocity(self, time: float = 0.0) -> tuple[float, float]:
        return (
            float(self.velocity_x if self.x_active(time) else 0.0),
            float(self.velocity_y if self.y_active(time) else 0.0),
        )

    def u_velocity_at(self, y_coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        velocity_x = self.velocity_x if self.x_active(time) else 0.0
        return velocity_x - self.angular_velocity * (y_coords - self.y)

    def v_velocity_at(self, x_coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        velocity_y = self.velocity_y if self.y_active(time) else 0.0
        return velocity_y + self.angular_velocity * (x_coords - self.x)

    def body_angle_deg(self) -> float:
        return float(self.angle_offset + np.rad2deg(self.angle))

    def advance(
        self,
        force_x: float,
        force_y: float,
        moment_z: float,
        dt: float,
        time: float = 0.0,
    ) -> None:
        if not np.isfinite(force_x):
            raise FloatingPointError("free-x cylinder force is not finite")
        if not np.isfinite(force_y):
            raise FloatingPointError("free-y cylinder force is not finite")
        if not np.isfinite(moment_z):
            raise FloatingPointError("free-theta cylinder moment is not finite")
        if (
            not np.isfinite(self.x)
            or not np.isfinite(self.y)
            or not np.isfinite(self.velocity_x)
            or not np.isfinite(self.velocity_y)
            or not np.isfinite(self.angle)
            or not np.isfinite(self.angular_velocity)
        ):
            raise FloatingPointError("free cylinder state is not finite")

        if self.free_x and not self.x_active(time):
            self.velocity_x = 0.0
        if self.free_x and self.x_active(time):
            if not self.released_x:
                self.velocity_x = float(self.initial_velocity_x)
                self.released_x = True
            displacement_x = self.x - self.cx0
            acceleration_x = (
                float(force_x)
                - self.damping * self.velocity_x
                - self.stiffness * displacement_x
            ) / self.mass
            if not np.isfinite(acceleration_x):
                raise FloatingPointError("free-x cylinder acceleration is not finite")
            self.velocity_x += float(dt) * acceleration_x
            self.velocity_x = float(
                np.clip(self.velocity_x, -self.max_speed, self.max_speed)
            )
            self.x += float(dt) * self.velocity_x
            x_min = self.cx0 - self.max_displacement
            x_max = self.cx0 + self.max_displacement
            if self.x <= x_min:
                self.x = float(x_min)
                if self.velocity_x < 0.0:
                    self.velocity_x = 0.0
            elif self.x >= x_max:
                self.x = float(x_max)
                if self.velocity_x > 0.0:
                    self.velocity_x = 0.0

        if self.free_y and not self.y_active(time):
            self.velocity_y = 0.0
        if self.free_y and self.y_active(time):
            if not self.released_y:
                self.velocity_y = float(self.initial_velocity_y)
                self.released_y = True
            displacement_y = self.y - self.cy0
            acceleration_y = (
                float(force_y)
                - self.damping * self.velocity_y
                - self.stiffness * displacement_y
            ) / self.mass
            if not np.isfinite(acceleration_y):
                raise FloatingPointError("free-y cylinder acceleration is not finite")
            self.velocity_y += float(dt) * acceleration_y
            self.velocity_y = float(
                np.clip(self.velocity_y, -self.max_speed, self.max_speed)
            )
            self.y += float(dt) * self.velocity_y
            y_min = self.cy0 - self.max_displacement
            y_max = self.cy0 + self.max_displacement
            if self.y <= y_min:
                self.y = float(y_min)
                if self.velocity_y < 0.0:
                    self.velocity_y = 0.0
            elif self.y >= y_max:
                self.y = float(y_max)
                if self.velocity_y > 0.0:
                    self.velocity_y = 0.0

        if self.free_theta:
            angular_acceleration = (
                float(moment_z)
                - self.angular_damping * self.angular_velocity
                - self.angular_stiffness * self.angle
            ) / self.inertia
            if not np.isfinite(angular_acceleration):
                raise FloatingPointError(
                    "free-theta cylinder angular acceleration is not finite"
                )
            self.angular_velocity += float(dt) * angular_acceleration
            self.angular_velocity = float(
                np.clip(
                    self.angular_velocity,
                    -self.max_angular_speed,
                    self.max_angular_speed,
                )
            )
            self.angle += float(dt) * self.angular_velocity
            if self.angle <= -self.max_angle:
                self.angle = float(-self.max_angle)
                if self.angular_velocity < 0.0:
                    self.angular_velocity = 0.0
            elif self.angle >= self.max_angle:
                self.angle = float(self.max_angle)
                if self.angular_velocity > 0.0:
                    self.angular_velocity = 0.0

    def record_force(self, raw_force_x: float, raw_force_y: float) -> None:
        if not np.isfinite(raw_force_x):
            raise FloatingPointError("free-x cylinder raw force is not finite")
        if not np.isfinite(raw_force_y):
            raise FloatingPointError("free-y cylinder raw force is not finite")
        alpha = float(np.clip(self.force_relaxation, 0.0, 1.0))
        self.last_force_x = (1.0 - alpha) * self.last_force_x + alpha * raw_force_x
        self.last_force_y = (1.0 - alpha) * self.last_force_y + alpha * raw_force_y

    def record_moment(self, raw_moment_z: float) -> None:
        if not np.isfinite(raw_moment_z):
            raise FloatingPointError("free-theta cylinder raw moment is not finite")
        alpha = float(np.clip(self.moment_relaxation, 0.0, 1.0))
        self.last_moment_z = (
            (1.0 - alpha) * self.last_moment_z + alpha * raw_moment_z
        )
