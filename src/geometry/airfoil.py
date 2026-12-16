"""Closed NACA contours. Both sides run from nose to tail."""
from dataclasses import dataclass, field
from .motion import Flapping
from .actuation import Actuator, SlotPair
import numpy as np
from .shapes import Pose, Shape, half_thickness


@dataclass(frozen=True)
class Airfoil:
    x: float
    y: float
    chord: float = 1.
    ratio: float = .12
    angle: float = 0.
    pivot: float = .25
    points: int = 101
    motion: Flapping = field(default_factory=Flapping)
    actuator: Actuator = field(default_factory=SlotPair)

    def __post_init__(self):
        if not (self.chord > 0 and self.ratio > 0 and 0 <= self.pivot <= 1 and self.points >= 3):
            raise ValueError("check chord, thickness, pivot and surface point count")

    @property
    def shape(self):
        return Shape("airfoil", self.chord/2, chord=self.chord,
                     thickness_ratio=self.ratio, closed=True)

    def state(self, time):
        """Pivot y, CCW angle (rad), vertical speed and angular speed."""
        h, a, speed, omega = self.motion.state(time)
        return self.y+h, np.deg2rad(self.angle)+a, speed, omega

    def velocity(self, time, u_y, v_x):
        y, _, speed, omega = self.state(time)
        return -omega*(u_y-y), speed + omega*(v_x-self.x)

    def pose(self, time):
        y, a, _, _ = self.state(time)
        d = (.5 - self.pivot)*self.chord
        return Pose(self.x + d*np.cos(a), y + d*np.sin(a), np.rad2deg(a))

    def slope(self, z):
        with np.errstate(divide="ignore"):
            return 5*self.ratio*(.14845/np.sqrt(z) - .126 - .7032*z + .8529*z**2 - .4144*z**3)

    def surface(self, time, side):
        sign = {"upper": 1, "lower": -1}[side]
        y, a, _, _ = self.state(time)
        rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        z = np.sin(np.linspace(0, np.pi/2, self.points))**2
        height = half_thickness(z, self.chord, self.ratio)
        xy = np.column_stack(((z-self.pivot)*self.chord, sign*height)) @ rotation + [self.x, y]
        # Differentiate with respect to sqrt(z) to avoid the singular nose slope.
        r = np.sqrt(z)
        dy = 5*self.ratio*(.2969 + 2*r*(-.126 - .7032*z + .8529*z**2 - .4144*z**3))
        tangent = np.column_stack((2*r, sign*dy)) @ rotation
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normal = sign*tangent[:, ::-1]*[-1, 1]
        return z, xy, tangent, normal
