"""Prescribed angular and translational motion."""

from dataclasses import dataclass

import numpy as np

from .shapes import Pose, Shape


@dataclass
class RotatingCircleSpec:
    cx: float
    cy: float
    radius: float
    omega_amplitude: float
    frequency: float
    phase: float
    mask_u: np.ndarray
    mask_v: np.ndarray
    u_y_offset: np.ndarray
    v_x_offset: np.ndarray

    def angular_velocity(self, time: float) -> float:
        return float(
            self.omega_amplitude * np.sin(2.0 * np.pi * self.frequency * time + self.phase)
        )


@dataclass
class TranslatingCircleSpec:
    cx: float
    cy: float
    radius: float
    amplitude_x: float
    amplitude_y: float
    frequency: float
    phase: float
    mask_u: np.ndarray
    mask_v: np.ndarray

    def center(self, time: float) -> tuple[float, float]:
        theta = 2.0 * np.pi * self.frequency * time + self.phase
        displacement = np.sin(theta)
        return (
            float(self.cx + self.amplitude_x * displacement),
            float(self.cy + self.amplitude_y * displacement),
        )

    def velocity(self, time: float) -> tuple[float, float]:
        theta = 2.0 * np.pi * self.frequency * time + self.phase
        scale = 2.0 * np.pi * self.frequency * np.cos(theta)
        return (
            float(self.amplitude_x * scale),
            float(self.amplitude_y * scale),
        )

    @property
    def geometry(self):
        return Shape("circle", self.radius)

    def pose(self, time):
        return Pose(*self.center(time))

@dataclass(frozen=True)
class Flapping:
    """Absolute time law. Angles and phases here are radians."""
    heave: float = 0.
    pitch: float = 0.
    frequency: float = 0.
    h_phase: float = 0.
    p_phase: float = 0.
    ramp: float = 0.
    mode: str = "sinusoidal"
    inflow: float = 1.

    def __post_init__(self):
        if self.frequency < 0 or (self.frequency == 0 and (self.heave or self.pitch)):
            raise ValueError("motion requires positive frequency")
        if self.mode not in ("sinusoidal", "coordinated") or self.ramp < 0:
            raise ValueError("invalid motion mode or startup duration")
        if self.mode == "coordinated" and (self.pitch or self.inflow <= 0):
            raise ValueError("coordinated motion sets pitch from heave and positive inflow")

    def state(self, time):
        w = 2*np.pi*self.frequency
        r, dr, ddr = 1., 0., 0.
        if time < self.ramp:
            q = time/self.ramp
            r = q**3*(10-15*q+6*q*q)
            dr = 30*q*q*(1-q)**2/self.ramp
            ddr = 60*q*(1-q)*(1-2*q)/self.ramp**2
        h, p = w*time+self.h_phase, w*time+self.p_phase
        speed = self.heave*(dr*np.sin(h)+r*w*np.cos(h))
        if self.mode == "coordinated":
            acc = self.heave*((ddr-r*w*w)*np.sin(h)+2*dr*w*np.cos(h))
            angle = -np.arctan2(speed, self.inflow)
            omega = -acc*self.inflow/(self.inflow**2+speed**2)
        else:
            angle = self.pitch*r*np.sin(p)
            omega = self.pitch*(dr*np.sin(p)+r*w*np.cos(p))
        return self.heave*r*np.sin(h), angle, speed, omega
