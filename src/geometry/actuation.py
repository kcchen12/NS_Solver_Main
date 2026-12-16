"""Mass-balanced prescribed transpiration through one smooth slot pair."""
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from .shapes import half_thickness


class Actuator(Protocol):
    """Prescribed MAC targets, surface kinematics and per-span diagnostics."""
    amplitude: float

    def strength(self, time): ...
    def faces(self, foil, time, grid): ...
    def normal_speed(self, foil, time, side, z): ...
    def metrics(self, foil, time, speed): ...


@dataclass(frozen=True)
class SlotPair:
    amplitude: float = 0.
    center: float = .35
    width: float = .3
    side: str = "upper"
    frequency: float = 0.
    phase: float = 0.
    ramp: float = 0.

    def __post_init__(self):
        if not (0 < self.center-self.width/2 < self.center+self.width/2 < 1):
            raise ValueError("slot pair must be strictly inside the chord")
        if self.side not in ("upper", "lower") or min(self.frequency, self.ramp) < 0:
            raise ValueError("invalid slot side, frequency or ramp")

    def strength(self, time):
        value = self.amplitude
        if self.frequency:
            value *= np.sin(2*np.pi*self.frequency*time+self.phase)
        if time < self.ramp:
            value *= np.sin(.5*np.pi*time/self.ramp)**2
        return value

    def profile(self, z, time):
        """Primitive in chord fractions and derivative (flux per projected dx)."""
        q = np.clip((z-self.center)/self.width+.5, 0, 1)
        a = self.strength(time)/(3*np.sqrt(3)*np.pi/4)
        s = np.sin(np.pi*q)
        return a*self.width*s**4, a*4*np.pi*s**3*np.cos(np.pi*q)

    def normal_speed(self, foil, time, side, z):
        if side != self.side or not self.amplitude:
            return np.zeros_like(z)
        return self.profile(z, time)[1]/np.hypot(1, foil.slope(z))

    def faces(self, foil, time, grid):
        """Discrete curl of a nodal streamfunction. No pressure RHS source."""
        y, angle, _, _ = foil.state(time)
        dx, dy = grid.xf[:, None]-foil.x, grid.yf[None, :]-y
        c, s = np.cos(angle), np.sin(angle)
        z = (c*dx+s*dy)/foil.chord + foil.pivot
        side = 1 if self.side == "upper" else -1
        local_y = side*(c*dy-s*dx)
        active = abs(z-self.center) < self.width/2
        psi = np.zeros_like(z)
        z = z[active]
        h = half_thickness(z, foil.chord, foil.ratio)
        slope = foil.slope(z)
        primitive, flux = self.profile(z, time)
        # Zero value and derivative at the opposite wall. At the active wall
        # the gradient is tangent, so the curl has only a normal component.
        offset = local_y[active]-h
        r = np.clip(1+offset/(2*h), 0, 1)
        psi[active] = -side*r*r*(3-2*r)*(
            foil.chord*primitive + offset*flux*slope/(1+slope**2))
        return (np.diff(psi, axis=1)/grid.dy_cells[None, :],
                -np.diff(psi, axis=0)/grid.dx_cells[:, None])

    def metrics(self, foil, time, speed):
        """Unit density, unit span. Integrate both lobes in projected chord space."""
        z = self.center+self.width*np.linspace(-.5, .5, 1001)
        flux = self.profile(z, time)[1]
        vn = self.normal_speed(foil, time, self.side, z)
        dx = self.width*foil.chord/(len(z)-1)
        return (dx*flux.sum(), 2*dx*(flux*vn).sum()/(speed**2*foil.chord),
                .5*dx*(abs(flux)*vn**2).sum())

@dataclass(frozen=True)
class PortConditions:
    """Fluid pressures at upstream and downstream lobes, in consistent units."""
    time: float
    upstream: float
    downstream: float
    density: float
    viscosity: float


class Channel(Protocol):
    """A future model owns its geometry and state. Evaluation must be repeatable."""
    def volume_rate(self, ports: PortConditions) -> float:
        """Signed per-span rate exiting upstream and entering downstream."""
        ...


def coupled_pair(channel: Channel, ports: PortConditions, pair: SlotPair, chord: float):
    """Convert one trial channel solution to balanced instantaneous IBM data."""
    if not (chord > 0 and ports.density > 0 and ports.viscosity > 0):
        raise ValueError("positive chord, density and dynamic viscosity required")
    rate = channel.volume_rate(ports)
    if not np.isfinite(rate):
        raise ValueError("channel returned nonfinite flow")
    # The primitive at the central split equals the single-lobe volume rate.
    amplitude = rate*3*np.sqrt(3)*np.pi/(4*chord*pair.width)
    return replace(pair, amplitude=amplitude, frequency=0., phase=0., ramp=0.)
