"""Rigid body poses and MAC face membership for the supported shapes."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    angle_deg: float = 0.0


@dataclass(frozen=True)
class Shape:
    kind: str
    radius: float
    indent_width: float = 0.0
    indent_depth: float = 0.0
    chord: float = 0.0
    thickness_ratio: float = 0.0
    polygon_points: np.ndarray | None = None
    closed: bool = False

    @property
    def reference_length(self):
        # Existing simulations use the nominal diameter, even for bluff bodies.
        return 2.0 * self.radius


def half_thickness(s, chord, ratio, closed=True):
    edge = 0.1036 if closed else 0.1015
    y = 5 * ratio * chord * (0.2969 * np.sqrt(s) - 0.1260 * s
                             - 0.3516 * s**2 + 0.2843 * s**3 - edge * s**4)
    return np.where(s == 1, 0., y) if closed else y


class FaceMasks:
    """Geometry kernels shared by both backends. OpenMP overrides the circle kernels."""

    def mask_at(self, shape: Shape, pose: Pose, x, y):
        cx, cy, angle = pose.x, pose.y, pose.angle_deg
        if shape.kind == "circle":
            return self._circle_mask(x, y, cx, cy, shape.radius)
        if shape.kind == "circle-with-top-indent":
            return self._circle_with_top_indent_mask(
                x, y, cx, cy, shape.radius, shape.indent_width, shape.indent_depth, angle
            )
        if shape.kind == "square":
            return self._rotated_rectangle_mask(x, y, cx, cy, shape.radius, shape.radius, angle)
        if shape.kind == "airfoil":
            return self._naca_00xx_mask(x, y, cx, cy, shape.chord, shape.thickness_ratio, angle, shape.closed)
        if shape.kind == "polygon":
            return self._polygon_mask(x, y, cx, cy, shape.polygon_points, angle)
        raise ValueError(f"unsupported free body shape: {shape.kind}")

    @staticmethod
    def _circle_mask(
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
    ) -> np.ndarray:
        radius_sq = float(radius) ** 2
        return ((x_coords - cx) ** 2 + (y_coords - cy) ** 2) <= radius_sq

    @staticmethod
    def _circle_force_weight(
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
        transition_width: float,
    ) -> np.ndarray:
        distance = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
        width = max(float(transition_width), np.finfo(float).eps)
        return np.clip(0.5 + (float(radius) - distance) / width, 0.0, 1.0)

    @staticmethod
    def _boundary_faces(mask: np.ndarray) -> np.ndarray:
        """Return solid mask entries touching at least one fluid neighbor."""
        if mask.size == 0:
            return mask.copy()
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        interior = padded[1:-1, 1:-1]
        neighbor_all_solid = (
            padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        return interior & ~neighbor_all_solid

    @staticmethod
    def _top_indent_mask(
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
        indent_width: float,
        indent_depth: float,
    ) -> np.ndarray:
        if indent_width <= 0.0 or indent_depth <= 0.0:
            return np.zeros_like(x_coords, dtype=bool)

        half_width = 0.5 * float(indent_width)
        y0 = float(cy + radius - indent_depth)
        y1 = float(cy + radius)
        return (
            (x_coords >= cx - half_width)
            & (x_coords <= cx + half_width)
            & (y_coords >= y0)
            & (y_coords <= y1)
        )

    @staticmethod
    def _body_local_coords(
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        angle_deg: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        angle = np.deg2rad(float(angle_deg))
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        x_rel = x_coords - float(cx)
        y_rel = y_coords - float(cy)
        return (
            cos_a * x_rel + sin_a * y_rel,
            -sin_a * x_rel + cos_a * y_rel,
        )

    @classmethod
    def _rotated_rectangle_mask(
        cls,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        half_width: float,
        half_height: float,
        angle_deg: float,
    ) -> np.ndarray:
        x_local, y_local = cls._body_local_coords(
            x_coords, y_coords, cx, cy, angle_deg
        )
        return (
            (np.abs(x_local) <= float(half_width))
            & (np.abs(y_local) <= float(half_height))
        )

    @classmethod
    def _circle_with_top_indent_mask(
        cls,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
        indent_width: float,
        indent_depth: float,
        angle_deg: float = 0.0,
    ) -> np.ndarray:
        x_local, y_local = cls._body_local_coords(
            x_coords, y_coords, cx, cy, angle_deg
        )
        circle = x_local ** 2 + y_local ** 2 <= float(radius) ** 2
        if indent_width <= 0.0 or indent_depth <= 0.0:
            return circle
        half_width = 0.5 * float(indent_width)
        notch = (
            (x_local >= -half_width)
            & (x_local <= half_width)
            & (y_local >= float(radius) - float(indent_depth))
            & (y_local <= float(radius))
        )
        return circle & ~notch

    def _circle_with_top_indent_masks(
        self,
        cx: float,
        cy: float,
        radius: float,
        indent_width: float,
        indent_depth: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        grid = self.grid

        xf = grid.xf[:, np.newaxis]
        yc = grid.yc[np.newaxis, :]
        mask_u = self._circle_with_top_indent_mask(
            xf,
            yc,
            cx,
            cy,
            radius,
            indent_width,
            indent_depth,
        )

        xc = grid.xc[:, np.newaxis]
        yf = grid.yf[np.newaxis, :]
        mask_v = self._circle_with_top_indent_mask(
            xc,
            yf,
            cx,
            cy,
            radius,
            indent_width,
            indent_depth,
        )
        return mask_u, mask_v

    def _rectangle_masks(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        grid = self.grid
        mask_u = (
            (grid.xf[:, np.newaxis] >= x0)
            & (grid.xf[:, np.newaxis] <= x1)
            & (grid.yc[np.newaxis, :] >= y0)
            & (grid.yc[np.newaxis, :] <= y1)
        )
        mask_v = (
            (grid.xc[:, np.newaxis] >= x0)
            & (grid.xc[:, np.newaxis] <= x1)
            & (grid.yf[np.newaxis, :] >= y0)
            & (grid.yf[np.newaxis, :] <= y1)
        )
        return mask_u, mask_v

    @staticmethod
    def _naca_00xx_mask(
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        chord: float,
        thickness_ratio: float,
        angle_deg: float,
        closed: bool = False,
    ) -> np.ndarray:
        chord = float(chord)
        thickness_ratio = float(thickness_ratio)
        angle = np.deg2rad(float(angle_deg))
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        x_rel = x_coords - float(cx)
        y_rel = y_coords - float(cy)
        x_local = cos_a * x_rel + sin_a * y_rel + 0.5 * chord
        y_local = -sin_a * x_rel + cos_a * y_rel

        s = np.clip(x_local / chord, 0.0, 1.0)
        y_thickness = half_thickness(s, chord, thickness_ratio, closed)
        return (
            (x_local >= 0.0)
            & (x_local <= chord)
            & (np.abs(y_local) <= y_thickness)
        )

    @classmethod
    def _polygon_mask(
        cls,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        cx: float,
        cy: float,
        points: np.ndarray,
        angle_deg: float = 0.0,
    ) -> np.ndarray:
        polygon = np.asarray(points, dtype=float)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
            raise ValueError("polygon points must be an Nx2 array with N >= 3")

        x_local, y_local = cls._body_local_coords(
            x_coords, y_coords, cx, cy, angle_deg
        )
        inside = np.zeros_like(x_local, dtype=bool)
        xj, yj = polygon[-1]
        eps = np.finfo(float).eps
        for xi, yi in polygon:
            crosses = ((yi > y_local) != (yj > y_local)) & (
                x_local
                < (xj - xi) * (y_local - yi) / ((yj - yi) + eps) + xi
            )
            inside ^= crosses
            xj, yj = xi, yi
        return inside
