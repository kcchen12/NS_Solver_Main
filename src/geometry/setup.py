"""Map legacy shape and motion controls to immersed bodies."""

import numpy as np

from .shapes import Shape


def _normalize_cylinder_rotation_mode(raw_value: str | None) -> str:
    value = "stationary" if raw_value is None else str(
        raw_value).strip().lower()
    aliases = {
        "fixed_cylinder": "stationary",
        "fixed-cylinder": "stationary",
    }
    value = aliases.get(value, value)
    return value if value in {"stationary", "oscillatory", "constant"} else "stationary"


def _normalize_cylinder_translation_mode(raw_value: str | None) -> str:
    value = "stationary" if raw_value is None else str(raw_value).strip().lower()
    aliases = {
        "none": "stationary",
        "off": "stationary",
        "fixed": "stationary",
        "left-right": "oscillatory-x",
        "left_right": "oscillatory-x",
        "horizontal": "oscillatory-x",
        "up-down": "oscillatory-y",
        "up_down": "oscillatory-y",
        "vertical": "oscillatory-y",
        "xy": "oscillatory-xy",
        "both": "oscillatory-xy",
        "oscillatory": "oscillatory-xy",
    }
    value = aliases.get(value, value)
    valid = {"stationary", "oscillatory-x", "oscillatory-y", "oscillatory-xy"}
    return value if value in valid else "stationary"


def _normalize_ibm_shape(raw_value: str | None) -> str:
    value = "circle" if raw_value is None else str(raw_value).strip().lower()
    aliases = {
        "cylinder": "circle",
        "square-cylinder": "square",
        "square_cylinder": "square",
        "square-bluff-body": "square",
        "square_bluff_body": "square",
        "airfoil": "airfoil",
        "naca": "airfoil",
        "naca0012": "airfoil",
        "naca-0012": "airfoil",
        "custom": "polygon",
        "coords": "polygon",
        "coordinates": "polygon",
        "user-polygon": "polygon",
        "user_polygon": "polygon",
        "circle_top_indent": "circle-with-top-indent",
        "circle-with-indent": "circle-with-top-indent",
        "indented-circle": "circle-with-top-indent",
    }
    value = aliases.get(value, value)
    return value if value in {
        "circle",
        "circle-with-top-indent",
        "square",
        "airfoil",
        "polygon",
    } else "circle"


def _normalize_cylinder_geometry_mode(raw_value: str | None) -> str:
    value = "circle" if raw_value is None else str(raw_value).strip().lower()
    aliases = {
        "ibm-circle": "circle",
        "square-cylinder": "square",
        "square_cylinder": "square",
        "square-bluff-body": "square",
        "square_bluff_body": "square",
        "naca": "airfoil",
        "naca0012": "airfoil",
        "naca-0012": "airfoil",
        "indented-circle": "circle-with-top-indent",
        "rectangular-top-indent": "circle-with-top-indent",
    }
    return _normalize_ibm_shape(aliases.get(value, value))


def _normalize_cylinder_experiment_mode(raw_value: str | None) -> str:
    value = "circle" if raw_value is None else str(raw_value).strip().lower()
    aliases = {
        "none": "circle",
        "off": "circle",
        "cylinder": "circle",
        "indent": "top-indent",
        "rectangular-indent": "top-indent",
        "square-cylinder": "square",
        "square_cylinder": "square",
        "square-bluff-body": "square",
        "square_bluff_body": "square",
        "naca": "airfoil",
        "naca0012": "airfoil",
        "naca-0012": "airfoil",
        "custom": "polygon",
        "coords": "polygon",
        "coordinates": "polygon",
        "user-polygon": "polygon",
        "user_polygon": "polygon",
    }
    value = aliases.get(value, value)
    return value if value in {
        "circle",
        "top-indent",
        "square",
        "airfoil",
        "polygon",
    } else "circle"


def _format_free_displacement_percent(percent: float) -> str:
    if np.isinf(percent):
        return "off"
    return f"{percent:.4g}% D"


def _format_free_positive_or_off(value: float) -> str:
    if np.isinf(value):
        return "off"
    return f"{value:.4g}"


def _expected_nonuniform_band(args) -> tuple[float, float, float, float]:
    start_x = float(np.clip(args.uniform_x_start, args.x_min, args.x_max))
    end_x = float(np.clip(args.uniform_x_end, args.x_min, args.x_max))
    if end_x <= start_x:
        raise ValueError("uniform_x_end must be greater than uniform_x_start")

    start_y = float(args.uniform_y_start)
    end_y = float(args.uniform_y_end)
    return start_x, end_x, start_y, end_y


def _resolve_cylinder_geometry(args) -> tuple[float, float, float]:
    cx = args.cylinder_center_x if args.cylinder_center_x >= 0.0 else args.x_min + 0.25 * args.lx
    cy = args.cylinder_center_y if args.cylinder_center_y >= 0.0 else args.y_min + 0.5 * args.ly
    radius = args.cylinder_radius if args.cylinder_radius > 0.0 else args.ly / 8.0
    return cx, cy, radius


def _resolve_downstream_cylinder_geometry(args) -> tuple[float, float, float] | None:
    """Fixed rear cylinder, relative to the primary's configured reference center."""
    if not getattr(args, "cylinder_downstream", False):
        return None
    if not args.cylinder:
        raise ValueError("cylinder_downstream requires cylinder = true")
    if _resolve_experiment_overrides(args) != "circle":
        raise ValueError("cylinder_downstream requires cylinder_experiment = circle")
    ratio = float(args.cylinder_downstream_spacing_ratio)
    if not np.isfinite(ratio) or ratio <= 1.0:
        raise ValueError("cylinder_downstream_spacing_ratio (L/D) must be finite and > 1")
    cx, cy, radius = _resolve_cylinder_geometry(args)
    rear_x = cx + ratio * 2.0 * radius
    for name, center_x in (("primary", cx), ("downstream", rear_x)):
        if not (args.x_min < center_x - radius and center_x + radius < args.x_max
                and args.y_min < cy - radius and cy + radius < args.y_max):
            raise ValueError(f"{name} cylinder must lie strictly inside the domain")
    return rear_x, cy, radius


def _resolve_cylinder_translation(args, cx: float, cy: float, radius: float) -> dict:
    mode = _normalize_cylinder_translation_mode(args.cylinder_translation_mode)
    diameter = Shape("circle", float(radius)).reference_length
    x_percent = max(float(args.cylinder_translation_x_percent), 0.0)
    y_percent = max(float(args.cylinder_translation_y_percent), 0.0)

    amplitude_x = 0.01 * x_percent * diameter if mode in {"oscillatory-x", "oscillatory-xy"} else 0.0
    amplitude_y = 0.01 * y_percent * diameter if mode in {"oscillatory-y", "oscillatory-xy"} else 0.0
    frequency = max(float(args.cylinder_translation_frequency), 0.0)

    if mode != "stationary" and frequency <= 0.0:
        raise ValueError("cylinder translation requires a positive frequency")

    if (
        mode != "stationary"
        and args.grid_type == "nonuniform"
        and args.uniform_x_start is not None
        and args.uniform_y_start is not None
    ):
        x0, x1, y0, y1 = _expected_nonuniform_band(args)
        swept_x0 = cx - radius - amplitude_x
        swept_x1 = cx + radius + amplitude_x
        swept_y0 = cy - radius - amplitude_y
        swept_y1 = cy + radius + amplitude_y
        if swept_x0 < x0 or swept_x1 > x1 or swept_y0 < y0 or swept_y1 > y1:
            raise ValueError(
                "moving cylinder sweep must stay inside the concentrated mesh "
                f"core: sweep=({swept_x0:.4g},{swept_x1:.4g}) x "
                f"({swept_y0:.4g},{swept_y1:.4g}), core=({x0:.4g},{x1:.4g}) x "
                f"({y0:.4g},{y1:.4g})"
            )

    return {
        "mode": mode,
        "amplitude_x": amplitude_x,
        "amplitude_y": amplitude_y,
        "frequency": frequency,
        "phase_rad": np.deg2rad(float(args.cylinder_translation_phase_deg)),
        "x_percent": x_percent,
        "y_percent": y_percent,
    }


def _cylinder_center_at_time(args, time: float) -> tuple[float, float, float]:
    cx, cy, radius = _resolve_cylinder_geometry(args)
    cfg = _resolve_cylinder_translation(args, cx, cy, radius)
    if cfg["mode"] == "stationary":
        return cx, cy, radius
    theta = 2.0 * np.pi * cfg["frequency"] * float(time) + cfg["phase_rad"]
    displacement = np.sin(theta)
    return (
        float(cx + cfg["amplitude_x"] * displacement),
        float(cy + cfg["amplitude_y"] * displacement),
        radius,
    )


def _resolve_indent_geometry(args, radius: float) -> tuple[float, float]:
    indent_width = float(args.cylinder_indent_width)
    indent_depth = float(args.cylinder_indent_depth)
    if indent_width <= 0.0:
        indent_width = 0.6 * radius
    if indent_depth <= 0.0:
        indent_depth = 0.35 * radius
    return indent_width, indent_depth


def _resolve_experiment_overrides(args) -> str:
    experiment = _normalize_cylinder_experiment_mode(
        getattr(args, "cylinder_experiment", "circle")
    )
    if experiment == "circle":
        return "circle"
    if experiment == "top-indent":
        return "circle-with-top-indent"
    if experiment == "square":
        return "square"
    if experiment == "airfoil":
        return "airfoil"
    if experiment == "polygon":
        return "polygon"
    return _normalize_cylinder_geometry_mode(
        getattr(args, "cylinder_geometry_mode", getattr(args, "ibm_shape", "circle"))
    )


def _resolve_airfoil_geometry(args, radius: float) -> tuple[float, float, float]:
    chord = float(getattr(args, "airfoil_chord", -1.0))
    if chord <= 0.0:
        chord = 2.0 * float(radius)
    thickness_ratio = 0.01 * float(getattr(args, "airfoil_thickness_percent", 12.0))
    angle_deg = float(getattr(args, "airfoil_angle_deg", 0.0))
    if thickness_ratio <= 0.0:
        raise ValueError("airfoil_thickness_percent must be positive")
    return chord, thickness_ratio, angle_deg


def _parse_polygon_points(raw_value: str) -> np.ndarray:
    text = str(raw_value or "").strip()
    if not text:
        raise ValueError("polygon_points must contain at least three x,y pairs")
    points: list[tuple[float, float]] = []
    for chunk in text.replace("|", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [part.strip() for part in chunk.split(",")]
        if len(parts) != 2:
            raise ValueError(
                "polygon_points must use 'x,y; x,y; x,y' coordinate pairs"
            )
        points.append((float(parts[0]), float(parts[1])))
    if len(points) < 3:
        raise ValueError("polygon_points must contain at least three points")
    return np.asarray(points, dtype=float)


def _resolve_polygon_geometry(args) -> tuple[np.ndarray, float]:
    points = _parse_polygon_points(getattr(args, "polygon_points", ""))
    angle_deg = float(getattr(args, "polygon_angle_deg", 0.0))
    return points, angle_deg


def _cylinder_angular_velocity(args, time: float) -> float:
    mode = _normalize_cylinder_rotation_mode(args.cylinder_rotation_mode)
    if mode == "constant":
        return float(args.cylinder_rotation_amplitude)
    if mode != "oscillatory":
        return 0.0
    phase = np.deg2rad(float(args.cylinder_rotation_phase_deg))
    return float(
        args.cylinder_rotation_amplitude *
        np.sin(2.0 * np.pi * args.cylinder_rotation_frequency * time + phase)
    )


def _kinematic_viscosity(args, inflow_u: float, cylinder_radius: float | None) -> float:
    if args.cylinder and args.re_is_cylinder_based and cylinder_radius is not None:
        if getattr(args, "airfoil_profile", "legacy") == "closed":
            return inflow_u * _resolve_airfoil_geometry(args, cylinder_radius)[0] / args.re
        return inflow_u * Shape(_resolve_experiment_overrides(args), cylinder_radius).reference_length / args.re
    return 1.0 / args.re


def configure_bodies(ibm, args, is_root):
    """Attach bodies in input order and return the primary reference radius."""
    r = None
    if args.cylinder:
        cx, cy, r = _resolve_cylinder_geometry(args)
        ibm_shape = _resolve_experiment_overrides(args)
        rotation_mode = _normalize_cylinder_rotation_mode(args.cylinder_rotation_mode)
        translation_cfg = _resolve_cylinder_translation(args, cx, cy, r)
        translation_mode = translation_cfg["mode"]
        free_cylinder_dof = (
            args.cylinder_free_x_dof
            or args.cylinder_free_y_dof
            or args.cylinder_free_theta_dof
        )
        profile = getattr(args, "airfoil_profile", "legacy")
        if profile != "legacy":
            if profile != "closed" or ibm_shape != "airfoil" or free_cylinder_dof:
                raise ValueError("closed profile requires a prescribed or fixed airfoil")
        if free_cylinder_dof:
            if rotation_mode != "stationary" or translation_mode != "stationary":
                raise ValueError(
                    "free cylinder DoF cannot be combined with prescribed "
                    "rotation or translation"
                )
            if args.cylinder_free_x_release_time < 0.0:
                raise ValueError("cylinder_free_x_release_time must be non-negative")
            if args.cylinder_free_y_release_time < 0.0:
                raise ValueError("cylinder_free_y_release_time must be non-negative")
        if ibm_shape != "circle" and rotation_mode != "stationary":
            raise ValueError(
                f"{ibm_shape} currently supports stationary IBM bodies only"
            )
        if ibm_shape != "circle" and translation_mode != "stationary":
            raise ValueError(
                f"{ibm_shape} currently supports stationary IBM bodies only"
            )
        if rotation_mode != "stationary" and translation_mode != "stationary":
            raise ValueError(
                "cylinder rotation and cylinder translation are mutually exclusive"
            )
        if free_cylinder_dof:
            if args.cylinder_free_x_dof and args.cylinder_free_y_dof:
                if not np.isclose(args.cylinder_free_x_mass, args.cylinder_free_y_mass):
                    raise ValueError("free x/y DoF currently require matching mass")
                if not np.isclose(args.cylinder_free_x_damping, args.cylinder_free_y_damping):
                    raise ValueError("free x/y DoF currently require matching damping")
                if not np.isclose(args.cylinder_free_x_stiffness, args.cylinder_free_y_stiffness):
                    raise ValueError("free x/y DoF currently require matching stiffness")
                if not np.isclose(
                    args.cylinder_free_x_force_relaxation,
                    args.cylinder_free_y_force_relaxation,
                ):
                    raise ValueError("free x/y DoF currently require matching force relaxation")
                if not np.isclose(
                    args.cylinder_free_x_max_displacement_percent,
                    args.cylinder_free_y_max_displacement_percent,
                ):
                    raise ValueError("free x/y DoF currently require matching max displacement")
                if not np.isclose(args.cylinder_free_x_max_speed, args.cylinder_free_y_max_speed):
                    raise ValueError("free x/y DoF currently require matching max speed")
            free_mass = (
                args.cylinder_free_x_mass
                if args.cylinder_free_x_dof
                else args.cylinder_free_y_mass
            )
            free_damping = (
                args.cylinder_free_x_damping
                if args.cylinder_free_x_dof
                else args.cylinder_free_y_damping
            )
            free_stiffness = (
                args.cylinder_free_x_stiffness
                if args.cylinder_free_x_dof
                else args.cylinder_free_y_stiffness
            )
            free_force_relaxation = (
                args.cylinder_free_x_force_relaxation
                if args.cylinder_free_x_dof
                else args.cylinder_free_y_force_relaxation
            )
            free_max_displacement_percent = (
                args.cylinder_free_x_max_displacement_percent
                if args.cylinder_free_x_dof
                else args.cylinder_free_y_max_displacement_percent
            )
            free_max_speed = (
                args.cylinder_free_x_max_speed
                if args.cylinder_free_x_dof
                else args.cylinder_free_y_max_speed
            )
            free_indent_width = 0.0
            free_indent_depth = 0.0
            free_chord = -1.0
            free_thickness_ratio = 0.12
            free_angle_deg = 0.0
            free_polygon_points = None
            if ibm_shape == "circle-with-top-indent":
                free_indent_width, free_indent_depth = _resolve_indent_geometry(args, r)
            elif ibm_shape == "airfoil":
                free_chord, free_thickness_ratio, free_angle_deg = (
                    _resolve_airfoil_geometry(args, r)
                )
            elif ibm_shape == "polygon":
                free_polygon_points, free_angle_deg = _resolve_polygon_geometry(args)
            ibm.add_free_y_circle(
                cx,
                cy,
                r,
                mass=free_mass,
                damping=free_damping,
                stiffness=free_stiffness,
                initial_velocity_x=args.cylinder_free_x_initial_velocity,
                initial_velocity_y=args.cylinder_free_y_initial_velocity,
                release_time_x=args.cylinder_free_x_release_time,
                release_time_y=args.cylinder_free_y_release_time,
                force_relaxation=free_force_relaxation,
                max_displacement=(
                    0.01
                    * free_max_displacement_percent
                    * 2.0
                    * r
                ),
                max_speed=free_max_speed,
                free_x=args.cylinder_free_x_dof,
                free_y=args.cylinder_free_y_dof,
                free_theta=args.cylinder_free_theta_dof,
                inertia=args.cylinder_free_theta_inertia,
                angular_damping=args.cylinder_free_theta_damping,
                angular_stiffness=args.cylinder_free_theta_stiffness,
                initial_angle=np.deg2rad(
                    args.cylinder_free_theta_initial_angle_deg
                ),
                initial_angular_velocity=(
                    args.cylinder_free_theta_initial_angular_velocity
                ),
                moment_relaxation=args.cylinder_free_theta_moment_relaxation,
                max_angle=np.deg2rad(args.cylinder_free_theta_max_angle_deg),
                max_angular_speed=args.cylinder_free_theta_max_angular_speed,
                shape=ibm_shape,
                indent_width=free_indent_width,
                indent_depth=free_indent_depth,
                chord=free_chord,
                thickness_ratio=free_thickness_ratio,
                angle_offset=free_angle_deg,
                polygon_points=free_polygon_points,
            )
        elif profile == "closed":
            from .airfoil import Airfoil
            from .motion import Flapping
            motion = Flapping(args.airfoil_heave, np.deg2rad(args.airfoil_pitch_deg),
                              args.airfoil_frequency, np.deg2rad(args.airfoil_heave_phase_deg),
                              np.deg2rad(args.airfoil_pitch_phase_deg), args.airfoil_ramp,
                              args.airfoil_mode, args.inflow_u)
            if args.inflow_v != 0 or args.inflow_u <= 0:
                raise ValueError("closed airfoil cases require positive horizontal inflow")
            from .actuation import SlotPair
            slot = SlotPair(args.airfoil_slot_amplitude, args.airfoil_slot_center,
                            args.airfoil_slot_width, args.airfoil_slot_side,
                            args.airfoil_slot_frequency, np.deg2rad(args.airfoil_slot_phase_deg),
                            args.airfoil_slot_ramp)
            foil = Airfoil(cx, cy, *_resolve_airfoil_geometry(args, r),
                           args.airfoil_pivot, args.airfoil_points, motion, slot)
            ibm.airfoil = foil
            ibm.update_airfoil(0.)
        elif translation_mode != "stationary":
            ibm.add_translating_circle(
                cx,
                cy,
                r,
                amplitude_x=translation_cfg["amplitude_x"],
                amplitude_y=translation_cfg["amplitude_y"],
                frequency=translation_cfg["frequency"],
                phase=translation_cfg["phase_rad"],
            )
        elif rotation_mode == "oscillatory":
            ibm.add_rotating_circle(
                cx,
                cy,
                r,
                omega_amplitude=args.cylinder_rotation_amplitude,
                frequency=args.cylinder_rotation_frequency,
                phase=np.deg2rad(args.cylinder_rotation_phase_deg),
            )
        elif rotation_mode == "constant":
            ibm.add_constant_rotating_circle(
                cx,
                cy,
                r,
                omega=args.cylinder_rotation_amplitude,
            )
        else:
            if ibm_shape == "circle-with-top-indent":
                indent_width, indent_depth = _resolve_indent_geometry(args, r)
                ibm.add_circle_with_top_indent(
                    cx,
                    cy,
                    r,
                    indent_width=indent_width,
                    indent_depth=indent_depth,
                )
            elif ibm_shape == "square":
                ibm.add_rectangle(cx - r, cx + r, cy - r, cy + r)
            elif ibm_shape == "airfoil":
                chord, thickness_ratio, angle_deg = _resolve_airfoil_geometry(args, r)
                ibm.add_naca_00xx_airfoil(
                    cx,
                    cy,
                    chord=chord,
                    thickness_ratio=thickness_ratio,
                    angle_deg=angle_deg,
                )
            elif ibm_shape == "polygon":
                polygon_points, polygon_angle_deg = _resolve_polygon_geometry(args)
                ibm.add_polygon(
                    cx,
                    cy,
                    polygon_points,
                    angle_deg=polygon_angle_deg,
                )
            else:
                ibm.add_circle(cx, cy, r)
        if is_root and args.verbose:
            print(
                f"  IBM cylinder: centre=({cx:.2f},{cy:.2f}), r={r:.4f}, "
                f"shape={ibm_shape}, "
                f"experiment={_normalize_cylinder_experiment_mode(args.cylinder_experiment)}"
            )
            if ibm_shape == "circle-with-top-indent":
                indent_width, indent_depth = _resolve_indent_geometry(args, r)
                print(
                    "  Top indent   : "
                    f"width={indent_width:.4f}, depth={indent_depth:.4f}"
                )
            elif ibm_shape == "square":
                print(f"  Square body  : side={2.0 * r:.4f}")
            elif ibm_shape == "airfoil":
                chord, thickness_ratio, angle_deg = _resolve_airfoil_geometry(args, r)
                print(
                    "  Airfoil body : "
                    f"NACA 00{100.0 * thickness_ratio:.0f}, "
                    f"chord={chord:.4f}, alpha={angle_deg:.4g} deg"
                )
            elif ibm_shape == "polygon":
                polygon_points, polygon_angle_deg = _resolve_polygon_geometry(args)
                print(
                    "  Polygon body : "
                    f"vertices={len(polygon_points)}, "
                    f"alpha={polygon_angle_deg:.4g} deg"
                )
            if free_cylinder_dof:
                free_axes = "".join(
                    axis
                    for axis, enabled in (
                        ("x", args.cylinder_free_x_dof),
                        ("y", args.cylinder_free_y_dof),
                        ("theta", args.cylinder_free_theta_dof),
                    )
                    if enabled
                )
                print(
                    "  Cylinder DOF : "
                    f"free-{free_axes}, "
                    f"m={free_mass:.4g}, "
                    f"c={free_damping:.4g}, "
                    f"k={free_stiffness:.4g}, "
                    f"vx0={args.cylinder_free_x_initial_velocity:.4g}, "
                    f"vy0={args.cylinder_free_y_initial_velocity:.4g}, "
                    f"omega0={args.cylinder_free_theta_initial_angular_velocity:.4g}, "
                    f"relax={free_force_relaxation:.4g}, "
                    f"release_x={args.cylinder_free_x_release_time:.4g}, "
                    f"release_y={args.cylinder_free_y_release_time:.4g}, "
                    "max displacement="
                    f"{_format_free_displacement_percent(free_max_displacement_percent)}, "
                    f"max speed={_format_free_positive_or_off(free_max_speed)}, "
                    f"I={args.cylinder_free_theta_inertia:.4g}, "
                    f"c_theta={args.cylinder_free_theta_damping:.4g}, "
                    f"k_theta={args.cylinder_free_theta_stiffness:.4g}, "
                    "max|theta|="
                    f"{_format_free_positive_or_off(args.cylinder_free_theta_max_angle_deg)} deg, "
                    "max|omega|="
                    f"{_format_free_positive_or_off(args.cylinder_free_theta_max_angular_speed)}"
                )
            if rotation_mode == "oscillatory":
                print(
                    "  Cylinder rot.: "
                    f"omega(t)={args.cylinder_rotation_amplitude:.4g}"
                    f"*sin(2*pi*{args.cylinder_rotation_frequency:.4g}*t + "
                    f"{args.cylinder_rotation_phase_deg:.4g} deg)"
                )
            elif rotation_mode == "constant":
                print(
                    "  Cylinder rot.: "
                    f"omega(t)={args.cylinder_rotation_amplitude:.4g}"
                )
            if translation_mode != "stationary":
                print(
                    "  Cylinder move: "
                    f"mode={translation_mode}, "
                    f"Ax={translation_cfg['amplitude_x']:.4g} "
                    f"({translation_cfg['x_percent']:.4g}% D), "
                    f"Ay={translation_cfg['amplitude_y']:.4g} "
                    f"({translation_cfg['y_percent']:.4g}% D), "
                    f"f={translation_cfg['frequency']:.4g}, "
                    f"phase={args.cylinder_translation_phase_deg:.4g} deg"
                )

    # ------------------------------------------------------------------
    # Both cylinders have independent Y oscillators when free Y motion is enabled.
    downstream = _resolve_downstream_cylinder_geometry(args)
    if downstream is not None:
        if args.cylinder_free_y_dof:
            ibm.add_free_y_circle(
                *downstream,
                mass=args.cylinder_free_y_mass,
                damping=args.cylinder_free_y_damping,
                stiffness=args.cylinder_free_y_stiffness,
                initial_velocity_y=args.cylinder_free_y_initial_velocity,
                release_time_y=args.cylinder_free_y_release_time,
                force_relaxation=args.cylinder_free_y_force_relaxation,
                max_displacement=0.01 * args.cylinder_free_y_max_displacement_percent * 2.0 * r,
                max_speed=args.cylinder_free_y_max_speed,
            )
        else:
            ibm.add_circle(*downstream)
        if is_root and args.verbose:
            print(f"  Downstream cyl.: center=({downstream[0]:.4g}, {downstream[1]:.4g}), "
                  f"radius={downstream[2]:.4g}, L/D={args.cylinder_downstream_spacing_ratio:.4g}")

    return r
