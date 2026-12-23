"""3-DOF holonomic OmniRobot kinematics, manual control, and Hard Safety Brake."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.lidar import Lidar2D, LidarScan
from core.models import (
    ROBOT_A_MAX,
    ROBOT_ALPHA_MAX,
    ROBOT_OMEGA_MAX,
    ROBOT_RADIUS,
    ROBOT_TRAY_CAPACITY,
    ROBOT_V_MAX,
    SAFETY_BRAKE_DISTANCE,
    SIM_DT,
    CircleObstacle,
    DishOrder,
    Person,
    PlannerType,
    Point2D,
    RobotState,
    _require_finite,
    _require_non_empty_str,
    _require_non_negative_finite,
    _require_positive_finite,
)
from core.occupancy_grid import LocalOccupancyGrid


def normalize_angle(angle: float) -> float:
    """Wrap an angle in radians into the half-open interval [-pi, pi)."""
    _require_finite(angle, "angle")
    wrapped = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped >= math.pi:
        wrapped = -math.pi
    return wrapped


def body_to_world_velocity(
    vx_body: float,
    vy_body: float,
    theta: float,
) -> tuple[float, float]:
    """Rotate Body Frame linear velocity (vx_body, vy_body) into World Frame via R(theta).

    vx_w = vx_body * cos(theta) - vy_body * sin(theta)
    vy_w = vx_body * sin(theta) + vy_body * cos(theta)
    """
    _require_finite(vx_body, "vx_body")
    _require_finite(vy_body, "vy_body")
    _require_finite(theta, "theta")
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    vx_w = vx_body * cos_t - vy_body * sin_t
    vy_w = vx_body * sin_t + vy_body * cos_t
    return (vx_w, vy_w)


def world_to_body_velocity(
    vx_world: float,
    vy_world: float,
    theta: float,
) -> tuple[float, float]:
    """Rotate World Frame linear velocity (vx_world, vy_world) into Body Frame via R(theta)^T.

    vx_b =  vx_world * cos(theta) + vy_world * sin(theta)
    vy_b = -vx_world * sin(theta) + vy_world * cos(theta)
    """
    _require_finite(vx_world, "vx_world")
    _require_finite(vy_world, "vy_world")
    _require_finite(theta, "theta")
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    vx_b = vx_world * cos_t + vy_world * sin_t
    vy_b = -vx_world * sin_t + vy_world * cos_t
    return (vx_b, vy_b)


def clamp_body_velocity(
    vx: float,
    vy: float,
    omega: float,
    v_max: float = ROBOT_V_MAX,
    omega_max: float = ROBOT_OMEGA_MAX,
) -> tuple[float, float, float]:
    """Clamp translational speed to hypot(vx, vy) <= v_max and |omega| <= omega_max.

    Linear velocity (vx, vy) is scaled proportionally when its Euclidean norm exceeds v_max,
    preserving the direction of motion.
    """
    _require_finite(vx, "vx")
    _require_finite(vy, "vy")
    _require_finite(omega, "omega")
    _require_non_negative_finite(v_max, "v_max")
    _require_non_negative_finite(omega_max, "omega_max")

    vx_f = float(vx)
    vy_f = float(vy)
    speed = math.hypot(vx_f, vy_f)
    if speed > v_max:
        scale = v_max / speed if speed > 0.0 else 0.0
        vx_f *= scale
        vy_f *= scale

    omega_f = max(-omega_max, min(omega_max, float(omega)))
    return (vx_f, vy_f, omega_f)


def apply_acceleration_limits(
    cur_vx: float,
    cur_vy: float,
    cur_omega: float,
    target_vx: float,
    target_vy: float,
    target_omega: float,
    dt: float = SIM_DT,
    *,
    a_max: float = ROBOT_A_MAX,
    alpha_max: float = ROBOT_ALPHA_MAX,
    v_max: float = ROBOT_V_MAX,
    omega_max: float = ROBOT_OMEGA_MAX,
) -> tuple[float, float, float]:
    """Apply per-axis acceleration limits matching Dynamic Window V_d, then clamp velocity.

    v_x in [cur_vx - a_max * dt, cur_vx + a_max * dt]
    v_y in [cur_vy - a_max * dt, cur_vy + a_max * dt]
    omega in [cur_omega - alpha_max * dt, cur_omega + alpha_max * dt]
    """
    _require_finite(cur_vx, "cur_vx")
    _require_finite(cur_vy, "cur_vy")
    _require_finite(cur_omega, "cur_omega")
    _require_finite(target_vx, "target_vx")
    _require_finite(target_vy, "target_vy")
    _require_finite(target_omega, "target_omega")
    _require_non_negative_finite(dt, "dt")
    _require_non_negative_finite(a_max, "a_max")
    _require_non_negative_finite(alpha_max, "alpha_max")
    _require_non_negative_finite(v_max, "v_max")
    _require_non_negative_finite(omega_max, "omega_max")

    max_dv = a_max * dt
    max_domega = alpha_max * dt

    dvx = max(-max_dv, min(max_dv, target_vx - cur_vx))
    dvy = max(-max_dv, min(max_dv, target_vy - cur_vy))
    domega = max(-max_domega, min(max_domega, target_omega - cur_omega))

    return clamp_body_velocity(
        cur_vx + dvx,
        cur_vy + dvy,
        cur_omega + domega,
        v_max=v_max,
        omega_max=omega_max,
    )


@dataclass(frozen=True, slots=True)
class ManualKeyInput:
    """Keyboard state for direct 3-DOF Body Frame manual override (W/S/A/D/Q/E)."""

    w: bool = False
    s: bool = False
    a: bool = False
    d: bool = False
    q: bool = False
    e: bool = False

    def to_target_velocity(
        self,
        v_max: float = ROBOT_V_MAX,
        omega_max: float = ROBOT_OMEGA_MAX,
    ) -> tuple[float, float, float]:
        """Convert active keys to target Body Frame velocity (vx, vy, omega).

        Right-handed Body Frame: +X_R forward (W/S), +Y_R left (A/D), +omega CCW (Q/E).
        Diagonal translational input is normalized so hypot(vx, vy) == v_max.
        """
        _require_non_negative_finite(v_max, "v_max")
        _require_non_negative_finite(omega_max, "omega_max")

        dx = (1.0 if self.w else 0.0) - (1.0 if self.s else 0.0)
        dy = (1.0 if self.a else 0.0) - (1.0 if self.d else 0.0)
        domega = (1.0 if self.q else 0.0) - (1.0 if self.e else 0.0)

        norm = math.hypot(dx, dy)
        if norm > 0.0:
            vx = (dx / norm) * v_max
            vy = (dy / norm) * v_max
        else:
            vx = 0.0
            vy = 0.0

        omega = domega * omega_max
        return (vx, vy, omega)


@dataclass(frozen=True, slots=True)
class SafetyBrakeResult:
    """Outcome of the Hard Safety Brake velocity filter."""

    vx_body: float
    vy_body: float
    omega: float
    emergency_stop: bool
    projected: bool
    min_obstacle_distance: float


def project_velocity_away_from_points(
    vx_world: float,
    vy_world: float,
    robot_x: float,
    robot_y: float,
    obstacle_points: np.ndarray,
    safety_distance: float = SAFETY_BRAKE_DISTANCE,
    max_iters: int = 8,
) -> tuple[float, float, bool]:
    """Project World velocity onto half-spaces v . n_i <= 0 for obstacle points within d_safe.

    For each point p_i with 0 < ||p_i - o|| <= safety_distance, the unit inward normal
    n_i = (p_i - o) / ||p_i - o|| points from the robot center toward the obstacle.
    Iteratively removes any positive component along n_i (v <- v - (v . n_i) n_i).
    If opposing constraints remain violated (v . n_i > 1e-4) after max_iters, clamps v = (0, 0).
    """
    _require_finite(vx_world, "vx_world")
    _require_finite(vy_world, "vy_world")
    _require_finite(robot_x, "robot_x")
    _require_finite(robot_y, "robot_y")
    _require_non_negative_finite(safety_distance, "safety_distance")
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or max_iters < 1:
        raise ValueError(f"max_iters must be an integer >= 1, got {max_iters!r}")

    vx = float(vx_world)
    vy = float(vy_world)

    pts = np.asarray(obstacle_points, dtype=np.float64)
    if pts.size == 0:
        return (vx, vy, False)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"obstacle_points must have shape (N, 2), got {pts.shape}")

    dx = pts[:, 0] - robot_x
    dy = pts[:, 1] - robot_y
    dists = np.hypot(dx, dy)
    active = (dists > 0.0) & (dists <= safety_distance)
    if not np.any(active):
        return (vx, vy, False)

    nx = dx[active] / dists[active]
    ny = dy[active] / dists[active]

    projected = False
    for _ in range(max_iters):
        changed = False
        for nxi, nyi in zip(nx.tolist(), ny.tolist(), strict=True):
            dot = vx * nxi + vy * nyi
            if dot > 0.0:
                vx -= dot * nxi
                vy -= dot * nyi
                projected = True
                changed = True
        if not changed:
            break

    if np.any(vx * nx + vy * ny > 1e-4):
        return (0.0, 0.0, True)

    return (vx, vy, projected)


def apply_hard_safety_brake(
    robot_x: float,
    robot_y: float,
    robot_theta: float,
    vx_body: float,
    vy_body: float,
    omega: float,
    *,
    manual_mode: bool,
    lidar_scan: LidarScan | None = None,
    dynamic_obstacles: Sequence[CircleObstacle | Person | Any] = (),
    safety_distance: float = SAFETY_BRAKE_DISTANCE,
) -> SafetyBrakeResult:
    """Enforce the Hard Safety Brake at threshold d_safe = SAFETY_BRAKE_DISTANCE (0.33 m).

    - Auto mode (manual_mode=False):
      1. Emergency full stop (0, 0, 0) if any dynamic obstacle has d_surface <= safety_distance.
      2. Otherwise, project World velocity out of any LiDAR static hit points within safety_distance.
    - Manual mode (manual_mode=True):
      Project World velocity out of all LiDAR hit points AND closest dynamic obstacle surface points
      within safety_distance, allowing smooth sliding or backing away while preventing penetration.
    """
    _require_finite(robot_x, "robot_x")
    _require_finite(robot_y, "robot_y")
    _require_finite(robot_theta, "robot_theta")
    _require_finite(vx_body, "vx_body")
    _require_finite(vy_body, "vy_body")
    _require_finite(omega, "omega")
    _require_non_negative_finite(safety_distance, "safety_distance")

    min_dyn_dist = math.inf
    min_person_dist = math.inf
    min_robot_dist = math.inf
    dyn_surface_points: list[tuple[float, float]] = []

    for obs in dynamic_obstacles:
        if isinstance(obs, Person):
            if not obs.is_dynamic_obstacle:
                continue
            ox = float(obs.x)
            oy = float(obs.y)
            r_obs = float(obs.radius)
            center_dist = math.hypot(ox - robot_x, oy - robot_y)
            d_surface = center_dist - r_obs
            if d_surface < min_person_dist:
                min_person_dist = d_surface
        else:
            ox = float(obs.x)
            oy = float(obs.y)
            center_dist = math.hypot(ox - robot_x, oy - robot_y)
            if center_dist <= 1e-6:
                continue
            radius = getattr(obs, "radius", None)
            if radius is None:
                radius = obs.r
            r_obs = float(radius)
            d_surface = center_dist - r_obs
            if d_surface < min_robot_dist:
                min_robot_dist = d_surface

        if d_surface < min_dyn_dist:
            min_dyn_dist = d_surface

        if d_surface <= safety_distance and center_dist > 1e-6:
            ux = (ox - robot_x) / center_dist
            uy = (oy - robot_y) / center_dist
            # Keep point distance strictly positive along the inward normal even if overlapping.
            pt_dist = max(d_surface, 1e-3)
            dyn_surface_points.append((robot_x + ux * pt_dist, robot_y + uy * pt_dist))

    min_lidar_dist = math.inf
    active_lidar_pts = np.empty((0, 2), dtype=np.float64)
    if lidar_scan is not None and lidar_scan.hit_points.size > 0:
        lidar_pts = np.asarray(lidar_scan.hit_points, dtype=np.float64)
        lidar_dists = np.hypot(lidar_pts[:, 0] - robot_x, lidar_pts[:, 1] - robot_y)
        min_lidar_dist = float(np.min(lidar_dists))
        active_lidar_pts = lidar_pts[(lidar_dists > 0.0) & (lidar_dists <= safety_distance)]

    min_obstacle_distance = min(min_dyn_dist, min_lidar_dist)

    if dyn_surface_points:
        dyn_arr = np.asarray(dyn_surface_points, dtype=np.float64)
        combined_pts = (
            np.vstack((active_lidar_pts, dyn_arr)) if active_lidar_pts.shape[0] > 0 else dyn_arr
        )
    else:
        combined_pts = active_lidar_pts

    if not manual_mode:
        # Unconditional emergency stop when a dynamic Person enters d_safe (0.33 m).
        if min_person_dist <= safety_distance:
            return SafetyBrakeResult(
                vx_body=0.0,
                vy_body=0.0,
                omega=0.0,
                emergency_stop=True,
                projected=False,
                min_obstacle_distance=min_obstacle_distance,
            )
        if combined_pts.shape[0] == 0:
            return SafetyBrakeResult(
                vx_body=float(vx_body),
                vy_body=float(vy_body),
                omega=float(omega),
                emergency_stop=False,
                projected=False,
                min_obstacle_distance=min_obstacle_distance,
            )
        vx_w, vy_w = body_to_world_velocity(vx_body, vy_body, robot_theta)
        new_vx_w, new_vy_w, projected = project_velocity_away_from_points(
            vx_w,
            vy_w,
            robot_x,
            robot_y,
            combined_pts,
            safety_distance=safety_distance,
        )
        # If another robot is within body radius and cannot separate cleanly, full stop.
        if min_robot_dist <= ROBOT_RADIUS and math.hypot(new_vx_w, new_vy_w) <= 1e-6:
            return SafetyBrakeResult(
                vx_body=0.0,
                vy_body=0.0,
                omega=0.0,
                emergency_stop=True,
                projected=True,
                min_obstacle_distance=min_obstacle_distance,
            )
        if projected:
            new_vx_b, new_vy_b = world_to_body_velocity(new_vx_w, new_vy_w, robot_theta)
        else:
            new_vx_b, new_vy_b = float(vx_body), float(vy_body)
        return SafetyBrakeResult(
            vx_body=new_vx_b,
            vy_body=new_vy_b,
            omega=float(omega),
            emergency_stop=False,
            projected=projected,
            min_obstacle_distance=min_obstacle_distance,
        )

    # Manual mode: project out of combined static LiDAR hits and dynamic surface points.

    if combined_pts.shape[0] == 0:
        return SafetyBrakeResult(
            vx_body=float(vx_body),
            vy_body=float(vy_body),
            omega=float(omega),
            emergency_stop=False,
            projected=False,
            min_obstacle_distance=min_obstacle_distance,
        )

    vx_w, vy_w = body_to_world_velocity(vx_body, vy_body, robot_theta)
    new_vx_w, new_vy_w, projected = project_velocity_away_from_points(
        vx_w,
        vy_w,
        robot_x,
        robot_y,
        combined_pts,
        safety_distance=safety_distance,
    )
    if projected:
        new_vx_b, new_vy_b = world_to_body_velocity(new_vx_w, new_vy_w, robot_theta)
    else:
        new_vx_b, new_vy_b = float(vx_body), float(vy_body)
    return SafetyBrakeResult(
        vx_body=new_vx_b,
        vy_body=new_vy_b,
        omega=float(omega),
        emergency_stop=False,
        projected=projected,
        min_obstacle_distance=min_obstacle_distance,
    )


@dataclass(slots=True)
class OmniRobot:
    """3-DOF holonomic restaurant service robot with perception, kinematics, and safety brake."""

    id: str
    x: float
    y: float
    theta: float = 0.0
    radius: float = ROBOT_RADIUS
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    v_max: float = ROBOT_V_MAX
    a_max: float = ROBOT_A_MAX
    omega_max: float = ROBOT_OMEGA_MAX
    alpha_max: float = ROBOT_ALPHA_MAX
    safety_distance: float = SAFETY_BRAKE_DISTANCE
    state: RobotState = RobotState.IDLE_IN_PARKING
    prev_state: RobotState | None = None
    planner_type: PlannerType = PlannerType.ASTAR
    global_path: list[Point2D] = field(default_factory=list)
    last_plan_time_ms: float = 0.0
    last_visited_nodes: int = 0
    plan_count: int = 0
    total_distance: float = 0.0
    local_grid: LocalOccupancyGrid = field(default_factory=LocalOccupancyGrid)
    last_scan: LidarScan | None = None
    last_safety_brake: SafetyBrakeResult | None = None
    dwa_trajectories: list[Any] = field(default_factory=list)
    tray: list[DishOrder] = field(default_factory=list)
    target_table_id: int | None = None
    assigned_parking_slot: Point2D | None = None
    assigned_pickup_id: str | None = None
    service_timer: float = 0.0
    waypoint_blocked_timer: float = 0.0
    stuck_timer: float = 0.0
    stuck_anchor_x: float | None = None
    stuck_anchor_y: float | None = None
    stuck_replan_count: int = 0
    recovery_timer: float = 0.0
    detour_blocked_points: list[Point2D] = field(default_factory=list)
    last_shortcut_eval_time: float = -1e9
    shortcut_switch_count: int = 0
    last_shortcut_switch_time: float = -1e9
    shortcut_re_stuck_counted: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "OmniRobot.id")
        _require_finite(self.x, "OmniRobot.x")
        _require_finite(self.y, "OmniRobot.y")
        _require_finite(self.theta, "OmniRobot.theta")
        _require_positive_finite(self.radius, "OmniRobot.radius")
        _require_finite(self.vx, "OmniRobot.vx")
        _require_finite(self.vy, "OmniRobot.vy")
        _require_finite(self.omega, "OmniRobot.omega")
        _require_positive_finite(self.v_max, "OmniRobot.v_max")
        _require_positive_finite(self.a_max, "OmniRobot.a_max")
        _require_positive_finite(self.omega_max, "OmniRobot.omega_max")
        _require_positive_finite(self.alpha_max, "OmniRobot.alpha_max")
        _require_non_negative_finite(self.safety_distance, "OmniRobot.safety_distance")
        _require_non_negative_finite(self.last_plan_time_ms, "OmniRobot.last_plan_time_ms")
        _require_non_negative_finite(self.total_distance, "OmniRobot.total_distance")
        _require_non_negative_finite(self.service_timer, "OmniRobot.service_timer")
        _require_non_negative_finite(
            self.waypoint_blocked_timer,
            "OmniRobot.waypoint_blocked_timer",
        )
        _require_non_negative_finite(self.stuck_timer, "OmniRobot.stuck_timer")
        _require_non_negative_finite(self.recovery_timer, "OmniRobot.recovery_timer")

        self.x = float(self.x)
        self.y = float(self.y)
        self.theta = normalize_angle(self.theta)
        self.local_grid.center_x = self.x
        self.local_grid.center_y = self.y

    @property
    def position(self) -> Point2D:
        """Return the robot's current World Frame position."""
        return Point2D(self.x, self.y)

    @property
    def is_manual(self) -> bool:
        """Return True when the robot is in MANUAL_OVERRIDE mode."""
        return self.state == RobotState.MANUAL_OVERRIDE

    @property
    def tray_count(self) -> int:
        """Return the number of dishes currently carried on the tray."""
        return len(self.tray)

    @property
    def has_tray_space(self) -> bool:
        """Return True when the robot can accept at least one more dish on its tray."""
        return len(self.tray) < ROBOT_TRAY_CAPACITY

    def reset_stuck_state(self) -> None:
        """Clear stuck-detection anchor, timers, and replan counter."""
        self.stuck_timer = 0.0
        self.stuck_anchor_x = None
        self.stuck_anchor_y = None
        self.stuck_replan_count = 0
        self.recovery_timer = 0.0

    def clear_detour_state(self) -> None:
        """Clear cooperative detour tracking state when starting or finishing a task."""
        self.detour_blocked_points.clear()
        self.last_shortcut_eval_time = -1e9
        self.shortcut_switch_count = 0
        self.last_shortcut_switch_time = -1e9
        self.shortcut_re_stuck_counted = False

    def enter_manual_mode(self) -> None:
        """Enter MANUAL_OVERRIDE mode, preserving the previous FSM state."""
        if self.state != RobotState.MANUAL_OVERRIDE:
            self.prev_state = self.state
            self.state = RobotState.MANUAL_OVERRIDE

    def exit_manual_mode(self) -> RobotState:
        """Restore the previously saved FSM state (or IDLE_IN_PARKING) and clear prev_state."""
        if self.state == RobotState.MANUAL_OVERRIDE:
            self.state = (
                self.prev_state if self.prev_state is not None else RobotState.IDLE_IN_PARKING
            )
        self.prev_state = None
        return self.state

    def update_perception(
        self,
        lidar: Lidar2D,
        people: Sequence[Person] = (),
        other_robots: Sequence[Any] = (),
        *,
        add_noise: bool = True,
    ) -> LidarScan:
        """Perform a 360-degree LiDAR scan and update the robot's LocalOccupancyGrid."""
        scan = lidar.scan(
            self.x,
            self.y,
            self.theta,
            people=people,
            other_robots=other_robots,
            add_noise=add_noise,
        )
        self.last_scan = scan
        self.local_grid.update_from_scan(scan)
        return scan

    def step_kinematics(
        self,
        vx_body_cmd: float,
        vy_body_cmd: float,
        omega_cmd: float,
        dt: float = SIM_DT,
        *,
        apply_accel_limits: bool = True,
        lidar_scan: LidarScan | None = None,
        dynamic_obstacles: Sequence[Any] = (),
    ) -> SafetyBrakeResult:
        """Advance robot pose by dt under Body Frame velocity commands and Hard Safety Brake."""
        _require_non_negative_finite(dt, "dt")
        _require_finite(vx_body_cmd, "vx_body_cmd")
        _require_finite(vy_body_cmd, "vy_body_cmd")
        _require_finite(omega_cmd, "omega_cmd")

        if apply_accel_limits:
            vx_b, vy_b, omega = apply_acceleration_limits(
                self.vx,
                self.vy,
                self.omega,
                vx_body_cmd,
                vy_body_cmd,
                omega_cmd,
                dt,
                a_max=self.a_max,
                alpha_max=self.alpha_max,
                v_max=self.v_max,
                omega_max=self.omega_max,
            )
        else:
            vx_b, vy_b, omega = clamp_body_velocity(
                vx_body_cmd,
                vy_body_cmd,
                omega_cmd,
                v_max=self.v_max,
                omega_max=self.omega_max,
            )

        scan = lidar_scan if lidar_scan is not None else self.last_scan
        brake = apply_hard_safety_brake(
            self.x,
            self.y,
            self.theta,
            vx_b,
            vy_b,
            omega,
            manual_mode=self.is_manual,
            lidar_scan=scan,
            dynamic_obstacles=dynamic_obstacles,
            safety_distance=self.safety_distance,
        )

        vx_w, vy_w = body_to_world_velocity(brake.vx_body, brake.vy_body, self.theta)
        dx = vx_w * dt
        dy = vy_w * dt
        self.x += dx
        self.y += dy
        self.theta = normalize_angle(self.theta + brake.omega * dt)

        self.vx = brake.vx_body
        self.vy = brake.vy_body
        self.omega = brake.omega
        self.total_distance += math.hypot(dx, dy)
        self.last_safety_brake = brake
        return brake

    def step_manual(
        self,
        keys: ManualKeyInput,
        dt: float = SIM_DT,
        *,
        lidar_scan: LidarScan | None = None,
        dynamic_obstacles: Sequence[Any] = (),
    ) -> SafetyBrakeResult:
        """Step the robot using ManualKeyInput target velocities and Hard Safety Brake."""
        target_vx, target_vy, target_omega = keys.to_target_velocity(
            v_max=self.v_max,
            omega_max=self.omega_max,
        )
        return self.step_kinematics(
            target_vx,
            target_vy,
            target_omega,
            dt,
            apply_accel_limits=True,
            lidar_scan=lidar_scan,
            dynamic_obstacles=dynamic_obstacles,
        )
