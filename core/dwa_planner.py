"""3-DOF Holonomic Dynamic Window Approach (Omni-DWA) local trajectory planner."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.lidar import LidarScan
from core.models import (
    DWA_CLEARANCE_MIN,
    DWA_HEADON_DETECT_RANGE,
    DWA_PREDICT_STEPS,
    DWA_PREDICT_TIME,
    ROBOT_A_MAX,
    ROBOT_ALPHA_MAX,
    ROBOT_OMEGA_MAX,
    ROBOT_RADIUS,
    ROBOT_V_MAX,
    SIM_DT,
    Person,
    Point2D,
    RobotState,
    _require_finite,
    _require_non_negative_finite,
    _require_positive_finite,
)
from core.omni_robot import OmniRobot, clamp_body_velocity, normalize_angle


def _require_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1, got {value!r}")


@dataclass(frozen=True, slots=True)
class DWAConfig:
    """Configuration parameters and scoring weights for OmniDWAPlanner."""

    dt: float = SIM_DT
    predict_time: float = DWA_PREDICT_TIME
    predict_steps: int = DWA_PREDICT_STEPS
    v_max: float = ROBOT_V_MAX
    a_max: float = ROBOT_A_MAX
    omega_max: float = ROBOT_OMEGA_MAX
    alpha_max: float = ROBOT_ALPHA_MAX
    min_clearance: float = DWA_CLEARANCE_MIN
    max_clearance_cap: float = 1.5
    lookahead_distance: float = 0.9
    goal_slowdown_radius: float = 0.8
    goal_tolerance: float = 0.12
    headon_detect_range: float = DWA_HEADON_DETECT_RANGE
    vx_samples: int = 5
    vy_samples: int = 5
    omega_samples: int = 3
    alpha_heading: float = 0.45
    beta_clearance: float = 0.30
    gamma_velocity: float = 0.15
    delta_right_hand: float = 0.10
    heading_yaw_weight: float = 0.12

    def __post_init__(self) -> None:
        _require_positive_finite(self.dt, "DWAConfig.dt")
        _require_positive_finite(self.predict_time, "DWAConfig.predict_time")
        _require_positive_int(self.predict_steps, "DWAConfig.predict_steps")
        _require_positive_finite(self.v_max, "DWAConfig.v_max")
        _require_positive_finite(self.a_max, "DWAConfig.a_max")
        _require_positive_finite(self.omega_max, "DWAConfig.omega_max")
        _require_positive_finite(self.alpha_max, "DWAConfig.alpha_max")
        _require_non_negative_finite(self.min_clearance, "DWAConfig.min_clearance")
        _require_positive_finite(self.max_clearance_cap, "DWAConfig.max_clearance_cap")
        if self.max_clearance_cap <= self.min_clearance:
            raise ValueError(
                "DWAConfig.max_clearance_cap must be greater than min_clearance, "
                f"got max_clearance_cap={self.max_clearance_cap}, min_clearance={self.min_clearance}"
            )
        _require_positive_finite(self.lookahead_distance, "DWAConfig.lookahead_distance")
        _require_positive_finite(self.goal_slowdown_radius, "DWAConfig.goal_slowdown_radius")
        _require_non_negative_finite(self.goal_tolerance, "DWAConfig.goal_tolerance")
        _require_positive_finite(self.headon_detect_range, "DWAConfig.headon_detect_range")
        _require_positive_int(self.vx_samples, "DWAConfig.vx_samples")
        _require_positive_int(self.vy_samples, "DWAConfig.vy_samples")
        _require_positive_int(self.omega_samples, "DWAConfig.omega_samples")
        _require_non_negative_finite(self.alpha_heading, "DWAConfig.alpha_heading")
        _require_non_negative_finite(self.beta_clearance, "DWAConfig.beta_clearance")
        _require_non_negative_finite(self.gamma_velocity, "DWAConfig.gamma_velocity")
        _require_non_negative_finite(self.delta_right_hand, "DWAConfig.delta_right_hand")
        _require_non_negative_finite(self.heading_yaw_weight, "DWAConfig.heading_yaw_weight")
        if self.heading_yaw_weight > 1.0:
            raise ValueError(
                f"DWAConfig.heading_yaw_weight must be <= 1.0, got {self.heading_yaw_weight!r}"
            )


@dataclass(frozen=True, slots=True)
class DWATrajectory:
    """Single evaluated DWA candidate velocity and its predicted world-frame rollout."""

    vx_body: float
    vy_body: float
    omega: float
    points: np.ndarray
    score: float
    admissible: bool


@dataclass(frozen=True, slots=True)
class DWAResult:
    """Output of a single Omni-DWA planning cycle."""

    vx_body: float
    vy_body: float
    omega: float
    best_trajectory: DWATrajectory | None
    trajectories: list[DWATrajectory]
    lookahead: Point2D | None
    headon_detected: bool
    yielding: bool
    has_admissible: bool


def robot_id_sort_key(robot_id: str) -> tuple[int, str]:
    """Return a natural numeric sort key for robot IDs so R2 sorts before R10."""
    digits = "".join(ch for ch in robot_id if ch.isdigit())
    if digits:
        return (int(digits), robot_id)
    return (0, robot_id)


def get_robot_priority(state: RobotState) -> int:
    """Return dynamic right-of-way priority for a robot FSM state.

    DELIVERING_FOOD (3) > MOVING_TO_TABLE_ORDER (2) > all other states (1).
    """
    if state == RobotState.DELIVERING_FOOD:
        return 3
    if state == RobotState.MOVING_TO_TABLE_ORDER:
        return 2
    return 1


def select_lookahead_waypoint(
    x: float,
    y: float,
    path: Sequence[Point2D],
    lookahead_distance: float = 0.9,
) -> Point2D | None:
    """Select the first waypoint ahead of the nearest path point at >= lookahead_distance."""
    _require_finite(x, "x")
    _require_finite(y, "y")
    _require_non_negative_finite(lookahead_distance, "lookahead_distance")

    if not path:
        return None

    closest_idx = 0
    best_dist = math.inf
    arc_len = 0.0
    best_arc_len = 0.0
    for idx, pt in enumerate(path):
        if idx > 0:
            prev = path[idx - 1]
            arc_len += math.hypot(pt.x - prev.x, pt.y - prev.y)
            if best_dist <= 0.6 and (arc_len - best_arc_len) > 2.5:
                break
        d = math.hypot(pt.x - x, pt.y - y)
        if d < best_dist:
            best_dist = d
            best_arc_len = arc_len
            closest_idx = idx

    for idx in range(closest_idx, len(path)):
        pt = path[idx]
        if math.hypot(pt.x - x, pt.y - y) >= lookahead_distance:
            return pt

    return path[-1]


class OmniDWAPlanner:
    """Vectorized 3-DOF Omni-DWA local planner with Right-Hand Rule and Dynamic Priority."""

    def __init__(self, config: DWAConfig | None = None) -> None:
        self.config: DWAConfig = config if config is not None else DWAConfig()
        cfg = self.config
        self._unit_vx: np.ndarray = np.linspace(0.0, 1.0, cfg.vx_samples, dtype=np.float64)
        self._unit_vy: np.ndarray = np.linspace(0.0, 1.0, cfg.vy_samples, dtype=np.float64)
        self._unit_omega: np.ndarray = np.linspace(0.0, 1.0, cfg.omega_samples, dtype=np.float64)

    def compute_velocity(
        self,
        robot: OmniRobot,
        global_path: Sequence[Point2D],
        lidar_scan: LidarScan | None = None,
        *,
        people: Sequence[Person] = (),
        other_robots: Sequence[OmniRobot | Any] = (),
        store_trajectories: bool = True,
        min_clearance: float | None = None,
    ) -> DWAResult:
        """Compute optimal Body Frame velocity (vx, vy, omega) inside Dynamic Window V_d."""
        cfg = self.config
        if not global_path:
            if store_trajectories:
                robot.dwa_trajectories = []
            return DWAResult(
                vx_body=0.0,
                vy_body=0.0,
                omega=0.0,
                best_trajectory=None,
                trajectories=[],
                lookahead=None,
                headon_detected=False,
                yielding=False,
                has_admissible=False,
            )

        goal = global_path[-1]
        dist_to_goal = math.hypot(goal.x - robot.x, goal.y - robot.y)

        vx_min, vx_max, vy_min, vy_max, omega_min, omega_max = self._dynamic_window_bounds(robot)

        if dist_to_goal <= cfg.goal_tolerance:
            stop_vx, stop_vy, stop_omega = self._decelerate_to_zero(
                vx_min, vx_max, vy_min, vy_max, omega_min, omega_max
            )
            pts, _ = self._rollout_trajectories(
                robot.x,
                robot.y,
                robot.theta,
                np.array([stop_vx], dtype=np.float64),
                np.array([stop_vy], dtype=np.float64),
                np.array([stop_omega], dtype=np.float64),
            )
            stop_traj = DWATrajectory(
                vx_body=stop_vx,
                vy_body=stop_vy,
                omega=stop_omega,
                points=pts[0],
                score=1.0,
                admissible=True,
            )
            trajs = [stop_traj]
            if store_trajectories:
                robot.dwa_trajectories = trajs
            return DWAResult(
                vx_body=stop_vx,
                vy_body=stop_vy,
                omega=stop_omega,
                best_trajectory=stop_traj,
                trajectories=trajs,
                lookahead=goal,
                headon_detected=False,
                yielding=False,
                has_admissible=True,
            )

        lookahead = select_lookahead_waypoint(
            robot.x,
            robot.y,
            global_path,
            cfg.lookahead_distance,
        )
        assert lookahead is not None

        lh_dx = lookahead.x - robot.x
        lh_dy = lookahead.y - robot.y
        dist_to_lookahead = math.hypot(lh_dx, lh_dy)
        if dist_to_lookahead > 1e-6:
            desired_yaw = math.atan2(lh_dy, lh_dx)
            yaw_err = normalize_angle(desired_yaw - robot.theta)
        else:
            desired_yaw = robot.theta
            yaw_err = 0.0
        omega_des = max(omega_min, min(omega_max, 2.0 * yaw_err))

        vx_cand, vy_cand, omega_cand = self._sample_candidates(
            vx_min,
            vx_max,
            vy_min,
            vy_max,
            omega_min,
            omega_max,
            omega_des,
        )

        traj_pts, theta_end = self._rollout_trajectories(
            robot.x,
            robot.y,
            robot.theta,
            vx_cand,
            vy_cand,
            omega_cand,
        )

        eval_pts = traj_pts[:, 1:, :]
        cap = cfg.max_clearance_cap
        min_x = float(eval_pts[..., 0].min()) - cap
        max_x = float(eval_pts[..., 0].max()) + cap
        min_y = float(eval_pts[..., 1].min()) - cap
        max_y = float(eval_pts[..., 1].max()) + cap

        obs_pts_all = self._extract_lidar_points(lidar_scan)
        if obs_pts_all.shape[0] > 0:
            obs_mask = (
                (obs_pts_all[:, 0] >= min_x)
                & (obs_pts_all[:, 0] <= max_x)
                & (obs_pts_all[:, 1] >= min_y)
                & (obs_pts_all[:, 1] <= max_y)
            )
            obs_pts = obs_pts_all[obs_mask]
        else:
            obs_pts = obs_pts_all

        dyn_circles_all = self._collect_dynamic_circles(robot, people, other_robots)
        if dyn_circles_all.shape[0] > 0:
            dyn_r = dyn_circles_all[:, 2]
            dyn_mask = (
                (dyn_circles_all[:, 0] >= min_x - dyn_r)
                & (dyn_circles_all[:, 0] <= max_x + dyn_r)
                & (dyn_circles_all[:, 1] >= min_y - dyn_r)
                & (dyn_circles_all[:, 1] <= max_y + dyn_r)
            )
            dyn_circles = dyn_circles_all[dyn_mask]
        else:
            dyn_circles = dyn_circles_all

        eff_min_clearance = (
            cfg.min_clearance
            if min_clearance is None
            else max(0.0, min(float(min_clearance), cfg.max_clearance_cap - 1e-3))
        )
        min_dist = self._compute_trajectory_clearance(eval_pts, obs_pts, dyn_circles)
        admissible = min_dist >= eff_min_clearance

        headon_detected, yielding, equal_priority = self._detect_headon(
            robot,
            lookahead,
            other_robots,
        )

        heading_score = self._score_heading(
            traj_pts[:, -1, :],
            theta_end,
            lookahead,
            desired_yaw,
            dist_to_goal,
            dist_to_lookahead,
        )
        clearance_score = np.clip(
            (min_dist - eff_min_clearance) / (cfg.max_clearance_cap - eff_min_clearance),
            0.0,
            1.0,
        )
        velocity_score = self._score_velocity(vx_cand, vy_cand, dist_to_goal)
        right_hand_score = self._score_right_hand(
            vx_cand,
            vy_cand,
            robot.theta,
            lh_dx,
            lh_dy,
            headon_detected,
        )

        w_alpha, w_beta, w_gamma, w_delta = self._select_weights(
            headon_detected=headon_detected,
            yielding=yielding,
            equal_priority=equal_priority,
        )

        total_score = (
            w_alpha * heading_score
            + w_beta * clearance_score
            + w_gamma * velocity_score
            + w_delta * right_hand_score
        )

        if store_trajectories:
            trajectories = [
                DWATrajectory(
                    vx_body=float(vx_cand[i]),
                    vy_body=float(vy_cand[i]),
                    omega=float(omega_cand[i]),
                    points=traj_pts[i],
                    score=float(total_score[i]),
                    admissible=bool(admissible[i]),
                )
                for i in range(vx_cand.shape[0])
            ]
        else:
            trajectories = []

        admissible_indices = np.flatnonzero(admissible)
        if admissible_indices.size > 0:
            best_idx = int(admissible_indices[int(np.argmax(total_score[admissible_indices]))])
            best_traj = (
                trajectories[best_idx]
                if store_trajectories
                else DWATrajectory(
                    vx_body=float(vx_cand[best_idx]),
                    vy_body=float(vy_cand[best_idx]),
                    omega=float(omega_cand[best_idx]),
                    points=traj_pts[best_idx],
                    score=float(total_score[best_idx]),
                    admissible=True,
                )
            )
            if store_trajectories:
                robot.dwa_trajectories = trajectories
            return DWAResult(
                vx_body=best_traj.vx_body,
                vy_body=best_traj.vy_body,
                omega=best_traj.omega,
                best_trajectory=best_traj,
                trajectories=trajectories,
                lookahead=lookahead,
                headon_detected=headon_detected,
                yielding=yielding,
                has_admissible=True,
            )

        # Fallback: no admissible trajectory — escape obstacle if clearance improves, else stop.
        stay_dist = self._compute_point_clearance(robot.x, robot.y, obs_pts_all, dyn_circles_all)
        escape_idx = int(np.argmax(min_dist))
        if float(min_dist[escape_idx]) > stay_dist + 1e-4:
            best_traj = (
                trajectories[escape_idx]
                if store_trajectories
                else DWATrajectory(
                    vx_body=float(vx_cand[escape_idx]),
                    vy_body=float(vy_cand[escape_idx]),
                    omega=float(omega_cand[escape_idx]),
                    points=traj_pts[escape_idx],
                    score=float(total_score[escape_idx]),
                    admissible=bool(admissible[escape_idx]),
                )
            )
            vx_out = best_traj.vx_body
            vy_out = best_traj.vy_body
            omega_out = best_traj.omega
        else:
            vx_out, vy_out, omega_out = self._decelerate_to_zero(
                vx_min, vx_max, vy_min, vy_max, omega_min, omega_max
            )
            fb_pts, _ = self._rollout_trajectories(
                robot.x,
                robot.y,
                robot.theta,
                np.array([vx_out], dtype=np.float64),
                np.array([vy_out], dtype=np.float64),
                np.array([omega_out], dtype=np.float64),
            )
            best_traj = DWATrajectory(
                vx_body=vx_out,
                vy_body=vy_out,
                omega=omega_out,
                points=fb_pts[0],
                score=0.0,
                admissible=False,
            )

        if store_trajectories:
            robot.dwa_trajectories = trajectories
        return DWAResult(
            vx_body=vx_out,
            vy_body=vy_out,
            omega=omega_out,
            best_trajectory=best_traj,
            trajectories=trajectories,
            lookahead=lookahead,
            headon_detected=headon_detected,
            yielding=yielding,
            has_admissible=False,
        )

    def _dynamic_window_bounds(
        self,
        robot: OmniRobot,
    ) -> tuple[float, float, float, float, float, float]:
        cfg = self.config
        dv = cfg.a_max * cfg.dt
        domega = cfg.alpha_max * cfg.dt
        vx_min = max(-cfg.v_max, robot.vx - dv)
        vx_max = min(cfg.v_max, robot.vx + dv)
        vy_min = max(-cfg.v_max, robot.vy - dv)
        vy_max = min(cfg.v_max, robot.vy + dv)
        omega_min = max(-cfg.omega_max, robot.omega - domega)
        omega_max = min(cfg.omega_max, robot.omega + domega)
        if vx_min > vx_max:
            vx_min = vx_max = max(-cfg.v_max, min(cfg.v_max, robot.vx))
        if vy_min > vy_max:
            vy_min = vy_max = max(-cfg.v_max, min(cfg.v_max, robot.vy))
        if omega_min > omega_max:
            omega_min = omega_max = max(-cfg.omega_max, min(cfg.omega_max, robot.omega))
        return (vx_min, vx_max, vy_min, vy_max, omega_min, omega_max)

    def _decelerate_to_zero(
        self,
        vx_min: float,
        vx_max: float,
        vy_min: float,
        vy_max: float,
        omega_min: float,
        omega_max: float,
    ) -> tuple[float, float, float]:
        vx = max(vx_min, min(vx_max, 0.0))
        vy = max(vy_min, min(vy_max, 0.0))
        omega = max(omega_min, min(omega_max, 0.0))
        return clamp_body_velocity(
            vx,
            vy,
            omega,
            v_max=self.config.v_max,
            omega_max=self.config.omega_max,
        )

    def _sample_candidates(
        self,
        vx_min: float,
        vx_max: float,
        vy_min: float,
        vy_max: float,
        omega_min: float,
        omega_max: float,
        omega_des: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        vx_grid = (
            np.array([vx_min], dtype=np.float64)
            if cfg.vx_samples == 1
            else vx_min + (vx_max - vx_min) * self._unit_vx
        )
        vy_grid = (
            np.array([vy_min], dtype=np.float64)
            if cfg.vy_samples == 1
            else vy_min + (vy_max - vy_min) * self._unit_vy
        )
        omega_base = (
            np.array([omega_min], dtype=np.float64)
            if cfg.omega_samples == 1
            else omega_min + (omega_max - omega_min) * self._unit_omega
        )

        if np.all(np.abs(omega_base - omega_des) > 1e-6):
            omega_grid = np.append(omega_base, omega_des)
        else:
            omega_grid = omega_base

        vx_mesh, vy_mesh, omega_mesh = np.meshgrid(vx_grid, vy_grid, omega_grid, indexing="ij")
        vx_flat = vx_mesh.ravel()
        vy_flat = vy_mesh.ravel()
        omega_flat = omega_mesh.ravel()

        speed_mask = np.hypot(vx_flat, vy_flat) <= (cfg.v_max + 1e-9)
        vx_cand = vx_flat[speed_mask]
        vy_cand = vy_flat[speed_mask]
        omega_cand = omega_flat[speed_mask]

        zero_in_window = (
            vx_min - 1e-9 <= 0.0 <= vx_max + 1e-9
            and vy_min - 1e-9 <= 0.0 <= vy_max + 1e-9
            and omega_min - 1e-9 <= 0.0 <= omega_max + 1e-9
        )
        if zero_in_window:
            has_zero = (
                vx_cand.size > 0
                and bool(
                    np.any(
                        (np.abs(vx_cand) <= 1e-9)
                        & (np.abs(vy_cand) <= 1e-9)
                        & (np.abs(omega_cand) <= 1e-9)
                    )
                )
            )
            if not has_zero:
                vx_cand = np.append(vx_cand, 0.0)
                vy_cand = np.append(vy_cand, 0.0)
                omega_cand = np.append(omega_cand, 0.0)

        if vx_cand.size == 0:
            fb_vx, fb_vy, fb_omega = self._decelerate_to_zero(
                vx_min, vx_max, vy_min, vy_max, omega_min, omega_max
            )
            vx_cand = np.array([fb_vx], dtype=np.float64)
            vy_cand = np.array([fb_vy], dtype=np.float64)
            omega_cand = np.array([fb_omega], dtype=np.float64)

        return (vx_cand, vy_cand, omega_cand)

    def _rollout_trajectories(
        self,
        x0: float,
        y0: float,
        theta0: float,
        vx_cand: np.ndarray,
        vy_cand: np.ndarray,
        omega_cand: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        num = vx_cand.shape[0]
        steps = cfg.predict_steps
        step_dt = cfg.predict_time / steps

        trajs = np.empty((num, steps + 1, 2), dtype=np.float64)
        trajs[:, 0, 0] = x0
        trajs[:, 0, 1] = y0

        x = np.full(num, x0, dtype=np.float64)
        y = np.full(num, y0, dtype=np.float64)
        theta = np.full(num, theta0, dtype=np.float64)

        for step in range(1, steps + 1):
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            vx_w = vx_cand * cos_t - vy_cand * sin_t
            vy_w = vx_cand * sin_t + vy_cand * cos_t
            x = x + vx_w * step_dt
            y = y + vy_w * step_dt
            theta = theta + omega_cand * step_dt
            trajs[:, step, 0] = x
            trajs[:, step, 1] = y

        theta_end = (theta + math.pi) % (2.0 * math.pi) - math.pi
        return (trajs, theta_end)

    @staticmethod
    def _extract_lidar_points(lidar_scan: LidarScan | None) -> np.ndarray:
        if lidar_scan is None or lidar_scan.hit_points.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts = np.asarray(lidar_scan.hit_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"lidar_scan.hit_points must have shape (N, 2), got {pts.shape}")
        return pts

    @staticmethod
    def _collect_dynamic_circles(
        robot: OmniRobot,
        people: Sequence[Person],
        other_robots: Sequence[OmniRobot | Any],
    ) -> np.ndarray:
        circles: list[tuple[float, float, float]] = []

        for person in people:
            if person.is_dynamic_obstacle:
                circles.append((float(person.x), float(person.y), float(person.radius)))

        for other in other_robots:
            other_id = getattr(other, "id", None)
            if other_id is not None and other_id == robot.id:
                continue
            ox = float(other.x)
            oy = float(other.y)
            if math.hypot(ox - robot.x, oy - robot.y) <= 1e-6:
                continue
            radius = getattr(other, "radius", None)
            if radius is None:
                radius = getattr(other, "r", ROBOT_RADIUS)
            circles.append((ox, oy, float(radius)))

        if not circles:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray(circles, dtype=np.float64)

    def _compute_trajectory_clearance(
        self,
        eval_pts: np.ndarray,
        obs_pts: np.ndarray,
        dyn_circles: np.ndarray,
    ) -> np.ndarray:
        num = eval_pts.shape[0]
        min_dist = np.full(num, self.config.max_clearance_cap, dtype=np.float64)

        has_obs = obs_pts.shape[0] > 0
        has_dyn = dyn_circles.shape[0] > 0
        if not has_obs and not has_dyn:
            return min_dist

        ex = eval_pts[:, :, 0]
        ey = eval_pts[:, :, 1]

        if has_obs:
            ox = obs_pts[:, 0]
            oy = obs_pts[:, 1]
            dx = ex[:, :, None] - ox[None, None, :]
            dy = ey[:, :, None] - oy[None, None, :]
            sq = dx * dx + dy * dy
            pt_min_dist = np.sqrt(np.min(sq, axis=(1, 2)))
            min_dist = np.minimum(min_dist, pt_min_dist)

        if has_dyn:
            cx = dyn_circles[:, 0]
            cy = dyn_circles[:, 1]
            r = dyn_circles[:, 2]
            dx = ex[:, :, None] - cx[None, None, :]
            dy = ey[:, :, None] - cy[None, None, :]
            c_dists = np.sqrt(dx * dx + dy * dy) - r[None, None, :]
            min_dist = np.minimum(min_dist, np.min(c_dists, axis=(1, 2)))

        return min_dist

    def _compute_point_clearance(
        self,
        px: float,
        py: float,
        obs_pts: np.ndarray,
        dyn_circles: np.ndarray,
    ) -> float:
        min_d = self.config.max_clearance_cap
        if obs_pts.shape[0] > 0:
            d_pts = float(np.min(np.hypot(obs_pts[:, 0] - px, obs_pts[:, 1] - py)))
            min_d = min(min_d, d_pts)
        if dyn_circles.shape[0] > 0:
            d_circ = float(
                np.min(np.hypot(dyn_circles[:, 0] - px, dyn_circles[:, 1] - py) - dyn_circles[:, 2])
            )
            min_d = min(min_d, d_circ)
        return min_d

    def _detect_headon(
        self,
        robot: OmniRobot,
        lookahead: Point2D,
        other_robots: Sequence[OmniRobot | Any],
    ) -> tuple[bool, bool, bool]:
        cfg = self.config
        my_priority = get_robot_priority(robot.state)
        lh_dx = lookahead.x - robot.x
        lh_dy = lookahead.y - robot.y
        lh_len = math.hypot(lh_dx, lh_dy)
        fwd_x = math.cos(robot.theta)
        fwd_y = math.sin(robot.theta)
        travel_ux = lh_dx / lh_len if lh_len > 1e-6 else fwd_x
        travel_uy = lh_dy / lh_len if lh_len > 1e-6 else fwd_y

        my_vx_w = robot.vx * fwd_x - robot.vy * fwd_y
        my_vy_w = robot.vx * fwd_y + robot.vy * fwd_x
        my_key = robot_id_sort_key(robot.id)

        headon_detected = False
        yielding = False
        max_other_priority = 0

        for other in other_robots:
            other_id = getattr(other, "id", None)
            if other_id is not None and other_id == robot.id:
                continue
            ox = float(other.x)
            oy = float(other.y)
            dx = ox - robot.x
            dy = oy - robot.y
            dist = math.hypot(dx, dy)
            if dist <= 1e-6 or dist > cfg.headon_detect_range:
                continue

            in_front_lh = (dx * lh_dx + dy * lh_dy) > 0.0
            in_front_heading = (dx * fwd_x + dy * fwd_y) > 0.0
            if not (in_front_lh or in_front_heading):
                continue

            # Ignore a robot moving steadily in the same direction ahead of us (not closing).
            ovx_b = float(getattr(other, "vx", 0.0))
            ovy_b = float(getattr(other, "vy", 0.0))
            otheta = float(getattr(other, "theta", 0.0))
            ocos = math.cos(otheta)
            osin = math.sin(otheta)
            ovx_w = ovx_b * ocos - ovy_b * osin
            ovy_w = ovx_b * osin + ovy_b * ocos
            o_speed = math.hypot(ovx_w, ovy_w)
            rel_vx = my_vx_w - ovx_w
            rel_vy = my_vy_w - ovy_w
            closing_speed = (rel_vx * dx + rel_vy * dy) / dist
            if (
                o_speed > 0.05
                and (ovx_w * travel_ux + ovy_w * travel_uy) > 0.5 * o_speed
                and closing_speed <= 0.15
            ):
                continue

            headon_detected = True
            raw_state = getattr(other, "state", RobotState.IDLE_IN_PARKING)
            other_prio = get_robot_priority(raw_state) if isinstance(raw_state, RobotState) else 1
            if other_prio > max_other_priority:
                max_other_priority = other_prio
            if other_prio > my_priority or (
                other_prio == my_priority
                and isinstance(other_id, str)
                and my_key > robot_id_sort_key(other_id)
            ):
                yielding = True

        if not headon_detected:
            return (False, False, False)

        equal_priority = my_priority == max_other_priority
        return (True, yielding, equal_priority)

    def _score_heading(
        self,
        end_pts: np.ndarray,
        theta_end: np.ndarray,
        lookahead: Point2D,
        desired_yaw: float,
        dist_to_goal: float,
        dist_to_lookahead: float,
    ) -> np.ndarray:
        dist_end = np.hypot(end_pts[:, 0] - lookahead.x, end_pts[:, 1] - lookahead.y)
        d_min = float(np.min(dist_end))
        d_max = float(np.max(dist_end))
        if d_max - d_min > 1e-9:
            pos_score = (d_max - dist_end) / (d_max - d_min)
        else:
            pos_score = np.ones(end_pts.shape[0], dtype=np.float64)

        w_yaw = self.config.heading_yaw_weight
        if dist_to_goal > 0.25 and dist_to_lookahead > 1e-6 and w_yaw > 0.0:
            yaw_err_end = (desired_yaw - theta_end + math.pi) % (2.0 * math.pi) - math.pi
            yaw_score = 1.0 - np.abs(yaw_err_end) / math.pi
            return (1.0 - w_yaw) * pos_score + w_yaw * yaw_score

        return pos_score

    def _score_velocity(
        self,
        vx_cand: np.ndarray,
        vy_cand: np.ndarray,
        dist_to_goal: float,
    ) -> np.ndarray:
        cfg = self.config
        speed = np.hypot(vx_cand, vy_cand)
        if dist_to_goal >= cfg.goal_slowdown_radius:
            return np.clip(speed / cfg.v_max, 0.0, 1.0)
        desired_speed = cfg.v_max * (dist_to_goal / cfg.goal_slowdown_radius)
        return np.clip(1.0 - np.abs(speed - desired_speed) / cfg.v_max, 0.0, 1.0)

    def _score_right_hand(
        self,
        vx_cand: np.ndarray,
        vy_cand: np.ndarray,
        theta: float,
        lh_dx: float,
        lh_dy: float,
        headon_detected: bool,
    ) -> np.ndarray:
        if not headon_detected:
            return np.zeros(vy_cand.shape[0], dtype=np.float64)

        lh_len = math.hypot(lh_dx, lh_dy)
        if lh_len > 1e-6:
            ux = lh_dx / lh_len
            uy = lh_dy / lh_len
        else:
            ux = math.cos(theta)
            uy = math.sin(theta)

        # World-frame right vector of the travel direction (ux, uy) is (uy, -ux).
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        vx_w = vx_cand * cos_t - vy_cand * sin_t
        vy_w = vx_cand * sin_t + vy_cand * cos_t
        v_right = vx_w * uy - vy_w * ux

        r_lo = float(np.min(v_right))
        r_hi = float(np.max(v_right))
        if r_hi - r_lo > 1e-9:
            rel_right = (v_right - r_lo) / (r_hi - r_lo)
        else:
            rel_right = np.where(v_right > 1e-9, 1.0, 0.0)

        abs_right = np.clip(v_right / self.config.v_max, 0.0, 1.0)
        is_rightward = np.where(v_right > 1e-9, 0.5, 0.0)
        return np.clip(0.7 * rel_right + 0.3 * np.maximum(abs_right, is_rightward), 0.0, 1.0)

    def _select_weights(
        self,
        *,
        headon_detected: bool,
        yielding: bool,
        equal_priority: bool,
    ) -> tuple[float, float, float, float]:
        cfg = self.config
        if headon_detected and yielding:
            return (
                cfg.alpha_heading * 0.75,
                cfg.beta_clearance * 1.8,
                cfg.gamma_velocity * 0.5,
                cfg.delta_right_hand * 4.0,
            )
        if headon_detected and equal_priority:
            return (
                cfg.alpha_heading * 0.85,
                cfg.beta_clearance * 1.3,
                cfg.gamma_velocity,
                cfg.delta_right_hand * 3.5,
            )
        if headon_detected:
            return (
                cfg.alpha_heading,
                cfg.beta_clearance,
                cfg.gamma_velocity,
                cfg.delta_right_hand,
            )
        return (cfg.alpha_heading, cfg.beta_clearance, cfg.gamma_velocity, 0.0)
