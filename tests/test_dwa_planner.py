"""Unit and integration tests for core.dwa_planner (Omni-DWA)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from core.dwa_planner import (
    DWAConfig,
    DWAResult,
    DWATrajectory,
    OmniDWAPlanner,
    get_robot_priority,
    select_lookahead_waypoint,
)
from core.global_planners import plan_astar
from core.lidar import Lidar2D, LidarScan
from core.map_io import compute_parking_slots, load_map
from core.models import (
    DWA_CLEARANCE_MIN,
    PERSON_RADIUS,
    ROBOT_RADIUS,
    SAFETY_BRAKE_DISTANCE,
    SIM_DT,
    Person,
    PersonState,
    Point2D,
    RestaurantMap,
    RobotState,
    Wall,
)
from core.occupancy_grid import GlobalOccupancyGrid
from core.omni_robot import OmniRobot

DEFAULT_MAP_PATH = Path(__file__).resolve().parents[1] / "config" / "maps" / "default_map.json"


def _build_corridor_map() -> RestaurantMap:
    """Build a 10m x 4m map with a 2.0m-wide horizontal corridor (y in [1.0, 3.0])."""
    walls = [
        Wall(0.0, 0.0, 10.0, 1.0),  # bottom corridor wall (inner edge y = 1.0)
        Wall(0.0, 3.0, 10.0, 1.0),  # top corridor wall (inner edge y = 3.0)
        Wall(0.0, 1.0, 0.2, 2.0),  # left perimeter wall
        Wall(9.8, 1.0, 0.2, 2.0),  # right perimeter wall
    ]
    return RestaurantMap(width=10.0, height=4.0, resolution=0.1, walls=walls)


def _straight_path(start: Point2D, goal: Point2D, step: float = 0.1) -> list[Point2D]:
    dist = start.distance_to(goal)
    n_steps = max(1, int(round(dist / step)))
    return [
        Point2D(
            start.x + (goal.x - start.x) * (i / n_steps),
            start.y + (goal.y - start.y) * (i / n_steps),
        )
        for i in range(n_steps + 1)
    ]


def _make_scan_with_hits(
    origin_x: float,
    origin_y: float,
    origin_theta: float,
    hit_points: list[tuple[float, float]],
) -> LidarScan:
    pts = (
        np.asarray(hit_points, dtype=np.float64)
        if hit_points
        else np.empty((0, 2), dtype=np.float64)
    )
    n = pts.shape[0]
    ranges = (
        np.hypot(pts[:, 0] - origin_x, pts[:, 1] - origin_y)
        if n > 0
        else np.empty((0,), dtype=np.float64)
    )
    angles = (
        np.arctan2(pts[:, 1] - origin_y, pts[:, 0] - origin_x)
        if n > 0
        else np.empty((0,), dtype=np.float64)
    )
    return LidarScan(
        origin_x=origin_x,
        origin_y=origin_y,
        origin_theta=origin_theta,
        relative_angles=angles - origin_theta,
        world_angles=angles,
        ranges=ranges,
        true_ranges=ranges.copy(),
        hits=np.ones(n, dtype=bool),
        endpoints=pts.copy(),
        hit_points=pts,
    )


def _min_static_surface_distance(rmap: RestaurantMap, x: float, y: float) -> float:
    """Compute exact Euclidean distance from (x, y) to nearest static wall, table, or chair."""
    best = math.inf
    for wall in rmap.walls:
        x0, y0, x1, y1 = wall.bounds
        cx = max(x0, min(x, x1))
        cy = max(y0, min(y, y1))
        best = min(best, math.hypot(x - cx, y - cy))
    for table in rmap.tables:
        x0, y0, x1, y1 = table.bounds
        cx = max(x0, min(x, x1))
        cy = max(y0, min(y, y1))
        best = min(best, math.hypot(x - cx, y - cy))
        for chair in table.chairs:
            best = min(best, math.hypot(x - chair.x, y - chair.y) - chair.r)
    return best


def test_omni_headon_uses_travel_direction_not_body_theta() -> None:
    """Two omni robots with identical body theta=0 moving opposite ways pass on opposite sides."""
    planner = OmniDWAPlanner()
    r1 = OmniRobot(id="R1", x=4.0, y=2.0, theta=0.0, state=RobotState.MOVING_TO_TABLE_ORDER)
    r2 = OmniRobot(id="R2", x=5.2, y=2.0, theta=0.0, state=RobotState.MOVING_TO_TABLE_ORDER)

    path1 = _straight_path(Point2D(4.0, 2.0), Point2D(8.0, 2.0))
    path2 = _straight_path(Point2D(5.2, 2.0), Point2D(1.0, 2.0))

    res1 = planner.compute_velocity(r1, path1, None, other_robots=[r2])
    res2 = planner.compute_velocity(r2, path2, None, other_robots=[r1])

    assert res1.headon_detected and res2.headon_detected
    # R1 travels +X (right is -Y); R2 travels -X even with theta=0 (right is +Y).
    assert res1.vy_body < -0.01
    assert res2.vy_body > 0.01


def test_equal_priority_headon_id_tiebreak() -> None:
    """When two robots share the same priority, higher numeric ID yields."""
    planner = OmniDWAPlanner()
    r1 = OmniRobot(id="R1", x=4.0, y=2.0, theta=0.0, state=RobotState.MOVING_TO_TABLE_ORDER)
    r2 = OmniRobot(id="R2", x=5.2, y=2.0, theta=math.pi, state=RobotState.MOVING_TO_TABLE_ORDER)

    path1 = _straight_path(Point2D(4.0, 2.0), Point2D(8.0, 2.0))
    path2 = _straight_path(Point2D(5.2, 2.0), Point2D(1.0, 2.0))

    res1 = planner.compute_velocity(r1, path1, None, other_robots=[r2])
    res2 = planner.compute_velocity(r2, path2, None, other_robots=[r1])

    assert res1.headon_detected and res2.headon_detected
    assert res1.yielding is False
    assert res2.yielding is True


def test_robot_priority_ordering() -> None:
    assert get_robot_priority(RobotState.DELIVERING_FOOD) == 3
    assert get_robot_priority(RobotState.MOVING_TO_TABLE_ORDER) == 2
    assert get_robot_priority(RobotState.RETURNING_TO_PICKUP) == 1
    assert get_robot_priority(RobotState.WAITING_PICKUP_SLOT) == 1
    assert get_robot_priority(RobotState.IDLE_IN_PARKING) == 1
    assert (
        get_robot_priority(RobotState.DELIVERING_FOOD)
        > get_robot_priority(RobotState.MOVING_TO_TABLE_ORDER)
        > get_robot_priority(RobotState.RETURNING_TO_PICKUP)
    )


def test_dwa_config_validation() -> None:
    cfg = DWAConfig()
    assert cfg.dt == pytest.approx(SIM_DT)
    assert cfg.min_clearance == pytest.approx(DWA_CLEARANCE_MIN)
    assert cfg.predict_steps == 6

    with pytest.raises(ValueError):
        DWAConfig(dt=0.0)
    with pytest.raises(ValueError):
        DWAConfig(predict_steps=0)
    with pytest.raises(ValueError):
        DWAConfig(predict_steps=True)
    with pytest.raises(ValueError):
        DWAConfig(min_clearance=2.0, max_clearance_cap=1.5)
    with pytest.raises(ValueError):
        DWAConfig(heading_yaw_weight=1.5)
    with pytest.raises(ValueError):
        DWAConfig(alpha_heading=-0.1)


def test_select_lookahead_waypoint() -> None:
    assert select_lookahead_waypoint(0.0, 0.0, []) is None

    path = [Point2D(0.2 * i, 0.0) for i in range(11)]  # x = 0.0 .. 2.0
    lh = select_lookahead_waypoint(0.35, 0.0, path, lookahead_distance=0.9)
    assert lh is not None
    assert math.hypot(lh.x - 0.35, lh.y) >= 0.9
    assert lh.x == pytest.approx(1.4)
    assert lh.y == pytest.approx(0.0)

    # Near the end of path, falls back to the final waypoint.
    lh_end = select_lookahead_waypoint(1.7, 0.0, path, lookahead_distance=0.9)
    assert lh_end == path[-1]


def test_dynamic_window_bounds_and_holonomic_speed_cap() -> None:
    cfg = DWAConfig()
    planner = OmniDWAPlanner(cfg)
    robot = OmniRobot(
        id="R1",
        x=2.0,
        y=2.0,
        theta=0.0,
        vx=0.72,
        vy=0.72,
        omega=0.2,
    )
    path = _straight_path(Point2D(2.0, 2.0), Point2D(8.0, 8.0))
    res = planner.compute_velocity(robot, path)

    assert isinstance(res, DWAResult)
    assert res.has_admissible is True
    assert res.best_trajectory is not None
    assert len(res.trajectories) > 0
    assert robot.dwa_trajectories == res.trajectories

    dv = cfg.a_max * cfg.dt
    domega = cfg.alpha_max * cfg.dt
    vx_lo, vx_hi = max(-cfg.v_max, robot.vx - dv), min(cfg.v_max, robot.vx + dv)
    vy_lo, vy_hi = max(-cfg.v_max, robot.vy - dv), min(cfg.v_max, robot.vy + dv)
    om_lo, om_hi = max(-cfg.omega_max, robot.omega - domega), min(
        cfg.omega_max, robot.omega + domega
    )

    for traj in res.trajectories:
        assert isinstance(traj, DWATrajectory)
        assert traj.points.shape == (cfg.predict_steps + 1, 2)
        assert vx_lo - 1e-9 <= traj.vx_body <= vx_hi + 1e-9
        assert vy_lo - 1e-9 <= traj.vy_body <= vy_hi + 1e-9
        assert om_lo - 1e-9 <= traj.omega <= om_hi + 1e-9
        assert math.hypot(traj.vx_body, traj.vy_body) <= cfg.v_max + 1e-9

    assert math.hypot(res.vx_body, res.vy_body) <= cfg.v_max + 1e-9

    # Also verify empty path and store_trajectories=False behavior.
    robot_idle = OmniRobot(id="R_idle", x=1.0, y=1.0)
    empty_res = planner.compute_velocity(robot_idle, [])
    assert empty_res.vx_body == 0.0
    assert empty_res.vy_body == 0.0
    assert empty_res.omega == 0.0
    assert empty_res.best_trajectory is None
    assert empty_res.lookahead is None

    robot_nostore = OmniRobot(id="R_ns", x=2.0, y=2.0)
    planner.compute_velocity(robot_nostore, path, store_trajectories=False)
    assert robot_nostore.dwa_trajectories == []


def test_clearance_filtering_rejects_unsafe_trajectories() -> None:
    cfg = DWAConfig()
    planner = OmniDWAPlanner(cfg)
    robot = OmniRobot(id="R1", x=2.0, y=2.0, theta=0.0, vx=0.5, vy=0.0, omega=0.0)
    path = _straight_path(Point2D(2.0, 2.0), Point2D(6.0, 2.0))

    # Place a LiDAR obstacle ahead at x = 2.95m:
    # fast forward (vx=0.6 -> x=2.72m, dist=0.23m < 0.30m) is rejected,
    # while slower/deflected (vx=0.4 -> x=2.48m, dist=0.47m >= 0.30m) is admissible.
    obs_x, obs_y = 2.95, 2.0
    scan = _make_scan_with_hits(2.0, 2.0, 0.0, [(obs_x, obs_y)])
    res = planner.compute_velocity(robot, path, lidar_scan=scan)

    assert res.has_admissible is True
    assert res.best_trajectory is not None
    assert res.best_trajectory.admissible is True

    # Verify every trajectory's admissibility flag matches the strict 0.30m threshold.
    rejected_count = 0
    admissible_count = 0
    for traj in res.trajectories:
        eval_pts = traj.points[1:]
        d_min = float(np.min(np.hypot(eval_pts[:, 0] - obs_x, eval_pts[:, 1] - obs_y)))
        if d_min < cfg.min_clearance:
            assert traj.admissible is False
            rejected_count += 1
        else:
            assert traj.admissible is True
            admissible_count += 1
    assert rejected_count > 0
    assert admissible_count > 0

    # Chosen trajectory must keep >= 0.30m from the obstacle.
    best_pts = res.best_trajectory.points[1:]
    best_d_min = float(np.min(np.hypot(best_pts[:, 0] - obs_x, best_pts[:, 1] - obs_y)))
    assert best_d_min >= cfg.min_clearance - 1e-9

    # Dynamic circle obstacle (Person) also rejects trajectories with surface clearance < 0.30m.
    person_ahead = Person(
        id="P_dyn",
        x=2.95 + PERSON_RADIUS,
        y=2.0,
        radius=PERSON_RADIUS,
        state=PersonState.ENTERING,
    )
    res_dyn = planner.compute_velocity(robot, path, lidar_scan=None, people=[person_ahead])
    assert res_dyn.has_admissible is True
    assert any(not t.admissible for t in res_dyn.trajectories)
    assert res_dyn.best_trajectory is not None
    dyn_pts = res_dyn.best_trajectory.points[1:]
    dyn_min = float(
        np.min(np.hypot(dyn_pts[:, 0] - person_ahead.x, dyn_pts[:, 1] - person_ahead.y))
        - person_ahead.radius
    )
    assert dyn_min >= cfg.min_clearance - 1e-9

    # Surrounded closely on all sides -> no admissible trajectory -> safe fallback.
    ring_hits = [
        (2.0 + 0.20 * math.cos(a), 2.0 + 0.20 * math.sin(a))
        for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    ]
    trapped_scan = _make_scan_with_hits(2.0, 2.0, 0.0, ring_hits)
    robot_trapped = OmniRobot(id="R2", x=2.0, y=2.0, theta=0.0, vx=0.05, vy=0.0, omega=0.0)
    fb_res = planner.compute_velocity(robot_trapped, path, lidar_scan=trapped_scan)
    assert fb_res.has_admissible is False
    assert math.hypot(fb_res.vx_body, fb_res.vy_body) <= cfg.v_max + 1e-9

    # Escape fallback: obstacle slightly closer than min_clearance on +X -> robot backs away (-X).
    close_scan = _make_scan_with_hits(2.0, 2.0, 0.0, [(2.25, 2.0)])
    robot_close = OmniRobot(id="R3", x=2.0, y=2.0, theta=0.0, vx=0.0, vy=0.0, omega=0.0)
    esc_res = planner.compute_velocity(robot_close, path, lidar_scan=close_scan)
    assert esc_res.vx_body < 0.0


def test_single_robot_follows_astar_path_on_default_map() -> None:
    rmap = load_map(DEFAULT_MAP_PATH)
    grid = GlobalOccupancyGrid(rmap)
    lidar = Lidar2D(rmap)
    planner = OmniDWAPlanner()

    slots = compute_parking_slots(rmap.kitchen.parking_zone, pickup_waypoints=rmap.kitchen.pickup_waypoints)
    assert len(slots) > 0
    start = slots[0]
    goal = rmap.tables[0].service_waypoint  # Table 1 service waypoint (7.0, 10.5)

    plan = plan_astar(grid, start, goal)
    assert plan.success is True
    assert len(plan.path) >= 2

    robot = OmniRobot(
        id="R1",
        x=start.x,
        y=start.y,
        theta=0.0,
        state=RobotState.MOVING_TO_TABLE_ORDER,
    )

    min_clearance_seen = math.inf
    reached = False
    for _ in range(450):
        scan = robot.update_perception(lidar, add_noise=False)
        res = planner.compute_velocity(robot, plan.path, scan)
        robot.step_kinematics(res.vx_body, res.vy_body, res.omega, SIM_DT, lidar_scan=scan)

        static_dist = _min_static_surface_distance(rmap, robot.x, robot.y)
        min_clearance_seen = min(min_clearance_seen, static_dist)
        assert static_dist > ROBOT_RADIUS, f"Collision with static obstacle: dist={static_dist:.4f}"

        if robot.position.distance_to(goal) <= 0.25:
            reached = True
            break

    assert reached, f"Robot did not reach goal within 0.25m (final dist={robot.position.distance_to(goal):.3f}m)"
    assert min_clearance_seen > ROBOT_RADIUS


def test_corridor_headon_deadlock_resolution() -> None:
    """CRITICAL DONE CRITERION: Two equal-priority robots pass right-to-right in a 2.0m corridor."""
    rmap = _build_corridor_map()
    lidar = Lidar2D(rmap)
    planner = OmniDWAPlanner()

    goal1 = Point2D(8.5, 2.0)
    goal2 = Point2D(1.5, 2.0)
    path1 = _straight_path(Point2D(1.5, 2.0), goal1)
    path2 = _straight_path(Point2D(8.5, 2.0), goal2)

    r1 = OmniRobot(
        id="R1",
        x=1.5,
        y=2.0,
        theta=0.0,
        state=RobotState.MOVING_TO_TABLE_ORDER,
    )
    r2 = OmniRobot(
        id="R2",
        x=8.5,
        y=2.0,
        theta=math.pi,
        state=RobotState.MOVING_TO_TABLE_ORDER,
    )

    min_center_dist = math.inf
    r1_min_y = r1.y
    r2_max_y = r2.y
    headon_seen = False

    for _ in range(350):
        scan1 = r1.update_perception(lidar, other_robots=[r2], add_noise=False)
        scan2 = r2.update_perception(lidar, other_robots=[r1], add_noise=False)

        res1 = planner.compute_velocity(r1, path1, scan1, other_robots=[r2])
        res2 = planner.compute_velocity(r2, path2, scan2, other_robots=[r1])

        if res1.headon_detected or res2.headon_detected:
            headon_seen = True

        r1.step_kinematics(
            res1.vx_body,
            res1.vy_body,
            res1.omega,
            SIM_DT,
            lidar_scan=scan1,
            dynamic_obstacles=[r2],
        )
        r2.step_kinematics(
            res2.vx_body,
            res2.vy_body,
            res2.omega,
            SIM_DT,
            lidar_scan=scan2,
            dynamic_obstacles=[r1],
        )

        center_dist = math.hypot(r1.x - r2.x, r1.y - r2.y)
        min_center_dist = min(min_center_dist, center_dist)
        assert center_dist > 2.0 * ROBOT_RADIUS, f"Robot-robot collision! dist={center_dist:.4f}m"

        assert _min_static_surface_distance(rmap, r1.x, r1.y) > ROBOT_RADIUS
        assert _min_static_surface_distance(rmap, r2.x, r2.y) > ROBOT_RADIUS

        r1_min_y = min(r1_min_y, r1.y)
        r2_max_y = max(r2_max_y, r2.y)

        if r1.position.distance_to(goal1) <= 0.30 and r2.position.distance_to(goal2) <= 0.30:
            break

    assert headon_seen is True
    assert min_center_dist > 2.0 * ROBOT_RADIUS
    assert r1.position.distance_to(goal1) <= 0.30, (
        f"R1 failed to reach goal1: pos=({r1.x:.2f}, {r1.y:.2f})"
    )
    assert r2.position.distance_to(goal2) <= 0.30, (
        f"R2 failed to reach goal2: pos=({r2.x:.2f}, {r2.y:.2f})"
    )
    # Right-hand rule verification: R1 (going +X) deflects to -Y; R2 (going -X) deflects to +Y.
    assert r1_min_y < 1.85, f"R1 did not deflect toward -Y (min_y={r1_min_y:.3f})"
    assert r2_max_y > 2.15, f"R2 did not deflect toward +Y (max_y={r2_max_y:.3f})"


def test_corridor_dynamic_priority_yielding() -> None:
    """DELIVERING_FOOD robot has priority; RETURNING_TO_PICKUP robot yields cleanly."""
    rmap = _build_corridor_map()
    lidar = Lidar2D(rmap)
    planner = OmniDWAPlanner()

    goal1 = Point2D(8.5, 2.0)
    goal2 = Point2D(1.5, 2.0)
    path1 = _straight_path(Point2D(1.5, 2.0), goal1)
    path2 = _straight_path(Point2D(8.5, 2.0), goal2)

    r1 = OmniRobot(
        id="R1",
        x=1.5,
        y=2.0,
        theta=0.0,
        state=RobotState.DELIVERING_FOOD,
    )
    r2 = OmniRobot(
        id="R2",
        x=8.5,
        y=2.0,
        theta=math.pi,
        state=RobotState.RETURNING_TO_PICKUP,
    )

    min_center_dist = math.inf
    r1_ever_yielded = False
    r2_ever_yielded = False

    for _ in range(350):
        scan1 = r1.update_perception(lidar, other_robots=[r2], add_noise=False)
        scan2 = r2.update_perception(lidar, other_robots=[r1], add_noise=False)

        res1 = planner.compute_velocity(r1, path1, scan1, other_robots=[r2])
        res2 = planner.compute_velocity(r2, path2, scan2, other_robots=[r1])

        if res1.yielding:
            r1_ever_yielded = True
        if res2.yielding:
            r2_ever_yielded = True

        r1.step_kinematics(
            res1.vx_body,
            res1.vy_body,
            res1.omega,
            SIM_DT,
            lidar_scan=scan1,
            dynamic_obstacles=[r2],
        )
        r2.step_kinematics(
            res2.vx_body,
            res2.vy_body,
            res2.omega,
            SIM_DT,
            lidar_scan=scan2,
            dynamic_obstacles=[r1],
        )

        center_dist = math.hypot(r1.x - r2.x, r1.y - r2.y)
        min_center_dist = min(min_center_dist, center_dist)
        assert center_dist > 2.0 * ROBOT_RADIUS, f"Robot-robot collision! dist={center_dist:.4f}m"
        assert _min_static_surface_distance(rmap, r1.x, r1.y) > ROBOT_RADIUS
        assert _min_static_surface_distance(rmap, r2.x, r2.y) > ROBOT_RADIUS

        if r1.position.distance_to(goal1) <= 0.30 and r2.position.distance_to(goal2) <= 0.30:
            break

    assert r1_ever_yielded is False
    assert r2_ever_yielded is True
    assert min_center_dist > 2.0 * ROBOT_RADIUS
    assert r1.position.distance_to(goal1) <= 0.30
    assert r2.position.distance_to(goal2) <= 0.30


def test_auto_safety_brake_with_person_and_resume() -> None:
    """In Auto mode, a Person stepping within d_surface <= 0.33m triggers immediate stop, then resumes."""
    rmap = _build_corridor_map()
    lidar = Lidar2D(rmap)
    planner = OmniDWAPlanner()

    goal = Point2D(8.5, 2.0)
    path = _straight_path(Point2D(1.5, 2.0), goal)
    robot = OmniRobot(
        id="R1",
        x=1.5,
        y=2.0,
        theta=0.0,
        state=RobotState.MOVING_TO_TABLE_ORDER,
    )

    # Accelerate forward along the corridor.
    for _ in range(15):
        scan = robot.update_perception(lidar, add_noise=False)
        res = planner.compute_velocity(robot, path, scan)
        brake = robot.step_kinematics(res.vx_body, res.vy_body, res.omega, SIM_DT, lidar_scan=scan)
        assert brake.emergency_stop is False
    assert robot.vx > 0.3

    # A walking Person steps right in front of the robot at d_surface = 0.30m <= 0.33m.
    person_dist = PERSON_RADIUS + SAFETY_BRAKE_DISTANCE - 0.03
    person = Person(
        id="P1",
        x=robot.x + person_dist,
        y=robot.y,
        radius=PERSON_RADIUS,
        state=PersonState.ENTERING,
    )
    scan_blocked = robot.update_perception(lidar, people=[person], add_noise=False)
    res_blocked = planner.compute_velocity(robot, path, scan_blocked, people=[person])
    brake_stop = robot.step_kinematics(
        res_blocked.vx_body,
        res_blocked.vy_body,
        res_blocked.omega,
        SIM_DT,
        lidar_scan=scan_blocked,
        dynamic_obstacles=[person],
    )

    assert brake_stop.emergency_stop is True
    assert robot.vx == 0.0
    assert robot.vy == 0.0
    assert robot.omega == 0.0

    # Person moves away -> robot resumes moving toward the goal.
    person.x = robot.x + 3.0
    person.y = 2.7
    x_before_resume = robot.x
    for _ in range(15):
        scan_clear = robot.update_perception(lidar, people=[person], add_noise=False)
        res_clear = planner.compute_velocity(robot, path, scan_clear, people=[person])
        brake_resume = robot.step_kinematics(
            res_clear.vx_body,
            res_clear.vy_body,
            res_clear.omega,
            SIM_DT,
            lidar_scan=scan_clear,
            dynamic_obstacles=[person],
        )
        assert brake_resume.emergency_stop is False

    assert robot.vx > 0.2
    assert robot.x > x_before_resume + 0.2
