"""Unit tests for core.omni_robot kinematics, manual control, and Hard Safety Brake."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.lidar import Lidar2D
from core.models import (
    ROBOT_A_MAX,
    ROBOT_ALPHA_MAX,
    ROBOT_OMEGA_MAX,
    ROBOT_RADIUS,
    ROBOT_TRAY_CAPACITY,
    ROBOT_V_MAX,
    SAFETY_BRAKE_DISTANCE,
    SIM_DT,
    Chair,
    CircleObstacle,
    DishOrder,
    Person,
    PersonState,
    Point2D,
    RestaurantMap,
    RobotState,
    Table,
    Wall,
)
from core.occupancy_grid import CELL_OCCUPIED
from core.omni_robot import (
    ManualKeyInput,
    OmniRobot,
    apply_acceleration_limits,
    apply_hard_safety_brake,
    body_to_world_velocity,
    clamp_body_velocity,
    normalize_angle,
    project_velocity_away_from_points,
    world_to_body_velocity,
)


def _dist_to_box(px: float, py: float, bounds: tuple[float, float, float, float]) -> float:
    """Return Euclidean distance from point (px, py) to an AABB (0 if inside)."""
    min_x, min_y, max_x, max_y = bounds
    dx = max(min_x - px, 0.0, px - max_x)
    dy = max(min_y - py, 0.0, py - max_y)
    return math.hypot(dx, dy)


def _dist_to_circle(px: float, py: float, cx: float, cy: float, r: float) -> float:
    """Return signed distance from point (px, py) to a circle surface."""
    return math.hypot(px - cx, py - cy) - r


def test_normalize_angle() -> None:
    assert normalize_angle(0.0) == pytest.approx(0.0)
    assert normalize_angle(-math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(3.0 * math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(-3.0 * math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(3.0 * math.pi / 2.0) == pytest.approx(-math.pi / 2.0)
    assert normalize_angle(-3.0 * math.pi / 2.0) == pytest.approx(math.pi / 2.0)
    assert normalize_angle(2.0 * math.pi + 0.25) == pytest.approx(0.25)
    assert -math.pi <= normalize_angle(-math.pi - 1e-18) < math.pi

    with pytest.raises(ValueError):
        normalize_angle(math.nan)
    with pytest.raises(ValueError):
        normalize_angle(math.inf)


@pytest.mark.parametrize(
    ("theta", "vx_b", "vy_b", "expected_vx_w", "expected_vy_w"),
    [
        (0.0, 0.8, -0.3, 0.8, -0.3),
        (math.pi / 2.0, 1.0, 0.0, 0.0, 1.0),
        (math.pi / 2.0, 0.0, 1.0, -1.0, 0.0),
        (math.pi, 0.6, 0.4, -0.6, -0.4),
        (math.pi / 4.0, 1.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
        (math.pi / 4.0, 0.0, 1.0, -math.sqrt(0.5), math.sqrt(0.5)),
        (math.pi / 4.0, 0.6, -0.4, (0.6 + 0.4) * math.sqrt(0.5), (0.6 - 0.4) * math.sqrt(0.5)),
    ],
)
def test_forward_and_inverse_kinematics(
    theta: float,
    vx_b: float,
    vy_b: float,
    expected_vx_w: float,
    expected_vy_w: float,
) -> None:
    vx_w, vy_w = body_to_world_velocity(vx_b, vy_b, theta)
    assert vx_w == pytest.approx(expected_vx_w, abs=1e-12)
    assert vy_w == pytest.approx(expected_vy_w, abs=1e-12)

    rec_vx_b, rec_vy_b = world_to_body_velocity(vx_w, vy_w, theta)
    assert rec_vx_b == pytest.approx(vx_b, abs=1e-12)
    assert rec_vy_b == pytest.approx(vy_b, abs=1e-12)


def test_clamp_body_velocity_and_acceleration_limits() -> None:
    # Speed > v_max scales proportionally while preserving direction
    vx, vy, omega = clamp_body_velocity(3.0, 4.0, 5.0, v_max=ROBOT_V_MAX, omega_max=ROBOT_OMEGA_MAX)
    assert math.hypot(vx, vy) == pytest.approx(ROBOT_V_MAX)
    assert vx == pytest.approx(0.6)
    assert vy == pytest.approx(0.8)
    assert omega == pytest.approx(ROBOT_OMEGA_MAX)

    # Within limits stays unchanged
    vx2, vy2, omega2 = clamp_body_velocity(-0.3, 0.4, -0.5)
    assert (vx2, vy2, omega2) == pytest.approx((-0.3, 0.4, -0.5))

    # Per-axis acceleration clamping: dv <= a_max * dt = 0.1, domega <= alpha_max * dt = 0.15
    nvx, nvy, nw = apply_acceleration_limits(
        0.0,
        0.0,
        0.0,
        target_vx=1.0,
        target_vy=-1.0,
        target_omega=1.5,
        dt=SIM_DT,
    )
    assert nvx == pytest.approx(ROBOT_A_MAX * SIM_DT)
    assert nvy == pytest.approx(-ROBOT_A_MAX * SIM_DT)
    assert nw == pytest.approx(ROBOT_ALPHA_MAX * SIM_DT)

    # Combined axes capped by v_max = 1.0 even if per-axis delta allows > 1.0 norm
    cvx, cvy, cw = apply_acceleration_limits(
        0.7,
        0.7,
        1.4,
        target_vx=1.0,
        target_vy=1.0,
        target_omega=2.0,
        dt=SIM_DT,
    )
    assert math.hypot(cvx, cvy) == pytest.approx(ROBOT_V_MAX)
    assert cvx == pytest.approx(cvy)
    assert cw == pytest.approx(ROBOT_OMEGA_MAX)

    with pytest.raises(ValueError):
        apply_acceleration_limits(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, dt=-0.05)


def test_manual_key_input_and_mode_switching() -> None:
    assert ManualKeyInput().to_target_velocity() == pytest.approx((0.0, 0.0, 0.0))
    assert ManualKeyInput(w=True).to_target_velocity() == pytest.approx((ROBOT_V_MAX, 0.0, 0.0))
    assert ManualKeyInput(s=True).to_target_velocity() == pytest.approx((-ROBOT_V_MAX, 0.0, 0.0))
    assert ManualKeyInput(a=True).to_target_velocity() == pytest.approx((0.0, ROBOT_V_MAX, 0.0))
    assert ManualKeyInput(d=True).to_target_velocity() == pytest.approx((0.0, -ROBOT_V_MAX, 0.0))
    assert ManualKeyInput(q=True).to_target_velocity() == pytest.approx((0.0, 0.0, ROBOT_OMEGA_MAX))
    assert ManualKeyInput(e=True).to_target_velocity() == pytest.approx((0.0, 0.0, -ROBOT_OMEGA_MAX))

    # Opposite keys cancel
    assert ManualKeyInput(w=True, s=True, a=True, d=True, q=True, e=True).to_target_velocity() == (
        pytest.approx((0.0, 0.0, 0.0))
    )

    # Diagonal W+A normalized to v_max
    vx, vy, omega = ManualKeyInput(w=True, a=True, q=True).to_target_velocity()
    assert math.hypot(vx, vy) == pytest.approx(ROBOT_V_MAX)
    assert vx == pytest.approx(ROBOT_V_MAX * math.sqrt(0.5))
    assert vy == pytest.approx(ROBOT_V_MAX * math.sqrt(0.5))
    assert omega == pytest.approx(ROBOT_OMEGA_MAX)

    # Mode switching preserves and restores prev_state
    robot = OmniRobot(id="R1", x=2.0, y=3.0, state=RobotState.DELIVERING_FOOD)
    assert not robot.is_manual
    assert robot.position == Point2D(2.0, 3.0)
    assert robot.tray_count == 0
    assert robot.has_tray_space

    robot.enter_manual_mode()
    assert robot.is_manual
    assert robot.state == RobotState.MANUAL_OVERRIDE
    assert robot.prev_state == RobotState.DELIVERING_FOOD

    # Calling enter_manual_mode again does not overwrite prev_state
    robot.enter_manual_mode()
    assert robot.prev_state == RobotState.DELIVERING_FOOD

    restored = robot.exit_manual_mode()
    assert restored == RobotState.DELIVERING_FOOD
    assert robot.state == RobotState.DELIVERING_FOOD
    assert robot.prev_state is None
    assert not robot.is_manual

    # Fallback to IDLE_IN_PARKING when prev_state is None in MANUAL_OVERRIDE
    manual_only = OmniRobot(id="R2", x=1.0, y=1.0, state=RobotState.MANUAL_OVERRIDE)
    assert manual_only.exit_manual_mode() == RobotState.IDLE_IN_PARKING
    assert manual_only.state == RobotState.IDLE_IN_PARKING


def test_robot_perception_tray_and_kinematics_integration() -> None:
    rmap = RestaurantMap(width=20.0, height=14.0, resolution=0.1)
    rmap.walls.append(Wall(x=7.0, y=4.0, w=0.5, h=4.0))
    lidar = Lidar2D(rmap, rng=np.random.default_rng(7))

    robot = OmniRobot(id="R1", x=5.0, y=6.0, theta=math.pi / 2.0)
    scan = robot.update_perception(lidar, add_noise=False)
    assert robot.last_scan is scan
    assert robot.local_grid.center_x == pytest.approx(5.0)
    assert robot.local_grid.center_y == pytest.approx(6.0)
    assert np.any(robot.local_grid.grid == CELL_OCCUPIED)

    # Integrate forward (+X_R) while facing +Y (theta = pi/2) -> moves along +Y in World Frame
    brake = robot.step_kinematics(1.0, 0.0, 0.0, dt=0.1, apply_accel_limits=False)
    assert not brake.emergency_stop
    assert not brake.projected
    assert robot.x == pytest.approx(5.0, abs=1e-12)
    assert robot.y == pytest.approx(6.1, abs=1e-12)
    assert robot.total_distance == pytest.approx(0.1, abs=1e-12)

    for i in range(ROBOT_TRAY_CAPACITY):
        assert robot.has_tray_space
        robot.tray.append(
            DishOrder(
                id=i + 1,
                table_id=1,
                menu_item_id="pho",
                dish_name="Pho",
                category="main",
                prep_time=5.0,
            )
        )
    assert robot.tray_count == ROBOT_TRAY_CAPACITY
    assert not robot.has_tray_space


def test_project_velocity_opposing_pinch_corner_clamps_to_zero() -> None:
    # Two opposing obstacle points on +X and -X and a wedge point on +Y
    pts = np.array(
        [
            [5.0 + 0.28, 5.0 + 0.09],
            [5.0 - 0.28, 5.0 + 0.09],
        ],
        dtype=np.float64,
    )
    vx, vy, projected = project_velocity_away_from_points(0.0, 1.0, 5.0, 5.0, pts)
    assert projected
    assert vx == pytest.approx(0.0, abs=1e-4)
    assert vy == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("add_noise", [False, True])
def test_hard_safety_brake_manual_wall_straight_and_diagonal_slide(add_noise: bool) -> None:
    rmap = RestaurantMap(width=20.0, height=14.0, resolution=0.1)
    wall = Wall(x=8.0, y=2.0, w=0.5, h=10.0)
    rmap.walls.append(wall)
    lidar = Lidar2D(rmap, rng=np.random.default_rng(101))

    # 1. Straight into wall (+X)
    robot_straight = OmniRobot(id="R_wall_straight", x=7.1, y=6.0, theta=0.0)
    robot_straight.enter_manual_mode()
    min_dist = math.inf
    for _ in range(60):
        robot_straight.update_perception(lidar, add_noise=add_noise)
        robot_straight.step_manual(ManualKeyInput(w=True), dt=SIM_DT)
        min_dist = min(min_dist, _dist_to_box(robot_straight.x, robot_straight.y, wall.bounds))
    assert min_dist >= ROBOT_RADIUS
    assert robot_straight.x <= wall.x - ROBOT_RADIUS

    # 2. Diagonal into wall (+X, +Y via W + A) -> must slide along +Y and never penetrate
    robot_diag = OmniRobot(id="R_wall_diag", x=7.1, y=5.0, theta=0.0)
    robot_diag.enter_manual_mode()
    start_y = robot_diag.y
    min_dist_diag = math.inf
    for _ in range(60):
        robot_diag.update_perception(lidar, add_noise=add_noise)
        robot_diag.step_manual(ManualKeyInput(w=True, a=True), dt=SIM_DT)
        min_dist_diag = min(min_dist_diag, _dist_to_box(robot_diag.x, robot_diag.y, wall.bounds))
    assert min_dist_diag >= ROBOT_RADIUS
    assert robot_diag.y - start_y > 0.8


@pytest.mark.parametrize("add_noise", [False, True])
def test_hard_safety_brake_manual_table_and_chair_never_penetrate(add_noise: bool) -> None:
    rmap = RestaurantMap(width=20.0, height=14.0, resolution=0.1)
    chair = Chair(x=6.0, y=5.0, r=0.20)
    table = Table(
        id=1,
        x=10.0,
        y=6.0,
        w=1.6,
        h=1.2,
        chairs=[chair],
        service_waypoint=Point2D(10.0, 4.8),
    )
    rmap.tables.append(table)
    lidar = Lidar2D(rmap, rng=np.random.default_rng(202))

    # Drive straight & diagonally into Table
    for keys in (ManualKeyInput(w=True), ManualKeyInput(w=True, a=True)):
        robot_tbl = OmniRobot(id="R_table", x=8.4, y=5.8, theta=0.0)
        robot_tbl.enter_manual_mode()
        min_dist_tbl = math.inf
        for _ in range(60):
            robot_tbl.update_perception(lidar, add_noise=add_noise)
            robot_tbl.step_manual(keys, dt=SIM_DT)
            min_dist_tbl = min(
                min_dist_tbl,
                _dist_to_box(robot_tbl.x, robot_tbl.y, table.bounds),
            )
        assert min_dist_tbl >= ROBOT_RADIUS

    # Drive straight & diagonally into Chair
    for keys in (ManualKeyInput(w=True), ManualKeyInput(w=True, a=True)):
        robot_ch = OmniRobot(id="R_chair", x=5.0, y=5.0, theta=0.0)
        robot_ch.enter_manual_mode()
        min_dist_ch = math.inf
        for _ in range(60):
            robot_ch.update_perception(lidar, add_noise=add_noise)
            robot_ch.step_manual(keys, dt=SIM_DT)
            min_dist_ch = min(
                min_dist_ch,
                _dist_to_circle(robot_ch.x, robot_ch.y, chair.x, chair.y, chair.r),
            )
        assert min_dist_ch >= ROBOT_RADIUS


@pytest.mark.parametrize("add_noise", [False, True])
def test_hard_safety_brake_manual_90_degree_corner(add_noise: bool) -> None:
    rmap = RestaurantMap(width=20.0, height=14.0, resolution=0.1)
    right_wall = Wall(x=10.0, y=2.0, w=0.5, h=8.5)
    top_wall = Wall(x=2.0, y=10.0, w=8.5, h=0.5)
    rmap.walls.extend([right_wall, top_wall])
    lidar = Lidar2D(rmap, rng=np.random.default_rng(303))

    robot = OmniRobot(id="R_corner", x=9.1, y=9.1, theta=0.0)
    robot.enter_manual_mode()
    min_right = math.inf
    min_top = math.inf
    for _ in range(60):
        robot.update_perception(lidar, add_noise=add_noise)
        robot.step_manual(ManualKeyInput(w=True, a=True), dt=SIM_DT)
        min_right = min(min_right, _dist_to_box(robot.x, robot.y, right_wall.bounds))
        min_top = min(min_top, _dist_to_box(robot.x, robot.y, top_wall.bounds))

    assert min_right >= ROBOT_RADIUS
    assert min_top >= ROBOT_RADIUS


def test_hard_safety_brake_manual_dynamic_obstacle_without_lidar() -> None:
    # Even without a LiDAR scan, manual mode uses dynamic obstacle surface points.
    person = Person(id="p1", x=5.55, y=5.0, radius=0.25, state=PersonState.ENTERING)
    # Surface distance = 0.55 - 0.25 = 0.30 <= 0.33
    robot = OmniRobot(id="R_dyn", x=5.0, y=5.0, theta=0.0)
    robot.enter_manual_mode()

    for _ in range(20):
        res = robot.step_manual(ManualKeyInput(w=True, a=True), dt=SIM_DT, dynamic_obstacles=[person])
        assert not res.emergency_stop
        assert _dist_to_circle(robot.x, robot.y, person.x, person.y, person.radius) >= ROBOT_RADIUS


def test_hard_safety_brake_auto_person_emergency_stop_and_resume() -> None:
    rmap = RestaurantMap(width=20.0, height=14.0, resolution=0.1)
    lidar = Lidar2D(rmap, rng=np.random.default_rng(404))
    robot = OmniRobot(
        id="R_auto",
        x=5.0,
        y=5.0,
        theta=0.0,
        vx=0.8,
        vy=0.2,
        omega=0.5,
        state=RobotState.MOVING_TO_TABLE_ORDER,
    )

    # Person steps within d_surface = 0.57 - 0.25 = 0.32 <= 0.33 -> immediate emergency stop
    person_near = Person(id="p_near", x=5.57, y=5.0, radius=0.25, state=PersonState.ENTERING)
    robot.update_perception(lidar, people=[person_near], add_noise=False)
    res_stop = robot.step_kinematics(
        0.8,
        0.2,
        0.5,
        dt=SIM_DT,
        dynamic_obstacles=[person_near],
    )
    assert res_stop.emergency_stop
    assert not res_stop.projected
    assert res_stop.min_obstacle_distance == pytest.approx(0.32)
    assert (res_stop.vx_body, res_stop.vy_body, res_stop.omega) == (0.0, 0.0, 0.0)
    assert (robot.vx, robot.vy, robot.omega) == (0.0, 0.0, 0.0)
    assert (robot.x, robot.y) == pytest.approx((5.0, 5.0))

    # Seated person is NOT a dynamic obstacle -> ignored for dynamic emergency stop
    person_seated = Person(id="p_seat", x=5.55, y=5.0, radius=0.25, state=PersonState.SEATED_WAITING)
    res_seated = apply_hard_safety_brake(
        robot.x,
        robot.y,
        robot.theta,
        0.5,
        0.0,
        0.0,
        manual_mode=False,
        lidar_scan=None,
        dynamic_obstacles=[person_seated],
    )
    assert not res_seated.emergency_stop
    assert res_seated.vx_body == pytest.approx(0.5)

    # Person moves away (d_surface = 1.0 - 0.25 = 0.75 > 0.33) -> robot resumes moving
    person_near.x = 6.0
    robot.update_perception(lidar, people=[person_near], add_noise=False)
    res_resume = robot.step_kinematics(
        0.8,
        0.0,
        0.0,
        dt=SIM_DT,
        dynamic_obstacles=[person_near],
    )
    assert not res_resume.emergency_stop
    assert res_resume.min_obstacle_distance > SAFETY_BRAKE_DISTANCE
    assert robot.vx > 0.0
    assert robot.x > 5.0


def test_hard_safety_brake_auto_static_wall_blocks_push_allows_retreat() -> None:
    rmap = RestaurantMap(width=20.0, height=14.0, resolution=0.1)
    # Wall starts at x = 8.0; place robot at x = 7.69 -> d = 0.31m <= 0.33m
    rmap.walls.append(Wall(x=8.0, y=2.0, w=0.5, h=8.0))
    lidar = Lidar2D(rmap, rng=np.random.default_rng(505))

    robot = OmniRobot(id="R_auto_wall", x=7.69, y=5.0, theta=0.0, state=RobotState.DELIVERING_FOOD)
    robot.update_perception(lidar, add_noise=False)

    # Pushing into wall (+X) is blocked (projected to ~0), not emergency_stop
    res_push = robot.step_kinematics(0.5, 0.0, 0.2, dt=SIM_DT, apply_accel_limits=False)
    assert not res_push.emergency_stop
    assert res_push.projected
    assert res_push.vx_body <= 1e-6
    assert res_push.omega == pytest.approx(0.2)
    assert robot.x <= 7.69 + 1e-6

    # Reset orientation to 0 and back away (-X) -> succeeds without projection
    robot.theta = 0.0
    robot.update_perception(lidar, add_noise=False)
    start_x = robot.x
    res_back = robot.step_kinematics(-0.5, 0.0, 0.0, dt=SIM_DT, apply_accel_limits=False)
    assert not res_back.emergency_stop
    assert not res_back.projected
    assert res_back.vx_body == pytest.approx(-0.5)
    assert robot.x < start_x

    # Self-filtering on dynamic_obstacles: CircleObstacle at robot's own pose is ignored
    res_self = apply_hard_safety_brake(
        robot.x,
        robot.y,
        robot.theta,
        -0.5,
        0.0,
        0.0,
        manual_mode=False,
        lidar_scan=None,
        dynamic_obstacles=[CircleObstacle(x=robot.x, y=robot.y, radius=ROBOT_RADIUS)],
    )
    assert not res_self.emergency_stop
    assert res_self.min_obstacle_distance == math.inf


def test_hard_safety_brake_auto_robot_allows_separation_without_mutual_lock() -> None:
    # Two robots within d_surface = 0.30m (<= 0.33m, > 0.25m): pushing closer is blocked,
    # while moving away is allowed (no permanent mutual freeze in tight parking).
    r1 = OmniRobot(id="R1", x=5.0, y=5.0, theta=0.0, state=RobotState.IDLE_IN_PARKING)
    r2 = OmniRobot(id="R2", x=5.55, y=5.0, theta=0.0, state=RobotState.MOVING_TO_TABLE_ORDER)

    res_push = apply_hard_safety_brake(
        r1.x,
        r1.y,
        r1.theta,
        0.5,
        0.0,
        0.0,
        manual_mode=False,
        dynamic_obstacles=[r2],
    )
    assert res_push.projected
    assert res_push.vx_body <= 1e-6

    res_escape = apply_hard_safety_brake(
        r1.x,
        r1.y,
        r1.theta,
        -0.5,
        0.0,
        0.0,
        manual_mode=False,
        dynamic_obstacles=[r2],
    )
    assert not res_escape.emergency_stop
    assert res_escape.vx_body == pytest.approx(-0.5)
