"""Unit and simulation tests for core.people_sim."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from core.map_io import load_map
from core.models import (
    CUSTOMER_SPEED_MAX,
    CUSTOMER_SPEED_MIN,
    PERSON_RADIUS,
    ROAMING_SPEED_MAX,
    ROAMING_SPEED_MIN,
    ROBOT_RADIUS,
    SIM_DT,
    Chair,
    CircleObstacle,
    Person,
    PersonState,
    Point2D,
    RestaurantMap,
    Table,
    Wall,
)
from core.occupancy_grid import GlobalOccupancyGrid
from core.people_sim import (
    ROAMING_ROBOT_CLEARANCE,
    SPAWN_DYNAMIC_SEPARATION,
    SPAWN_STATIC_MARGIN,
    _collides_static,
    spawn_roaming_people,
    step_all_people,
    step_customer_person,
    step_roaming_person,
)

DEFAULT_MAP_PATH = Path(__file__).resolve().parents[1] / "config" / "maps" / "default_map.json"


@dataclass(frozen=True, slots=True)
class _MockRobot:
    x: float
    y: float
    radius: float = ROBOT_RADIUS


def _load_default_map() -> RestaurantMap:
    return load_map(DEFAULT_MAP_PATH)


def test_collides_static_exact_circle_aabb_and_ignore_chair() -> None:
    rmap = RestaurantMap(width=10.0, height=10.0, resolution=0.1)
    rmap.walls.append(Wall(x=4.0, y=4.0, w=2.0, h=2.0))
    rmap.tables.append(
        Table(
            id=1,
            x=8.0,
            y=2.0,
            w=1.0,
            h=1.0,
            chairs=[Chair(x=8.0, y=2.7, r=0.20), Chair(x=8.0, y=1.3, r=0.20)],
            service_waypoint=Point2D(7.1, 2.0),
        )
    )

    # Map bounds
    assert _collides_static(0.20, 5.0, 0.25, rmap)
    assert _collides_static(9.80, 5.0, 0.25, rmap)
    assert not _collides_static(0.30, 5.0, 0.25, rmap)

    # Exact corner distance for wall [4, 6] x [4, 6] with radius 0.25:
    # Point (3.80, 3.80) is sqrt(0.20^2 + 0.20^2) = 0.2828 > 0.25 -> no collision
    # Point (3.85, 3.85) is sqrt(0.15^2 + 0.15^2) = 0.2121 < 0.25 -> collision
    assert not _collides_static(3.80, 3.80, 0.25, rmap)
    assert _collides_static(3.85, 3.85, 0.25, rmap)

    # Chair collision vs ignore_chair_pos
    assert _collides_static(8.0, 2.95, 0.25, rmap)
    assert not _collides_static(8.0, 2.95, 0.25, rmap, ignore_chair_pos=(8.0, 2.7))
    # Other chair is still enforced
    assert _collides_static(8.0, 1.05, 0.25, rmap, ignore_chair_pos=(8.0, 2.7))


@pytest.mark.parametrize("count", [0, 10, 15])
def test_spawn_roaming_people_on_default_map(count: int) -> None:
    rmap = _load_default_map()
    grid = GlobalOccupancyGrid(rmap)
    rng = np.random.default_rng(100 + count)

    existing = [
        Person(
            id="ROAM_1",
            x=10.0,
            y=2.5,
            radius=PERSON_RADIUS,
            speed=0.5,
            is_roaming=True,
        )
    ]
    robots = [_MockRobot(x=6.5, y=8.0), CircleObstacle(x=12.5, y=2.5, radius=ROBOT_RADIUS)]

    people = spawn_roaming_people(
        count,
        rmap,
        grid,
        existing_people=existing,
        robots=robots,
        rng=rng,
    )

    assert len(people) == count
    pz = rmap.kitchen.parking_zone
    assert pz is not None
    px0, py0, px1, py1 = pz.bounds

    ids = [p.id for p in people]
    assert len(set(ids)) == count
    assert "ROAM_1" not in ids

    for person in people:
        assert person.is_roaming is True
        assert person.radius == pytest.approx(PERSON_RADIUS)
        assert ROAMING_SPEED_MIN <= person.speed <= ROAMING_SPEED_MAX
        assert math.hypot(person.vx, person.vy) == pytest.approx(person.speed)

        # Static obstacle clearance with spawn margin
        assert not _collides_static(person.x, person.y, PERSON_RADIUS + SPAWN_STATIC_MARGIN, rmap)
        assert grid.is_world_point_free(person.x, person.y)

        # Outside padded parking zone
        in_pz = (px0 - PERSON_RADIUS) <= person.x <= (px1 + PERSON_RADIUS) and (
            py0 - PERSON_RADIUS
        ) <= person.y <= (py1 + PERSON_RADIUS)
        assert not in_pz

        # Minimum separation from existing people and robots
        for other in existing:
            assert (
                math.hypot(person.x - other.x, person.y - other.y)
                >= person.radius + other.radius + SPAWN_DYNAMIC_SEPARATION - 1e-9
            )
        for robot in robots:
            assert (
                math.hypot(person.x - robot.x, person.y - robot.y)
                >= person.radius + robot.radius + SPAWN_DYNAMIC_SEPARATION - 1e-9
            )

    # Pairwise separation among newly spawned people
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            p1, p2 = people[i], people[j]
            assert (
                math.hypot(p1.x - p2.x, p1.y - p2.y)
                >= p1.radius + p2.radius + SPAWN_DYNAMIC_SEPARATION - 1e-9
            )


def test_spawn_roaming_people_validation() -> None:
    rmap = _load_default_map()
    with pytest.raises(ValueError):
        spawn_roaming_people(-1, rmap)
    with pytest.raises(ValueError):
        spawn_roaming_people(True, rmap)  # type: ignore[arg-type]


def test_multi_second_random_walk_on_default_map() -> None:
    rmap = _load_default_map()
    rng = np.random.default_rng(2026)
    robots = [
        _MockRobot(x=6.5, y=8.0, radius=ROBOT_RADIUS),
        _MockRobot(x=12.8, y=8.0, radius=ROBOT_RADIUS),
    ]
    people = spawn_roaming_people(10, rmap, robots=robots, rng=rng)
    assert len(people) == 10

    prev_positions = [(p.x, p.y) for p in people]
    traveled = [0.0 for _ in people]

    for _ in range(200):  # 200 * 0.05s = 10s
        step_all_people(people, SIM_DT, rmap, robots=robots, rng=rng)
        for idx, person in enumerate(people):
            step_dist = math.hypot(
                person.x - prev_positions[idx][0],
                person.y - prev_positions[idx][1],
            )
            traveled[idx] += step_dist
            prev_positions[idx] = (person.x, person.y)

            speed = math.hypot(person.vx, person.vy)
            assert ROAMING_SPEED_MIN - 1e-9 <= speed <= ROAMING_SPEED_MAX + 1e-9
            assert person.radius <= person.x <= rmap.width - person.radius
            assert person.radius <= person.y <= rmap.height - person.radius
            assert not _collides_static(person.x, person.y, person.radius, rmap)

            for robot in robots:
                assert (
                    math.hypot(person.x - robot.x, person.y - robot.y)
                    >= person.radius + robot.radius + ROAMING_ROBOT_CLEARANCE - 1e-9
                )

    for dist in traveled:
        assert dist > 0.5


def test_roaming_head_on_wall_and_robot_bounce() -> None:
    rmap = RestaurantMap(width=10.0, height=10.0, resolution=0.1)
    rmap.walls.append(Wall(x=5.0, y=0.0, w=0.5, h=10.0))

    # Head-on into wall at x=5.0
    rng_wall = np.random.default_rng(7)
    person_wall = Person(
        id="R_WALL",
        x=4.74,
        y=5.0,
        radius=PERSON_RADIUS,
        vx=0.5,
        vy=0.0,
        speed=0.5,
        is_roaming=True,
    )
    # Place just outside contact (5.0 - 0.25 = 4.75); moving +0.5 * 0.05 = +0.025 crosses 4.75
    step_roaming_person(person_wall, SIM_DT, rmap, rng=rng_wall, turn_prob_per_sec=0.0)
    assert not _collides_static(person_wall.x, person_wall.y, person_wall.radius, rmap)
    assert person_wall.x <= 4.75
    assert person_wall.vx < 0.0
    assert math.hypot(person_wall.vx, person_wall.vy) == pytest.approx(0.5)

    # Head-on into a robot in open space
    open_map = RestaurantMap(width=10.0, height=10.0, resolution=0.1)
    robot = _MockRobot(x=5.55, y=5.0, radius=ROBOT_RADIUS)
    # Clearance threshold = 0.25 + 0.25 + 0.05 = 0.55; person at x=4.99 moving +x hits threshold
    rng_robot = np.random.default_rng(11)
    person_robot = Person(
        id="R_ROBOT",
        x=4.99,
        y=5.0,
        radius=PERSON_RADIUS,
        vx=0.6,
        vy=0.0,
        speed=0.6,
        is_roaming=True,
    )
    step_roaming_person(
        person_robot,
        SIM_DT,
        open_map,
        robots=[robot],
        rng=rng_robot,
        turn_prob_per_sec=0.0,
    )
    assert (
        math.hypot(person_robot.x - robot.x, person_robot.y - robot.y)
        >= person_robot.radius + robot.radius + ROAMING_ROBOT_CLEARANCE - 1e-9
    )
    assert math.hypot(person_robot.vx, person_robot.vy) == pytest.approx(0.6)
    assert person_robot.vx < 0.6  # Heading deflected/reversed away from robot


def test_roaming_boxed_in_reverses_heading_in_place() -> None:
    # Tight 0.52m x 0.52m box leaves only 0.01m freedom around center for radius 0.25
    tiny_map = RestaurantMap(width=0.52, height=0.52, resolution=0.1)
    person = Person(
        id="R_BOXED",
        x=0.26,
        y=0.26,
        radius=0.25,
        vx=0.5,
        vy=0.0,
        speed=0.5,
        is_roaming=True,
    )
    step_roaming_person(
        person,
        0.1,  # step size 0.05m exceeds available 0.01m clearance in every direction
        tiny_map,
        rng=np.random.default_rng(0),
        turn_prob_per_sec=0.0,
    )
    assert person.x == pytest.approx(0.26)
    assert person.y == pytest.approx(0.26)
    assert person.vx == pytest.approx(-0.5)
    assert person.vy == pytest.approx(0.0)


def test_step_customer_person_multi_waypoint_arrival() -> None:
    rmap = _load_default_map()
    customer = Person(
        id="CUST_1",
        x=10.0,
        y=1.2,
        radius=PERSON_RADIUS,
        speed=0.7,
        state=PersonState.ENTERING,
        is_roaming=False,
        path=[
            Point2D(10.0, 3.0),
            Point2D(12.8, 3.0),
            Point2D(12.8, 8.0),
        ],
    )
    assert CUSTOMER_SPEED_MIN <= customer.speed <= CUSTOMER_SPEED_MAX

    arrived = False
    for _ in range(350):
        arrived = step_customer_person(customer, SIM_DT, rmap)
        assert not _collides_static(customer.x, customer.y, customer.radius, rmap)
        assert math.hypot(customer.vx, customer.vy) <= customer.speed + 1e-9
        if arrived:
            break

    assert arrived is True
    assert customer.path == []
    assert customer.vx == pytest.approx(0.0)
    assert customer.vy == pytest.approx(0.0)
    assert math.hypot(customer.x - 12.8, customer.y - 8.0) <= 0.15 + 1e-6


def test_step_customer_person_deflects_around_robot_and_person_obstacles() -> None:
    rmap = RestaurantMap(width=14.0, height=10.0, resolution=0.1)
    customer = Person(
        id="CUST_SF",
        x=2.0,
        y=5.0,
        radius=PERSON_RADIUS,
        speed=0.65,
        state=PersonState.ENTERING,
        is_roaming=False,
        path=[Point2D(11.0, 5.0)],
    )
    robot_obstacle = _MockRobot(x=5.0, y=5.0, radius=ROBOT_RADIUS)
    person_obstacle = Person(
        id="OTHER_P",
        x=8.0,
        y=5.05,
        radius=PERSON_RADIUS,
        speed=0.0,
        state=PersonState.SEATED_WAITING,
        is_roaming=False,
    )

    max_lateral_dev = 0.0
    min_robot_dist = float("inf")
    min_person_dist = float("inf")
    arrived = False

    for _ in range(400):
        arrived = step_customer_person(
            customer,
            SIM_DT,
            rmap,
            other_people=[customer, person_obstacle],
            robots=[robot_obstacle],
        )
        max_lateral_dev = max(max_lateral_dev, abs(customer.y - 5.0))
        min_robot_dist = min(
            min_robot_dist,
            math.hypot(customer.x - robot_obstacle.x, customer.y - robot_obstacle.y),
        )
        min_person_dist = min(
            min_person_dist,
            math.hypot(customer.x - person_obstacle.x, customer.y - person_obstacle.y),
        )
        assert math.hypot(customer.vx, customer.vy) <= customer.speed + 1e-9
        if arrived:
            break

    assert arrived is True
    assert max_lateral_dev > 0.25
    assert min_robot_dist > PERSON_RADIUS + ROBOT_RADIUS * 0.5
    assert min_person_dist > PERSON_RADIUS + person_obstacle.radius * 0.5


def test_step_customer_person_static_fallback_and_step_all_people_states() -> None:
    # 1. Social force pushing customer toward a wall must fall back to pure path-following
    corridor_map = RestaurantMap(width=10.0, height=10.0, resolution=0.1)
    corridor_map.walls.append(Wall(x=0.0, y=4.0, w=10.0, h=0.2))  # Wall top edge at y = 4.2
    # Customer walks east right next to the wall (y = 4.46, clearance = 0.01m)
    customer_near_wall = Person(
        id="CUST_WALL",
        x=2.0,
        y=4.46,
        radius=PERSON_RADIUS,
        speed=0.7,
        state=PersonState.ENTERING,
        path=[Point2D(8.0, 4.46)],
    )
    # Robot just north pushes social force southward (-y) into the wall
    robot_north = _MockRobot(x=2.3, y=5.0, radius=ROBOT_RADIUS)
    arrived = step_customer_person(
        customer_near_wall,
        SIM_DT,
        corridor_map,
        robots=[robot_north],
    )
    assert arrived is False
    assert not _collides_static(
        customer_near_wall.x,
        customer_near_wall.y,
        customer_near_wall.radius,
        corridor_map,
    )
    assert customer_near_wall.x > 2.0
    assert customer_near_wall.y == pytest.approx(4.46)

    # 2. step_all_people advances roaming and ENTERING/EXITING, leaving SEATED/EATING/EXITED fixed
    rmap = _load_default_map()
    seated = Person(
        id="C_SEATED",
        x=11.2,
        y=11.3,
        speed=0.6,
        state=PersonState.SEATED_WAITING,
        path=[Point2D(10.0, 1.0)],
    )
    eating = Person(
        id="C_EATING",
        x=8.0,
        y=9.7,
        speed=0.6,
        state=PersonState.EATING,
        path=[Point2D(10.0, 1.0)],
    )
    exited = Person(
        id="C_EXITED",
        x=10.0,
        y=0.5,
        speed=0.6,
        state=PersonState.EXITED,
        path=[Point2D(10.0, 3.0)],
    )
    exiting = Person(
        id="C_EXITING",
        x=8.0,
        y=11.3,  # Starting right on Table 1 chair 0
        speed=0.6,
        state=PersonState.EXITING,
        target_table_id=1,
        chair_index=0,
        path=[Point2D(8.0, 12.2)],
    )
    roamer = Person(
        id="ROAM_99",
        x=10.0,
        y=2.5,
        vx=0.5,
        vy=0.0,
        speed=0.5,
        is_roaming=True,
    )

    step_all_people(
        [seated, eating, exited, exiting, roamer],
        SIM_DT,
        rmap,
        rng=np.random.default_rng(42),
    )

    assert (seated.x, seated.y) == (11.2, 11.3)
    assert (eating.x, eating.y) == (8.0, 9.7)
    assert (exited.x, exited.y) == (10.0, 0.5)
    # Exiting customer ignored own chair and moved north toward (8.0, 12.2)
    assert exiting.y > 11.3
    # Roaming person moved
    assert math.hypot(roamer.x - 10.0, roamer.y - 2.5) > 0.0


def test_customer_group_seats_cleanly_on_four_chair_vie_restaurant_table() -> None:
    from core.customer_flow import CustomerFlowManager
    from core.occupancy_grid import GlobalOccupancyGrid

    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    grid = GlobalOccupancyGrid(rmap)
    flow = CustomerFlowManager(rmap, grid, rng=np.random.default_rng(7))
    group = flow.spawn_group_for_table(18, group_size=4, entrance_id="E1")
    assert group is not None

    for _ in range(800):
        step_all_people(flow.active_people(), SIM_DT, rmap)
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: False)
        if not group.pending_spawns and all(
            m.state == PersonState.SEATED_WAITING for m in group.members
        ):
            break

    assert not group.pending_spawns
    assert len(group.members) == 4
    assert all(m.state == PersonState.SEATED_WAITING for m in group.members)


@pytest.mark.parametrize(
    "map_rel_path",
    ["config/maps/default_map.json", "config/maps/vie_restaurant.json"],
)
def test_all_tables_enter_eat_exit_and_reopen_without_getting_stuck(map_rel_path: str) -> None:
    from core.customer_flow import CustomerFlowManager
    from core.occupancy_grid import GlobalOccupancyGrid

    rmap = load_map(Path(map_rel_path))
    grid = GlobalOccupancyGrid(rmap)

    for table in rmap.tables:
        if not table.chairs:
            continue
        flow = CustomerFlowManager(rmap, grid, rng=np.random.default_rng(table.id + 10))
        grp = flow.spawn_group_for_table(
            table.id,
            group_size=len(table.chairs),
            eating_time=0.2,
        )
        assert grp is not None

        for _ in range(1200):
            flow.step(SIM_DT, table_ready_to_eat=lambda _tid: True)
            step_all_people(flow.active_people(), SIM_DT, rmap)
            if not flow.is_table_occupied(table.id):
                break

        assert not flow.is_table_occupied(table.id), (
            f"{map_rel_path} table {table.id} remained occupied: "
            f"{[(m.chair_index, m.state.value, round(m.x, 2), round(m.y, 2)) for m in grp.members]}"
        )

        # Verify a second group can enter the same table right after the first group exits.
        grp2 = flow.spawn_group_for_table(table.id, group_size=1, eating_time=0.2)
        assert grp2 is not None


def test_customer_does_not_walk_through_stationary_or_headon_robot() -> None:
    rmap = load_map(Path("config/maps/default_map.json"))
    robot = _MockRobot(x=10.0, y=2.0, radius=ROBOT_RADIUS)
    customer = Person(
        id="CUST_AVOID",
        x=8.0,
        y=2.0,
        radius=PERSON_RADIUS,
        speed=0.7,
        state=PersonState.EXITING,
        is_roaming=False,
        path=[Point2D(12.0, 2.0)],
    )

    arrived = False
    for _ in range(200):
        arrived = step_customer_person(customer, SIM_DT, rmap, robots=[robot])
        dist = math.hypot(customer.x - robot.x, customer.y - robot.y)
        assert dist >= customer.radius + robot.radius - 1e-6
        if arrived:
            break

    assert arrived
    assert customer.x > 11.8


def test_roaming_person_steers_around_robot_without_triggering_emergency_stop() -> None:
    from core.models import SAFETY_BRAKE_DISTANCE

    rmap = load_map(Path("config/maps/default_map.json"))
    robot = _MockRobot(x=10.0, y=2.0, radius=ROBOT_RADIUS)
    roamer = Person(
        id="ROAM_AVOID",
        x=8.2,
        y=2.0,
        radius=PERSON_RADIUS,
        vx=0.5,
        vy=0.0,
        speed=0.5,
        is_roaming=True,
    )
    rng = np.random.default_rng(77)

    for _ in range(120):
        step_roaming_person(roamer, SIM_DT, rmap, robots=[robot], rng=rng, turn_prob_per_sec=0.0)
        surface_dist_to_robot = math.hypot(roamer.x - robot.x, roamer.y - robot.y) - roamer.radius
        assert surface_dist_to_robot > SAFETY_BRAKE_DISTANCE


def test_customer_headon_avoidance_is_smooth_without_sign_flip_oscillation() -> None:
    rmap = load_map(Path("config/maps/default_map.json"))
    robot = _MockRobot(x=10.0, y=2.0, radius=ROBOT_RADIUS)
    customer = Person(
        id="CUST_SMOOTH",
        x=7.8,
        y=2.0,
        radius=PERSON_RADIUS,
        speed=0.7,
        state=PersonState.EXITING,
        is_roaming=False,
        path=[Point2D(8.5, 2.0), Point2D(9.5, 2.0), Point2D(10.5, 2.0), Point2D(12.2, 2.0)],
    )

    vy_signs: list[int] = []
    for _ in range(160):
        arrived = step_customer_person(customer, SIM_DT, rmap, robots=[robot])
        if abs(customer.vy) > 0.05:
            sign = 1 if customer.vy > 0.0 else -1
            if not vy_signs or vy_signs[-1] != sign:
                vy_signs.append(sign)
        if arrived:
            break

    # Going around one side of the robot may curve out then back in (at most 2 sign changes),
    # never rapid frame-by-frame left-right oscillation.
    sign_flips = max(0, len(vy_signs) - 1)
    assert sign_flips <= 2
    assert customer.x > 11.8


def test_customer_replans_around_robot_blocking_narrow_aisle() -> None:
    from core.customer_flow import CustomerFlowManager
    from core.occupancy_grid import GlobalOccupancyGrid

    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    grid = GlobalOccupancyGrid(rmap)
    flow = CustomerFlowManager(rmap, grid, rng=np.random.default_rng(305))

    # Spawn a 1-person group at T20 and let them finish eating.
    grp = flow.spawn_group_for_table(20, group_size=1, entrance_id="E1", eating_time=0.1)
    assert grp is not None
    for _ in range(400):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: True)
        step_all_people(flow.active_people(), SIM_DT, rmap)
        if grp.is_exiting:
            break
    assert grp.is_exiting
    member = grp.members[0]

    # Place a stationary robot blocking the narrow aisle on the right side of T20 (x=13.7, y=2.6).
    blocker = _MockRobot(x=13.7, y=2.6, radius=ROBOT_RADIUS)
    # Force member into that blocked right-side aisle heading down toward the blocker.
    member.x, member.y = 13.7, 3.3
    member.path = [Point2D(13.7, 2.0), Point2D(10.5, 0.8)]

    for _ in range(600):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: True, robots=[blocker])
        step_all_people(flow.active_people(), SIM_DT, rmap, robots=[blocker])
        if not flow.is_table_occupied(20):
            break

    assert not flow.is_table_occupied(20)
    assert member.state == PersonState.EXITED


def test_stuck_customer_can_squeeze_between_t16_and_t17_chairs() -> None:
    from core.customer_flow import CustomerFlowManager
    from core.occupancy_grid import GlobalOccupancyGrid

    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    grid = GlobalOccupancyGrid(rmap)
    flow = CustomerFlowManager(rmap, grid, rng=np.random.default_rng(306))

    grp = flow.spawn_group_for_table(16, group_size=1, entrance_id="E1", eating_time=0.1)
    assert grp is not None
    for _ in range(400):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: True)
        step_all_people(flow.active_people(), SIM_DT, rmap)
        if grp.is_exiting:
            break
    assert grp.is_exiting
    member = grp.members[0]

    # Mirror the screenshot: R3 blocks the aisle below (9.1, 2.7), another robot blocks left (8.3, 3.7).
    r3 = _MockRobot(x=9.1, y=2.7, radius=ROBOT_RADIUS)
    r_left = _MockRobot(x=8.3, y=3.7, radius=ROBOT_RADIUS)
    member.x, member.y = 9.2, 3.7
    member.path = [Point2D(9.1, 3.0), Point2D(10.5, 0.8)]

    crossed_t16_t17_gap = False
    for _ in range(600):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: True, robots=[r3, r_left])
        step_all_people(flow.active_people(), SIM_DT, rmap, robots=[r3, r_left])
        if member.x > 10.2 and 3.3 <= member.y <= 3.8:
            crossed_t16_t17_gap = True
        if not flow.is_table_occupied(16):
            break

    assert crossed_t16_t17_gap
    assert not flow.is_table_occupied(16)
    assert member.state == PersonState.EXITED


def test_customer_escapes_headon_robot_between_seated_tables_t13_t14() -> None:
    from core.customer_flow import CustomerFlowManager
    from core.occupancy_grid import GlobalOccupancyGrid

    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    grid = GlobalOccupancyGrid(rmap)
    flow = CustomerFlowManager(rmap, grid, rng=np.random.default_rng(307))

    # Seat customers on T13 and T14 so purple seated people flank the T13-T14 gap.
    t13_grp = flow.spawn_group_for_table(13, group_size=3, entrance_id="E1", eating_time=20.0)
    t14_grp = flow.spawn_group_for_table(14, group_size=2, entrance_id="E1", eating_time=20.0)
    assert t13_grp is not None and t14_grp is not None
    for _ in range(800):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: False)
        step_all_people(flow.active_people(), SIM_DT, rmap)
        if (
            not t13_grp.pending_spawns
            and not t14_grp.pending_spawns
            and all(m.state == PersonState.SEATED_WAITING for m in t13_grp.members)
            and all(m.state == PersonState.SEATED_WAITING for m in t14_grp.members)
        ):
            break

    # Spawn a new ENTERING customer heading to T13's 4th chair, blocked right above by R35.
    t13 = next(t for t in rmap.tables if t.id == 13)
    c4 = t13.chairs[3]
    ent = Person(
        id="CUST_T13_4",
        x=6.6,
        y=3.6,
        radius=PERSON_RADIUS,
        speed=0.65,
        state=PersonState.ENTERING,
        target_table_id=13,
        chair_index=3,
        path=[Point2D(6.5, 4.3), Point2D(c4.x, c4.y)],
    )
    # Attach to t13_grp so CustomerFlowManager monitors stuck & replanning for ent.
    t13_grp.members.append(ent)
    r35 = _MockRobot(x=6.4, y=4.15, radius=ROBOT_RADIUS)

    for _ in range(500):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: False, robots=[r35])
        step_all_people(flow.active_people(), SIM_DT, rmap, robots=[r35])
        if ent.state == PersonState.SEATED_WAITING:
            break

    assert ent.state == PersonState.SEATED_WAITING


def test_exiting_customer_never_enters_table_bounds_when_blocked() -> None:
    from core.customer_flow import CustomerFlowManager
    from core.occupancy_grid import GlobalOccupancyGrid

    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    grid = GlobalOccupancyGrid(rmap)
    flow = CustomerFlowManager(rmap, grid, rng=np.random.default_rng(308))

    grp = flow.spawn_group_for_table(19, group_size=2, entrance_id="E1", eating_time=0.1)
    assert grp is not None
    for _ in range(600):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: True)
        step_all_people(flow.active_people(), SIM_DT, rmap)
        if grp.is_exiting:
            break
    assert grp.is_exiting

    # Place robots blocking the right aisle of T19 (like R5, R6 in the screenshot).
    r5 = _MockRobot(x=13.5, y=4.9, radius=ROBOT_RADIUS)
    r6 = _MockRobot(x=13.5, y=4.3, radius=ROBOT_RADIUS)
    t19 = next(t for t in rmap.tables if t.id == 19)
    x0, y0, x1, y1 = t19.bounds

    for _ in range(800):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: True, robots=[r5, r6])
        step_all_people(flow.active_people(), SIM_DT, rmap, robots=[r5, r6])
        for m in grp.members:
            if m.state == PersonState.EXITING:
                assert not (x0 < m.x < x1 and y0 < m.y < y1), (
                    f"Exiting customer {m.id} entered T19 bounds at ({m.x:.2f}, {m.y:.2f})"
                )
        if not flow.is_table_occupied(19):
            break

    assert not flow.is_table_occupied(19)


def test_group_of_4_customers_replans_together_when_corridor_blocked_by_robot() -> None:
    from core.customer_flow import CustomerFlowManager
    from core.occupancy_grid import GlobalOccupancyGrid

    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    grid = GlobalOccupancyGrid(rmap)
    flow = CustomerFlowManager(rmap, grid, rng=np.random.default_rng(309))

    # Group of 4 ENTERING from E2 heading to T15, blocked in the 1.2m bottom corridor by R6.
    grp = flow.spawn_group_for_table(15, group_size=4, entrance_id="E2", eating_time=5.0)
    assert grp is not None
    r6 = _MockRobot(x=6.2, y=0.8, radius=ROBOT_RADIUS)

    for _ in range(1200):
        flow.step(SIM_DT, table_ready_to_eat=lambda _tid: False, robots=[r6])
        step_all_people(flow.active_people(), SIM_DT, rmap, robots=[r6])
        if (
            not grp.pending_spawns
            and len(grp.members) == 4
            and all(m.state == PersonState.SEATED_WAITING for m in grp.members)
        ):
            break

    assert not grp.pending_spawns
    assert len(grp.members) == 4
    assert all(m.state == PersonState.SEATED_WAITING for m in grp.members)
