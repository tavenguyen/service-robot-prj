"""Dynamic people simulation: roaming random walk and customer path-following with social force."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from core.models import (
    PERSON_RADIUS,
    ROAMING_SPEED_MAX,
    ROAMING_SPEED_MIN,
    ROBOT_RADIUS,
    Person,
    PersonState,
    RestaurantMap,
    _require_non_empty_str,
    _require_non_negative_finite,
)
from core.occupancy_grid import GlobalOccupancyGrid

SPAWN_STATIC_MARGIN: float = 0.05
SPAWN_DYNAMIC_SEPARATION: float = 0.15
ROAMING_ROBOT_CLEARANCE: float = 0.05
ROAMING_MAX_BOUNCE_SAMPLES: int = 16
ROAMING_TURN_PERTURBATION: float = 0.8
SOCIAL_FORCE_RANGE: float = 0.9
SOCIAL_FORCE_GAIN: float = 0.25
SOCIAL_FORCE_TANGENTIAL_WEIGHT: float = 0.65
SOCIAL_FORCE_MAX_RATIO: float = 0.85
ROBOT_SOCIAL_FORCE_RANGE: float = 1.6
ROBOT_SOCIAL_FORCE_GAIN: float = 0.45
ROBOT_SOCIAL_FORCE_TANGENTIAL_WEIGHT: float = 1.15
ROBOT_SOCIAL_FORCE_MAX_RATIO: float = 1.25
CUSTOMER_ROBOT_CLEARANCE: float = 0.08
ROBOT_LOOKAHEAD_SEC: float = 0.35
CUSTOMER_VEL_SMOOTH_RATE: float = 8.0
ROAMING_MAX_STEER_RATE: float = 2.8
TANGENTIAL_HYSTERESIS_BAND: float = 0.15
CHAIR_SHOULDER_MARGIN: float = 0.04
TABLE_SHOULDER_MARGIN: float = 0.02
IGNORE_CHAIR_TOLERANCE: float = 0.05
_SPAWN_RANDOM_ATTEMPTS: int = 2000


def _robot_pose_and_radius(robot: Any) -> tuple[float, float, float]:
    """Extract (x, y, radius) from a robot or circular obstacle object."""
    rx = float(robot.x)
    ry = float(robot.y)
    radius = getattr(robot, "radius", None)
    if radius is None:
        radius = getattr(robot, "r", ROBOT_RADIUS)
    return rx, ry, float(radius)


def _robot_world_velocity(robot: Any) -> tuple[float, float]:
    """Extract world-frame (vx, vy) from an OmniRobot or return (0, 0) if unavailable."""
    vx = float(getattr(robot, "vx", 0.0))
    vy = float(getattr(robot, "vy", 0.0))
    if abs(vx) <= 1e-9 and abs(vy) <= 1e-9:
        return 0.0, 0.0
    theta = float(getattr(robot, "theta", 0.0))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    return vx * cos_t - vy * sin_t, vx * sin_t + vy * cos_t


def _min_robot_clearance(
    x: float,
    y: float,
    radius: float,
    robots: Sequence[Any],
    clearance: float,
) -> float:
    """Return signed minimum clearance from circle (x, y, radius) to all robots."""
    min_clear = math.inf
    for robot in robots:
        rx, ry, r_radius = _robot_pose_and_radius(robot)
        clear = math.hypot(x - rx, y - ry) - (radius + r_radius + clearance)
        if clear < min_clear:
            min_clear = clear
    return min_clear


def _aabb_distance(
    x: float,
    y: float,
    bounds: tuple[float, float, float, float],
) -> float:
    """Return Euclidean distance from point (x, y) to AABB (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = bounds
    closest_x = min(max(x, x0), x1)
    closest_y = min(max(y, y0), y1)
    return math.hypot(x - closest_x, y - closest_y)


def _circle_intersects_aabb(
    x: float,
    y: float,
    radius: float,
    bounds: tuple[float, float, float, float],
) -> bool:
    """Return True if circle (x, y, radius) strictly overlaps AABB (x0, y0, x1, y1)."""
    return _aabb_distance(x, y, bounds) < radius


def _min_static_clearance(
    x: float,
    y: float,
    radius: float,
    rmap: RestaurantMap,
    *,
    ignore_chair_pos: tuple[float, float] | None = None,
    chair_margin: float = 0.0,
    table_margin: float = 0.0,
    ignore_all_chairs: bool = False,
) -> float:
    """Return signed minimum clearance from circle (x, y, radius) to map bounds and static obstacles."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(radius)) or radius < 0.0:
        return -math.inf

    min_clear = min(x, rmap.width - x, y, rmap.height - y) - radius

    for wall in rmap.walls:
        clear = _aabb_distance(x, y, wall.bounds) - radius
        if clear < min_clear:
            min_clear = clear

    eff_table_r = max(0.0, radius - table_margin)
    for table in rmap.tables:
        clear = _aabb_distance(x, y, table.bounds) - eff_table_r
        if clear < min_clear:
            min_clear = clear
        if not ignore_all_chairs:
            for chair in table.chairs:
                if (
                    ignore_chair_pos is not None
                    and math.hypot(chair.x - ignore_chair_pos[0], chair.y - ignore_chair_pos[1])
                    <= IGNORE_CHAIR_TOLERANCE
                ):
                    continue
                eff_chair_r = max(0.0, chair.r - chair_margin)
                clear = math.hypot(x - chair.x, y - chair.y) - (eff_chair_r + radius)
                if clear < min_clear:
                    min_clear = clear

    return min_clear


def _collides_static(
    x: float,
    y: float,
    radius: float,
    rmap: RestaurantMap,
    *,
    ignore_chair_pos: tuple[float, float] | None = None,
    chair_margin: float = 0.0,
    table_margin: float = 0.0,
    ignore_all_chairs: bool = False,
) -> bool:
    """Return True if circle (x, y, radius) collides with map bounds, walls, tables, or chairs."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(radius)) or radius < 0.0:
        return True
    if x < radius or x > rmap.width - radius or y < radius or y > rmap.height - radius:
        return True

    for wall in rmap.walls:
        if _circle_intersects_aabb(x, y, radius, wall.bounds):
            return True

    eff_table_r = max(0.0, radius - table_margin)
    for table in rmap.tables:
        if _circle_intersects_aabb(x, y, eff_table_r, table.bounds):
            return True
        if not ignore_all_chairs:
            for chair in table.chairs:
                if (
                    ignore_chair_pos is not None
                    and math.hypot(chair.x - ignore_chair_pos[0], chair.y - ignore_chair_pos[1])
                    <= IGNORE_CHAIR_TOLERANCE
                ):
                    continue
                eff_chair_r = max(0.0, chair.r - chair_margin)
                if math.hypot(x - chair.x, y - chair.y) < eff_chair_r + radius:
                    return True

    return False


def _in_padded_parking_zone(x: float, y: float, rmap: RestaurantMap, pad: float) -> bool:
    """Return True if (x, y) lies inside kitchen.parking_zone expanded by pad."""
    pz = rmap.kitchen.parking_zone
    if pz is None:
        return False
    x0, y0, x1, y1 = pz.bounds
    return (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad)


def _is_roaming_position_clear(
    x: float,
    y: float,
    person: Person,
    rmap: RestaurantMap,
    other_people: Sequence[Person],
    robots: Sequence[Any],
) -> bool:
    """Return True if a roaming person at (x, y) is clear of static obstacles, people, and robots."""
    if _collides_static(x, y, person.radius, rmap):
        return False

    for other in other_people:
        if (
            other is person
            or not other.is_active
            or other.state in (PersonState.SEATED_WAITING, PersonState.EATING)
        ):
            continue
        if math.hypot(x - other.x, y - other.y) < person.radius + other.radius:
            return False

    for robot in robots:
        rx, ry, r_radius = _robot_pose_and_radius(robot)
        if math.hypot(x - rx, y - ry) < person.radius + r_radius + ROAMING_ROBOT_CLEARANCE:
            return False

    return True


def spawn_roaming_people(
    count: int,
    rmap: RestaurantMap,
    global_grid: GlobalOccupancyGrid | None = None,
    *,
    existing_people: Sequence[Person] = (),
    robots: Sequence[Any] = (),
    rng: np.random.Generator | None = None,
    id_prefix: str = "ROAM",
) -> list[Person]:
    """Spawn `count` collision-free roaming Person agents outside the kitchen parking zone."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count must be a non-negative integer, got {count!r}")
    _require_non_empty_str(id_prefix, "id_prefix")

    if count == 0:
        return []

    generator = rng if rng is not None else np.random.default_rng()
    spawn_static_r = PERSON_RADIUS + SPAWN_STATIC_MARGIN
    min_x = spawn_static_r
    max_x = rmap.width - spawn_static_r
    min_y = spawn_static_r
    max_y = rmap.height - spawn_static_r
    if min_x >= max_x or min_y >= max_y:
        raise RuntimeError(
            f"Map ({rmap.width}m x {rmap.height}m) is too small to spawn roaming people"
        )

    robot_circles = [_robot_pose_and_radius(robot) for robot in robots]
    active_existing = [p for p in existing_people if p.is_active]
    used_ids = {p.id for p in existing_people}
    spawned: list[Person] = []

    def _is_valid_spawn(cx: float, cy: float) -> bool:
        if _collides_static(cx, cy, spawn_static_r, rmap):
            return False
        if global_grid is not None and not global_grid.is_world_point_free(cx, cy):
            return False
        if _in_padded_parking_zone(cx, cy, rmap, PERSON_RADIUS):
            return False
        for other in active_existing:
            if (
                math.hypot(cx - other.x, cy - other.y)
                < PERSON_RADIUS + other.radius + SPAWN_DYNAMIC_SEPARATION
            ):
                return False
        for other in spawned:
            if (
                math.hypot(cx - other.x, cy - other.y)
                < PERSON_RADIUS + other.radius + SPAWN_DYNAMIC_SEPARATION
            ):
                return False
        for rx, ry, r_radius in robot_circles:
            if math.hypot(cx - rx, cy - ry) < PERSON_RADIUS + r_radius + SPAWN_DYNAMIC_SEPARATION:
                return False
        return True

    fallback_candidates: list[tuple[float, float]] | None = None
    next_idx = 1

    for idx in range(count):
        chosen: tuple[float, float] | None = None
        for _ in range(_SPAWN_RANDOM_ATTEMPTS):
            cx = float(generator.uniform(min_x, max_x))
            cy = float(generator.uniform(min_y, max_y))
            if _is_valid_spawn(cx, cy):
                chosen = (cx, cy)
                break

        if chosen is None:
            if fallback_candidates is None:
                step = 0.25
                xs = np.arange(min_x, max_x + 1e-9, step, dtype=np.float64)
                ys = np.arange(min_y, max_y + 1e-9, step, dtype=np.float64)
                grid_pts = [(float(x), float(y)) for x in xs for y in ys]
                order = generator.permutation(len(grid_pts))
                fallback_candidates = [grid_pts[int(i)] for i in order]
            for cx, cy in fallback_candidates:
                if _is_valid_spawn(cx, cy):
                    chosen = (cx, cy)
                    break

        if chosen is None:
            raise RuntimeError(
                f"Unable to find valid spawn position for roaming person {idx + 1}/{count}"
            )

        while f"{id_prefix}_{next_idx}" in used_ids:
            next_idx += 1
        person_id = f"{id_prefix}_{next_idx}"
        used_ids.add(person_id)
        next_idx += 1

        speed = float(generator.uniform(ROAMING_SPEED_MIN, ROAMING_SPEED_MAX))
        heading = float(generator.uniform(0.0, 2.0 * math.pi))
        spawned.append(
            Person(
                id=person_id,
                x=chosen[0],
                y=chosen[1],
                radius=PERSON_RADIUS,
                vx=speed * math.cos(heading),
                vy=speed * math.sin(heading),
                speed=speed,
                is_roaming=True,
            )
        )

    return spawned


def step_roaming_person(
    person: Person,
    dt: float,
    rmap: RestaurantMap,
    *,
    other_people: Sequence[Person] = (),
    robots: Sequence[Any] = (),
    rng: np.random.Generator | None = None,
    turn_prob_per_sec: float = 0.25,
) -> None:
    """Advance a roaming Person by dt seconds using collision-checked random walk."""
    _require_non_negative_finite(dt, "dt")
    _require_non_negative_finite(turn_prob_per_sec, "turn_prob_per_sec")
    if dt == 0.0 or not person.is_roaming:
        return

    generator = rng if rng is not None else np.random.default_rng()
    speed = min(max(float(person.speed), ROAMING_SPEED_MIN), ROAMING_SPEED_MAX)
    person.speed = speed

    cur_speed = math.hypot(person.vx, person.vy)
    if cur_speed <= 1e-9:
        heading = float(generator.uniform(0.0, 2.0 * math.pi))
    else:
        heading = math.atan2(person.vy, person.vx)

    if turn_prob_per_sec > 0.0 and float(generator.random()) < min(1.0, turn_prob_per_sec * dt):
        heading += float(generator.uniform(-ROAMING_TURN_PERTURBATION, ROAMING_TURN_PERTURBATION))

    # Steer smoothly around nearby robots before hitting the hard clearance boundary.
    if robots:
        des_ux = math.cos(heading)
        des_uy = math.sin(heading)
        rep_vx, rep_vy = _compute_social_force(
            person,
            des_ux,
            des_uy,
            speed,
            other_people=(),
            robots=robots,
        )
        steer_vx = speed * des_ux + rep_vx
        steer_vy = speed * des_uy + rep_vy
        if math.hypot(steer_vx, steer_vy) > 1e-6:
            target_heading = math.atan2(steer_vy, steer_vx)
            diff = (target_heading - heading + math.pi) % (2.0 * math.pi) - math.pi
            max_step_turn = ROAMING_MAX_STEER_RATE * dt
            if abs(diff) > max_step_turn:
                heading += math.copysign(max_step_turn, diff)
            else:
                heading = target_heading

    person.vx = speed * math.cos(heading)
    person.vy = speed * math.sin(heading)

    nx = person.x + person.vx * dt
    ny = person.y + person.vy * dt
    if _is_roaming_position_clear(nx, ny, person, rmap, other_people, robots):
        person.x = nx
        person.y = ny
        return

    opposite = math.atan2(-person.vy, -person.vx)
    random_angles = generator.uniform(0.0, 2.0 * math.pi, size=ROAMING_MAX_BOUNCE_SAMPLES)
    if robots:
        # Prefer clear angles closest to the current heading for smooth detours around robots.
        candidate_angles = sorted(
            (float(a) for a in random_angles),
            key=lambda a: abs((a - heading + math.pi) % (2.0 * math.pi) - math.pi),
        )
    else:
        candidate_angles = [float(a) for a in random_angles]
    candidate_angles.append(opposite)

    for cand_angle in candidate_angles:
        cand_vx = speed * math.cos(cand_angle)
        cand_vy = speed * math.sin(cand_angle)
        cx = person.x + cand_vx * dt
        cy = person.y + cand_vy * dt
        if _is_roaming_position_clear(cx, cy, person, rmap, other_people, robots):
            person.vx = cand_vx
            person.vy = cand_vy
            person.x = cx
            person.y = cy
            return

    person.vx = -person.vx
    person.vy = -person.vy


def _compute_social_force(
    person: Person,
    goal_ux: float,
    goal_uy: float,
    step_speed: float,
    other_people: Sequence[Person],
    robots: Sequence[Any],
) -> tuple[float, float]:
    """Compute capped repulsive + tangential social force from nearby people and robots."""
    rep_vx = 0.0
    rep_vy = 0.0
    has_nearby_robot = False

    def _accumulate(
        ox: float,
        oy: float,
        obs_radius: float,
        *,
        force_range: float,
        gain: float,
        tan_weight: float,
    ) -> bool:
        nonlocal rep_vx, rep_vy
        rx = person.x - ox
        ry = person.y - oy
        dist = math.hypot(rx, ry)
        if dist >= force_range:
            return False

        if dist > 1e-6:
            ux = rx / dist
            uy = ry / dist
        else:
            ux = goal_uy
            uy = -goal_ux

        min_sep = person.radius + obs_radius
        max_gap = max(force_range - min_sep, 0.05)
        gap = max(dist - min_sep, 0.02)
        inv_term = max(0.0, (1.0 / gap) - (1.0 / max_gap))
        mag = gain * step_speed * inv_term

        rep_vx += mag * ux
        rep_vy += mag * uy

        ahead = (-ux) * goal_ux + (-uy) * goal_uy
        if ahead > 0.0:
            cross = goal_ux * (-uy) - goal_uy * (-ux)
            if abs(cross) <= TANGENTIAL_HYSTERESIS_BAND:
                cur_cross = goal_ux * person.vy - goal_uy * person.vx
                if cur_cross > 0.05:
                    tx, ty = -goal_uy, goal_ux
                else:
                    # Default to right-hand rule when nearly head-on.
                    tx, ty = goal_uy, -goal_ux
            elif cross > 0.0:
                tx, ty = goal_uy, -goal_ux
            else:
                tx, ty = -goal_uy, goal_ux
            tan_mag = tan_weight * mag * ahead
            rep_vx += tan_mag * tx
            rep_vy += tan_mag * ty
        return True

    for other in other_people:
        if (
            other is person
            or not other.is_active
            or other.state in (PersonState.SEATED_WAITING, PersonState.EATING)
        ):
            continue
        same_group = person.group_id is not None and other.group_id == person.group_id
        _accumulate(
            other.x,
            other.y,
            other.radius,
            force_range=0.58 if same_group else SOCIAL_FORCE_RANGE,
            gain=0.12 if same_group else SOCIAL_FORCE_GAIN,
            tan_weight=0.35 if same_group else SOCIAL_FORCE_TANGENTIAL_WEIGHT,
        )

    for robot in robots:
        rx, ry, r_radius = _robot_pose_and_radius(robot)
        rvx, rvy = _robot_world_velocity(robot)
        pred_x = rx + rvx * ROBOT_LOOKAHEAD_SEC
        pred_y = ry + rvy * ROBOT_LOOKAHEAD_SEC
        d_cur = math.hypot(person.x - rx, person.y - ry)
        d_pred = math.hypot(person.x - pred_x, person.y - pred_y)
        tx_r, ty_r = (pred_x, pred_y) if d_pred < d_cur else (rx, ry)
        if _accumulate(
            tx_r,
            ty_r,
            r_radius,
            force_range=ROBOT_SOCIAL_FORCE_RANGE,
            gain=ROBOT_SOCIAL_FORCE_GAIN,
            tan_weight=ROBOT_SOCIAL_FORCE_TANGENTIAL_WEIGHT,
        ):
            has_nearby_robot = True

    rep_norm = math.hypot(rep_vx, rep_vy)
    max_ratio = ROBOT_SOCIAL_FORCE_MAX_RATIO if has_nearby_robot else SOCIAL_FORCE_MAX_RATIO
    max_rep = max_ratio * step_speed
    if rep_norm > max_rep > 0.0:
        scale = max_rep / rep_norm
        rep_vx *= scale
        rep_vy *= scale

    return rep_vx, rep_vy


def step_customer_person(
    person: Person,
    dt: float,
    rmap: RestaurantMap,
    *,
    other_people: Sequence[Person] = (),
    robots: Sequence[Any] = (),
    arrival_tolerance: float = 0.15,
    ignore_chair_pos: tuple[float, float] | None = None,
) -> bool:
    """Advance an ENTERING/EXITING customer along person.path with light social force.

    Returns True when person.path becomes empty (arrived at destination).
    """
    _require_non_negative_finite(dt, "dt")
    _require_non_negative_finite(arrival_tolerance, "arrival_tolerance")

    while (
        person.path
        and math.hypot(person.path[0].x - person.x, person.path[0].y - person.y)
        <= arrival_tolerance
    ):
        person.path.pop(0)

    if not person.path:
        person.vx = 0.0
        person.vy = 0.0
        return True

    if dt == 0.0:
        return False

    # Prune waypoints that were passed laterally or are blocked by a robot while detouring.
    while len(person.path) > 1 and not (
        person.state == PersonState.ENTERING
        and ignore_chair_pos is not None
        and math.hypot(person.path[-1].x - person.x, person.path[-1].y - person.y) <= 1.8
    ):
        p0 = person.path[0]
        p1 = person.path[1]
        d_p0 = math.hypot(p0.x - person.x, p0.y - person.y)
        p0_blocked_by_robot = bool(robots) and d_p0 <= 1.4 and (
            _min_robot_clearance(p0.x, p0.y, person.radius, robots, CUSTOMER_ROBOT_CLEARANCE)
            < 0.10
        )
        if p0_blocked_by_robot:
            person.path.pop(0)
            continue
        if d_p0 > 0.55:
            break
        if (p0.x - person.x) * (p1.x - p0.x) + (p0.y - person.y) * (p1.y - p0.y) < 0.0:
            person.path.pop(0)
        else:
            break

    target = person.path[0]
    dx_goal = target.x - person.x
    dy_goal = target.y - person.y
    dist_goal = math.hypot(dx_goal, dy_goal)
    speed = float(person.speed)

    if dist_goal <= 1e-9 or speed <= 0.0:
        person.vx = 0.0
        person.vy = 0.0
        return False

    goal_ux = dx_goal / dist_goal
    goal_uy = dy_goal / dist_goal
    step_speed = min(speed, dist_goal / dt) if len(person.path) == 1 else speed
    des_vx = goal_ux * step_speed
    des_vy = goal_uy * step_speed

    final_goal = person.path[-1]
    dist_to_final = math.hypot(final_goal.x - person.x, final_goal.y - person.y)
    is_final_chair_approach = (
        person.state == PersonState.ENTERING
        and ignore_chair_pos is not None
        and math.hypot(final_goal.x - ignore_chair_pos[0], final_goal.y - ignore_chair_pos[1])
        <= IGNORE_CHAIR_TOLERANCE
        and (
            (len(person.path) == 1 and dist_to_final <= 1.2)
            or (len(person.path) == 2 and dist_to_final <= 0.65)
        )
    )
    is_initial_chair_departure = (
        person.state == PersonState.EXITING
        and ignore_chair_pos is not None
        and math.hypot(person.x - ignore_chair_pos[0], person.y - ignore_chair_pos[1]) <= 0.9
    )
    bypass_chair_table_collision = is_final_chair_approach

    if is_final_chair_approach or is_initial_chair_departure:
        rep_vx, rep_vy = 0.0, 0.0
    else:
        rep_vx, rep_vy = _compute_social_force(
            person,
            goal_ux,
            goal_uy,
            step_speed,
            other_people,
            robots,
        )

    vx = des_vx + rep_vx
    vy = des_vy + rep_vy
    v_norm = math.hypot(vx, vy)
    if v_norm > speed > 0.0:
        scale = speed / v_norm
        vx *= scale
        vy *= scale

    enforce_robot_clearance = bool(robots) and not (
        is_final_chair_approach and dist_to_final <= 0.6
    )

    if enforce_robot_clearance:
        # Project out inward velocity when skimming a robot's clearance shell for smooth gliding.
        for robot in robots:
            rx, ry, r_radius = _robot_pose_and_radius(robot)
            dx_r = person.x - rx
            dy_r = person.y - ry
            dist_r = math.hypot(dx_r, dy_r)
            shell_r = person.radius + r_radius + CUSTOMER_ROBOT_CLEARANCE
            if 1e-6 < dist_r <= shell_r + 0.12:
                nx_r = dx_r / dist_r
                ny_r = dy_r / dist_r
                vn = vx * nx_r + vy * ny_r
                if vn < 0.0:
                    vx -= vn * nx_r
                    vy -= vn * ny_r
                    if math.hypot(vx, vy) < 0.25 * step_speed:
                        t1x, t1y = -ny_r, nx_r
                        t2x, t2y = ny_r, -nx_r
                        if (t1x * person.vx + t1y * person.vy) >= (t2x * person.vx + t2y * person.vy):
                            tx_g, ty_g = t1x, t1y
                        else:
                            tx_g, ty_g = t2x, t2y
                        vx += 0.5 * step_speed * tx_g
                        vy += 0.5 * step_speed * ty_g

    if not bypass_chair_table_collision and math.hypot(person.vx, person.vy) > 1e-6:
        alpha = min(1.0, CUSTOMER_VEL_SMOOTH_RATE * dt)
        vx = (1.0 - alpha) * person.vx + alpha * vx
        vy = (1.0 - alpha) * person.vy + alpha * vy
        sm_norm = math.hypot(vx, vy)
        if sm_norm > 1e-6:
            target_spd = min(speed, max(math.hypot(des_vx, des_vy), sm_norm))
            vx = vx / sm_norm * target_spd
            vy = vy / sm_norm * target_spd

    def _is_step_allowed(cx: float, cy: float) -> bool:
        if enforce_robot_clearance:
            next_r_clear = _min_robot_clearance(
                cx, cy, person.radius, robots, CUSTOMER_ROBOT_CLEARANCE
            )
            if next_r_clear < 0.0:
                cur_r_clear = _min_robot_clearance(
                    person.x, person.y, person.radius, robots, CUSTOMER_ROBOT_CLEARANCE
                )
                if not (cur_r_clear < 0.0 and next_r_clear > cur_r_clear + 1e-9):
                    return False

        if bypass_chair_table_collision:
            # On final seating approach or initial chair departure, only enforce map bounds and walls
            # so the customer (R=0.25m) can step past a chair placed 0.20m from the table/next chair.
            if (
                cx < person.radius
                or cx > rmap.width - person.radius
                or cy < person.radius
                or cy > rmap.height - person.radius
            ):
                return False
            return not any(
                _circle_intersects_aabb(cx, cy, person.radius, wall.bounds)
                for wall in rmap.walls
            )
        eff_table_margin = CHAIR_SHOULDER_MARGIN if is_initial_chair_departure else TABLE_SHOULDER_MARGIN
        if not _collides_static(
            cx,
            cy,
            person.radius,
            rmap,
            ignore_chair_pos=ignore_chair_pos,
            chair_margin=CHAIR_SHOULDER_MARGIN,
            table_margin=eff_table_margin,
            ignore_all_chairs=is_initial_chair_departure,
        ):
            return True
        cur_clear = _min_static_clearance(
            person.x,
            person.y,
            person.radius,
            rmap,
            ignore_chair_pos=ignore_chair_pos,
            chair_margin=CHAIR_SHOULDER_MARGIN,
            table_margin=eff_table_margin,
            ignore_all_chairs=is_initial_chair_departure,
        )
        if cur_clear < 0.0:
            next_clear = _min_static_clearance(
                cx,
                cy,
                person.radius,
                rmap,
                ignore_chair_pos=ignore_chair_pos,
                chair_margin=CHAIR_SHOULDER_MARGIN,
                table_margin=eff_table_margin,
                ignore_all_chairs=is_initial_chair_departure,
            )
            return next_clear > cur_clear + 1e-9
        return False

    nx = person.x + vx * dt
    ny = person.y + vy * dt
    if _is_step_allowed(nx, ny):
        person.x = nx
        person.y = ny
        person.vx = vx
        person.vy = vy
    else:
        px = person.x + des_vx * dt
        py = person.y + des_vy * dt
        if _is_step_allowed(px, py):
            person.x = px
            person.y = py
            person.vx = des_vx
            person.vy = des_vy
        else:
            # Desired direction is also blocked (e.g. by a robot or wall): try tangential sidesteps.
            moved_sidestep = False
            des_angle = math.atan2(des_vy, des_vx)
            cur_cross = des_vx * person.vy - des_vy * person.vx
            if abs(cur_cross) > 0.05:
                sign_pref = 1.0 if cur_cross > 0.0 else -1.0
            else:
                cross_rep = des_vx * rep_vy - des_vy * rep_vx
                sign_pref = 1.0 if cross_rep >= 0.0 else -1.0
            for deg in (35.0, 65.0, 95.0, 125.0, 150.0, 180.0):
                for sign in (sign_pref, -sign_pref):
                    ang = des_angle + sign * math.radians(deg)
                    svx = step_speed * math.cos(ang)
                    svy = step_speed * math.sin(ang)
                    sx = person.x + svx * dt
                    sy = person.y + svy * dt
                    if _is_step_allowed(sx, sy):
                        person.x = sx
                        person.y = sy
                        person.vx = svx
                        person.vy = svy
                        moved_sidestep = True
                        break
                if moved_sidestep:
                    break
            if not moved_sidestep:
                person.vx = 0.0
                person.vy = 0.0

    while (
        person.path
        and math.hypot(person.path[0].x - person.x, person.path[0].y - person.y)
        <= arrival_tolerance
    ):
        person.path.pop(0)

    if not person.path:
        person.vx = 0.0
        person.vy = 0.0
        return True

    return False


def step_all_people(
    people: Sequence[Person],
    dt: float,
    rmap: RestaurantMap,
    *,
    robots: Sequence[Any] = (),
    rng: np.random.Generator | None = None,
) -> None:
    """Advance all roaming people and ENTERING/EXITING customers by dt seconds."""
    _require_non_negative_finite(dt, "dt")
    if dt == 0.0:
        return

    generator = rng if rng is not None else np.random.default_rng()
    tables_by_id = {table.id: table for table in rmap.tables}

    for person in people:
        if person.is_roaming:
            step_roaming_person(
                person,
                dt,
                rmap,
                other_people=people,
                robots=robots,
                rng=generator,
            )
        elif person.state in (PersonState.ENTERING, PersonState.EXITING):
            ignore_chair_pos: tuple[float, float] | None = None
            if person.target_table_id is not None and person.chair_index is not None:
                table = tables_by_id.get(person.target_table_id)
                if table is not None and 0 <= person.chair_index < len(table.chairs):
                    chair = table.chairs[person.chair_index]
                    ignore_chair_pos = (chair.x, chair.y)
            step_customer_person(
                person,
                dt,
                rmap,
                other_people=people,
                robots=robots,
                ignore_chair_pos=ignore_chair_pos,
            )
