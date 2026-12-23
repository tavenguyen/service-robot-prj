"""Customer group lifecycle manager (Entrance -> Table -> Eat -> Exit)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.global_planners import plan_astar
from core.models import (
    CUSTOMER_EATING_TIME_MAX,
    CUSTOMER_EATING_TIME_MIN,
    CUSTOMER_GROUP_MAX_SIZE,
    CUSTOMER_SPEED_MAX,
    CUSTOMER_SPEED_MIN,
    CUSTOMER_STAGGER_MAX,
    CUSTOMER_STAGGER_MIN,
    PERSON_RADIUS,
    PERSON_STUCK_PROGRESS_DIST,
    PERSON_STUCK_TIMEOUT,
    ROBOT_RADIUS,
    Chair,
    Entrance,
    Person,
    PersonState,
    Point2D,
    RestaurantMap,
    Table,
    _require_non_negative_finite,
    _require_positive_finite,
)
from core.occupancy_grid import GlobalOccupancyGrid

_CHAIR_ARRIVAL_TOLERANCE: float = 0.18
_MAX_SPAWN_JITTER: float = 0.15


@dataclass(slots=True)
class CustomerGroup:
    """Tracked group of customer Person agents assigned to a single table."""

    group_id: int
    table_id: int
    entrance_id: str
    chair_indices: list[int]
    members: list[Person] = field(default_factory=list)
    pending_spawns: list[int] = field(default_factory=list)
    spawn_timer: float = 0.0
    eating_time: float = 10.0
    remaining_eating_time: float = 10.0
    auto_order_on_seated: bool = False
    order_placed: bool = False
    is_eating: bool = False
    is_exiting: bool = False


class CustomerFlowManager:
    """Manages spawning, seating, eating, and exiting of customer groups."""

    def __init__(
        self,
        rmap: RestaurantMap,
        global_grid: GlobalOccupancyGrid,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.rmap: RestaurantMap = rmap
        self.global_grid: GlobalOccupancyGrid = global_grid
        self._person_grid: GlobalOccupancyGrid = GlobalOccupancyGrid(rmap, inflation_radius=0.22)
        self.rng: np.random.Generator = rng if rng is not None else np.random.default_rng()
        self.groups: dict[int, CustomerGroup] = {}
        self.table_to_group: dict[int, int] = {}
        self._tables_by_id: dict[int, Table] = {table.id: table for table in rmap.tables}
        self._entrances_by_id: dict[str, Entrance] = {e.id: e for e in rmap.entrances}
        self._next_group_id: int = 1
        self._next_person_idx: int = 1
        self.replan_count: int = 0
        self._static_chair_paths: dict[tuple[str, int, int], list[Point2D]] = {}

    def is_table_occupied(self, table_id: int) -> bool:
        """Return True if a customer group is currently assigned to table_id."""
        return table_id in self.table_to_group

    def available_table_ids(self) -> list[int]:
        """Return IDs of tables with >= 1 chair that are not currently occupied."""
        return [
            table.id
            for table in self.rmap.tables
            if table.chairs and table.id not in self.table_to_group
        ]

    def spawn_group_for_table(
        self,
        table_id: int,
        *,
        auto_order_on_seated: bool = False,
        group_size: int | None = None,
        entrance_id: str | None = None,
        eating_time: float | None = None,
    ) -> CustomerGroup | None:
        """Spawn a new customer group targeting table_id, or return None if unavailable."""
        table = self._tables_by_id.get(table_id)
        if table is None or self.is_table_occupied(table_id) or not table.chairs:
            return None
        if not self.rmap.entrances:
            return None

        max_k = min(len(table.chairs), CUSTOMER_GROUP_MAX_SIZE)
        if group_size is not None:
            if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
                raise ValueError(f"group_size must be an integer >= 1, got {group_size!r}")
            k = min(group_size, max_k)
        else:
            k = int(self.rng.integers(1, max_k + 1))

        if entrance_id is not None:
            entrance = self._entrances_by_id.get(entrance_id)
            if entrance is None:
                raise ValueError(f"Unknown entrance_id: {entrance_id!r}")
        else:
            ent_idx = int(self.rng.integers(0, len(self.rmap.entrances)))
            entrance = self.rmap.entrances[ent_idx]

        if eating_time is not None:
            _require_positive_finite(eating_time, "eating_time")
            eating_t = float(eating_time)
        else:
            eating_t = float(self.rng.uniform(CUSTOMER_EATING_TIME_MIN, CUSTOMER_EATING_TIME_MAX))

        chair_indices = list(range(k))
        pending_spawns = chair_indices[1:]
        spawn_timer = (
            float(self.rng.uniform(CUSTOMER_STAGGER_MIN, CUSTOMER_STAGGER_MAX))
            if pending_spawns
            else 0.0
        )

        group_id = self._next_group_id
        self._next_group_id += 1

        group = CustomerGroup(
            group_id=group_id,
            table_id=table_id,
            entrance_id=entrance.id,
            chair_indices=chair_indices,
            pending_spawns=pending_spawns,
            spawn_timer=spawn_timer,
            eating_time=eating_t,
            remaining_eating_time=eating_t,
            auto_order_on_seated=auto_order_on_seated,
        )

        self._spawn_member_for_chair(group, chair_indices[0], entrance)
        self.groups[group_id] = group
        self.table_to_group[table_id] = group_id
        return group

    def _spawn_member_for_chair(
        self,
        group: CustomerGroup,
        chair_idx: int,
        entrance: Entrance,
    ) -> Person:
        """Spawn a single Person at entrance and plan an A* path to their assigned chair."""
        center = entrance.center
        jitter_r = min(_MAX_SPAWN_JITTER, entrance.w * 0.2, entrance.h * 0.2)
        if jitter_r > 0.0:
            angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
            radius = float(self.rng.uniform(0.0, jitter_r))
            start = Point2D(
                center.x + radius * math.cos(angle),
                center.y + radius * math.sin(angle),
            )
        else:
            start = center

        table = self._tables_by_id[group.table_id]
        chair = table.chairs[chair_idx]
        chair_pt = Point2D(chair.x, chair.y)

        cache_key = (entrance.id, table.id, chair_idx)
        base_path = self._static_chair_paths.get(cache_key)
        if base_path is None:
            if self.global_grid.is_world_point_free(chair_pt.x, chair_pt.y):
                plan = plan_astar(self.global_grid, center, chair_pt, snap_goal_to_free=True)
                if plan.success and plan.path:
                    base_path = list(plan.path)
                else:
                    sw = table.service_waypoint
                    sw_plan = plan_astar(self.global_grid, center, sw, snap_goal_to_free=True)
                    base_path = list(sw_plan.path) if sw_plan.success and sw_plan.path else [sw]
                    base_path.extend(self._table_perimeter_approach(table, base_path[-1], chair_pt))
            else:
                sw = table.service_waypoint
                sw_plan = plan_astar(self.global_grid, center, sw, snap_goal_to_free=True)
                if sw_plan.success and sw_plan.path:
                    base_path = list(sw_plan.path)
                    base_path.extend(self._table_perimeter_approach(table, base_path[-1], chair_pt))
                else:
                    plan = plan_astar(self.global_grid, center, chair_pt, snap_goal_to_free=True)
                    if plan.success and plan.path:
                        base_path = list(plan.path)
                    else:
                        base_path = [sw]
                        base_path.extend(
                            self._table_perimeter_approach(table, base_path[-1], chair_pt)
                        )
            if not base_path or base_path[-1].distance_to(chair_pt) > 1e-6:
                base_path.append(chair_pt)
            self._static_chair_paths[cache_key] = base_path

        if base_path and start.distance_to(base_path[0]) <= 1e-6:
            path = list(base_path)
        else:
            path = [start, *base_path]
        if not path or path[-1].distance_to(chair_pt) > 1e-6:
            path.append(chair_pt)

        person_id = f"CUST_{self._next_person_idx}"
        self._next_person_idx += 1
        speed = float(self.rng.uniform(CUSTOMER_SPEED_MIN, CUSTOMER_SPEED_MAX))

        person = Person(
            id=person_id,
            x=start.x,
            y=start.y,
            radius=PERSON_RADIUS,
            speed=speed,
            state=PersonState.ENTERING,
            is_roaming=False,
            group_id=group.group_id,
            target_table_id=table.id,
            chair_index=chair_idx,
            eating_time=group.eating_time,
            remaining_eating_time=group.eating_time,
            path=path,
        )
        group.members.append(person)
        return person

    def _chair_departure_point(self, table: Table, chair: Chair) -> Point2D:
        """Compute a free clearance point outside the chair/table pocket."""
        x0, y0, x1, y1 = table.bounds
        edge_x = min(max(chair.x, x0), x1)
        edge_y = min(max(chair.y, y0), y1)
        dx = chair.x - edge_x
        dy = chair.y - edge_y
        norm = math.hypot(dx, dy)
        if norm <= 1e-6:
            dx = chair.x - table.x
            dy = chair.y - table.y
            norm = math.hypot(dx, dy)
        if norm <= 1e-6:
            ux, uy = 0.0, 1.0
        else:
            ux, uy = dx / norm, dy / norm

        margin = PERSON_RADIUS + 0.05
        # Prefer stepping radially outward from the table; if blocked (e.g. near a wall),
        # try tangential directions along the table side until a grid-free point is found.
        tx, ty = -uy, ux
        dirs = [
            (ux, uy),
            (tx, ty),
            (-tx, -ty),
            (tx - 0.15 * ux, ty - 0.15 * uy),
            (-tx - 0.15 * ux, -ty - 0.15 * uy),
        ]
        for dist in (0.55, 0.85, 1.25, 1.65):
            candidates: list[Point2D] = []
            for dir_x, dir_y in dirs:
                cx = min(max(chair.x + dir_x * dist, margin), self.rmap.width - margin)
                cy = min(max(chair.y + dir_y * dist, margin), self.rmap.height - margin)
                if self.global_grid.is_world_point_free(cx, cy):
                    candidates.append(Point2D(cx, cy))
            if candidates:
                sw = table.service_waypoint
                return min(candidates, key=lambda p: p.distance_to(sw))

        dep_x = min(max(chair.x + ux * 0.55, margin), self.rmap.width - margin)
        dep_y = min(max(chair.y + uy * 0.55, margin), self.rmap.height - margin)
        return Point2D(dep_x, dep_y)

    @staticmethod
    def _table_perimeter_approach(
        table: Table,
        from_pt: Point2D,
        to_pt: Point2D,
    ) -> list[Point2D]:
        """Add an outside corner waypoint if the segment crosses the table AABB."""
        pad = 0.45
        x0, y0, x1, y1 = table.bounds
        px0, py0, px1, py1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        if not (min(from_pt.x, to_pt.x) < x1 and max(from_pt.x, to_pt.x) > x0):
            return []
        if not (min(from_pt.y, to_pt.y) < y1 and max(from_pt.y, to_pt.y) > y0):
            return []
        corners = [
            Point2D(px0, py0),
            Point2D(px0, py1),
            Point2D(px1, py0),
            Point2D(px1, py1),
        ]
        best_corner = min(
            corners,
            key=lambda c: from_pt.distance_to(c) + c.distance_to(to_pt),
        )
        return [best_corner]

    def _nearest_entrance_to_table(self, table_id: int) -> Entrance | None:
        """Return the Entrance whose center is closest to the target table's center."""
        if not self.rmap.entrances:
            return None
        table = self._tables_by_id.get(table_id)
        if table is None:
            return self.rmap.entrances[0]
        tx, ty = table.x, table.y
        return min(
            self.rmap.entrances,
            key=lambda e: math.hypot(e.center.x - tx, e.center.y - ty),
        )

    @staticmethod
    def _update_member_stuck(member: Person, dt: float) -> bool:
        """Track translation progress for a moving customer; return True at PERSON_STUCK_TIMEOUT."""
        if member.stuck_anchor_x is None or member.stuck_anchor_y is None:
            member.stuck_anchor_x = member.x
            member.stuck_anchor_y = member.y
            member.stuck_timer = 0.0
            return False

        moved = math.hypot(member.x - member.stuck_anchor_x, member.y - member.stuck_anchor_y)
        if moved >= PERSON_STUCK_PROGRESS_DIST:
            member.stuck_anchor_x = member.x
            member.stuck_anchor_y = member.y
            member.stuck_timer = 0.0
            return False

        member.stuck_timer += dt
        if member.stuck_timer >= PERSON_STUCK_TIMEOUT:
            member.stuck_timer = 0.0
            return True
        return False

    def _replan_single_member(
        self,
        group: CustomerGroup,
        member: Person,
        robots: Sequence[Any],
    ) -> None:
        """Replan a single customer's A* path around blocking robots to find an alternate route."""
        goal: Point2D | None = None
        if member.state == PersonState.ENTERING:
            table = self._tables_by_id.get(group.table_id)
            if (
                table is not None
                and member.chair_index is not None
                and 0 <= member.chair_index < len(table.chairs)
            ):
                chair = table.chairs[member.chair_index]
                goal = Point2D(chair.x, chair.y)
        elif member.state == PersonState.EXITING:
            exit_entrance = self._entrances_by_id.get(group.entrance_id)
            if exit_entrance is not None:
                goal = exit_entrance.center

        if goal is None:
            return

        circles_wide: list[tuple[float, float, float]] = []
        circles_tight: list[tuple[float, float, float]] = []
        for r in robots:
            rx = float(r.x)
            ry = float(r.y)
            if math.hypot(rx - goal.x, ry - goal.y) <= 0.35:
                continue
            rad = float(getattr(r, "radius", ROBOT_RADIUS))
            dist_r = math.hypot(rx - member.x, ry - member.y)
            max_safe_r = max(0.05, dist_r - 0.02)
            circles_wide.append((rx, ry, min(rad + member.radius + 0.10, max_safe_r)))
            circles_tight.append((rx, ry, min(rad + member.radius + 0.02, max_safe_r)))

        grid_wide = (
            self.global_grid.with_extra_circles(circles_wide)
            if circles_wide
            else self.global_grid
        )
        plan = plan_astar(grid_wide, member.position, goal, snap_goal_to_free=True)

        person_grid_wide = (
            self._person_grid.with_extra_circles(circles_wide)
            if circles_wide
            else self._person_grid
        )
        person_plan = plan_astar(
            person_grid_wide, member.position, goal, snap_goal_to_free=True
        )
        if person_plan.success and (
            not plan.success or person_plan.path_length * 1.35 < plan.path_length
        ):
            plan = person_plan

        if not plan.success and circles_tight:
            grid_tight = self._person_grid.with_extra_circles(circles_tight)
            plan = plan_astar(grid_tight, member.position, goal, snap_goal_to_free=True)

        if plan.success and plan.path:
            path = list(plan.path)
            if path[-1].distance_to(goal) > 1e-6:
                path.append(goal)
            member.path = path
            member.stuck_anchor_x = member.x
            member.stuck_anchor_y = member.y
            member.stuck_timer = 0.0

    def _replan_blocked_member(
        self,
        group: CustomerGroup,
        member: Person,
        robots: Sequence[Any],
    ) -> None:
        """Replan a stuck customer and coordinate nearby same-group members to detour together."""
        self.replan_count += 1
        self._replan_single_member(group, member, robots)
        for other in group.members:
            if (
                other is member
                or other.state != member.state
                or math.hypot(other.x - member.x, other.y - member.y) > 2.0
            ):
                continue
            self._replan_single_member(group, other, robots)

    def step(
        self,
        dt: float,
        *,
        table_ready_to_eat: Callable[[int], bool],
        robots: Sequence[Any] = (),
    ) -> list[int]:
        """Advance all customer groups by dt seconds and return tables to auto-order."""
        _require_non_negative_finite(dt, "dt")
        tables_to_auto_order: list[int] = []

        for group in list(self.groups.values()):
            if dt > 0.0 and group.pending_spawns:
                group.spawn_timer -= dt
                entrance = self._entrances_by_id.get(group.entrance_id)
                if entrance is None and self.rmap.entrances:
                    entrance = self.rmap.entrances[0]
                while group.pending_spawns and group.spawn_timer <= 0.0:
                    next_chair_idx = group.pending_spawns.pop(0)
                    if entrance is not None:
                        self._spawn_member_for_chair(group, next_chair_idx, entrance)
                    if group.pending_spawns:
                        group.spawn_timer += float(
                            self.rng.uniform(CUSTOMER_STAGGER_MIN, CUSTOMER_STAGGER_MAX)
                        )
                    else:
                        group.spawn_timer = 0.0

            table = self._tables_by_id.get(group.table_id)
            for member in group.members:
                if member.state != PersonState.ENTERING:
                    continue
                if (
                    table is not None
                    and member.chair_index is not None
                    and 0 <= member.chair_index < len(table.chairs)
                ):
                    chair = table.chairs[member.chair_index]
                    dist_to_chair = math.hypot(member.x - chair.x, member.y - chair.y)
                    if not member.path or dist_to_chair <= _CHAIR_ARRIVAL_TOLERANCE:
                        member.x = chair.x
                        member.y = chair.y
                        member.vx = 0.0
                        member.vy = 0.0
                        member.path.clear()
                        member.stuck_timer = 0.0
                        member.stuck_anchor_x = None
                        member.stuck_anchor_y = None
                        member.state = PersonState.SEATED_WAITING
                    elif dt > 0.0 and self._update_member_stuck(member, dt):
                        self._replan_blocked_member(group, member, robots)
                elif not member.path:
                    member.vx = 0.0
                    member.vy = 0.0
                    member.state = PersonState.SEATED_WAITING

            if (
                not group.is_eating
                and not group.is_exiting
                and not group.pending_spawns
                and group.members
                and all(m.state == PersonState.SEATED_WAITING for m in group.members)
            ):
                if group.auto_order_on_seated and not group.order_placed:
                    group.order_placed = True
                    tables_to_auto_order.append(group.table_id)
                if table_ready_to_eat(group.table_id):
                    group.is_eating = True
                    for member in group.members:
                        member.state = PersonState.EATING

            if group.is_eating:
                group.remaining_eating_time = max(0.0, group.remaining_eating_time - dt)
                for member in group.members:
                    member.remaining_eating_time = group.remaining_eating_time
                if group.remaining_eating_time <= 0.0:
                    group.is_eating = False
                    group.is_exiting = True
                    nearest_entrance = self._nearest_entrance_to_table(group.table_id)
                    if nearest_entrance is not None:
                        group.entrance_id = nearest_entrance.id
                        exit_target = nearest_entrance.center
                        for member in group.members:
                            member.state = PersonState.EXITING
                            start_pt = member.position
                            dep_pt: Point2D | None = None
                            if (
                                table is not None
                                and member.chair_index is not None
                                and 0 <= member.chair_index < len(table.chairs)
                            ):
                                dep_pt = self._chair_departure_point(
                                    table, table.chairs[member.chair_index]
                                )
                                start_pt = dep_pt

                            plan = plan_astar(
                                self.global_grid,
                                start_pt,
                                exit_target,
                                snap_goal_to_free=True,
                            )
                            if plan.success and plan.path:
                                path = ([dep_pt] if dep_pt is not None else []) + list(plan.path)
                            elif table is not None:
                                sw = table.service_waypoint
                                sw_plan = plan_astar(
                                    self.global_grid,
                                    sw,
                                    exit_target,
                                    snap_goal_to_free=True,
                                )
                                path = ([dep_pt] if dep_pt is not None else [])
                                path.extend(self._table_perimeter_approach(table, start_pt, sw))
                                path.append(sw)
                                if sw_plan.success and sw_plan.path:
                                    path.extend(sw_plan.path)
                            else:
                                path = [dep_pt] if dep_pt is not None else []
                            if not path or path[-1].distance_to(exit_target) > 1e-6:
                                path.append(exit_target)
                            member.path = path
                    else:
                        for member in group.members:
                            member.state = PersonState.EXITED
                            member.vx = 0.0
                            member.vy = 0.0
                            member.path.clear()

            if group.is_exiting:
                exit_entrance = self._entrances_by_id.get(group.entrance_id)
                for member in group.members:
                    if member.state != PersonState.EXITING:
                        continue
                    reached_entrance = (
                        exit_entrance is not None
                        and exit_entrance.contains_point(member.x, member.y)
                    )
                    if reached_entrance or not member.path:
                        member.state = PersonState.EXITED
                        member.vx = 0.0
                        member.vy = 0.0
                        member.path.clear()
                        member.stuck_timer = 0.0
                        member.stuck_anchor_x = None
                        member.stuck_anchor_y = None
                    elif dt > 0.0 and self._update_member_stuck(member, dt):
                        self._replan_blocked_member(group, member, robots)
                if all(member.state == PersonState.EXITED for member in group.members):
                    self.groups.pop(group.group_id, None)
                    self.table_to_group.pop(group.table_id, None)

        return tables_to_auto_order

    def active_people(self) -> list[Person]:
        """Return all customer Person instances that have not exited."""
        return [
            member
            for group in self.groups.values()
            for member in group.members
            if member.state != PersonState.EXITED
        ]

    def reset(self) -> None:
        """Clear all active customer groups and reset ID counters."""
        self.groups.clear()
        self.table_to_group.clear()
        self._next_group_id = 1
        self._next_person_idx = 1
        self.replan_count = 0
