"""Customer group lifecycle manager (Entrance -> Table -> Eat -> Exit)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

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
        self.rng: np.random.Generator = rng if rng is not None else np.random.default_rng()
        self.groups: dict[int, CustomerGroup] = {}
        self.table_to_group: dict[int, int] = {}
        self._tables_by_id: dict[int, Table] = {table.id: table for table in rmap.tables}
        self._entrances_by_id: dict[str, Entrance] = {e.id: e for e in rmap.entrances}
        self._next_group_id: int = 1
        self._next_person_idx: int = 1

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

        plan = plan_astar(self.global_grid, start, chair_pt, snap_goal_to_free=True)
        if plan.success and plan.path:
            path = list(plan.path)
        else:
            sw = table.service_waypoint
            sw_plan = plan_astar(self.global_grid, start, sw, snap_goal_to_free=True)
            path = list(sw_plan.path) if sw_plan.success and sw_plan.path else [sw]
            path.extend(self._table_perimeter_approach(table, path[-1], chair_pt))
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

    def step(
        self,
        dt: float,
        *,
        table_ready_to_eat: Callable[[int], bool],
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
                        member.state = PersonState.SEATED_WAITING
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
                            plan = plan_astar(
                                self.global_grid,
                                member.position,
                                exit_target,
                                snap_goal_to_free=True,
                            )
                            if plan.success and plan.path:
                                path = list(plan.path)
                            elif table is not None:
                                sw = table.service_waypoint
                                sw_plan = plan_astar(
                                    self.global_grid,
                                    sw,
                                    exit_target,
                                    snap_goal_to_free=True,
                                )
                                path = self._table_perimeter_approach(table, member.position, sw)
                                path.append(sw)
                                if sw_plan.success and sw_plan.path:
                                    path.extend(sw_plan.path)
                            else:
                                path = []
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
