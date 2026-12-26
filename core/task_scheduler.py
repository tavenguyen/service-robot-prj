"""Multi-robot task scheduler, kitchen coordination, and simulation loop."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from pathlib import Path

import numpy as np

from core.cooperative_belief import CooperativeReplanConfig, SharedBeliefMap
from core.customer_flow import CustomerFlowManager
from core.dwa_planner import (
    DWAConfig,
    OmniDWAPlanner,
    get_robot_priority,
    robot_id_sort_key,
    select_lookahead_waypoint,
)
from core.global_planners import PlanResult, plan_path
from core.lidar import Lidar2D
from core.map_io import compute_parking_slots
from core.menu_io import load_menu
from core.models import (
    DWA_CLEARANCE_MIN,
    INFLATION_RADIUS,
    PARKING_SLOT_SPACING,
    ROBOT_TRAY_CAPACITY,
    SAFETY_BRAKE_DISTANCE,
    SERVICE_COUNTDOWN_SECONDS,
    SIM_DT,
    STUCK_MAX_REPLANS_BEFORE_RECOVERY,
    STUCK_PROGRESS_DIST,
    STUCK_RECOVERY_DURATION,
    STUCK_TIMEOUT,
    WAYPOINT_BLOCKED_RADIUS,
    WAYPOINT_BLOCKED_TIMEOUT,
    DishOrder,
    DishStatus,
    MenuItem,
    Person,
    PersonState,
    PickupWaypoint,
    PlannerType,
    Point2D,
    RestaurantMap,
    RobotState,
    Table,
    _require_non_negative_finite,
    _require_positive_finite,
)
from core.occupancy_grid import GlobalOccupancyGrid
from core.omni_robot import ManualKeyInput, OmniRobot, world_to_body_velocity
from core.people_sim import StaticObstacleIndex, spawn_roaming_people, step_all_people
from core.slam_mapper import SlamMapper, SlamMetrics


class SimPhase(str, Enum):
    """Top-level simulation phase."""

    MAPPING = "MAPPING"
    SERVICE = "SERVICE"

WAYPOINT_ARRIVAL_RADIUS: float = 0.25
PARKING_ARRIVAL_RADIUS: float = 0.20
DEFAULT_MENU_PATH: Path = Path("config/menu.json")


def _resolve_planner_type(planner_type: PlannerType | str) -> PlannerType:
    if isinstance(planner_type, PlannerType):
        return planner_type
    if isinstance(planner_type, str):
        try:
            return PlannerType(planner_type)
        except ValueError as exc:
            raise ValueError(f"Unknown planner type: {planner_type!r}") from exc
    raise ValueError(f"Unknown planner type: {planner_type!r}")


def order_tables_nearest_neighbor(
    start: Point2D,
    table_ids: Iterable[int],
    tables_by_id: Mapping[int, Table],
) -> list[int]:
    """Order unique valid table IDs greedily by nearest Euclidean service_waypoint."""
    remaining: list[int] = []
    seen: set[int] = set()
    for tid in table_ids:
        if tid in seen or tid not in tables_by_id:
            continue
        seen.add(tid)
        remaining.append(tid)

    ordered: list[int] = []
    current = start
    while remaining:
        next_tid = min(
            remaining,
            key=lambda tid: (current.distance_to(tables_by_id[tid].service_waypoint), tid),
        )
        ordered.append(next_tid)
        remaining.remove(next_tid)
        current = tables_by_id[next_tid].service_waypoint
    return ordered


class TaskScheduler:
    """Centralized multi-robot task scheduler, kitchen coordinator, and sim stepper."""

    def __init__(
        self,
        rmap: RestaurantMap,
        menu_items: Sequence[MenuItem] | None = None,
        *,
        global_grid: GlobalOccupancyGrid | None = None,
        lidar: Lidar2D | None = None,
        dwa_planner: OmniDWAPlanner | None = None,
        lidar_noise: bool = True,
        enable_traffic_cost: bool = True,
        enable_cooperative_replan: bool = False,
        cooperative_replan_config: CooperativeReplanConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.rmap: RestaurantMap = rmap
        self.rng: np.random.Generator = rng if rng is not None else np.random.default_rng()
        self.global_grid: GlobalOccupancyGrid = (
            global_grid if global_grid is not None else GlobalOccupancyGrid(rmap)
        )
        self._ground_truth_grid: GlobalOccupancyGrid = self.global_grid
        self.phase: SimPhase = SimPhase.SERVICE
        self.slam_mapper: SlamMapper | None = None
        self.slam_robot_id: str | None = None
        self.slam_elapsed_sec: float = 0.0
        self.slam_goal: Point2D | None = None
        self.last_slam_metrics: SlamMetrics | None = None
        self._slam_replan_timer: float = 0.0
        self._slam_stuck_anchor: tuple[float, float] | None = None
        self._slam_stuck_timer: float = 0.0
        self._slam_backoff_timer: float = 0.0
        self._slam_backoff_dir: tuple[float, float] = (0.0, 0.0)
        self.lidar: Lidar2D = lidar if lidar is not None else Lidar2D(rmap, rng=self.rng)
        self.dwa_planner: OmniDWAPlanner = (
            dwa_planner
            if dwa_planner is not None
            else OmniDWAPlanner(
                DWAConfig(min_clearance=max(DWA_CLEARANCE_MIN, SAFETY_BRAKE_DISTANCE + 0.03))
            )
        )
        self.lidar_noise: bool = bool(lidar_noise)
        self.enable_traffic_cost: bool = bool(enable_traffic_cost)
        self.enable_cooperative_replan: bool = bool(enable_cooperative_replan)
        self.cooperative_replan_config: CooperativeReplanConfig = (
            cooperative_replan_config
            if cooperative_replan_config is not None
            else CooperativeReplanConfig()
        )
        self.belief_map: SharedBeliefMap | None = (
            SharedBeliefMap(self.global_grid, self.cooperative_replan_config)
            if self.enable_cooperative_replan
            else None
        )
        self.shortcut_evals: int = 0
        self.shortcut_switches: int = 0
        self.shortcut_rejected_hysteresis: int = 0
        self.shortcut_re_stuck_events: int = 0
        self.shortcut_total_saved_m: float = 0.0

        if menu_items is None:
            self.menu_items: list[MenuItem] = (
                load_menu(DEFAULT_MENU_PATH) if DEFAULT_MENU_PATH.exists() else []
            )
        else:
            self.menu_items = list(menu_items)

        self._tables_by_id: dict[int, Table] = {table.id: table for table in rmap.tables}
        self._pickups_by_id: dict[str, PickupWaypoint] = {
            wp.id: wp for wp in rmap.kitchen.pickup_waypoints
        }

        raw_slots = compute_parking_slots(
            rmap.kitchen.parking_zone,
            PARKING_SLOT_SPACING,
            rmap.kitchen.pickup_waypoints,
        )
        self.parking_slots: list[Point2D] = [
            slot for slot in raw_slots if self.global_grid.is_world_point_free(slot.x, slot.y)
        ]

        self.robots: list[OmniRobot] = []
        self.reserved_slots: dict[int, str] = {}
        self.reserved_waypoints: dict[str, str] = {}
        self.orders: list[DishOrder] = []
        self.delivered_count: int = 0
        self.ready_queue: deque[int] = deque()
        self.collected_orders: dict[str, list[DishOrder]] = {}
        self.table_order_robot: dict[int, str] = {}
        self.table_session_orders: dict[int, list[int]] = {}
        self.pending_table_orders: dict[int, list[MenuItem]] = {}
        self.customer_flow: CustomerFlowManager = CustomerFlowManager(
            rmap,
            self.global_grid,
            rng=self.rng,
        )
        self._static_obstacle_index: StaticObstacleIndex = StaticObstacleIndex(rmap)
        self.roaming_people: list[Person] = []

        self.sim_time: float = 0.0
        self.is_paused: bool = False
        self.auto_customer_flow: bool = False
        self.auto_random_order: bool = False
        self.auto_order_interval: float = 8.0
        self._auto_order_timer: float = 0.0

        self._next_robot_num: int = 1
        self._next_order_id: int = 1
        self._orders_by_id: dict[int, DishOrder] = {}
        self._active_orders: list[DishOrder] = []
        self._synced_orders_len: int = 0
        self._cached_parking_plan: dict[str, tuple[Point2D, Point2D, PlanResult]] = {}

    @property
    def n_max(self) -> int:
        """Maximum number of robots supported by usable parking slots."""
        return len(self.parking_slots)

    @property
    def can_add_robot(self) -> bool:
        """Return True if another robot can be added within the parking capacity."""
        return len(self.robots) < self.n_max

    def get_robot(self, robot_id: str) -> OmniRobot | None:
        """Return the robot with matching id, or None if not found."""
        for robot in self.robots:
            if robot.id == robot_id:
                return robot
        return None

    def _is_in_or_near_parking_zone(self, robot: OmniRobot, margin: float = 0.8) -> bool:
        """Return True if robot is inside or within `margin` meters of kitchen.parking_zone."""
        pz = self.rmap.kitchen.parking_zone
        if pz is None:
            return False
        x0, y0, x1, y1 = pz.bounds
        return (x0 - margin) <= robot.x <= (x1 + margin) and (y0 - margin) <= robot.y <= (
            y1 + margin
        )

    def _is_parking_slot_blocked(self, robot: OmniRobot, slot: Point2D) -> bool:
        """Return True if another robot is physically occupying or blocking `slot`."""
        for other in self.robots:
            if other is robot:
                continue
            if math.hypot(other.x - slot.x, other.y - slot.y) <= (
                robot.radius + other.radius + 0.08
            ):
                return True
        return False

    def _parking_exit_edge(self) -> tuple[str, float, float]:
        """Return (edge_name, ref_x, ref_y) for the parking zone edge facing the kitchen/hall."""
        pz = self.rmap.kitchen.parking_zone
        assert pz is not None
        x0, y0, x1, y1 = pz.bounds
        wps = self.rmap.kitchen.pickup_waypoints
        if wps:
            ref_x = sum(wp.x for wp in wps) / len(wps)
            ref_y = sum(wp.y for wp in wps) / len(wps)
        else:
            ref_x = self.rmap.width / 2.0
            ref_y = self.rmap.height / 2.0

        edge_dists = {
            "bottom": abs(ref_y - y0),
            "top": abs(ref_y - y1),
            "left": abs(ref_x - x0),
            "right": abs(ref_x - x1),
        }
        # Prefer the edge whose perpendicular axis actually faces the reference point.
        facing: dict[str, float] = {}
        if ref_y < y0:
            facing["bottom"] = edge_dists["bottom"]
        elif ref_y > y1:
            facing["top"] = edge_dists["top"]
        if ref_x < x0:
            facing["left"] = edge_dists["left"]
        elif ref_x > x1:
            facing["right"] = edge_dists["right"]
        pool = facing if facing else edge_dists
        edge = min(pool, key=pool.get)
        return (edge, ref_x, ref_y)

    def _parking_depth(self, pt: Point2D) -> float:
        """Return perpendicular depth of `pt` inside parking_zone measured from its exit edge."""
        pz = self.rmap.kitchen.parking_zone
        if pz is None:
            return 0.0
        x0, y0, x1, y1 = pz.bounds
        edge, _, _ = self._parking_exit_edge()
        if edge == "bottom":
            return pt.y - y0
        if edge == "top":
            return y1 - pt.y
        if edge == "left":
            return pt.x - x0
        return x1 - pt.x

    def _parking_slot_depth_order(self, indices: list[int]) -> list[int]:
        """Sort slot indices back-to-front by row depth, filling deep corners first."""
        pz = self.rmap.kitchen.parking_zone
        if pz is None or not indices:
            return indices
        _, ref_x, ref_y = self._parking_exit_edge()
        return sorted(
            indices,
            key=lambda idx: (
                -round(self._parking_depth(self.parking_slots[idx]), 2),
                -math.hypot(
                    self.parking_slots[idx].x - ref_x,
                    self.parking_slots[idx].y - ref_y,
                ),
                -idx,
            ),
        )

    def _allocate_parking_slot(
        self,
        robot_id: str,
        *,
        excluded_indices: set[int] | None = None,
        prefer_nearest: bool = False,
    ) -> Point2D | None:
        if not excluded_indices:
            for idx, holder in self.reserved_slots.items():
                if holder == robot_id:
                    return self.parking_slots[idx]

        free_indices = [
            idx
            for idx in range(len(self.parking_slots))
            if idx not in self.reserved_slots
            and (excluded_indices is None or idx not in excluded_indices)
        ]
        if not free_indices:
            return None

        ordered_deep = self._parking_slot_depth_order(free_indices)

        robot = self.get_robot(robot_id)
        if robot is not None:
            self._cached_parking_plan.pop(robot_id, None)
            unblocked = [
                idx
                for idx in ordered_deep
                if not self._is_parking_slot_blocked(robot, self.parking_slots[idx])
            ]
            candidates = unblocked if unblocked else ordered_deep
            if prefer_nearest:
                candidates = sorted(
                    candidates,
                    key=lambda idx: robot.position.distance_to(self.parking_slots[idx]),
                )

            start_pos = robot.position
            parking_grid = self._planning_grid_for(robot, extra_clearance=0.18)
            best_idx: int | None = None
            best_plan: PlanResult | None = None
            best_len = math.inf
            for idx in candidates:
                slot = self.parking_slots[idx]
                if prefer_nearest and start_pos.distance_to(slot) >= best_len:
                    break
                res = plan_path(
                    parking_grid,
                    start_pos,
                    slot,
                    PlannerType.ASTAR,
                    snap_goal_to_free=False,
                )
                if res.success:
                    if not prefer_nearest:
                        self.reserved_slots[idx] = robot_id
                        self._cached_parking_plan[robot_id] = (start_pos, slot, res)
                        return slot
                    if res.path_length < best_len:
                        best_len = res.path_length
                        best_idx = idx
                        best_plan = res
            if best_idx is not None:
                slot = self.parking_slots[best_idx]
                self.reserved_slots[best_idx] = robot_id
                if best_plan is not None:
                    self._cached_parking_plan[robot_id] = (start_pos, slot, best_plan)
                return slot

            # Fallback with tighter clearance: still prefer deepest reachable slot first.
            aware_grid = self._planning_grid_for(robot, extra_clearance=0.12)
            for idx in candidates:
                slot = self.parking_slots[idx]
                res = plan_path(
                    aware_grid,
                    start_pos,
                    slot,
                    PlannerType.ASTAR,
                    snap_goal_to_free=False,
                )
                if res.success:
                    self.reserved_slots[idx] = robot_id
                    self._cached_parking_plan[robot_id] = (start_pos, slot, res)
                    return slot

            nearest_candidates = sorted(
                candidates,
                key=lambda idx: start_pos.distance_to(self.parking_slots[idx]),
            )
            fallback_idx = nearest_candidates[0]
            self.reserved_slots[fallback_idx] = robot_id
            return self.parking_slots[fallback_idx]

        deepest_idx = ordered_deep[0]
        self.reserved_slots[deepest_idx] = robot_id
        return self.parking_slots[deepest_idx]

    def _reallocate_parking_slot_if_blocked(
        self,
        robot: OmniRobot,
        *,
        force_switch: bool = False,
    ) -> Point2D | None:
        """Release a blocked/congested slot and switch to the deepest clear, reachable slot."""
        old_indices = {
            idx for idx, holder in self.reserved_slots.items() if holder == robot.id
        }
        if (
            not force_switch
            and robot.assigned_parking_slot is not None
            and not self._is_parking_slot_blocked(robot, robot.assigned_parking_slot)
        ):
            return robot.assigned_parking_slot

        self._release_parking_slot(robot.id)
        new_slot = self._allocate_parking_slot(
            robot.id,
            excluded_indices=old_indices if force_switch else None,
            prefer_nearest=False,
        )
        if new_slot is None:
            new_slot = self._allocate_parking_slot(robot.id, prefer_nearest=False)
        robot.assigned_parking_slot = new_slot
        return new_slot

    def _release_parking_slot(self, robot_id: str) -> None:
        self._cached_parking_plan.pop(robot_id, None)
        for idx in [k for k, holder in self.reserved_slots.items() if holder == robot_id]:
            del self.reserved_slots[idx]

    def _release_pickup_waypoint(self, robot_id: str) -> None:
        for wp_id in [k for k, holder in self.reserved_waypoints.items() if holder == robot_id]:
            del self.reserved_waypoints[wp_id]

    def add_robot(self, planner_type: PlannerType | str = PlannerType.ASTAR) -> OmniRobot | None:
        """Spawn a new OmniRobot in the nearest free parking slot, or return None at n_max."""
        resolved = _resolve_planner_type(planner_type)
        if not self.can_add_robot:
            return None

        robot_id = f"R{self._next_robot_num}"
        self._next_robot_num += 1
        slot = self._allocate_parking_slot(robot_id)
        if slot is None:
            return None

        robot = OmniRobot(
            id=robot_id,
            x=slot.x,
            y=slot.y,
            theta=0.0,
            state=RobotState.IDLE_IN_PARKING,
            planner_type=resolved,
            assigned_parking_slot=slot,
        )
        self.robots.append(robot)
        return robot

    def remove_robot(self, robot_id: str) -> bool:
        """Remove a robot, releasing reservations and re-queueing any in-progress orders."""
        robot = self.get_robot(robot_id)
        if robot is None:
            return False

        self._release_parking_slot(robot_id)
        self._release_pickup_waypoint(robot_id)

        for order in self.collected_orders.pop(robot_id, []):
            order.status = DishStatus.PENDING_PICKUP
            order.assigned_robot_id = None

        for tid in [t for t, rid in self.table_order_robot.items() if rid == robot_id]:
            del self.table_order_robot[tid]

        for order in robot.tray:
            order.status = DishStatus.READY_FOR_DELIVERY
            order.assigned_robot_id = None
            if order.id not in self.ready_queue:
                self.ready_queue.append(order.id)
        robot.tray.clear()

        self.robots.remove(robot)
        return True

    def _planning_grid_for(
        self,
        robot: OmniRobot,
        *,
        extra_clearance: float = 0.14,
        include_people: bool = False,
    ) -> GlobalOccupancyGrid:
        """Build a planning grid that also treats other stationary/stuck robots as obstacles."""
        stationary_circles: list[tuple[float, float, float]] = []
        for other in self.robots:
            if other is robot:
                continue
            is_stationary = other.state in (
                RobotState.IDLE_IN_PARKING,
                RobotState.WAITING_PICKUP_SLOT,
                RobotState.TAKING_ORDER,
                RobotState.SERVING_FOOD,
            )
            if (
                not is_stationary
                and other.state == RobotState.AT_PICKUP_COUNTER
                and other.assigned_pickup_id in self._pickups_by_id
            ):
                wp = self._pickups_by_id[other.assigned_pickup_id]
                is_stationary = math.hypot(other.x - wp.x, other.y - wp.y) <= WAYPOINT_ARRIVAL_RADIUS
            if not is_stationary:
                is_stationary = (
                    math.hypot(other.vx, other.vy) <= 0.05 or other.stuck_replan_count > 0
                )
            if is_stationary:
                pad = max(extra_clearance, 0.20) if other.stuck_replan_count > 0 else extra_clearance
                stationary_circles.append((other.x, other.y, other.radius + pad))

        if include_people and robot.last_scan is not None and robot.last_scan.hit_points.size > 0:
            # Use only physical LiDAR hits (line-of-sight, <= 3.0m) rather than oracle people pose.
            seen_cells: set[tuple[int, int]] = set()
            for hx, hy in robot.last_scan.hit_points:
                fx = float(hx)
                fy = float(hy)
                if math.hypot(fx - robot.x, fy - robot.y) > 3.0:
                    continue
                cell_key = (int(math.floor(fx / 0.25)), int(math.floor(fy / 0.25)))
                if cell_key in seen_cells:
                    continue
                seen_cells.add(cell_key)
                stationary_circles.append((fx, fy, 0.18))

        return self.global_grid.with_extra_circles(stationary_circles)

    def _clear_cost_anchors(self, cost_map: np.ndarray, *anchors: Point2D | None) -> None:
        """Zero out soft congestion penalties within 0.8 m of the given world anchors."""
        grid = self.global_grid
        rows, cols = grid.rows, grid.cols
        clear_radius = max(1, int(round(0.8 / grid.resolution)))
        for anchor in anchors:
            if anchor is None:
                continue
            arc = grid.world_to_grid(anchor.x, anchor.y)
            if arc is None:
                continue
            r0 = max(0, arc[0] - clear_radius)
            r1 = min(rows, arc[0] + clear_radius + 1)
            c0 = max(0, arc[1] - clear_radius)
            c1 = min(cols, arc[1] + clear_radius + 1)
            cost_map[r0:r1, c0:c1] = 0.0

    def _build_base_traffic_cost_map(
        self,
        exclude_robot: OmniRobot | None = None,
    ) -> np.ndarray | None:
        """Build a shared, capped soft congestion cost map from active robots."""
        active_others = [
            other
            for other in self.robots
            if other is not exclude_robot
            and (
                bool(other.global_path)
                or other.state not in (RobotState.IDLE_IN_PARKING, RobotState.WAITING_PICKUP_SLOT)
            )
            and not (
                other.state == RobotState.IDLE_IN_PARKING
                and self._is_in_or_near_parking_zone(other, margin=0.0)
            )
        ]
        if not active_others:
            return None

        grid = self.global_grid
        rows, cols = grid.rows, grid.cols
        cost_map = np.zeros((rows, cols), dtype=np.float32)
        robot_stamp = np.zeros((rows, cols), dtype=np.float32)

        for other in active_others:
            robot_stamp.fill(0.0)
            if other.global_path:
                for pt in other.global_path[::2]:
                    prc = grid.world_to_grid(pt.x, pt.y)
                    if prc is None:
                        continue
                    r0 = max(0, prc[0] - 2)
                    r1 = min(rows, prc[0] + 3)
                    c0 = max(0, prc[1] - 2)
                    c1 = min(cols, prc[1] + 3)
                    np.maximum(robot_stamp[r0:r1, c0:c1], 0.06, out=robot_stamp[r0:r1, c0:c1])

            rc = grid.world_to_grid(other.x, other.y)
            if rc is not None:
                r0 = max(0, rc[0] - 3)
                r1 = min(rows, rc[0] + 4)
                c0 = max(0, rc[1] - 3)
                c1 = min(cols, rc[1] + 4)
                np.maximum(robot_stamp[r0:r1, c0:c1], 0.12, out=robot_stamp[r0:r1, c0:c1])

            cost_map += robot_stamp

        np.minimum(cost_map, 0.25, out=cost_map)
        return cost_map

    def _build_traffic_cost_map(
        self,
        robot: OmniRobot,
        target: Point2D | None = None,
    ) -> np.ndarray | None:
        """Build a resolution-scaled, capped soft congestion cost map from active robots."""
        cost_map = self._build_base_traffic_cost_map(exclude_robot=robot)
        if cost_map is None:
            return None
        # Do not penalize cells right around the robot's own start or target goal.
        self._clear_cost_anchors(cost_map, robot.position, target)
        return cost_map

    def _apply_plan_result(self, robot: OmniRobot, result: PlanResult) -> PlanResult:
        robot.global_path = list(result.path)
        robot.last_plan_time_ms = result.plan_time_ms
        robot.last_visited_nodes = result.visited_nodes
        robot.plan_count += 1
        return result

    def _plan_robot_to(
        self,
        robot: OmniRobot,
        target: Point2D,
        *,
        include_people: bool = False,
    ) -> PlanResult:
        cached = self._cached_parking_plan.pop(robot.id, None)
        if (
            cached is not None
            and not include_people
            and robot.state in (RobotState.IDLE_IN_PARKING, RobotState.WAITING_PICKUP_SLOT)
        ):
            cached_start, cached_slot, cached_res = cached
            if (
                cached_res.success
                and cached_res.algorithm == robot.planner_type
                and target.distance_to(cached_slot) <= 1e-4
                and robot.position.distance_to(cached_start) <= 1e-4
            ):
                return self._apply_plan_result(robot, cached_res)

        aware_grid = self._planning_grid_for(robot, include_people=include_people)
        cost_map = (
            self._build_traffic_cost_map(robot, target)
            if self.enable_traffic_cost
            and robot.state
            in (
                RobotState.MOVING_TO_TABLE_ORDER,
                RobotState.RETURNING_TO_PICKUP,
                RobotState.AT_PICKUP_COUNTER,
                RobotState.DELIVERING_FOOD,
            )
            else None
        )
        result = plan_path(
            aware_grid,
            robot.position,
            target,
            robot.planner_type,
            snap_goal_to_free=True,
            cost_map=cost_map,
        )
        if not result.success and include_people:
            aware_grid = self._planning_grid_for(robot, include_people=False)
            result = plan_path(
                aware_grid,
                robot.position,
                target,
                robot.planner_type,
                snap_goal_to_free=True,
                cost_map=cost_map,
            )
        if not result.success:
            result = plan_path(
                self.global_grid,
                robot.position,
                target,
                robot.planner_type,
                snap_goal_to_free=True,
                cost_map=cost_map,
            )
        return self._apply_plan_result(robot, result)

    def _replan_for_current_state(self, robot: OmniRobot) -> PlanResult | None:
        include_people = robot.stuck_replan_count > 0
        if robot.state in (RobotState.MOVING_TO_TABLE_ORDER, RobotState.DELIVERING_FOOD):
            if robot.target_table_id is not None:
                table = self._tables_by_id.get(robot.target_table_id)
                if table is not None:
                    near_wp = (
                        robot.position.distance_to(table.service_waypoint)
                        <= WAYPOINT_BLOCKED_RADIUS
                    )
                    return self._plan_robot_to(
                        robot,
                        table.service_waypoint,
                        include_people=(include_people and not near_wp),
                    )
            return None

        if robot.state == RobotState.AT_PICKUP_COUNTER:
            if robot.assigned_pickup_id is not None:
                wp = self._pickups_by_id.get(robot.assigned_pickup_id)
                if wp is not None:
                    return self._plan_robot_to(
                        robot, Point2D(wp.x, wp.y), include_people=include_people
                    )
            return None

        if robot.state == RobotState.RETURNING_TO_PICKUP:
            self._acquire_pickup_or_wait(robot)
            if robot.state == RobotState.AT_PICKUP_COUNTER and robot.assigned_pickup_id is not None:
                wp = self._pickups_by_id[robot.assigned_pickup_id]
                return self._plan_robot_to(robot, Point2D(wp.x, wp.y))
            if (
                robot.state == RobotState.WAITING_PICKUP_SLOT
                and robot.assigned_parking_slot is not None
                and robot.position.distance_to(robot.assigned_parking_slot) > PARKING_ARRIVAL_RADIUS
            ):
                return self._plan_robot_to(robot, robot.assigned_parking_slot)
            return None

        if robot.state in (RobotState.IDLE_IN_PARKING, RobotState.WAITING_PICKUP_SLOT):
            if (
                robot.assigned_parking_slot is None
                or self._is_parking_slot_blocked(robot, robot.assigned_parking_slot)
                or robot.stuck_replan_count > 0
            ):
                self._reallocate_parking_slot_if_blocked(robot, force_switch=True)
            if (
                robot.assigned_parking_slot is not None
                and robot.position.distance_to(robot.assigned_parking_slot) > PARKING_ARRIVAL_RADIUS
            ):
                return self._plan_robot_to(robot, robot.assigned_parking_slot)
            robot.global_path.clear()
            return None

        return None

    def _update_stuck_detector(self, robot: OmniRobot, dt: float) -> bool:
        """Track translation progress; return True when robot is stuck for STUCK_TIMEOUT."""
        if robot.stuck_anchor_x is None or robot.stuck_anchor_y is None:
            robot.stuck_anchor_x = robot.x
            robot.stuck_anchor_y = robot.y
            robot.stuck_timer = 0.0
            return False

        moved = math.hypot(robot.x - robot.stuck_anchor_x, robot.y - robot.stuck_anchor_y)
        if moved >= STUCK_PROGRESS_DIST:
            robot.stuck_anchor_x = robot.x
            robot.stuck_anchor_y = robot.y
            robot.stuck_timer = 0.0
            robot.stuck_replan_count = 0
            return False

        robot.stuck_timer += dt
        if robot.stuck_timer >= STUCK_TIMEOUT:
            robot.stuck_timer = 0.0
            robot.stuck_replan_count += 1
            return True
        return False

    def _compute_stuck_recovery_velocity(
        self,
        robot: OmniRobot,
        other_robots: Sequence[OmniRobot],
    ) -> tuple[float, float, float]:
        """Pick an open-space back-off / yield direction using LiDAR and nearby robots."""
        my_prio = get_robot_priority(robot.state)
        detect_range = self.dwa_planner.config.headon_detect_range
        blocker: OmniRobot | None = None
        best_dist = math.inf

        for other in other_robots:
            dist = math.hypot(other.x - robot.x, other.y - robot.y)
            if dist <= 1e-6 or dist > detect_range:
                continue
            other_prio = get_robot_priority(other.state)
            should_yield = (other_prio > my_prio) or (
                other_prio == my_prio
                and robot_id_sort_key(other.id) < robot_id_sort_key(robot.id)
            )
            if should_yield and dist < best_dist:
                best_dist = dist
                blocker = other

        away_ux, away_uy = -math.cos(robot.theta), -math.sin(robot.theta)
        if blocker is not None:
            away_x = robot.x - blocker.x
            away_y = robot.y - blocker.y
            norm = math.hypot(away_x, away_y)
            if norm > 1e-6:
                away_ux = away_x / norm
                away_uy = away_y / norm

        scan_pts = (
            robot.last_scan.hit_points
            if robot.last_scan is not None and robot.last_scan.hit_points.size > 0
            else None
        )
        best_score = -math.inf
        best_ux, best_uy = away_ux, away_uy
        probe_dist = 0.35

        for k in range(8):
            ang = k * (math.pi / 4.0)
            ux = math.cos(ang)
            uy = math.sin(ang)
            px = robot.x + ux * probe_dist
            py = robot.y + uy * probe_dist

            min_clear = 2.0
            if scan_pts is not None:
                d_pts = float(np.min(np.hypot(scan_pts[:, 0] - px, scan_pts[:, 1] - py)))
                min_clear = min(min_clear, d_pts)
            for other in other_robots:
                d_other = math.hypot(other.x - px, other.y - py) - other.radius
                if d_other < min_clear:
                    min_clear = d_other

            away_dot = ux * away_ux + uy * away_uy
            score = min_clear + 0.25 * away_dot
            if score > best_score:
                best_score = score
                best_ux, best_uy = ux, uy

        vx_w = 0.40 * best_ux
        vy_w = 0.40 * best_uy
        vx_b, vy_b = world_to_body_velocity(vx_w, vy_w, robot.theta)
        return (vx_b, vy_b, 0.0)

    def set_robot_manual_mode(self, robot_id: str, manual: bool) -> None:
        """Toggle MANUAL_OVERRIDE for a robot; replan immediately when returning to Auto."""
        robot = self.get_robot(robot_id)
        if robot is None:
            return
        if manual:
            robot.enter_manual_mode()
        else:
            robot.exit_manual_mode()
            self._replan_for_current_state(robot)

    def set_robot_planner(
        self,
        robot_id: str,
        planner_type: PlannerType | str,
    ) -> PlanResult | None:
        """Update a robot's global planner and replan immediately if in a moving state."""
        resolved = _resolve_planner_type(planner_type)
        robot = self.get_robot(robot_id)
        if robot is None:
            return None
        robot.planner_type = resolved
        return self._replan_for_current_state(robot)

    def _is_table_seated(self, table_id: int) -> bool:
        """Return True if a customer group is completely seated at table_id."""
        gid = self.customer_flow.table_to_group.get(table_id)
        if gid is None:
            return False
        group = self.customer_flow.groups.get(gid)
        if group is None or group.pending_spawns or not group.members:
            return False
        return all(
            m.state in (PersonState.SEATED_WAITING, PersonState.EATING) for m in group.members
        )

    def place_order(
        self,
        table_id: int,
        menu_items: Sequence[MenuItem],
        *,
        spawn_customer_if_empty: bool = True,
    ) -> list[DishOrder]:
        """Create DishOrders in PENDING_PICKUP for table_id, or defer until customers are seated."""
        if self.phase == SimPhase.MAPPING:
            return []
        if table_id not in self._tables_by_id:
            raise ValueError(f"Unknown table_id: {table_id!r}")
        if not menu_items:
            return []

        if spawn_customer_if_empty and self.rmap.entrances and not self._is_table_seated(table_id):
            self.pending_table_orders.setdefault(table_id, []).extend(menu_items)
            gid = self.customer_flow.table_to_group.get(table_id)
            if gid is None:
                self.customer_flow.spawn_group_for_table(table_id, auto_order_on_seated=True)
            else:
                group = self.customer_flow.groups.get(gid)
                if group is not None and not group.is_exiting:
                    group.auto_order_on_seated = True
                    group.order_placed = False
            return []

        created: list[DishOrder] = []
        session_list = self.table_session_orders.setdefault(table_id, [])
        for item in menu_items:
            order = DishOrder.from_menu_item(self._next_order_id, table_id, item)
            self._next_order_id += 1
            self.orders.append(order)
            self._orders_by_id[order.id] = order
            self._active_orders.append(order)
            self._synced_orders_len = len(self.orders)
            session_list.append(order.id)
            created.append(order)

        return created

    def place_random_order(
        self,
        table_id: int,
        *,
        min_dishes: int = 1,
        max_dishes: int = 4,
        spawn_customer_if_empty: bool = True,
    ) -> list[DishOrder]:
        """Place between min_dishes and max_dishes random menu items for table_id."""
        if isinstance(min_dishes, bool) or not isinstance(min_dishes, int) or min_dishes < 1:
            raise ValueError(f"min_dishes must be an integer >= 1, got {min_dishes!r}")
        if (
            isinstance(max_dishes, bool)
            or not isinstance(max_dishes, int)
            or max_dishes < min_dishes
        ):
            raise ValueError(
                f"max_dishes must be an integer >= min_dishes ({min_dishes}), got {max_dishes!r}"
            )
        if not self.menu_items:
            return []

        count = int(self.rng.integers(min_dishes, max_dishes + 1))
        indices = self.rng.integers(0, len(self.menu_items), size=count)
        chosen = [self.menu_items[int(idx)] for idx in indices]
        return self.place_order(
            table_id,
            chosen,
            spawn_customer_if_empty=spawn_customer_if_empty,
        )

    def set_roaming_people_count(self, count: int) -> None:
        """Adjust the number of roaming random-walk people to count."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}")
        current = len(self.roaming_people)
        if count == current:
            return
        if count < current:
            self.roaming_people = self.roaming_people[:count]
            return
        needed = count - current
        spawned = spawn_roaming_people(
            needed,
            self.rmap,
            self.global_grid,
            existing_people=self.all_people(),
            robots=self.robots,
            rng=self.rng,
        )
        self.roaming_people.extend(spawned)

    def _sync_active_orders(self) -> list[DishOrder]:
        """Keep _active_orders in O(N_active) while staying synced with direct list edits."""
        if len(self.orders) != self._synced_orders_len:
            self._active_orders = [
                order for order in self.orders if order.status != DishStatus.DELIVERED
            ]
            self._synced_orders_len = len(self.orders)
            return self._active_orders
        if any(order.status == DishStatus.DELIVERED for order in self._active_orders):
            self._active_orders = [
                order for order in self._active_orders if order.status != DishStatus.DELIVERED
            ]
        return self._active_orders

    def active_orders(self) -> list[DishOrder]:
        """Return all orders that have not yet reached DELIVERED."""
        return list(self._sync_active_orders())

    def all_people(self) -> list[Person]:
        """Return all active customer and roaming Person agents."""
        return [*self.customer_flow.active_people(), *self.roaming_people]

    def pause(self) -> None:
        """Pause simulation stepping."""
        self.is_paused = True

    def resume(self) -> None:
        """Resume simulation stepping."""
        self.is_paused = False

    def start_slam_mapping(self, *, use_scan_matching: bool = False) -> None:
        """Enter Phase 1 (MAPPING) using the first robot to explore the map via SLAM."""
        if not self.robots:
            return
        explorer = self.robots[0]
        self.slam_robot_id = explorer.id
        if explorer.assigned_parking_slot is not None:
            explorer.x = explorer.assigned_parking_slot.x
            explorer.y = explorer.assigned_parking_slot.y
        explorer.vx = 0.0
        explorer.vy = 0.0
        explorer.omega = 0.0
        explorer.global_path.clear()
        explorer.dwa_trajectories.clear()
        explorer.reset_stuck_state()

        self.slam_mapper = SlamMapper(
            self.rmap,
            resolution=self.rmap.resolution,
            use_scan_matching=use_scan_matching,
        )
        self.phase = SimPhase.MAPPING
        self.slam_elapsed_sec = 0.0
        self.slam_goal = None
        self.last_slam_metrics = None
        self._slam_replan_timer = 0.0
        self._slam_stuck_anchor = None
        self._slam_stuck_timer = 0.0
        self._slam_backoff_timer = 0.0
        self._slam_backoff_dir = (0.0, 0.0)

    def skip_slam_mapping(self) -> None:
        """Abort Phase 1 (MAPPING) immediately and restore the ground-truth map for SERVICE."""
        self.slam_mapper = None
        self.slam_goal = None
        self.last_slam_metrics = None
        self._slam_replan_timer = 0.0
        self._slam_stuck_anchor = None
        self._slam_stuck_timer = 0.0
        self._slam_backoff_timer = 0.0
        self._slam_backoff_dir = (0.0, 0.0)
        self.global_grid = self._ground_truth_grid
        self.phase = SimPhase.SERVICE

        explorer = self.get_robot(self.slam_robot_id) if self.slam_robot_id is not None else None
        if explorer is not None:
            explorer.vx = 0.0
            explorer.vy = 0.0
            explorer.omega = 0.0
            explorer.dwa_trajectories.clear()
            explorer.reset_stuck_state()
            self._send_robot_to_parking(explorer)

    def finish_slam_mapping(self, *, stop_reason: str = "no_frontiers") -> SlamMetrics | None:
        """Finalize Phase 1 (MAPPING), evaluate map quality, and switch to SERVICE."""
        if self.slam_mapper is None:
            self.phase = SimPhase.SERVICE
            return None

        metrics = self.slam_mapper.compute_map_quality(
            self._ground_truth_grid,
            elapsed_sec=self.slam_elapsed_sec,
            stop_reason=stop_reason,
        )
        self.last_slam_metrics = metrics
        self.global_grid = self.slam_mapper.export_global_grid(
            inflation_radius=INFLATION_RADIUS
        )
        self.slam_goal = None
        self._slam_replan_timer = 0.0
        self._slam_stuck_anchor = None
        self._slam_stuck_timer = 0.0
        self._slam_backoff_timer = 0.0
        self._slam_backoff_dir = (0.0, 0.0)
        self.phase = SimPhase.SERVICE

        explorer = self.get_robot(self.slam_robot_id) if self.slam_robot_id is not None else None
        if explorer is not None:
            explorer.vx = 0.0
            explorer.vy = 0.0
            explorer.omega = 0.0
            explorer.dwa_trajectories.clear()
            explorer.reset_stuck_state()
            self._send_robot_to_parking(explorer)
            if (
                explorer.assigned_parking_slot is not None
                and explorer.position.distance_to(explorer.assigned_parking_slot)
                > PARKING_ARRIVAL_RADIUS
                and not explorer.global_path
            ):
                self._reallocate_parking_slot_if_blocked(explorer, force_switch=True)
                if explorer.assigned_parking_slot is not None:
                    self._plan_robot_to(explorer, explorer.assigned_parking_slot)

        return metrics

    def _step_slam_mapping(self, dt: float) -> None:
        """Advance one simulation step in Phase 1 (SLAM frontier exploration)."""
        self.sim_time += dt
        self.slam_elapsed_sec += dt

        explorer = self.get_robot(self.slam_robot_id) if self.slam_robot_id is not None else None
        if explorer is None or self.slam_mapper is None:
            self.finish_slam_mapping()
            return

        other_robots = [r for r in self.robots if r.id != explorer.id]
        explorer.update_perception(
            self.lidar,
            people=(),
            other_robots=other_robots,
            add_noise=self.lidar_noise,
        )
        if explorer.last_scan is not None:
            self.slam_mapper.update(explorer.x, explorer.y, explorer.theta, explorer.last_scan)

        if self._slam_backoff_timer > 0.0:
            self._slam_backoff_timer = max(0.0, self._slam_backoff_timer - dt)
            vx_w = 0.35 * self._slam_backoff_dir[0]
            vy_w = 0.35 * self._slam_backoff_dir[1]
            vx_cmd, vy_cmd = world_to_body_velocity(vx_w, vy_w, explorer.theta)
            explorer.dwa_trajectories = []
            explorer.step_kinematics(vx_cmd, vy_cmd, 0.0, dt, dynamic_obstacles=other_robots)
            if self._slam_backoff_timer <= 0.0:
                self.slam_goal = None
                explorer.global_path.clear()
                self._slam_stuck_anchor = None
                self._slam_stuck_timer = 0.0
            return

        if self.slam_goal is not None:
            if self._slam_stuck_anchor is None:
                self._slam_stuck_anchor = (explorer.x, explorer.y)
                self._slam_stuck_timer = 0.0
            else:
                moved = math.hypot(
                    explorer.x - self._slam_stuck_anchor[0],
                    explorer.y - self._slam_stuck_anchor[1],
                )
                if moved >= 0.12:
                    self._slam_stuck_anchor = (explorer.x, explorer.y)
                    self._slam_stuck_timer = 0.0
                else:
                    self._slam_stuck_timer += dt
                    if self._slam_stuck_timer >= 2.5:
                        self.slam_mapper.mark_unreachable(
                            self.slam_goal,
                            now_sec=self.slam_elapsed_sec,
                        )
                        scan = explorer.last_scan
                        if scan is not None and scan.ranges.size > 0:
                            min_range = float(np.min(scan.ranges))
                            if min_range <= 0.40:
                                best_idx = int(np.argmax(scan.ranges))
                                best_ang = float(scan.world_angles[best_idx])
                                self._slam_backoff_dir = (
                                    math.cos(best_ang),
                                    math.sin(best_ang),
                                )
                                self._slam_backoff_timer = 0.45
                        self.slam_goal = None
                        explorer.global_path.clear()
                        self._slam_stuck_anchor = None
                        self._slam_stuck_timer = 0.0

        self._slam_replan_timer += dt
        need_replan = (
            self.slam_goal is None
            or not explorer.global_path
            or explorer.position.distance_to(self.slam_goal) <= 0.65
            or self._slam_replan_timer >= 4.0
        )
        if need_replan and self._slam_backoff_timer <= 0.0:
            self._slam_replan_timer = 0.0
            if self.slam_elapsed_sec >= 180.0:
                self.finish_slam_mapping(stop_reason="timeout")
                return
            goal, plan_res, _ = self.slam_mapper.plan_goal_and_path(
                explorer.x,
                explorer.y,
                now_sec=self.slam_elapsed_sec,
            )
            if (goal is None or plan_res is None) and self.slam_mapper._unreachable_cells:
                # Retry pass: clear temporarily blacklisted cells before concluding done.
                self.slam_mapper.clear_unreachable()
                goal, plan_res, _ = self.slam_mapper.plan_goal_and_path(
                    explorer.x,
                    explorer.y,
                    now_sec=self.slam_elapsed_sec,
                )
            if goal is None or plan_res is None:
                self.finish_slam_mapping(stop_reason="no_frontiers")
                return
            if self.slam_goal is None or self.slam_goal.distance_to(goal) > 0.20:
                self._slam_stuck_anchor = (explorer.x, explorer.y)
                self._slam_stuck_timer = 0.0
            self.slam_goal = goal
            self._apply_plan_result(explorer, plan_res)

        if explorer.global_path and self._slam_backoff_timer <= 0.0:
            dwa = self.dwa_planner.compute_velocity(
                explorer,
                explorer.global_path,
                explorer.last_scan,
                people=(),
                other_robots=other_robots,
                store_trajectories=True,
            )
            vx_cmd, vy_cmd, omega_cmd = dwa.vx_body, dwa.vy_body, dwa.omega
        else:
            explorer.dwa_trajectories = []
            vx_cmd, vy_cmd, omega_cmd = 0.0, 0.0, 0.0

        explorer.step_kinematics(vx_cmd, vy_cmd, omega_cmd, dt, dynamic_obstacles=other_robots)

    def reset(self) -> None:
        """Reset orders, people, timers, and return all robots to parking slots."""
        self.phase = SimPhase.SERVICE
        self.slam_mapper = None
        self.slam_robot_id = None
        self.slam_elapsed_sec = 0.0
        self.slam_goal = None
        self.last_slam_metrics = None
        self._slam_replan_timer = 0.0
        self._slam_stuck_anchor = None
        self._slam_stuck_timer = 0.0
        self._slam_backoff_timer = 0.0
        self._slam_backoff_dir = (0.0, 0.0)
        self.global_grid = self._ground_truth_grid

        self.orders.clear()
        self.delivered_count = 0
        self._orders_by_id.clear()
        self._active_orders.clear()
        self._synced_orders_len = 0
        self.ready_queue.clear()
        self.collected_orders.clear()
        self.table_order_robot.clear()
        self.table_session_orders.clear()
        self.pending_table_orders.clear()
        self._next_order_id = 1

        self.customer_flow.reset()
        self.roaming_people.clear()

        self.sim_time = 0.0
        self._auto_order_timer = 0.0

        self.reserved_slots.clear()
        self.reserved_waypoints.clear()
        self._cached_parking_plan.clear()
        if self.belief_map is not None:
            self.belief_map.reset()
        self.shortcut_evals = 0
        self.shortcut_switches = 0
        self.shortcut_rejected_hysteresis = 0
        self.shortcut_re_stuck_events = 0
        self.shortcut_total_saved_m = 0.0

        for robot in self.robots:
            slot = self._allocate_parking_slot(robot.id)
            if slot is not None:
                robot.x = slot.x
                robot.y = slot.y
            robot.theta = 0.0
            robot.vx = 0.0
            robot.vy = 0.0
            robot.omega = 0.0
            robot.state = RobotState.IDLE_IN_PARKING
            robot.prev_state = None
            robot.global_path.clear()
            robot.dwa_trajectories.clear()
            robot.last_scan = None
            robot.last_safety_brake = None
            robot.last_plan_time_ms = 0.0
            robot.last_visited_nodes = 0
            robot.plan_count = 0
            robot.total_distance = 0.0
            robot.tray.clear()
            robot.target_table_id = None
            robot.assigned_parking_slot = slot
            robot.assigned_pickup_id = None
            robot.service_timer = 0.0
            robot.waypoint_blocked_timer = 0.0
            robot.reset_stuck_state()
            robot.clear_detour_state()
            robot.local_grid.center_x = robot.x
            robot.local_grid.center_y = robot.y
            robot.local_grid.clear()

    def _is_table_ready_to_eat(self, table_id: int) -> bool:
        order_ids = self.table_session_orders.get(table_id)
        if not order_ids:
            return False
        for oid in order_ids:
            order = self._orders_by_id.get(oid)
            if order is None or order.status != DishStatus.DELIVERED:
                return False
        return True

    def _step_auto_scenarios(self, dt: float) -> None:
        if not (self.auto_customer_flow or self.auto_random_order):
            self._auto_order_timer = 0.0
            return

        _require_positive_finite(self.auto_order_interval, "auto_order_interval")
        self._auto_order_timer += dt
        while self._auto_order_timer >= self.auto_order_interval:
            self._auto_order_timer -= self.auto_order_interval
            if self.auto_customer_flow:
                avail = self.customer_flow.available_table_ids()
                if avail and self.rmap.entrances:
                    tid = avail[int(self.rng.integers(0, len(avail)))]
                    self.customer_flow.spawn_group_for_table(tid, auto_order_on_seated=True)
            elif self.auto_random_order and self.rmap.tables and self.menu_items:
                avail = self.customer_flow.available_table_ids()
                if avail and self.rmap.entrances:
                    tid = avail[int(self.rng.integers(0, len(avail)))]
                    self.customer_flow.spawn_group_for_table(tid, auto_order_on_seated=True)
                else:
                    tid = self.rmap.tables[int(self.rng.integers(0, len(self.rmap.tables)))].id
                    if self._is_table_seated(tid):
                        self.place_random_order(tid, spawn_customer_if_empty=False)

    def _acquire_pickup_or_wait(
        self,
        robot: OmniRobot,
        *,
        precomputed_plan: PlanResult | None = None,
        precomputed_target: Point2D | None = None,
    ) -> None:
        free_wps = [
            wp
            for wp in self.rmap.kitchen.pickup_waypoints
            if wp.id not in self.reserved_waypoints
        ]
        if free_wps:
            wp = min(free_wps, key=lambda w: math.hypot(w.x - robot.x, w.y - robot.y))
            wp_pt = Point2D(wp.x, wp.y)
            self._release_parking_slot(robot.id)
            robot.assigned_parking_slot = None
            self.reserved_waypoints[wp.id] = robot.id
            robot.assigned_pickup_id = wp.id
            robot.state = RobotState.AT_PICKUP_COUNTER
            if (
                precomputed_plan is not None
                and precomputed_target is not None
                and precomputed_plan.algorithm == robot.planner_type
                and wp_pt.distance_to(precomputed_target) <= 1e-4
            ):
                self._apply_plan_result(robot, precomputed_plan)
            else:
                self._plan_robot_to(robot, wp_pt)
            return

        slot = self._allocate_parking_slot(robot.id)
        robot.assigned_parking_slot = slot
        robot.assigned_pickup_id = None
        robot.state = RobotState.WAITING_PICKUP_SLOT
        if slot is not None and robot.position.distance_to(slot) > PARKING_ARRIVAL_RADIUS:
            self._plan_robot_to(robot, slot)
        else:
            robot.global_path.clear()

    def _promote_waiting_robots(self) -> None:
        for robot in self.robots:
            if robot.state != RobotState.WAITING_PICKUP_SLOT:
                continue
            free_wps = [
                wp
                for wp in self.rmap.kitchen.pickup_waypoints
                if wp.id not in self.reserved_waypoints
            ]
            if not free_wps:
                break
            wp = min(free_wps, key=lambda w: math.hypot(w.x - robot.x, w.y - robot.y))
            self._release_parking_slot(robot.id)
            robot.assigned_parking_slot = None
            self.reserved_waypoints[wp.id] = robot.id
            robot.assigned_pickup_id = wp.id
            robot.state = RobotState.AT_PICKUP_COUNTER
            self._plan_robot_to(robot, Point2D(wp.x, wp.y))

    def _ready_dish_count(self) -> int:
        count = 0
        for oid in self.ready_queue:
            order = self._orders_by_id.get(oid)
            if order is not None and order.status == DishStatus.READY_FOR_DELIVERY:
                count += 1
        return count

    def _select_unblocked_idle_robot(
        self,
        idle_robots: list[OmniRobot],
        target: Point2D,
    ) -> tuple[OmniRobot, PlanResult | None]:
        """Pick the clearest outermost idle robot with the shortest actual path to target."""
        # Prefer candidates outside parking or shallower in the bay, then closest to target.
        ordered = sorted(
            idle_robots,
            key=lambda r: (
                r.stuck_replan_count > 0,
                r.position.distance_to(target)
                + (
                    0.15 * max(0.0, self._parking_depth(r.position))
                    if self._is_in_or_near_parking_zone(r, margin=0.0)
                    else 0.0
                ),
            ),
        )
        best_robot: OmniRobot | None = None
        best_plan: PlanResult | None = None
        best_score: tuple[bool, bool, float] = (True, True, math.inf)
        best_clean_len = math.inf
        clean_evaluated = 0
        max_clean_evals = 2

        base_cost_map = (
            self._build_base_traffic_cost_map() if self.enable_traffic_cost else None
        )
        if base_cost_map is not None:
            self._clear_cost_anchors(base_cost_map, target)

        for idx, candidate in enumerate(ordered):
            if clean_evaluated >= max_clean_evals:
                break
            cand_dist = candidate.position.distance_to(target)
            if not best_score[0] and not best_score[1] and cand_dist >= best_clean_len + 0.5:
                break
            aware_grid = self._planning_grid_for(candidate)
            if base_cost_map is not None:
                cost_map = base_cost_map.copy()
                self._clear_cost_anchors(cost_map, candidate.position)
            else:
                cost_map = None
            res = plan_path(
                aware_grid,
                candidate.position,
                target,
                PlannerType.ASTAR,
                snap_goal_to_free=True,
                cost_map=cost_map,
            )
            if not res.success:
                continue
            is_snapped = bool(res.start_snapped)
            is_stuck = candidate.stuck_replan_count > 0
            if not is_snapped and not is_stuck:
                clean_evaluated += 1
            depth_tiebreak = (
                0.08 * max(0.0, self._parking_depth(candidate.position))
                if self._is_in_or_near_parking_zone(candidate, margin=0.0)
                else 0.0
            )
            score = (is_snapped, is_stuck, res.path_length + depth_tiebreak)
            if score < best_score:
                best_score = score
                best_robot = candidate
                best_plan = res
                if not is_snapped and not is_stuck:
                    best_clean_len = res.path_length
            # Stop early if the first clean candidate already has a near-direct path
            # shorter than (or competitive with) the next candidate's straight-line bound.
            if (
                not is_snapped
                and not is_stuck
                and clean_evaluated == 1
                and res.path_length <= 1.25 * cand_dist
                and idx + 1 < len(ordered)
                and res.path_length <= ordered[idx + 1].position.distance_to(target) + 0.5
            ):
                break

        if best_robot is not None:
            return best_robot, best_plan
        return ordered[0], None

    def _dispatch_idle_robots(self) -> None:
        idle_robots = [r for r in self.robots if r.state == RobotState.IDLE_IN_PARKING]
        if not idle_robots:
            return

        dispatched = 0
        max_dispatch_per_tick = 1

        ready_count = self._ready_dish_count()
        if ready_count > 0:
            enroute_capacity = sum(
                ROBOT_TRAY_CAPACITY - len(r.tray)
                for r in self.robots
                if r.state in (RobotState.AT_PICKUP_COUNTER, RobotState.WAITING_PICKUP_SLOT)
            )
            wps = self.rmap.kitchen.pickup_waypoints
            if wps:
                while (
                    ready_count > enroute_capacity
                    and idle_robots
                    and dispatched < max_dispatch_per_tick
                ):
                    free_wps = [wp for wp in wps if wp.id not in self.reserved_waypoints]
                    target_wps = free_wps if free_wps else wps
                    cx = sum(wp.x for wp in target_wps) / len(target_wps)
                    cy = sum(wp.y for wp in target_wps) / len(target_wps)
                    pickup_ref = Point2D(cx, cy)
                    robot, pre_plan = self._select_unblocked_idle_robot(idle_robots, pickup_ref)
                    idle_robots.remove(robot)
                    self._acquire_pickup_or_wait(
                        robot,
                        precomputed_plan=pre_plan,
                        precomputed_target=pickup_ref,
                    )
                    enroute_capacity += ROBOT_TRAY_CAPACITY - len(robot.tray)
                    dispatched += 1

        if not idle_robots or dispatched >= max_dispatch_per_tick:
            return

        pending_tables: list[int] = []
        seen_tables: set[int] = set()
        for order in self._sync_active_orders():
            if (
                order.status == DishStatus.PENDING_PICKUP
                and order.table_id not in self.table_order_robot
                and order.table_id not in seen_tables
                and order.table_id in self._tables_by_id
            ):
                seen_tables.add(order.table_id)
                pending_tables.append(order.table_id)

        for tid in pending_tables:
            if not idle_robots or dispatched >= max_dispatch_per_tick:
                break
            table = self._tables_by_id[tid]
            wp = table.service_waypoint
            robot, pre_plan = self._select_unblocked_idle_robot(idle_robots, wp)
            idle_robots.remove(robot)

            self._release_parking_slot(robot.id)
            robot.assigned_parking_slot = None
            robot.target_table_id = tid
            robot.service_timer = SERVICE_COUNTDOWN_SECONDS
            robot.waypoint_blocked_timer = 0.0
            robot.state = RobotState.MOVING_TO_TABLE_ORDER
            self.table_order_robot[tid] = robot.id
            if pre_plan is not None and pre_plan.algorithm == robot.planner_type:
                self._apply_plan_result(robot, pre_plan)
            else:
                self._plan_robot_to(robot, wp)
            dispatched += 1

    def _check_table_arrival(
        self,
        robot: OmniRobot,
        table: Table,
        dt: float,
    ) -> bool:
        wp = table.service_waypoint
        dist_wp = robot.position.distance_to(wp)
        if dist_wp <= WAYPOINT_ARRIVAL_RADIUS:
            robot.waypoint_blocked_timer = 0.0
            return True

        x0, y0, x1, y1 = table.bounds
        cx = min(max(robot.x, x0), x1)
        cy = min(max(robot.y, y0), y1)
        dist_table_edge = math.hypot(robot.x - cx, robot.y - cy)
        if dist_wp <= WAYPOINT_BLOCKED_RADIUS and dist_table_edge <= 0.75:
            robot.waypoint_blocked_timer += dt
            if robot.waypoint_blocked_timer >= WAYPOINT_BLOCKED_TIMEOUT:
                robot.waypoint_blocked_timer = 0.0
                return True
        elif dist_wp > WAYPOINT_BLOCKED_RADIUS:
            robot.waypoint_blocked_timer = 0.0
        return False

    def _send_robot_to_parking(self, robot: OmniRobot) -> None:
        slot = self._allocate_parking_slot(robot.id)
        robot.assigned_parking_slot = slot
        robot.target_table_id = None
        robot.state = RobotState.IDLE_IN_PARKING
        if slot is not None and robot.position.distance_to(slot) > PARKING_ARRIVAL_RADIUS:
            self._plan_robot_to(robot, slot)
        else:
            robot.global_path.clear()

    def _step_robot_fsm(self, robot: OmniRobot, dt: float) -> bool:
        """Advance robot FSM by dt; return True if robot should follow global_path via DWA."""
        if robot.state in (RobotState.IDLE_IN_PARKING, RobotState.WAITING_PICKUP_SLOT):
            if robot.assigned_parking_slot is None:
                robot.assigned_parking_slot = self._allocate_parking_slot(robot.id)
            slot = robot.assigned_parking_slot
            if slot is not None and robot.position.distance_to(slot) > PARKING_ARRIVAL_RADIUS:
                if not robot.global_path:
                    self._plan_robot_to(robot, slot)
                return True
            robot.global_path.clear()
            return False

        if robot.state == RobotState.MOVING_TO_TABLE_ORDER:
            table = (
                self._tables_by_id.get(robot.target_table_id)
                if robot.target_table_id is not None
                else None
            )
            if table is None:
                self._send_robot_to_parking(robot)
                return False
            if self._check_table_arrival(robot, table, dt):
                robot.state = RobotState.TAKING_ORDER
                robot.service_timer = SERVICE_COUNTDOWN_SECONDS
                robot.global_path.clear()
                robot.clear_detour_state()
                return False
            if not robot.global_path:
                self._plan_robot_to(robot, table.service_waypoint)
            return True

        if robot.state == RobotState.TAKING_ORDER:
            robot.service_timer = max(0.0, robot.service_timer - dt)
            if robot.service_timer <= 0.0:
                tid = robot.target_table_id
                collected = self.collected_orders.setdefault(robot.id, [])
                for order in self.orders:
                    if order.table_id == tid and order.status == DishStatus.PENDING_PICKUP:
                        order.status = DishStatus.ORDER_COLLECTED
                        order.assigned_robot_id = robot.id
                        collected.append(order)
                if tid is not None and self.table_order_robot.get(tid) == robot.id:
                    del self.table_order_robot[tid]
                robot.target_table_id = None
                self._acquire_pickup_or_wait(robot)
            return False

        if robot.state == RobotState.RETURNING_TO_PICKUP:
            self._acquire_pickup_or_wait(robot)
            return bool(robot.global_path)

        if robot.state == RobotState.AT_PICKUP_COUNTER:
            wp = (
                self._pickups_by_id.get(robot.assigned_pickup_id)
                if robot.assigned_pickup_id is not None
                else None
            )
            if wp is None:
                self._acquire_pickup_or_wait(robot)
                return False
            wp_pt = Point2D(wp.x, wp.y)
            if robot.position.distance_to(wp_pt) <= WAYPOINT_ARRIVAL_RADIUS:
                for order in self.collected_orders.pop(robot.id, []):
                    order.status = DishStatus.COOKING
                    order.assigned_robot_id = None

                while robot.has_tray_space and self.ready_queue:
                    oid = self.ready_queue.popleft()
                    order = self._orders_by_id.get(oid)
                    if order is None or order.status != DishStatus.READY_FOR_DELIVERY:
                        continue
                    order.status = DishStatus.IN_TRANSIT
                    order.assigned_robot_id = robot.id
                    robot.tray.append(order)

                self._release_pickup_waypoint(robot.id)
                robot.assigned_pickup_id = None
                robot.clear_detour_state()

                if robot.tray:
                    ordered_tables = order_tables_nearest_neighbor(
                        robot.position,
                        [o.table_id for o in robot.tray],
                        self._tables_by_id,
                    )
                    robot.target_table_id = ordered_tables[0]
                    robot.waypoint_blocked_timer = 0.0
                    robot.state = RobotState.DELIVERING_FOOD
                    self._plan_robot_to(
                        robot,
                        self._tables_by_id[robot.target_table_id].service_waypoint,
                    )
                else:
                    self._send_robot_to_parking(robot)
                return False

            if not robot.global_path:
                self._plan_robot_to(robot, wp_pt)
            return True

        if robot.state == RobotState.DELIVERING_FOOD:
            table = (
                self._tables_by_id.get(robot.target_table_id)
                if robot.target_table_id is not None
                else None
            )
            if table is None:
                robot.global_path.clear()
                return False
            if self._check_table_arrival(robot, table, dt):
                robot.state = RobotState.SERVING_FOOD
                robot.service_timer = SERVICE_COUNTDOWN_SECONDS
                robot.global_path.clear()
                robot.clear_detour_state()
                return False
            if not robot.global_path:
                self._plan_robot_to(robot, table.service_waypoint)
            return True

        if robot.state == RobotState.SERVING_FOOD:
            robot.service_timer = max(0.0, robot.service_timer - dt)
            if robot.service_timer <= 0.0:
                tid = robot.target_table_id
                remaining_tray: list[DishOrder] = []
                for order in robot.tray:
                    if order.table_id == tid:
                        order.status = DishStatus.DELIVERED
                        order.assigned_robot_id = None
                        self.delivered_count += 1
                    else:
                        remaining_tray.append(order)
                robot.tray = remaining_tray

                if robot.tray:
                    ordered_tables = order_tables_nearest_neighbor(
                        robot.position,
                        [o.table_id for o in robot.tray],
                        self._tables_by_id,
                    )
                    robot.target_table_id = ordered_tables[0]
                    robot.waypoint_blocked_timer = 0.0
                    robot.state = RobotState.DELIVERING_FOOD
                    self._plan_robot_to(
                        robot,
                        self._tables_by_id[robot.target_table_id].service_waypoint,
                    )
                elif self._ready_dish_count() > 0:
                    robot.target_table_id = None
                    self._acquire_pickup_or_wait(robot)
                else:
                    self._send_robot_to_parking(robot)
            return False

        return False

    def _remaining_path_length(self, robot: OmniRobot) -> float:
        """Compute remaining arc length from the robot's nearest point on global_path to goal."""
        path = robot.global_path
        if not path:
            return 0.0
        closest_idx = 0
        best_dist = math.inf
        rx, ry = robot.x, robot.y
        for idx, pt in enumerate(path):
            d = math.hypot(pt.x - rx, pt.y - ry)
            if d < best_dist:
                best_dist = d
                closest_idx = idx
        total = best_dist
        for idx in range(closest_idx + 1, len(path)):
            total += path[idx - 1].distance_to(path[idx])
        return total

    def _current_task_target(self, robot: OmniRobot) -> Point2D | None:
        if robot.state in (RobotState.MOVING_TO_TABLE_ORDER, RobotState.DELIVERING_FOOD):
            if robot.target_table_id is None:
                return None
            table = self._tables_by_id.get(robot.target_table_id)
            return table.service_waypoint if table is not None else None
        if robot.state == RobotState.AT_PICKUP_COUNTER:
            if robot.assigned_pickup_id is None:
                return None
            wp = self._pickups_by_id.get(robot.assigned_pickup_id)
            return Point2D(wp.x, wp.y) if wp is not None else None
        return None

    def _estimate_blocked_point(
        self,
        robot: OmniRobot,
        other_robots: Sequence[OmniRobot],
    ) -> Point2D:
        """Estimate the world point ahead of the robot that caused a stuck event."""
        nearest_other: OmniRobot | None = None
        best_d = 1.25
        for other in other_robots:
            d = math.hypot(other.x - robot.x, other.y - robot.y)
            if 1e-6 < d < best_d:
                best_d = d
                nearest_other = other
        if nearest_other is not None:
            return Point2D(nearest_other.x, nearest_other.y)

        lh = select_lookahead_waypoint(robot.x, robot.y, robot.global_path, 0.75)
        if lh is not None:
            dx = lh.x - robot.x
            dy = lh.y - robot.y
            norm = math.hypot(dx, dy)
            if norm > 1e-6:
                step = min(0.75, norm)
                return Point2D(robot.x + dx / norm * step, robot.y + dy / norm * step)
        return Point2D(robot.x + 0.6 * math.cos(robot.theta), robot.y + 0.6 * math.sin(robot.theta))

    def _try_cooperative_shortcut(self, robot: OmniRobot) -> bool:
        """Re-evaluate a detour when shared belief reports the blocked zone is freshly clear."""
        belief = self.belief_map
        if belief is None or not robot.detour_blocked_points:
            return False
        cfg = self.cooperative_replan_config
        if robot.shortcut_switch_count >= cfg.max_switches_per_task:
            return False
        if (self.sim_time - robot.last_shortcut_eval_time) < cfg.eval_cooldown_s:
            return False
        target = self._current_task_target(robot)
        if target is None:
            return False
        rem_len = self._remaining_path_length(robot)
        direct_dist = robot.position.distance_to(target)
        if rem_len < cfg.min_detour_ratio * max(direct_dist, 1e-6):
            return False
        if (rem_len - direct_dist) < cfg.min_detour_excess_m:
            return False

        is_fresh, staleness_ratio = belief.has_fresh_clearance(
            robot.detour_blocked_points,
            self.sim_time,
            exclude_observer_id=robot.id,
        )
        if not is_fresh:
            return False

        robot.last_shortcut_eval_time = self.sim_time
        self.shortcut_evals += 1

        aware_grid = self._planning_grid_for(robot, include_people=True)
        cost_map = (
            self._build_traffic_cost_map(robot, target) if self.enable_traffic_cost else None
        )
        cand = plan_path(
            aware_grid,
            robot.position,
            target,
            robot.planner_type,
            snap_goal_to_free=True,
            cost_map=cost_map,
        )
        if not cand.success or not cand.path:
            self.shortcut_rejected_hysteresis += 1
            return False

        cur_lh = select_lookahead_waypoint(robot.x, robot.y, robot.global_path, 0.9)
        cand_lh = select_lookahead_waypoint(robot.x, robot.y, cand.path, 0.9)
        heading_cos = 1.0
        if cur_lh is not None and cand_lh is not None:
            cx, cy = cur_lh.x - robot.x, cur_lh.y - robot.y
            nx, ny = cand_lh.x - robot.x, cand_lh.y - robot.y
            cn, nn = math.hypot(cx, cy), math.hypot(nx, ny)
            if cn > 1e-6 and nn > 1e-6:
                heading_cos = max(-1.0, min(1.0, (cx * nx + cy * ny) / (cn * nn)))

        turn_penalty = cfg.heading_turn_penalty_m * 0.5 * (1.0 - heading_cos)
        risk_penalty = cfg.staleness_risk_penalty_m * staleness_ratio
        c_keep = rem_len
        c_switch = cand.path_length + cfg.switch_penalty_m + turn_penalty + risk_penalty
        net_saving = c_keep - c_switch
        raw_saving = c_keep - cand.path_length
        if net_saving >= cfg.min_saving_m and raw_saving >= cfg.min_saving_ratio * c_keep:
            self._apply_plan_result(robot, cand)
            robot.shortcut_switch_count += 1
            robot.last_shortcut_switch_time = self.sim_time
            robot.shortcut_re_stuck_counted = False
            robot.detour_blocked_points.clear()
            self.shortcut_switches += 1
            self.shortcut_total_saved_m += max(0.0, raw_saving)
            return True

        self.shortcut_rejected_hysteresis += 1
        return False

    def step(
        self,
        dt: float = SIM_DT,
        *,
        manual_inputs: Mapping[str, ManualKeyInput] | None = None,
        debug_robot_id: str | None = None,
    ) -> None:
        """Advance the entire simulation by dt seconds."""
        _require_non_negative_finite(dt, "dt")
        if self.is_paused or dt == 0.0:
            return

        if self.phase == SimPhase.MAPPING:
            self._step_slam_mapping(dt)
            return

        self.sim_time += dt

        for order in self._sync_active_orders():
            if order.advance_cooking(dt) and order.id not in self.ready_queue:
                self.ready_queue.append(order.id)

        self._step_auto_scenarios(dt)

        tables_to_auto_order = self.customer_flow.step(
            dt,
            table_ready_to_eat=self._is_table_ready_to_eat,
            robots=self.robots,
        )
        for tid in tables_to_auto_order:
            pending_items = self.pending_table_orders.pop(tid, None)
            if pending_items is not None:
                self.place_order(tid, pending_items, spawn_customer_if_empty=False)
            else:
                self.place_random_order(tid, spawn_customer_if_empty=False)

        for tid in list(self.table_session_orders):
            if not self.customer_flow.is_table_occupied(tid):
                oids = self.table_session_orders[tid]
                if oids and all(
                    self._orders_by_id[oid].status == DishStatus.DELIVERED
                    for oid in oids
                    if oid in self._orders_by_id
                ):
                    del self.table_session_orders[tid]

        all_ppl = self.all_people()
        step_all_people(
            all_ppl,
            dt,
            self.rmap,
            robots=self.robots,
            rng=self.rng,
            static_index=self._static_obstacle_index,
        )

        self._promote_waiting_robots()
        self._dispatch_idle_robots()
        shortcut_evals_this_step = 0

        for robot in self.robots:
            if robot.is_manual:
                other_robots = [r for r in self.robots if r.id != robot.id]
                robot.update_perception(
                    self.lidar,
                    people=all_ppl,
                    other_robots=other_robots,
                    add_noise=self.lidar_noise,
                )
                if self.belief_map is not None:
                    if robot.last_scan is not None:
                        self.belief_map.update_from_scan(robot.last_scan, self.sim_time, robot.id)
                    self.belief_map.update_from_traversal(
                        robot.x,
                        robot.y,
                        math.hypot(robot.vx, robot.vy),
                        self.sim_time,
                        robot.id,
                    )
                robot.reset_stuck_state()
                robot.dwa_trajectories = []
                if manual_inputs is not None and robot.id in manual_inputs:
                    robot.step_manual(
                        manual_inputs[robot.id],
                        dt,
                        dynamic_obstacles=other_robots,
                    )
                continue

            should_move = self._step_robot_fsm(robot, dt)
            moving_with_path = should_move and bool(robot.global_path)
            needs_perception = moving_with_path or (
                debug_robot_id is None or robot.id == debug_robot_id
            )
            other_robots: list[OmniRobot] | None = None
            if needs_perception:
                other_robots = [r for r in self.robots if r.id != robot.id]
                robot.update_perception(
                    self.lidar,
                    people=all_ppl,
                    other_robots=other_robots,
                    add_noise=self.lidar_noise,
                )
                if self.belief_map is not None:
                    if robot.last_scan is not None:
                        self.belief_map.update_from_scan(robot.last_scan, self.sim_time, robot.id)
                    self.belief_map.update_from_traversal(
                        robot.x,
                        robot.y,
                        math.hypot(robot.vx, robot.vy),
                        self.sim_time,
                        robot.id,
                    )

            if moving_with_path:
                if other_robots is None:
                    other_robots = [r for r in self.robots if r.id != robot.id]
                if (
                    robot.state in (RobotState.IDLE_IN_PARKING, RobotState.WAITING_PICKUP_SLOT)
                    and robot.assigned_parking_slot is not None
                    and self._is_parking_slot_blocked(robot, robot.assigned_parking_slot)
                ):
                    self._reallocate_parking_slot_if_blocked(robot, force_switch=True)
                    if robot.assigned_parking_slot is not None:
                        self._plan_robot_to(robot, robot.assigned_parking_slot)

                if robot.recovery_timer > 0.0:
                    robot.recovery_timer = max(0.0, robot.recovery_timer - dt)
                    robot.dwa_trajectories = []
                    vx_cmd, vy_cmd, omega_cmd = self._compute_stuck_recovery_velocity(
                        robot, other_robots
                    )
                    if robot.recovery_timer <= 0.0:
                        self._replan_for_current_state(robot)
                else:
                    near_target_wp = (
                        robot.state in (RobotState.MOVING_TO_TABLE_ORDER, RobotState.DELIVERING_FOOD)
                        and robot.target_table_id in self._tables_by_id
                        and robot.position.distance_to(
                            self._tables_by_id[robot.target_table_id].service_waypoint
                        )
                        <= WAYPOINT_BLOCKED_RADIUS
                    )
                    if (
                        robot.waypoint_blocked_timer <= 0.0
                        and not near_target_wp
                        and self._update_stuck_detector(robot, dt)
                    ):
                        if self.belief_map is not None:
                            blk_pt = self._estimate_blocked_point(robot, other_robots)
                            self.belief_map.record_blocked_zone(
                                blk_pt.x, blk_pt.y, self.sim_time, robot.id
                            )
                            robot.detour_blocked_points = [blk_pt]
                            if (
                                not robot.shortcut_re_stuck_counted
                                and (self.sim_time - robot.last_shortcut_switch_time)
                                <= self.cooperative_replan_config.re_stuck_monitor_s
                            ):
                                self.shortcut_re_stuck_events += 1
                                robot.shortcut_re_stuck_counted = True
                        self._replan_for_current_state(robot)
                        if robot.stuck_replan_count >= STUCK_MAX_REPLANS_BEFORE_RECOVERY:
                            robot.recovery_timer = STUCK_RECOVERY_DURATION
                    elif (
                        self.belief_map is not None
                        and not near_target_wp
                        and robot.detour_blocked_points
                        and shortcut_evals_this_step
                        < self.cooperative_replan_config.max_evals_per_step
                    ):
                        prev_evals = self.shortcut_evals
                        self._try_cooperative_shortcut(robot)
                        if self.shortcut_evals > prev_evals:
                            shortcut_evals_this_step += 1

                    if robot.recovery_timer > 0.0:
                        robot.dwa_trajectories = []
                        vx_cmd, vy_cmd, omega_cmd = self._compute_stuck_recovery_velocity(
                            robot, other_robots
                        )
                    else:
                        dwa = self.dwa_planner.compute_velocity(
                            robot,
                            robot.global_path,
                            robot.last_scan,
                            people=(),
                            other_robots=other_robots,
                            store_trajectories=(
                                debug_robot_id is None or robot.id == debug_robot_id
                            ),
                            min_clearance=(
                                SAFETY_BRAKE_DISTANCE + 0.01
                                if self._is_in_or_near_parking_zone(robot)
                                else None
                            ),
                        )
                        vx_cmd, vy_cmd, omega_cmd = dwa.vx_body, dwa.vy_body, dwa.omega
            else:
                robot.reset_stuck_state()
                robot.dwa_trajectories = []
                vx_cmd, vy_cmd, omega_cmd = 0.0, 0.0, 0.0

            robot.step_kinematics(
                vx_cmd,
                vy_cmd,
                omega_cmd,
                dt,
                dynamic_obstacles=other_robots if other_robots is not None else (),
            )
