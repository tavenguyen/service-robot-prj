"""Global 2D grid path planners (A* and Dijkstra) on GlobalOccupancyGrid."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np

from core.models import PlannerType, Point2D
from core.occupancy_grid import CELL_FREE, GlobalOccupancyGrid


@dataclass(frozen=True, slots=True)
class PlanResult:
    """Result of a global grid path planning query."""

    path: list[Point2D]
    plan_time_ms: float
    visited_nodes: int
    path_length: float
    success: bool
    algorithm: PlannerType
    start_snapped: bool = False
    goal_snapped: bool = False


def _resolve_algorithm(algorithm: PlannerType | str) -> PlannerType:
    if isinstance(algorithm, PlannerType):
        return algorithm
    if isinstance(algorithm, str):
        try:
            return PlannerType(algorithm)
        except ValueError as exc:
            raise ValueError(f"Unknown planner algorithm: {algorithm!r}") from exc
    raise ValueError(f"Unknown planner algorithm: {algorithm!r}")


def _compute_path_length(path: list[Point2D]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(path)):
        total += path[i - 1].distance_to(path[i])
    return total


def _run_grid_search(
    grid: GlobalOccupancyGrid,
    start: Point2D,
    goal: Point2D,
    algorithm: PlannerType,
    *,
    snap_goal_to_free: bool,
    cost_map: np.ndarray | None = None,
) -> PlanResult:
    t0 = time.perf_counter()

    start_snapped = False
    goal_snapped = False

    start_cell = grid.world_to_grid(start.x, start.y)
    if start_cell is None or grid.is_occupied(start_cell[0], start_cell[1]):
        snapped_start = grid.find_nearest_free_cell(start.x, start.y)
        if snapped_start is None:
            return PlanResult(
                path=[],
                plan_time_ms=(time.perf_counter() - t0) * 1000.0,
                visited_nodes=0,
                path_length=0.0,
                success=False,
                algorithm=algorithm,
                start_snapped=False,
                goal_snapped=False,
            )
        start_cell = snapped_start
        start_snapped = True

    goal_cell = grid.world_to_grid(goal.x, goal.y)
    if goal_cell is None or grid.is_occupied(goal_cell[0], goal_cell[1]):
        if not snap_goal_to_free:
            return PlanResult(
                path=[],
                plan_time_ms=(time.perf_counter() - t0) * 1000.0,
                visited_nodes=0,
                path_length=0.0,
                success=False,
                algorithm=algorithm,
                start_snapped=start_snapped,
                goal_snapped=False,
            )
        snapped_goal = grid.find_nearest_free_cell(goal.x, goal.y)
        if snapped_goal is None:
            return PlanResult(
                path=[],
                plan_time_ms=(time.perf_counter() - t0) * 1000.0,
                visited_nodes=0,
                path_length=0.0,
                success=False,
                algorithm=algorithm,
                start_snapped=start_snapped,
                goal_snapped=False,
            )
        goal_cell = snapped_goal
        goal_snapped = True

    rows = grid.rows
    cols = grid.cols
    res = grid.resolution
    occ = grid.grid
    use_astar = algorithm == PlannerType.ASTAR

    start_r, start_c = start_cell
    goal_r, goal_c = goal_cell
    start_idx = start_r * cols + start_c
    goal_idx = goal_r * cols + goal_c

    total_cells = rows * cols
    inf = float("inf")
    g_score = [inf] * total_cells
    parent = [-1] * total_cells
    closed = bytearray(total_cells)

    g_score[start_idx] = 0.0
    h0 = math.hypot(start_r - goal_r, start_c - goal_c) * res if use_astar else 0.0
    open_heap: list[tuple[float, float, int]] = [(h0, h0, start_idx)]

    cardinal_cost = res
    diagonal_cost = math.sqrt(2.0) * res
    directions = (
        (-1, 0, cardinal_cost, False),
        (1, 0, cardinal_cost, False),
        (0, -1, cardinal_cost, False),
        (0, 1, cardinal_cost, False),
        (-1, -1, diagonal_cost, True),
        (-1, 1, diagonal_cost, True),
        (1, -1, diagonal_cost, True),
        (1, 1, diagonal_cost, True),
    )

    visited_nodes = 0
    found = False

    while open_heap:
        _, _, cur_idx = heapq.heappop(open_heap)
        if closed[cur_idx]:
            continue
        closed[cur_idx] = 1
        visited_nodes += 1

        if cur_idx == goal_idx:
            found = True
            break

        r, c = divmod(cur_idx, cols)
        g_cur = g_score[cur_idx]

        for dr, dc, step_cost, is_diag in directions:
            nr = r + dr
            nc = c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if occ[nr, nc] != CELL_FREE:
                continue
            if is_diag and occ[r + dr, c] != CELL_FREE and occ[r, c + dc] != CELL_FREE:
                continue

            n_idx = nr * cols + nc
            if closed[n_idx]:
                continue

            extra_cost = float(cost_map[nr, nc]) if cost_map is not None else 0.0
            tentative_g = g_cur + step_cost + extra_cost
            if tentative_g < g_score[n_idx]:
                g_score[n_idx] = tentative_g
                parent[n_idx] = cur_idx
                h = math.hypot(nr - goal_r, nc - goal_c) * res if use_astar else 0.0
                heapq.heappush(open_heap, (tentative_g + h, h, n_idx))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not found:
        return PlanResult(
            path=[],
            plan_time_ms=elapsed_ms,
            visited_nodes=visited_nodes,
            path_length=0.0,
            success=False,
            algorithm=algorithm,
            start_snapped=start_snapped,
            goal_snapped=goal_snapped,
        )

    cells: list[tuple[int, int]] = []
    trace = goal_idx
    while trace != -1:
        cells.append(divmod(trace, cols))
        trace = parent[trace]
    cells.reverse()

    path = [grid.grid_to_world(r, c) for (r, c) in cells]
    path_length = _compute_path_length(path)

    return PlanResult(
        path=path,
        plan_time_ms=elapsed_ms,
        visited_nodes=visited_nodes,
        path_length=path_length,
        success=True,
        algorithm=algorithm,
        start_snapped=start_snapped,
        goal_snapped=goal_snapped,
    )


def plan_astar(
    grid: GlobalOccupancyGrid,
    start: Point2D,
    goal: Point2D,
    *,
    snap_goal_to_free: bool = False,
    cost_map: np.ndarray | None = None,
) -> PlanResult:
    """Plan an optimal 8-directional grid path using A* with Euclidean heuristic."""
    return _run_grid_search(
        grid,
        start,
        goal,
        PlannerType.ASTAR,
        snap_goal_to_free=snap_goal_to_free,
        cost_map=cost_map,
    )


def plan_dijkstra(
    grid: GlobalOccupancyGrid,
    start: Point2D,
    goal: Point2D,
    *,
    snap_goal_to_free: bool = False,
    cost_map: np.ndarray | None = None,
) -> PlanResult:
    """Plan an optimal 8-directional grid path using Dijkstra's algorithm."""
    return _run_grid_search(
        grid,
        start,
        goal,
        PlannerType.DIJKSTRA,
        snap_goal_to_free=snap_goal_to_free,
        cost_map=cost_map,
    )


def plan_path(
    grid: GlobalOccupancyGrid,
    start: Point2D,
    goal: Point2D,
    algorithm: PlannerType | str = PlannerType.ASTAR,
    *,
    snap_goal_to_free: bool = False,
    cost_map: np.ndarray | None = None,
) -> PlanResult:
    """Dispatch global path planning to the requested algorithm."""
    resolved = _resolve_algorithm(algorithm)
    return _run_grid_search(
        grid,
        start,
        goal,
        resolved,
        snap_goal_to_free=snap_goal_to_free,
        cost_map=cost_map,
    )
