"""Comprehensive map audit, grid reachability analysis, and edge-case validator."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from core.models import (
    INFLATION_RADIUS,
    MAX_SERVICE_DISTANCE,
    MIN_ENTRANCE_SIZE,
    PARKING_SLOT_SPACING,
    Chair,
    Entrance,
    ParkingZone,
    PickupWaypoint,
    Point2D,
    RestaurantMap,
    Table,
)


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Single map validation finding with optional code, hint, and spatial coordinates."""

    severity: Literal["ERROR", "WARNING"]
    message: str
    target: str = ""
    code: str = ""
    hint: str = ""
    location: Point2D | None = None
    secondary_location: Point2D | None = None


@dataclass(frozen=True, slots=True)
class ReadinessCheck:
    """Status summary for one category of the map readiness checklist."""

    key: str
    label: str
    status: Literal["PASS", "WARN", "FAIL"]
    detail: str


@dataclass(frozen=True, slots=True)
class MapAuditReport:
    """Full audit result combining readiness checklist, issues, parking slots, and reachability."""

    checklist: list[ReadinessCheck]
    issues: list[ValidationIssue]
    usable_parking_slots: list[Point2D]
    blocked_parking_slots: list[Point2D]
    unreachable_targets: frozenset[str]
    reachable_mask: np.ndarray
    free_space_ratio: float

    @property
    def error_count(self) -> int:
        """Return the number of ERROR-severity issues."""
        return sum(1 for issue in self.issues if issue.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        """Return the number of WARNING-severity issues."""
        return sum(1 for issue in self.issues if issue.severity == "WARNING")

    @property
    def is_ready(self) -> bool:
        """Return True if the map has zero ERROR-severity issues."""
        return self.error_count == 0


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return True if two axis-aligned boxes (min_x, min_y, max_x, max_y) overlap strictly."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _circle_overlaps_box(
    cx: float,
    cy: float,
    r: float,
    box: tuple[float, float, float, float],
) -> bool:
    """Return True if a circle (cx, cy, r) strictly overlaps an axis-aligned box."""
    min_x, min_y, max_x, max_y = box
    closest_x = min(max(cx, min_x), max_x)
    closest_y = min(max(cy, min_y), max_y)
    return math.hypot(cx - closest_x, cy - closest_y) < r - 1e-9


def _point_in_inflated_obstacles(
    px: float,
    py: float,
    rmap: RestaurantMap,
    pad: float = INFLATION_RADIUS,
) -> str | None:
    """Return the first obstacle label containing (px, py) within pad, or None."""
    for idx, wall in enumerate(rmap.walls):
        if wall.contains_point(px, py, pad=pad):
            return f"wall[{idx}]"
    for table in rmap.tables:
        if table.contains_point(px, py, pad=pad):
            return f"table:{table.id}"
        for c_idx, chair in enumerate(table.chairs):
            if chair.contains_point(px, py, pad=pad):
                return f"table:{table.id}.chair[{c_idx}]"
    return None


def _build_inflated_occupancy_grid(
    rmap: RestaurantMap,
    inflation_radius: float = INFLATION_RADIUS,
) -> np.ndarray:
    """Rasterize walls, tables, and chairs inflated by inflation_radius onto a boolean grid."""
    res = rmap.resolution
    cols = max(1, int(round(rmap.width / res)))
    rows = max(1, int(round(rmap.height / res)))
    occupied = np.zeros((rows, cols), dtype=bool)

    xs = (np.arange(cols, dtype=np.float64) + 0.5) * res
    ys = (np.arange(rows, dtype=np.float64) + 0.5) * res

    def _fill_box(bounds: tuple[float, float, float, float]) -> None:
        ix0 = bounds[0] - inflation_radius
        iy0 = bounds[1] - inflation_radius
        ix1 = bounds[2] + inflation_radius
        iy1 = bounds[3] + inflation_radius
        c0 = max(0, int(math.floor(ix0 / res)) - 1)
        c1 = min(cols, int(math.ceil(ix1 / res)) + 1)
        r0 = max(0, int(math.floor(iy0 / res)) - 1)
        r1 = min(rows, int(math.ceil(iy1 / res)) + 1)
        if c0 >= c1 or r0 >= r1:
            return
        c_mask = (xs[c0:c1] >= ix0) & (xs[c0:c1] <= ix1)
        r_mask = (ys[r0:r1] >= iy0) & (ys[r0:r1] <= iy1)
        occupied[r0:r1, c0:c1] |= r_mask[:, None] & c_mask[None, :]

    def _fill_circle(cx: float, cy: float, radius: float) -> None:
        eff_r = radius + inflation_radius
        ix0, iy0 = cx - eff_r, cy - eff_r
        ix1, iy1 = cx + eff_r, cy + eff_r
        c0 = max(0, int(math.floor(ix0 / res)) - 1)
        c1 = min(cols, int(math.ceil(ix1 / res)) + 1)
        r0 = max(0, int(math.floor(iy0 / res)) - 1)
        r1 = min(rows, int(math.ceil(iy1 / res)) + 1)
        if c0 >= c1 or r0 >= r1:
            return
        dx = xs[c0:c1][None, :] - cx
        dy = ys[r0:r1][:, None] - cy
        occupied[r0:r1, c0:c1] |= (dx * dx + dy * dy) <= (eff_r * eff_r)

    for wall in rmap.walls:
        _fill_box(wall.bounds)
    for table in rmap.tables:
        _fill_box(table.bounds)
        for chair in table.chairs:
            _fill_circle(chair.x, chair.y, chair.r)

    return occupied


def _point_to_cell(
    px: float,
    py: float,
    rmap: RestaurantMap,
    rows: int,
    cols: int,
) -> tuple[int, int] | None:
    """Map world (px, py) to grid (row, col), or None if outside [0, width] x [0, height]."""
    if not (0.0 <= px <= rmap.width and 0.0 <= py <= rmap.height):
        return None
    res = rmap.resolution
    col = min(cols - 1, max(0, int(math.floor(px / res))))
    row = min(rows - 1, max(0, int(math.floor(py / res))))
    return (row, col)


def _compute_reachability(
    occupied: np.ndarray,
    seed_cells: list[tuple[int, int]],
) -> np.ndarray:
    """Run 8-neighbor BFS over free cells starting from seed_cells."""
    rows, cols = occupied.shape
    reachable = np.zeros((rows, cols), dtype=bool)
    if not seed_cells:
        return reachable

    queue: deque[tuple[int, int]] = deque()
    for r, c in seed_cells:
        if 0 <= r < rows and 0 <= c < cols and not occupied[r, c] and not reachable[r, c]:
            reachable[r, c] = True
            queue.append((r, c))

    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    while queue:
        r, c = queue.popleft()
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not occupied[nr, nc] and not reachable[nr, nc]:
                reachable[nr, nc] = True
                queue.append((nr, nc))

    return reachable


def _merged_interval_coverage(intervals: list[tuple[float, float]]) -> float:
    """Return total length covered by a list of [start, end] intervals."""
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals)
    total = 0.0
    cur_start, cur_end = sorted_iv[0]
    for start, end in sorted_iv[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


def _find_open_perimeter_sides(rmap: RestaurantMap) -> list[str]:
    """Return names of map edges ('bottom', 'top', 'left', 'right') with < 90% wall/entrance coverage."""
    w, h = rmap.width, rmap.height
    band = 0.25
    bottom_iv: list[tuple[float, float]] = []
    top_iv: list[tuple[float, float]] = []
    left_iv: list[tuple[float, float]] = []
    right_iv: list[tuple[float, float]] = []

    for box in (*rmap.walls, *rmap.entrances):
        x0, y0, x1, y1 = box.bounds
        cx0, cx1 = max(0.0, x0), min(w, x1)
        cy0, cy1 = max(0.0, y0), min(h, y1)
        if cx1 > cx0:
            if y0 <= band and y1 >= 0.0:
                bottom_iv.append((cx0, cx1))
            if y1 >= h - band and y0 <= h:
                top_iv.append((cx0, cx1))
        if cy1 > cy0:
            if x0 <= band and x1 >= 0.0:
                left_iv.append((cy0, cy1))
            if x1 >= w - band and x0 <= w:
                right_iv.append((cy0, cy1))

    open_sides: list[str] = []
    if _merged_interval_coverage(bottom_iv) < 0.90 * w:
        open_sides.append("bottom")
    if _merged_interval_coverage(top_iv) < 0.90 * w:
        open_sides.append("top")
    if _merged_interval_coverage(left_iv) < 0.90 * h:
        open_sides.append("left")
    if _merged_interval_coverage(right_iv) < 0.90 * h:
        open_sides.append("right")
    return open_sides


def _audit_parking_zone(
    rmap: RestaurantMap,
    pz: ParkingZone | None,
    occupied: np.ndarray,
    issues: list[ValidationIssue],
) -> tuple[list[Point2D], list[Point2D], int]:
    """Validate parking zone and split slots into usable vs blocked."""
    from core.map_io import compute_parking_slots

    if pz is None:
        issues.append(
            ValidationIssue(
                severity="ERROR",
                message="Kitchen parking_zone is missing.",
                target="kitchen.parking_zone",
                code="MISSING_PARKING_ZONE",
                hint="Draw or define a parking zone inside the kitchen area.",
            )
        )
        return [], [], 0

    rows, cols = occupied.shape
    all_slots = compute_parking_slots(pz, PARKING_SLOT_SPACING, rmap.kitchen.pickup_waypoints)
    pz_center = Point2D(pz.x + pz.w / 2.0, pz.y + pz.h / 2.0)

    if not all_slots:
        issues.append(
            ValidationIssue(
                severity="ERROR",
                message="Kitchen parking_zone yields 0 parking slots (N_max == 0).",
                target="kitchen.parking_zone",
                code="ZERO_PARKING_CAPACITY",
                hint=f"Increase parking zone width and height to at least {PARKING_SLOT_SPACING:.2f}m.",
                location=pz_center,
            )
        )

    pz_bounds = pz.bounds
    if (
        pz_bounds[0] < 0.0
        or pz_bounds[1] < 0.0
        or pz_bounds[2] > rmap.width
        or pz_bounds[3] > rmap.height
    ):
        issues.append(
            ValidationIssue(
                severity="WARNING",
                message="Parking zone extends outside map bounds.",
                target="kitchen.parking_zone",
                code="OUT_OF_BOUNDS",
                hint="Move or resize parking zone so it stays within [0, width] x [0, height].",
                location=pz_center,
            )
        )

    for idx, wall in enumerate(rmap.walls):
        if _boxes_overlap(pz_bounds, wall.bounds):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Parking zone overlaps wall[{idx}].",
                    target="kitchen.parking_zone",
                    code="PARKING_OVERLAPS_OBSTACLE",
                    hint="Move parking zone away from walls.",
                    location=pz_center,
                )
            )
    for table in rmap.tables:
        if _boxes_overlap(pz_bounds, table.bounds):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Parking zone overlaps table {table.id}.",
                    target="kitchen.parking_zone",
                    code="PARKING_OVERLAPS_OBSTACLE",
                    hint="Move parking zone or table so they do not overlap.",
                    location=pz_center,
                )
            )
        for c_idx, chair in enumerate(table.chairs):
            if _circle_overlaps_box(chair.x, chair.y, chair.r, pz_bounds):
                issues.append(
                    ValidationIssue(
                        severity="WARNING",
                        message=f"Parking zone overlaps table {table.id} chair[{c_idx}].",
                        target="kitchen.parking_zone",
                        code="PARKING_OVERLAPS_OBSTACLE",
                        hint="Move parking zone or chair so they do not overlap.",
                        location=pz_center,
                    )
                )

    usable_slots: list[Point2D] = []
    blocked_slots: list[Point2D] = []
    for slot in all_slots:
        cell = _point_to_cell(slot.x, slot.y, rmap, rows, cols)
        in_obs = _point_in_inflated_obstacles(slot.x, slot.y, rmap) is not None
        if in_obs or cell is None or occupied[cell[0], cell[1]]:
            blocked_slots.append(slot)
        else:
            usable_slots.append(slot)

    if all_slots and not usable_slots:
        issues.append(
            ValidationIssue(
                severity="ERROR",
                message="All parking slots are blocked by obstacles or out of bounds.",
                target="kitchen.parking_zone",
                code="NO_USABLE_PARKING_SLOT",
                hint="Clear obstacles near the parking zone or enlarge it.",
                location=pz_center,
            )
        )
    elif usable_slots and blocked_slots:
        issues.append(
            ValidationIssue(
                severity="WARNING",
                message=(
                    f"{len(blocked_slots)} of {len(all_slots)} parking slots are blocked "
                    "by inflated obstacles."
                ),
                target="kitchen.parking_zone",
                code="PARTIAL_BLOCKED_SLOTS",
                hint="Shift the parking zone slightly away from nearby walls or furniture.",
                location=blocked_slots[0],
            )
        )

    return usable_slots, blocked_slots, len(all_slots)


def _audit_walls(
    rmap: RestaurantMap,
    free_space_ratio: float,
    issues: list[ValidationIssue],
) -> None:
    """Validate walls for bounds, thickness, perimeter closure, and free space ratio."""
    for idx, wall in enumerate(rmap.walls):
        x0, y0, x1, y1 = wall.bounds
        center = Point2D(wall.x + wall.w / 2.0, wall.y + wall.h / 2.0)
        if x0 < 0.0 or y0 < 0.0 or x1 > rmap.width or y1 > rmap.height:
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"wall[{idx}] extends outside map bounds.",
                    target=f"wall[{idx}]",
                    code="OUT_OF_BOUNDS",
                    hint="Keep all walls inside [0, width] x [0, height].",
                    location=center,
                )
            )
        if wall.w < rmap.resolution - 1e-9 or wall.h < rmap.resolution - 1e-9:
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=(
                        f"wall[{idx}] is thinner than map resolution ({rmap.resolution:.2f}m)."
                    ),
                    target=f"wall[{idx}]",
                    code="THIN_WALL",
                    hint=f"Increase wall thickness to at least {rmap.resolution:.2f}m.",
                    location=center,
                )
            )

    open_sides = _find_open_perimeter_sides(rmap)
    if open_sides:
        sides_str = ", ".join(open_sides)
        issues.append(
            ValidationIssue(
                severity="WARNING",
                message=f"Map perimeter is open on side(s): {sides_str}.",
                target="walls",
                code="OPEN_PERIMETER",
                hint="Add perimeter walls around all 4 edges to enclose the restaurant.",
            )
        )

    if free_space_ratio < 0.15:
        issues.append(
            ValidationIssue(
                severity="WARNING",
                message=f"Free navigable space is low ({free_space_ratio:.1%} < 15%).",
                target="walls",
                code="LOW_FREE_SPACE",
                hint="Remove excess obstacles or enlarge corridors so robots can maneuver.",
            )
        )


def _audit_pickups(
    rmap: RestaurantMap,
    pz: ParkingZone | None,
    has_usable_parking: bool,
    reachable_mask: np.ndarray,
    issues: list[ValidationIssue],
    unreachable_targets: set[str],
) -> None:
    """Validate pickup waypoints for presence, uniqueness, placement, and reachability."""
    pickups: list[PickupWaypoint] = rmap.kitchen.pickup_waypoints
    if not pickups:
        issues.append(
            ValidationIssue(
                severity="ERROR",
                message="At least one kitchen pickup_waypoint is required.",
                target="kitchen.pickup_waypoints",
                code="MISSING_PICKUP_WAYPOINT",
                hint="Add at least one pickup waypoint in the kitchen.",
            )
        )
        return

    rows, cols = reachable_mask.shape
    seen_ids: set[str] = set()
    for wp in pickups:
        target = f"pickup:{wp.id}"
        loc = Point2D(wp.x, wp.y)

        if wp.id in seen_ids:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    message=f"Duplicate pickup_waypoint id '{wp.id}'.",
                    target=target,
                    code="DUPLICATE_PICKUP_ID",
                    hint="Assign a unique id to every pickup waypoint.",
                    location=loc,
                )
            )
        seen_ids.add(wp.id)

        if not (0.0 <= wp.x <= rmap.width and 0.0 <= wp.y <= rmap.height):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Pickup waypoint '{wp.id}' is outside map bounds.",
                    target=target,
                    code="OUT_OF_BOUNDS",
                    hint="Move pickup waypoint inside map bounds.",
                    location=loc,
                )
            )

        if pz is not None and pz.x <= wp.x <= pz.x + pz.w and pz.y <= wp.y <= pz.y + pz.h:
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Pickup waypoint '{wp.id}' lies inside the parking zone.",
                    target=target,
                    code="PICKUP_INSIDE_PARKING",
                    hint="Place pickup waypoints outside the parking zone to avoid congestion.",
                    location=loc,
                )
            )

        blocker = _point_in_inflated_obstacles(wp.x, wp.y, rmap)
        if blocker is not None:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    message=(
                        f"Pickup waypoint '{wp.id}' lies inside obstacle/inflated zone ({blocker})."
                    ),
                    target=target,
                    code="PICKUP_IN_OBSTACLE",
                    hint="Move pickup waypoint at least 0.30m away from walls and furniture.",
                    location=loc,
                )
            )
            unreachable_targets.add(target)
        elif has_usable_parking:
            cell = _point_to_cell(wp.x, wp.y, rmap, rows, cols)
            if cell is None or not reachable_mask[cell[0], cell[1]]:
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        message=(
                            f"Pickup waypoint '{wp.id}' is unreachable from the parking zone."
                        ),
                        target=target,
                        code="UNREACHABLE_PICKUP",
                        hint="Open a clear corridor (>= 0.60m wide) from parking to this pickup.",
                        location=loc,
                    )
                )
                unreachable_targets.add(target)

    for i, wp1 in enumerate(pickups):
        p1 = Point2D(wp1.x, wp1.y)
        for wp2 in pickups[i + 1 :]:
            p2 = Point2D(wp2.x, wp2.y)
            dist = p1.distance_to(p2)
            if dist < PARKING_SLOT_SPACING - 1e-9:
                issues.append(
                    ValidationIssue(
                        severity="WARNING",
                        message=(
                            f"Pickup waypoints '{wp1.id}' and '{wp2.id}' are too close "
                            f"({dist:.2f}m < {PARKING_SLOT_SPACING:.2f}m)."
                        ),
                        target=f"pickup:{wp1.id}",
                        code="PICKUPS_TOO_CLOSE",
                        hint=f"Space pickup waypoints at least {PARKING_SLOT_SPACING:.2f}m apart.",
                        location=p1,
                        secondary_location=p2,
                    )
                )


def _audit_tables(
    rmap: RestaurantMap,
    has_usable_parking: bool,
    reachable_mask: np.ndarray,
    issues: list[ValidationIssue],
    unreachable_targets: set[str],
) -> None:
    """Validate tables, chairs, and service waypoints."""
    tables: list[Table] = rmap.tables
    if not tables:
        issues.append(
            ValidationIssue(
                severity="WARNING",
                message="Map contains no tables.",
                target="tables",
                code="NO_TABLES",
                hint="Add at least one dining table.",
            )
        )
        return

    rows, cols = reachable_mask.shape
    seen_ids: set[int] = set()

    for idx, table in enumerate(tables):
        target = f"table:{table.id}"
        t_loc = Point2D(table.x, table.y)
        t_bounds = table.bounds

        if table.id in seen_ids:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    message=f"Duplicate table id {table.id}.",
                    target=target,
                    code="DUPLICATE_TABLE_ID",
                    hint="Assign a unique integer id to every table.",
                    location=t_loc,
                )
            )
        seen_ids.add(table.id)

        tx0, ty0, tx1, ty1 = t_bounds
        if tx0 < 0.0 or ty0 < 0.0 or tx1 > rmap.width or ty1 > rmap.height:
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Table {table.id} extends outside map bounds.",
                    target=target,
                    code="OUT_OF_BOUNDS",
                    hint="Move table inside map bounds.",
                    location=t_loc,
                )
            )

        for w_idx, wall in enumerate(rmap.walls):
            if _boxes_overlap(t_bounds, wall.bounds):
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        message=f"Table {table.id} overlaps wall[{w_idx}].",
                        target=target,
                        code="TABLE_OVERLAPS_WALL",
                        hint="Move table away from the wall.",
                        location=t_loc,
                    )
                )

        if not table.chairs:
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Table {table.id} has no chairs.",
                    target=target,
                    code="TABLE_NO_CHAIRS",
                    hint="Add chairs or apply a chair layout preset.",
                    location=t_loc,
                )
            )

        for c_idx, chair in enumerate(table.chairs):
            c_loc = Point2D(chair.x, chair.y)
            if (
                chair.x - chair.r < 0.0
                or chair.y - chair.r < 0.0
                or chair.x + chair.r > rmap.width
                or chair.y + chair.r > rmap.height
            ):
                issues.append(
                    ValidationIssue(
                        severity="WARNING",
                        message=f"Table {table.id} chair[{c_idx}] extends outside map bounds.",
                        target=f"{target}.chair[{c_idx}]",
                        code="OUT_OF_BOUNDS",
                        hint="Move table or chair inside map bounds.",
                        location=c_loc,
                    )
                )
            _check_chair_overlaps(rmap, idx, table, c_idx, chair, issues)

        sw = table.service_waypoint
        sw_target = f"{target}.service_waypoint"
        if not (0.0 <= sw.x <= rmap.width and 0.0 <= sw.y <= rmap.height):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Table {table.id} service_waypoint is outside map bounds.",
                    target=sw_target,
                    code="OUT_OF_BOUNDS",
                    hint="Move service waypoint inside map bounds.",
                    location=sw,
                )
            )

        dist = math.hypot(sw.x - table.x, sw.y - table.y)
        if dist > MAX_SERVICE_DISTANCE + 1e-9:
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=(
                        f"Table {table.id} service_waypoint distance ({dist:.2f}m) "
                        f"exceeds MAX_SERVICE_DISTANCE ({MAX_SERVICE_DISTANCE:.2f}m)."
                    ),
                    target=sw_target,
                    code="SERVICE_WP_TOO_FAR",
                    hint=f"Keep service waypoint within {MAX_SERVICE_DISTANCE:.2f}m of table center.",
                    location=sw,
                )
            )

        blocker = _point_in_inflated_obstacles(sw.x, sw.y, rmap)
        if blocker is not None:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    message=(
                        f"Table {table.id} service_waypoint lies inside "
                        f"obstacle/inflated zone ({blocker})."
                    ),
                    target=sw_target,
                    code="SERVICE_WP_IN_OBSTACLE",
                    hint="Move service waypoint at least 0.30m away from table, chairs, and walls.",
                    location=sw,
                )
            )
            unreachable_targets.add(sw_target)
        elif has_usable_parking:
            cell = _point_to_cell(sw.x, sw.y, rmap, rows, cols)
            if cell is None or not reachable_mask[cell[0], cell[1]]:
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        message=(
                            f"Table {table.id} service_waypoint is unreachable from the parking zone."
                        ),
                        target=sw_target,
                        code="UNREACHABLE_TABLE",
                        hint="Ensure a navigable corridor (>= 0.60m wide) reaches this table.",
                        location=sw,
                    )
                )
                unreachable_targets.add(sw_target)

    for i, t1 in enumerate(tables):
        for t2 in tables[i + 1 :]:
            if _boxes_overlap(t1.bounds, t2.bounds):
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        message=f"Table {t1.id} overlaps Table {t2.id}.",
                        target=f"table:{t1.id}",
                        code="TABLE_OVERLAPS_TABLE",
                        hint="Separate overlapping tables.",
                        location=Point2D(t1.x, t1.y),
                        secondary_location=Point2D(t2.x, t2.y),
                    )
                )
            sw_dist = t1.service_waypoint.distance_to(t2.service_waypoint)
            if sw_dist < PARKING_SLOT_SPACING - 1e-9:
                issues.append(
                    ValidationIssue(
                        severity="WARNING",
                        message=(
                            f"Table {t1.id} and Table {t2.id} service_waypoints are too close "
                            f"({sw_dist:.2f}m < {PARKING_SLOT_SPACING:.2f}m)."
                        ),
                        target=f"table:{t1.id}.service_waypoint",
                        code="SERVICE_WPS_TOO_CLOSE",
                        hint=(
                            f"Space service waypoints at least {PARKING_SLOT_SPACING:.2f}m apart."
                        ),
                        location=t1.service_waypoint,
                        secondary_location=t2.service_waypoint,
                    )
                )


def _check_chair_overlaps(
    rmap: RestaurantMap,
    table_idx: int,
    table: Table,
    c_idx: int,
    chair: Chair,
    issues: list[ValidationIssue],
) -> None:
    """Check whether a chair overlaps any wall, another table, or another table's chair."""
    c_loc = Point2D(chair.x, chair.y)
    target = f"table:{table.id}"

    for w_idx, wall in enumerate(rmap.walls):
        if _circle_overlaps_box(chair.x, chair.y, chair.r, wall.bounds):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Table {table.id} chair[{c_idx}] overlaps wall[{w_idx}].",
                    target=target,
                    code="CHAIR_OVERLAP",
                    hint="Move table away from the wall.",
                    location=c_loc,
                )
            )
            return

    for o_idx, other in enumerate(rmap.tables):
        if o_idx == table_idx:
            continue
        if _circle_overlaps_box(chair.x, chair.y, chair.r, other.bounds):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Table {table.id} chair[{c_idx}] overlaps Table {other.id}.",
                    target=target,
                    code="CHAIR_OVERLAP",
                    hint="Increase spacing between tables.",
                    location=c_loc,
                )
            )
            return
        for o_chair in other.chairs:
            if math.hypot(chair.x - o_chair.x, chair.y - o_chair.y) < chair.r + o_chair.r - 1e-9:
                issues.append(
                    ValidationIssue(
                        severity="WARNING",
                        message=(
                            f"Table {table.id} chair[{c_idx}] overlaps a chair of Table {other.id}."
                        ),
                        target=target,
                        code="CHAIR_OVERLAP",
                        hint="Increase spacing between adjacent tables.",
                        location=c_loc,
                    )
                )
                return


def _entrance_cells(
    entrance: Entrance,
    rmap: RestaurantMap,
    rows: int,
    cols: int,
) -> list[tuple[int, int]]:
    """Return grid (row, col) indices whose centers lie inside entrance.bounds."""
    res = rmap.resolution
    ex0, ey0, ex1, ey1 = entrance.bounds
    c0 = max(0, int(math.floor(ex0 / res)))
    c1 = min(cols, int(math.ceil(ex1 / res)))
    r0 = max(0, int(math.floor(ey0 / res)))
    r1 = min(rows, int(math.ceil(ey1 / res)))
    cells: list[tuple[int, int]] = []
    for r in range(r0, r1):
        cy = (r + 0.5) * res
        if not (ey0 - 1e-9 <= cy <= ey1 + 1e-9):
            continue
        for c in range(c0, c1):
            cx = (c + 0.5) * res
            if ex0 - 1e-9 <= cx <= ex1 + 1e-9:
                cells.append((r, c))
    if not cells:
        center_cell = _point_to_cell(entrance.center.x, entrance.center.y, rmap, rows, cols)
        if center_cell is not None:
            cells.append(center_cell)
    return cells


def _audit_entrances(
    rmap: RestaurantMap,
    pz: ParkingZone | None,
    has_usable_parking: bool,
    occupied: np.ndarray,
    reachable_mask: np.ndarray,
    issues: list[ValidationIssue],
    unreachable_targets: set[str],
) -> None:
    """Validate entrance zones for presence, uniqueness, size, overlaps, and reachability."""
    entrances = rmap.entrances
    if not entrances:
        issues.append(
            ValidationIssue(
                severity="ERROR",
                message="At least one entrance zone is required.",
                target="entrances",
                code="MISSING_ENTRANCE",
                hint="Add at least one entrance zone along the restaurant perimeter.",
            )
        )
        return

    rows, cols = occupied.shape
    seen_ids: set[str] = set()
    for entrance in entrances:
        target = f"entrance:{entrance.id}"
        loc = entrance.center
        e_bounds = entrance.bounds

        if entrance.id in seen_ids:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    message=f"Duplicate entrance id '{entrance.id}'.",
                    target=target,
                    code="DUPLICATE_ENTRANCE_ID",
                    hint="Assign a unique id to every entrance zone.",
                    location=loc,
                )
            )
        seen_ids.add(entrance.id)

        if (
            entrance.w < MIN_ENTRANCE_SIZE - 1e-9
            or entrance.h < MIN_ENTRANCE_SIZE - 1e-9
        ):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=(
                        f"Entrance '{entrance.id}' is smaller than MIN_ENTRANCE_SIZE "
                        f"({MIN_ENTRANCE_SIZE:.2f}m)."
                    ),
                    target=target,
                    code="ENTRANCE_TOO_SMALL",
                    hint=f"Resize entrance to at least {MIN_ENTRANCE_SIZE:.2f}m x {MIN_ENTRANCE_SIZE:.2f}m.",
                    location=loc,
                )
            )

        ex0, ey0, ex1, ey1 = e_bounds
        if ex0 < 0.0 or ey0 < 0.0 or ex1 > rmap.width or ey1 > rmap.height:
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Entrance '{entrance.id}' extends outside map bounds.",
                    target=target,
                    code="OUT_OF_BOUNDS",
                    hint="Move or resize entrance so it stays within [0, width] x [0, height].",
                    location=loc,
                )
            )

        for table in rmap.tables:
            if _boxes_overlap(e_bounds, table.bounds):
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        message=f"Entrance '{entrance.id}' overlaps Table {table.id}.",
                        target=target,
                        code="ENTRANCE_OVERLAPS_TABLE",
                        hint="Move entrance or table so they do not overlap.",
                        location=loc,
                    )
                )

        if pz is not None and _boxes_overlap(e_bounds, pz.bounds):
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    message=f"Entrance '{entrance.id}' overlaps the parking zone.",
                    target=target,
                    code="ENTRANCE_OVERLAPS_PARKING",
                    hint="Move entrance away from the kitchen parking zone.",
                    location=loc,
                )
            )

        cells = _entrance_cells(entrance, rmap, rows, cols)
        free_cells = [(r, c) for (r, c) in cells if not occupied[r, c]]
        if not free_cells:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    message=(
                        f"Entrance '{entrance.id}' has no free navigable cell on the inflated grid."
                    ),
                    target=target,
                    code="ENTRANCE_IN_OBSTACLE",
                    hint="Ensure the entrance zone is not completely blocked by walls or furniture.",
                    location=loc,
                )
            )
            unreachable_targets.add(target)
        elif has_usable_parking and not any(reachable_mask[r, c] for (r, c) in free_cells):
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    message=(
                        f"Entrance '{entrance.id}' is unreachable from the parking zone."
                    ),
                    target=target,
                    code="UNREACHABLE_ENTRANCE",
                    hint="Open a clear corridor (>= 0.60m wide) from parking to this entrance.",
                    location=loc,
                )
            )
            unreachable_targets.add(target)


def _build_checklist(
    rmap: RestaurantMap,
    issues: list[ValidationIssue],
    usable_slots: list[Point2D],
    total_slots: int,
    unreachable_targets: frozenset[str],
    free_space_ratio: float,
) -> list[ReadinessCheck]:
    """Construct the 6-item map readiness checklist."""
    # 1. Perimeter
    wall_warns = [
        i
        for i in issues
        if i.code in {"OPEN_PERIMETER", "THIN_WALL", "LOW_FREE_SPACE"}
        or (i.code == "OUT_OF_BOUNDS" and i.target.startswith("wall"))
    ]
    if wall_warns:
        perimeter_check = ReadinessCheck(
            key="perimeter",
            label="Tường bao 4 cạnh",
            status="WARN",
            detail=wall_warns[0].message,
        )
    else:
        perimeter_check = ReadinessCheck(
            key="perimeter",
            label="Tường bao 4 cạnh",
            status="PASS",
            detail=f"{len(rmap.walls)} tường, free space {free_space_ratio:.0%}",
        )

    # 2. Parking
    parking_errors = [
        i for i in issues if i.severity == "ERROR" and i.target == "kitchen.parking_zone"
    ]
    parking_warns = [
        i for i in issues if i.severity == "WARNING" and i.target == "kitchen.parking_zone"
    ]
    if parking_errors:
        parking_check = ReadinessCheck(
            key="parking",
            label="Kitchen Parking Zone",
            status="FAIL",
            detail=parking_errors[0].message,
        )
    elif parking_warns:
        parking_check = ReadinessCheck(
            key="parking",
            label="Kitchen Parking Zone",
            status="WARN",
            detail=parking_warns[0].message,
        )
    else:
        parking_check = ReadinessCheck(
            key="parking",
            label="Kitchen Parking Zone",
            status="PASS",
            detail=f"{len(usable_slots)}/{total_slots} slots khả dụng",
        )

    # 3. Pickup waypoints
    pickup_errors = [
        i
        for i in issues
        if i.severity == "ERROR"
        and i.code in {"MISSING_PICKUP_WAYPOINT", "DUPLICATE_PICKUP_ID", "PICKUP_IN_OBSTACLE"}
    ]
    pickup_warns = [
        i
        for i in issues
        if i.severity == "WARNING"
        and (
            i.code in {"PICKUPS_TOO_CLOSE", "PICKUP_INSIDE_PARKING"}
            or (i.code == "OUT_OF_BOUNDS" and i.target.startswith("pickup:"))
        )
    ]
    if pickup_errors:
        pickup_check = ReadinessCheck(
            key="pickup",
            label="Pickup Waypoints",
            status="FAIL",
            detail=pickup_errors[0].message,
        )
    elif pickup_warns:
        pickup_check = ReadinessCheck(
            key="pickup",
            label="Pickup Waypoints",
            status="WARN",
            detail=pickup_warns[0].message,
        )
    else:
        pickup_check = ReadinessCheck(
            key="pickup",
            label="Pickup Waypoints",
            status="PASS",
            detail=f"{len(rmap.kitchen.pickup_waypoints)} pickup hợp lệ",
        )

    # 4. Tables
    table_errors = [
        i
        for i in issues
        if i.severity == "ERROR"
        and i.code
        in {
            "DUPLICATE_TABLE_ID",
            "TABLE_OVERLAPS_WALL",
            "TABLE_OVERLAPS_TABLE",
            "SERVICE_WP_IN_OBSTACLE",
        }
    ]
    table_warns = [
        i
        for i in issues
        if i.severity == "WARNING"
        and (
            i.code
            in {
                "NO_TABLES",
                "TABLE_NO_CHAIRS",
                "CHAIR_OVERLAP",
                "SERVICE_WP_TOO_FAR",
                "SERVICE_WPS_TOO_CLOSE",
            }
            or (i.code == "OUT_OF_BOUNDS" and i.target.startswith("table:"))
        )
    ]
    if table_errors:
        table_check = ReadinessCheck(
            key="tables",
            label="Khu vực Bàn ăn",
            status="FAIL",
            detail=table_errors[0].message,
        )
    elif table_warns:
        table_check = ReadinessCheck(
            key="tables",
            label="Khu vực Bàn ăn",
            status="WARN",
            detail=table_warns[0].message,
        )
    else:
        table_check = ReadinessCheck(
            key="tables",
            label="Khu vực Bàn ăn",
            status="PASS",
            detail=f"{len(rmap.tables)} bàn hợp lệ",
        )

    # 5. Entrance
    entrance_errors = [
        i
        for i in issues
        if i.severity == "ERROR"
        and i.code
        in {
            "MISSING_ENTRANCE",
            "DUPLICATE_ENTRANCE_ID",
            "ENTRANCE_OVERLAPS_TABLE",
            "ENTRANCE_IN_OBSTACLE",
        }
    ]
    entrance_warns = [
        i
        for i in issues
        if i.severity == "WARNING"
        and (
            i.code in {"ENTRANCE_TOO_SMALL", "ENTRANCE_OVERLAPS_PARKING"}
            or (i.code == "OUT_OF_BOUNDS" and i.target.startswith("entrance:"))
        )
    ]
    if entrance_errors:
        entrance_check = ReadinessCheck(
            key="entrance",
            label="Cổng vào nhà hàng",
            status="FAIL",
            detail=entrance_errors[0].message,
        )
    elif entrance_warns:
        entrance_check = ReadinessCheck(
            key="entrance",
            label="Cổng vào nhà hàng",
            status="WARN",
            detail=entrance_warns[0].message,
        )
    else:
        entrance_check = ReadinessCheck(
            key="entrance",
            label="Cổng vào nhà hàng",
            status="PASS",
            detail=f"{len(rmap.entrances)} cổng vào hợp lệ",
        )

    # 6. Reachability
    if not usable_slots:
        reach_check = ReadinessCheck(
            key="reachability",
            label="Thông tuyến A*/Dijkstra",
            status="FAIL",
            detail="Không có parking slot khả dụng để xuất phát.",
        )
    elif unreachable_targets:
        reach_check = ReadinessCheck(
            key="reachability",
            label="Thông tuyến A*/Dijkstra",
            status="FAIL",
            detail=f"{len(unreachable_targets)} mục tiêu bị chặn hoặc không thông tuyến.",
        )
    else:
        reach_check = ReadinessCheck(
            key="reachability",
            label="Thông tuyến A*/Dijkstra",
            status="PASS",
            detail=(
                f"Thông tuyến tới {len(rmap.kitchen.pickup_waypoints)} pickup "
                f"& {len(rmap.tables)} bàn"
            ),
        )

    return [
        perimeter_check,
        parking_check,
        pickup_check,
        table_check,
        entrance_check,
        reach_check,
    ]


def audit_map(rmap: RestaurantMap) -> MapAuditReport:
    """Run full geometry, obstacle inflation, BFS reachability, and edge-case audit on rmap."""
    occupied = _build_inflated_occupancy_grid(rmap, INFLATION_RADIUS)
    rows, cols = occupied.shape
    free_space_ratio = float(np.count_nonzero(~occupied)) / float(occupied.size)

    issues: list[ValidationIssue] = []
    unreachable_targets: set[str] = set()

    pz = rmap.kitchen.parking_zone
    usable_slots, blocked_slots, total_slots = _audit_parking_zone(rmap, pz, occupied, issues)

    seed_cells: list[tuple[int, int]] = []
    for slot in usable_slots:
        cell = _point_to_cell(slot.x, slot.y, rmap, rows, cols)
        if cell is not None:
            seed_cells.append(cell)

    reachable_mask = _compute_reachability(occupied, seed_cells)
    has_usable_parking = bool(usable_slots)

    _audit_walls(rmap, free_space_ratio, issues)
    _audit_pickups(rmap, pz, has_usable_parking, reachable_mask, issues, unreachable_targets)
    _audit_tables(rmap, has_usable_parking, reachable_mask, issues, unreachable_targets)
    _audit_entrances(
        rmap, pz, has_usable_parking, occupied, reachable_mask, issues, unreachable_targets
    )

    frozen_unreachable = frozenset(unreachable_targets)
    checklist = _build_checklist(
        rmap=rmap,
        issues=issues,
        usable_slots=usable_slots,
        total_slots=total_slots,
        unreachable_targets=frozen_unreachable,
        free_space_ratio=free_space_ratio,
    )

    return MapAuditReport(
        checklist=checklist,
        issues=issues,
        usable_parking_slots=usable_slots,
        blocked_parking_slots=blocked_slots,
        unreachable_targets=frozen_unreachable,
        reachable_mask=reachable_mask,
        free_space_ratio=free_space_ratio,
    )


def validate_map(rmap: RestaurantMap) -> list[ValidationIssue]:
    """Validate a RestaurantMap and return all ERROR and WARNING issues."""
    return audit_map(rmap).issues
