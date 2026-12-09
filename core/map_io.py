"""Map JSON I/O, parking slot calculation, presets, validation, and default map generation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from core.models import (
    DEFAULT_CHAIR_RADIUS,
    DEFAULT_MAP_HEIGHT,
    DEFAULT_MAP_WIDTH,
    DEFAULT_RESOLUTION,
    INFLATION_RADIUS,
    MAX_SERVICE_DISTANCE,
    PARKING_SLOT_SPACING,
    Chair,
    KitchenZone,
    ParkingZone,
    PickupWaypoint,
    Point2D,
    RestaurantMap,
    Table,
    Wall,
)


class MapFormatError(ValueError):
    """Raised when a restaurant map JSON payload has an invalid schema or value."""


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Single map validation finding."""

    severity: Literal["ERROR", "WARNING"]
    message: str
    target: str = ""


def _round3(value: float) -> float:
    return round(float(value), 3)


def _as_float(mapping: Mapping[str, Any], key: str, context: str) -> float:
    if key not in mapping:
        raise MapFormatError(f"Missing required field '{key}' in {context}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise MapFormatError(f"Field '{key}' in {context} must be a number, got {type(val).__name__}")
    result = float(val)
    if not math.isfinite(result):
        raise MapFormatError(f"Field '{key}' in {context} must be finite, got {val!r}")
    return result


def _as_int(mapping: Mapping[str, Any], key: str, context: str) -> int:
    if key not in mapping:
        raise MapFormatError(f"Missing required field '{key}' in {context}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise MapFormatError(f"Field '{key}' in {context} must be an integer, got {type(val).__name__}")
    return val


def _as_str(mapping: Mapping[str, Any], key: str, context: str) -> str:
    if key not in mapping:
        raise MapFormatError(f"Missing required field '{key}' in {context}")
    val = mapping[key]
    if not isinstance(val, str):
        raise MapFormatError(f"Field '{key}' in {context} must be a string, got {type(val).__name__}")
    return val


def _as_mapping(obj: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise MapFormatError(f"Expected object for {context}, got {type(obj).__name__}")
    return obj


def _as_list(mapping: Mapping[str, Any], key: str, context: str) -> list[Any]:
    if key not in mapping:
        raise MapFormatError(f"Missing required field '{key}' in {context}")
    val = mapping[key]
    if not isinstance(val, list):
        raise MapFormatError(f"Field '{key}' in {context} must be a list, got {type(val).__name__}")
    return val


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return True if two axis-aligned boxes (min_x, min_y, max_x, max_y) overlap strictly."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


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


def compute_parking_slots(
    zone: ParkingZone | None,
    spacing: float = PARKING_SLOT_SPACING,
    pickup_waypoints: Sequence[PickupWaypoint] = (),
) -> list[Point2D]:
    """Compute symmetrically centered parking slot coordinates inside a parking zone.

    Slots are sorted by ascending distance to the pickup waypoints centroid, or by
    descending x then descending y when no pickup waypoints are provided.
    """
    if zone is None:
        return []
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")

    nx = int(math.floor(zone.w / spacing))
    ny = int(math.floor(zone.h / spacing))
    if nx < 1 or ny < 1:
        return []

    offset_x = (zone.w - (nx - 1) * spacing) / 2.0
    offset_y = (zone.h - (ny - 1) * spacing) / 2.0

    slots = [
        Point2D(zone.x + offset_x + ix * spacing, zone.y + offset_y + iy * spacing)
        for ix in range(nx)
        for iy in range(ny)
    ]

    if pickup_waypoints:
        cx = sum(wp.x for wp in pickup_waypoints) / len(pickup_waypoints)
        cy = sum(wp.y for wp in pickup_waypoints) / len(pickup_waypoints)
        slots.sort(key=lambda pt: (math.hypot(pt.x - cx, pt.y - cy), -pt.x, -pt.y))
    else:
        slots.sort(key=lambda pt: (-pt.x, -pt.y))

    return slots


def build_table_preset(
    table_id: int,
    cx: float,
    cy: float,
    w: float = 1.2,
    h: float = 1.2,
    chair_layout: str = "2_tb",
    wp_side: str = "left",
    chair_radius: float = DEFAULT_CHAIR_RADIUS,
    wp_offset: float = 0.40,
) -> Table:
    """Create a Table with preset chair arrangement and service waypoint placement."""
    if chair_radius <= 0.0:
        raise ValueError(f"chair_radius must be positive, got {chair_radius}")
    if wp_offset < 0.0:
        raise ValueError(f"wp_offset must be non-negative, got {wp_offset}")

    half_w = w / 2.0
    half_h = h / 2.0

    if chair_layout == "2_tb":
        chairs = [
            Chair(cx, cy + half_h + chair_radius, chair_radius),
            Chair(cx, cy - half_h - chair_radius, chair_radius),
        ]
    elif chair_layout == "2_lr":
        chairs = [
            Chair(cx - half_w - chair_radius, cy, chair_radius),
            Chair(cx + half_w + chair_radius, cy, chair_radius),
        ]
    elif chair_layout == "4_sides":
        chairs = [
            Chair(cx, cy + half_h + chair_radius, chair_radius),
            Chair(cx, cy - half_h - chair_radius, chair_radius),
            Chair(cx - half_w - chair_radius, cy, chair_radius),
            Chair(cx + half_w + chair_radius, cy, chair_radius),
        ]
    elif chair_layout == "4_tb":
        quarter_w = w / 4.0
        chairs = [
            Chair(cx - quarter_w, cy + half_h + chair_radius, chair_radius),
            Chair(cx + quarter_w, cy + half_h + chair_radius, chair_radius),
            Chair(cx - quarter_w, cy - half_h - chair_radius, chair_radius),
            Chair(cx + quarter_w, cy - half_h - chair_radius, chair_radius),
        ]
    else:
        raise ValueError(f"Unsupported chair_layout: {chair_layout!r}")

    if wp_side == "left":
        service_waypoint = Point2D(cx - half_w - wp_offset, cy)
    elif wp_side == "right":
        service_waypoint = Point2D(cx + half_w + wp_offset, cy)
    elif wp_side == "top":
        service_waypoint = Point2D(cx, cy + half_h + wp_offset)
    elif wp_side == "bottom":
        service_waypoint = Point2D(cx, cy - half_h - wp_offset)
    else:
        raise ValueError(f"Unsupported wp_side: {wp_side!r}")

    return Table(
        id=table_id,
        x=cx,
        y=cy,
        w=w,
        h=h,
        chairs=chairs,
        service_waypoint=service_waypoint,
    )


def map_to_dict(rmap: RestaurantMap) -> dict[str, Any]:
    """Serialize a RestaurantMap into a JSON-compatible dict matching json-schemas.md."""
    pz = rmap.kitchen.parking_zone
    return {
        "width": _round3(rmap.width),
        "height": _round3(rmap.height),
        "resolution": _round3(rmap.resolution),
        "walls": [
            {
                "x": _round3(wall.x),
                "y": _round3(wall.y),
                "w": _round3(wall.w),
                "h": _round3(wall.h),
            }
            for wall in rmap.walls
        ],
        "kitchen": {
            "parking_zone": (
                {
                    "x": _round3(pz.x),
                    "y": _round3(pz.y),
                    "w": _round3(pz.w),
                    "h": _round3(pz.h),
                }
                if pz is not None
                else None
            ),
            "pickup_waypoints": [
                {"id": wp.id, "x": _round3(wp.x), "y": _round3(wp.y)}
                for wp in rmap.kitchen.pickup_waypoints
            ],
        },
        "tables": [
            {
                "id": table.id,
                "x": _round3(table.x),
                "y": _round3(table.y),
                "w": _round3(table.w),
                "h": _round3(table.h),
                "chairs": [
                    {
                        "x": _round3(chair.x),
                        "y": _round3(chair.y),
                        "r": _round3(chair.r),
                    }
                    for chair in table.chairs
                ],
                "service_waypoint": {
                    "x": _round3(table.service_waypoint.x),
                    "y": _round3(table.service_waypoint.y),
                },
            }
            for table in rmap.tables
        ],
    }


def map_from_dict(data: Mapping[str, Any]) -> RestaurantMap:
    """Deserialize a mapping into a validated RestaurantMap."""
    root = _as_mapping(data, "map root")
    width = _as_float(root, "width", "map root")
    height = _as_float(root, "height", "map root")
    resolution = _as_float(root, "resolution", "map root")

    walls: list[Wall] = []
    for idx, raw_wall in enumerate(_as_list(root, "walls", "map root")):
        w_map = _as_mapping(raw_wall, f"walls[{idx}]")
        try:
            walls.append(
                Wall(
                    x=_as_float(w_map, "x", f"walls[{idx}]"),
                    y=_as_float(w_map, "y", f"walls[{idx}]"),
                    w=_as_float(w_map, "w", f"walls[{idx}]"),
                    h=_as_float(w_map, "h", f"walls[{idx}]"),
                )
            )
        except ValueError as exc:
            raise MapFormatError(f"Invalid walls[{idx}]: {exc}") from exc

    raw_kitchen = _as_mapping(root.get("kitchen"), "kitchen") if "kitchen" in root else None
    if raw_kitchen is None:
        raise MapFormatError("Missing required field 'kitchen' in map root")

    raw_pz = raw_kitchen.get("parking_zone")
    parking_zone: ParkingZone | None = None
    if raw_pz is not None:
        pz_map = _as_mapping(raw_pz, "kitchen.parking_zone")
        try:
            parking_zone = ParkingZone(
                x=_as_float(pz_map, "x", "kitchen.parking_zone"),
                y=_as_float(pz_map, "y", "kitchen.parking_zone"),
                w=_as_float(pz_map, "w", "kitchen.parking_zone"),
                h=_as_float(pz_map, "h", "kitchen.parking_zone"),
            )
        except ValueError as exc:
            raise MapFormatError(f"Invalid kitchen.parking_zone: {exc}") from exc

    pickup_waypoints: list[PickupWaypoint] = []
    for idx, raw_wp in enumerate(_as_list(raw_kitchen, "pickup_waypoints", "kitchen")):
        wp_map = _as_mapping(raw_wp, f"kitchen.pickup_waypoints[{idx}]")
        try:
            pickup_waypoints.append(
                PickupWaypoint(
                    id=_as_str(wp_map, "id", f"kitchen.pickup_waypoints[{idx}]"),
                    x=_as_float(wp_map, "x", f"kitchen.pickup_waypoints[{idx}]"),
                    y=_as_float(wp_map, "y", f"kitchen.pickup_waypoints[{idx}]"),
                )
            )
        except ValueError as exc:
            raise MapFormatError(f"Invalid kitchen.pickup_waypoints[{idx}]: {exc}") from exc

    tables: list[Table] = []
    for idx, raw_table in enumerate(_as_list(root, "tables", "map root")):
        t_ctx = f"tables[{idx}]"
        t_map = _as_mapping(raw_table, t_ctx)
        chairs: list[Chair] = []
        for c_idx, raw_chair in enumerate(_as_list(t_map, "chairs", t_ctx)):
            c_ctx = f"{t_ctx}.chairs[{c_idx}]"
            c_map = _as_mapping(raw_chair, c_ctx)
            try:
                chairs.append(
                    Chair(
                        x=_as_float(c_map, "x", c_ctx),
                        y=_as_float(c_map, "y", c_ctx),
                        r=_as_float(c_map, "r", c_ctx),
                    )
                )
            except ValueError as exc:
                raise MapFormatError(f"Invalid {c_ctx}: {exc}") from exc

        if "service_waypoint" not in t_map:
            raise MapFormatError(f"Missing required field 'service_waypoint' in {t_ctx}")
        sw_map = _as_mapping(t_map["service_waypoint"], f"{t_ctx}.service_waypoint")
        service_waypoint = Point2D(
            x=_as_float(sw_map, "x", f"{t_ctx}.service_waypoint"),
            y=_as_float(sw_map, "y", f"{t_ctx}.service_waypoint"),
        )

        try:
            tables.append(
                Table(
                    id=_as_int(t_map, "id", t_ctx),
                    x=_as_float(t_map, "x", t_ctx),
                    y=_as_float(t_map, "y", t_ctx),
                    w=_as_float(t_map, "w", t_ctx),
                    h=_as_float(t_map, "h", t_ctx),
                    chairs=chairs,
                    service_waypoint=service_waypoint,
                )
            )
        except ValueError as exc:
            raise MapFormatError(f"Invalid {t_ctx}: {exc}") from exc

    try:
        return RestaurantMap(
            width=width,
            height=height,
            resolution=resolution,
            walls=walls,
            kitchen=KitchenZone(parking_zone=parking_zone, pickup_waypoints=pickup_waypoints),
            tables=tables,
        )
    except ValueError as exc:
        raise MapFormatError(f"Invalid map metadata: {exc}") from exc


def save_map(rmap: RestaurantMap, path: Path | str) -> None:
    """Write a RestaurantMap to a UTF-8 JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = map_to_dict(rmap)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_map(path: Path | str) -> RestaurantMap:
    """Read and parse a RestaurantMap from a UTF-8 JSON file."""
    source = Path(path)
    raw_text = source.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MapFormatError(f"Malformed JSON in {source}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise MapFormatError(f"Top-level JSON in {source} must be an object")
    return map_from_dict(data)


def validate_map(rmap: RestaurantMap) -> list[ValidationIssue]:
    """Validate a RestaurantMap and return all ERROR and WARNING issues."""
    issues: list[ValidationIssue] = []

    pz = rmap.kitchen.parking_zone
    if pz is None:
        issues.append(
            ValidationIssue("ERROR", "Kitchen parking_zone is missing.", "kitchen.parking_zone")
        )
    else:
        slots = compute_parking_slots(pz, PARKING_SLOT_SPACING, rmap.kitchen.pickup_waypoints)
        if not slots:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "Kitchen parking_zone yields 0 parking slots (N_max == 0).",
                    "kitchen.parking_zone",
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
                ValidationIssue("WARNING", "Parking zone extends outside map bounds.", "kitchen.parking_zone")
            )
        for idx, wall in enumerate(rmap.walls):
            if _boxes_overlap(pz_bounds, wall.bounds):
                issues.append(
                    ValidationIssue(
                        "WARNING",
                        f"Parking zone overlaps wall[{idx}].",
                        "kitchen.parking_zone",
                    )
                )
        for table in rmap.tables:
            if _boxes_overlap(pz_bounds, table.bounds):
                issues.append(
                    ValidationIssue(
                        "WARNING",
                        f"Parking zone overlaps table {table.id}.",
                        "kitchen.parking_zone",
                    )
                )

    if not rmap.kitchen.pickup_waypoints:
        issues.append(
            ValidationIssue(
                "ERROR",
                "At least one kitchen pickup_waypoint is required.",
                "kitchen.pickup_waypoints",
            )
        )

    seen_pickup_ids: set[str] = set()
    for wp in rmap.kitchen.pickup_waypoints:
        target = f"pickup:{wp.id}"
        if wp.id in seen_pickup_ids:
            issues.append(
                ValidationIssue("ERROR", f"Duplicate pickup_waypoint id '{wp.id}'.", target)
            )
        seen_pickup_ids.add(wp.id)

        if not (0.0 <= wp.x <= rmap.width and 0.0 <= wp.y <= rmap.height):
            issues.append(
                ValidationIssue(
                    "WARNING",
                    f"Pickup waypoint '{wp.id}' is outside map bounds.",
                    target,
                )
            )
        blocker = _point_in_inflated_obstacles(wp.x, wp.y, rmap)
        if blocker is not None:
            issues.append(
                ValidationIssue(
                    "WARNING",
                    f"Pickup waypoint '{wp.id}' lies inside obstacle/inflated zone ({blocker}).",
                    target,
                )
            )

    for idx, wall in enumerate(rmap.walls):
        x0, y0, x1, y1 = wall.bounds
        if x0 < 0.0 or y0 < 0.0 or x1 > rmap.width or y1 > rmap.height:
            issues.append(
                ValidationIssue(
                    "WARNING",
                    f"wall[{idx}] extends outside map bounds.",
                    f"wall[{idx}]",
                )
            )

    if not rmap.tables:
        issues.append(ValidationIssue("WARNING", "Map contains no tables.", "tables"))

    seen_table_ids: set[int] = set()
    for table in rmap.tables:
        target = f"table:{table.id}"
        if table.id in seen_table_ids:
            issues.append(ValidationIssue("ERROR", f"Duplicate table id {table.id}.", target))
        seen_table_ids.add(table.id)

        tx0, ty0, tx1, ty1 = table.bounds
        if tx0 < 0.0 or ty0 < 0.0 or tx1 > rmap.width or ty1 > rmap.height:
            issues.append(
                ValidationIssue("WARNING", f"Table {table.id} extends outside map bounds.", target)
            )

        for c_idx, chair in enumerate(table.chairs):
            if (
                chair.x - chair.r < 0.0
                or chair.y - chair.r < 0.0
                or chair.x + chair.r > rmap.width
                or chair.y + chair.r > rmap.height
            ):
                issues.append(
                    ValidationIssue(
                        "WARNING",
                        f"Table {table.id} chair[{c_idx}] extends outside map bounds.",
                        f"{target}.chair[{c_idx}]",
                    )
                )

        sw = table.service_waypoint
        if not (0.0 <= sw.x <= rmap.width and 0.0 <= sw.y <= rmap.height):
            issues.append(
                ValidationIssue(
                    "WARNING",
                    f"Table {table.id} service_waypoint is outside map bounds.",
                    f"{target}.service_waypoint",
                )
            )

        dist = math.hypot(sw.x - table.x, sw.y - table.y)
        if dist > MAX_SERVICE_DISTANCE + 1e-9:
            issues.append(
                ValidationIssue(
                    "WARNING",
                    (
                        f"Table {table.id} service_waypoint distance ({dist:.2f}m) "
                        f"exceeds MAX_SERVICE_DISTANCE ({MAX_SERVICE_DISTANCE:.2f}m)."
                    ),
                    f"{target}.service_waypoint",
                )
            )

        blocker = _point_in_inflated_obstacles(sw.x, sw.y, rmap)
        if blocker is not None:
            issues.append(
                ValidationIssue(
                    "WARNING",
                    f"Table {table.id} service_waypoint lies inside obstacle/inflated zone ({blocker}).",
                    f"{target}.service_waypoint",
                )
            )

    return issues


def create_perimeter_walls(
    width: float = DEFAULT_MAP_WIDTH,
    height: float = DEFAULT_MAP_HEIGHT,
    thickness: float = 0.2,
) -> list[Wall]:
    """Create 4 non-overlapping perimeter walls enclosing [0, width] x [0, height]."""
    if width <= 2.0 * thickness or height <= 2.0 * thickness:
        raise ValueError("Map dimensions must exceed 2 * wall thickness")
    return [
        Wall(0.0, 0.0, width, thickness),
        Wall(0.0, height - thickness, width, thickness),
        Wall(0.0, thickness, thickness, height - 2.0 * thickness),
        Wall(width - thickness, thickness, thickness, height - 2.0 * thickness),
    ]


def create_default_map() -> RestaurantMap:
    """Create the default 20m x 14m restaurant map with 8 tables and a valid kitchen."""
    walls = create_perimeter_walls(DEFAULT_MAP_WIDTH, DEFAULT_MAP_HEIGHT, thickness=0.2)
    # Kitchen divider walls framing the upper-left kitchen with a 2.6m wide doorway (y=10.2..12.8).
    walls.extend(
        [
            Wall(0.2, 9.4, 5.4, 0.2),
            Wall(5.4, 12.8, 0.2, 1.0),
            Wall(5.4, 9.6, 0.2, 0.6),
        ]
    )

    kitchen = KitchenZone(
        parking_zone=ParkingZone(0.5, 10.0, 4.0, 3.2),
        pickup_waypoints=[
            PickupWaypoint("P1", 4.8, 12.2),
            PickupWaypoint("P2", 4.8, 10.8),
        ],
    )

    table_centers = [
        (8.0, 10.5),
        (11.2, 10.5),
        (14.4, 10.5),
        (17.6, 10.5),
        (8.0, 5.5),
        (11.2, 5.5),
        (14.4, 5.5),
        (17.6, 5.5),
    ]
    tables = [
        build_table_preset(
            table_id=idx,
            cx=cx,
            cy=cy,
            w=1.2,
            h=1.2,
            chair_layout="2_tb",
            wp_side="left",
        )
        for idx, (cx, cy) in enumerate(table_centers, start=1)
    ]

    return RestaurantMap(
        width=DEFAULT_MAP_WIDTH,
        height=DEFAULT_MAP_HEIGHT,
        resolution=DEFAULT_RESOLUTION,
        walls=walls,
        kitchen=kitchen,
        tables=tables,
    )
