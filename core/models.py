"""Core domain models and constants for restaurant_robot_sim."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

DEFAULT_MAP_WIDTH: float = 20.0
DEFAULT_MAP_HEIGHT: float = 14.0
DEFAULT_RESOLUTION: float = 0.1
ROBOT_RADIUS: float = 0.25
INFLATION_RADIUS: float = 0.30
PARKING_SLOT_SPACING: float = 0.65
DEFAULT_CHAIR_RADIUS: float = 0.20
MAX_SERVICE_DISTANCE: float = 1.20
MIN_ENTRANCE_SIZE: float = 0.60


@dataclass(frozen=True, slots=True)
class Point2D:
    """Immutable 2D point in the standard robotics frame (meters)."""

    x: float
    y: float

    def distance_to(self, other: Point2D) -> float:
        """Return Euclidean distance to another point."""
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass(slots=True)
class Wall:
    """Axis-aligned rectangular wall defined by bottom-left corner (x, y) and size (w, h)."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(f"Wall dimensions must be positive, got w={self.w}, h={self.h}")

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (min_x, min_y, max_x, max_y) bounding box."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def contains_point(self, px: float, py: float, pad: float = 0.0) -> bool:
        """Return True if (px, py) lies inside the wall expanded by pad."""
        return (
            (self.x - pad) <= px <= (self.x + self.w + pad)
            and (self.y - pad) <= py <= (self.y + self.h + pad)
        )


@dataclass(slots=True)
class Chair:
    """Circular chair obstacle defined by center (x, y) and radius r."""

    x: float
    y: float
    r: float = DEFAULT_CHAIR_RADIUS

    def __post_init__(self) -> None:
        if self.r <= 0.0:
            raise ValueError(f"Chair radius must be positive, got r={self.r}")

    def contains_point(self, px: float, py: float, pad: float = 0.0) -> bool:
        """Return True if (px, py) lies inside the chair expanded by pad."""
        radius = self.r + pad
        if radius < 0.0:
            return False
        return math.hypot(px - self.x, py - self.y) <= radius


@dataclass(slots=True)
class Table:
    """Rectangular table defined by center (x, y), size (w, h), chairs, and service waypoint."""

    id: int
    x: float
    y: float
    w: float
    h: float
    chairs: list[Chair]
    service_waypoint: Point2D

    def __post_init__(self) -> None:
        if self.id < 1:
            raise ValueError(f"Table id must be >= 1, got id={self.id}")
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(f"Table dimensions must be positive, got w={self.w}, h={self.h}")

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (min_x, min_y, max_x, max_y) bounding box."""
        half_w = self.w / 2.0
        half_h = self.h / 2.0
        return (self.x - half_w, self.y - half_h, self.x + half_w, self.y + half_h)

    def contains_point(self, px: float, py: float, pad: float = 0.0) -> bool:
        """Return True if (px, py) lies inside the table expanded by pad."""
        min_x, min_y, max_x, max_y = self.bounds
        return (min_x - pad) <= px <= (max_x + pad) and (min_y - pad) <= py <= (max_y + pad)

    def move_by(self, dx: float, dy: float) -> None:
        """Shift the table, all its chairs, and its service waypoint by (dx, dy)."""
        self.x += dx
        self.y += dy
        for chair in self.chairs:
            chair.x += dx
            chair.y += dy
        self.service_waypoint = Point2D(
            self.service_waypoint.x + dx,
            self.service_waypoint.y + dy,
        )


@dataclass(slots=True)
class ParkingZone:
    """Rectangular robot parking zone defined by bottom-left corner (x, y) and size (w, h)."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(
                f"ParkingZone dimensions must be positive, got w={self.w}, h={self.h}"
            )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (min_x, min_y, max_x, max_y) bounding box."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass(slots=True)
class PickupWaypoint:
    """Kitchen pickup waypoint identified by a non-empty string id."""

    id: str
    x: float
    y: float

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"PickupWaypoint id must be a non-empty string, got {self.id!r}")


@dataclass(slots=True)
class KitchenZone:
    """Kitchen configuration containing an optional parking zone and pickup waypoints."""

    parking_zone: ParkingZone | None = None
    pickup_waypoints: list[PickupWaypoint] = field(default_factory=list)


@dataclass(slots=True)
class Entrance:
    """Rectangular entrance/exit zone defined by bottom-left corner (x, y) and size (w, h)."""

    id: str
    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"Entrance id must be a non-empty string, got {self.id!r}")
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(
                f"Entrance dimensions must be positive, got w={self.w}, h={self.h}"
            )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (min_x, min_y, max_x, max_y) bounding box."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    @property
    def center(self) -> Point2D:
        """Return the geometric center of the entrance zone."""
        return Point2D(self.x + self.w / 2.0, self.y + self.h / 2.0)

    def contains_point(self, px: float, py: float, pad: float = 0.0) -> bool:
        """Return True if (px, py) lies inside the entrance expanded by pad."""
        return (
            (self.x - pad) <= px <= (self.x + self.w + pad)
            and (self.y - pad) <= py <= (self.y + self.h + pad)
        )


@dataclass(slots=True)
class RestaurantMap:
    """Complete restaurant map specification in the standard robotics frame."""

    width: float = DEFAULT_MAP_WIDTH
    height: float = DEFAULT_MAP_HEIGHT
    resolution: float = DEFAULT_RESOLUTION
    walls: list[Wall] = field(default_factory=list)
    kitchen: KitchenZone = field(default_factory=KitchenZone)
    tables: list[Table] = field(default_factory=list)
    entrances: list[Entrance] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError(
                f"Map dimensions must be positive, got width={self.width}, height={self.height}"
            )
        if self.resolution <= 0.0:
            raise ValueError(f"Map resolution must be positive, got resolution={self.resolution}")

    def clone(self) -> RestaurantMap:
        """Return a deep copy of this map."""
        return copy.deepcopy(self)

    def next_table_id(self) -> int:
        """Return the next available sequential table ID (>= 1)."""
        return max((table.id for table in self.tables), default=0) + 1

    def next_pickup_id(self) -> str:
        """Return the next unused pickup waypoint ID (e.g. 'P1', 'P2', ...)."""
        existing = {wp.id for wp in self.kitchen.pickup_waypoints}
        idx = 1
        while f"P{idx}" in existing:
            idx += 1
        return f"P{idx}"

    def next_entrance_id(self) -> str:
        """Return the next unused entrance ID (e.g. 'E1', 'E2', ...)."""
        existing = {e.id for e in self.entrances}
        idx = 1
        while f"E{idx}" in existing:
            idx += 1
        return f"E{idx}"
