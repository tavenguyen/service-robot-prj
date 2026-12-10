"""Core domain models and constants for restaurant_robot_sim."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from enum import Enum

DEFAULT_MAP_WIDTH: float = 20.0
DEFAULT_MAP_HEIGHT: float = 14.0
DEFAULT_RESOLUTION: float = 0.1
ROBOT_RADIUS: float = 0.25
INFLATION_RADIUS: float = 0.30
PARKING_SLOT_SPACING: float = 0.65
DEFAULT_CHAIR_RADIUS: float = 0.20
MAX_SERVICE_DISTANCE: float = 1.20
MIN_ENTRANCE_SIZE: float = 0.60
PERSON_RADIUS: float = 0.25
ROBOT_TRAY_CAPACITY: int = 3
SIM_DT: float = 0.05
SERVICE_COUNTDOWN_SECONDS: float = 2.0
LIDAR_NUM_RAYS: int = 120
LIDAR_MAX_RANGE: float = 4.0
LIDAR_NOISE_STD: float = 0.01
LOCAL_GRID_SIZE_METERS: float = 8.0
LOCAL_GRID_CELLS: int = 80
DWA_CLEARANCE_MIN: float = 0.30
SAFETY_BRAKE_DISTANCE: float = 0.33
ROBOT_V_MAX: float = 1.0
ROBOT_A_MAX: float = 2.0
ROBOT_OMEGA_MAX: float = 1.5
ROBOT_ALPHA_MAX: float = 3.0
DWA_PREDICT_TIME: float = 1.2
DWA_PREDICT_STEPS: int = 6
DWA_HEADON_DETECT_RANGE: float = 1.5
ROAMING_SPEED_MIN: float = 0.4
ROAMING_SPEED_MAX: float = 0.6
CUSTOMER_SPEED_MIN: float = 0.5
CUSTOMER_SPEED_MAX: float = 0.8
WAYPOINT_BLOCKED_RADIUS: float = 0.80
WAYPOINT_BLOCKED_TIMEOUT: float = 2.0
STUCK_PROGRESS_DIST: float = 0.12
STUCK_TIMEOUT: float = 2.5
STUCK_RECOVERY_DURATION: float = 1.0
STUCK_MAX_REPLANS_BEFORE_RECOVERY: int = 2
CUSTOMER_GROUP_MAX_SIZE: int = 4
CUSTOMER_STAGGER_MIN: float = 0.6
CUSTOMER_STAGGER_MAX: float = 0.9
CUSTOMER_EATING_TIME_MIN: float = 8.0
CUSTOMER_EATING_TIME_MAX: float = 15.0
PERSON_STUCK_PROGRESS_DIST: float = 0.12
PERSON_STUCK_TIMEOUT: float = 1.0


class RobotState(str, Enum):
    """Finite-state-machine states for OmniRobot."""

    IDLE_IN_PARKING = "IDLE_IN_PARKING"
    MOVING_TO_TABLE_ORDER = "MOVING_TO_TABLE_ORDER"
    TAKING_ORDER = "TAKING_ORDER"
    RETURNING_TO_PICKUP = "RETURNING_TO_PICKUP"
    WAITING_PICKUP_SLOT = "WAITING_PICKUP_SLOT"
    AT_PICKUP_COUNTER = "AT_PICKUP_COUNTER"
    DELIVERING_FOOD = "DELIVERING_FOOD"
    SERVING_FOOD = "SERVING_FOOD"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"


class DishStatus(str, Enum):
    """Lifecycle states for a single DishOrder."""

    PENDING_PICKUP = "PENDING_PICKUP"
    ORDER_COLLECTED = "ORDER_COLLECTED"
    COOKING = "COOKING"
    READY_FOR_DELIVERY = "READY_FOR_DELIVERY"
    IN_TRANSIT = "IN_TRANSIT"
    DELIVERED = "DELIVERED"


class PersonState(str, Enum):
    """Lifecycle states for a customer Person."""

    ENTERING = "ENTERING"
    SEATED_WAITING = "SEATED_WAITING"
    EATING = "EATING"
    EXITING = "EXITING"
    EXITED = "EXITED"


class PlannerType(str, Enum):
    """Supported global grid path planners."""

    ASTAR = "A*"
    DIJKSTRA = "Dijkstra"


def _require_non_empty_str(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")


def _require_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")


def _require_positive_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{field_name} must be finite and > 0, got {value!r}")


def _require_non_negative_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}")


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


@dataclass(frozen=True, slots=True)
class MenuItem:
    """Immutable restaurant menu item definition."""

    id: str
    name: str
    category: str
    prep_time: float

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "MenuItem.id")
        _require_non_empty_str(self.name, "MenuItem.name")
        _require_non_empty_str(self.category, "MenuItem.category")
        _require_positive_finite(self.prep_time, "MenuItem.prep_time")


@dataclass(slots=True)
class DishOrder:
    """Individual dish order tracked independently through its lifecycle."""

    id: int
    table_id: int
    menu_item_id: str
    dish_name: str
    category: str
    prep_time: float
    remaining_prep_time: float | None = None
    status: DishStatus = DishStatus.PENDING_PICKUP
    assigned_robot_id: str | None = None

    def __post_init__(self) -> None:
        if self.id < 1:
            raise ValueError(f"DishOrder.id must be >= 1, got {self.id!r}")
        if self.table_id < 1:
            raise ValueError(f"DishOrder.table_id must be >= 1, got {self.table_id!r}")
        _require_non_empty_str(self.menu_item_id, "DishOrder.menu_item_id")
        _require_non_empty_str(self.dish_name, "DishOrder.dish_name")
        _require_non_empty_str(self.category, "DishOrder.category")
        _require_positive_finite(self.prep_time, "DishOrder.prep_time")
        if self.remaining_prep_time is None:
            self.remaining_prep_time = float(self.prep_time)
        _require_non_negative_finite(self.remaining_prep_time, "DishOrder.remaining_prep_time")

    @classmethod
    def from_menu_item(cls, order_id: int, table_id: int, item: MenuItem) -> DishOrder:
        """Create a new DishOrder from a MenuItem."""
        return cls(
            id=order_id,
            table_id=table_id,
            menu_item_id=item.id,
            dish_name=item.name,
            category=item.category,
            prep_time=item.prep_time,
        )

    def advance_cooking(self, dt: float) -> bool:
        """Advance cooking timer by dt seconds; return True if dish becomes ready."""
        _require_non_negative_finite(dt, "dt")
        if self.status != DishStatus.COOKING:
            return False
        current = self.prep_time if self.remaining_prep_time is None else self.remaining_prep_time
        self.remaining_prep_time = max(0.0, current - dt)
        if self.remaining_prep_time <= 0.0:
            self.status = DishStatus.READY_FOR_DELIVERY
            return True
        return False

    def ui_status_text(self) -> str:
        """Return the Vietnamese UI status label for this order."""
        if self.status in (DishStatus.PENDING_PICKUP, DishStatus.ORDER_COLLECTED):
            return "Chờ nhận order"
        if self.status == DishStatus.COOKING:
            remaining = 0.0 if self.remaining_prep_time is None else self.remaining_prep_time
            return f"Đang nấu ({math.ceil(remaining)}s)"
        if self.status == DishStatus.READY_FOR_DELIVERY:
            return "Chờ giao"
        if self.status == DishStatus.IN_TRANSIT:
            return "Đang giao"
        return "Đã giao"


@dataclass(slots=True)
class Person:
    """Dynamic customer or roaming person agent in the restaurant."""

    id: str
    x: float
    y: float
    radius: float = PERSON_RADIUS
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 0.5
    state: PersonState = PersonState.ENTERING
    is_roaming: bool = False
    group_id: int | None = None
    target_table_id: int | None = None
    chair_index: int | None = None
    eating_time: float = 0.0
    remaining_eating_time: float = 0.0
    path: list[Point2D] = field(default_factory=list)
    stuck_timer: float = 0.0
    stuck_anchor_x: float | None = None
    stuck_anchor_y: float | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "Person.id")
        _require_positive_finite(self.radius, "Person.radius")
        _require_non_negative_finite(self.speed, "Person.speed")
        _require_non_negative_finite(self.eating_time, "Person.eating_time")
        _require_non_negative_finite(
            self.remaining_eating_time, "Person.remaining_eating_time"
        )

    @property
    def position(self) -> Point2D:
        """Return the person's current 2D position."""
        return Point2D(self.x, self.y)

    @property
    def is_dynamic_obstacle(self) -> bool:
        """Return True when this person acts as a moving obstacle for LiDAR/DWA."""
        return self.is_roaming or self.state in (PersonState.ENTERING, PersonState.EXITING)

    @property
    def is_active(self) -> bool:
        """Return True while this person is still active in the simulation."""
        return self.is_roaming or self.state != PersonState.EXITED


@dataclass(frozen=True, slots=True)
class CircleObstacle:
    """Immutable circular obstacle representation for sensors and planners."""

    x: float
    y: float
    radius: float

    def __post_init__(self) -> None:
        _require_finite(self.x, "CircleObstacle.x")
        _require_finite(self.y, "CircleObstacle.y")
        _require_positive_finite(self.radius, "CircleObstacle.radius")
