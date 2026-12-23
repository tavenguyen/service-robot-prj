"""Interactive PyQt5 map editor canvas widget for restaurant_robot_sim."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PyQt5.QtWidgets import QWidget

from core.map_io import build_table_preset, compute_parking_slots
from core.map_validator import MapAuditReport
from core.models import (
    INFLATION_RADIUS,
    MAX_SERVICE_DISTANCE,
    PARKING_SLOT_SPACING,
    ROBOT_RADIUS,
    Entrance,
    ParkingZone,
    PickupWaypoint,
    Point2D,
    RestaurantMap,
    Table,
    Wall,
)
from ui.coord_transform import CoordinateTransform

MIN_SCALE: float = 15.0
MAX_SCALE: float = 80.0
DEFAULT_SCALE: float = 50.0
MIN_WALL_SIZE: float = 0.1
MIN_PARKING_SIZE: float = 0.2
MIN_ENTRANCE_RECT_SIZE: float = 0.2


class EditorTool(str, Enum):
    """Available editing tools in the map editor canvas."""

    SELECT = "select"
    WALL = "wall"
    TABLE = "table"
    PARKING_ZONE = "parking_zone"
    PICKUP_WAYPOINT = "pickup_waypoint"
    ENTRANCE = "entrance"
    DELETE = "delete"


@dataclass(frozen=True, slots=True)
class SelectionRef:
    """Reference to a currently selected object on the map."""

    kind: Literal[
        "wall",
        "table",
        "service_waypoint",
        "parking_zone",
        "pickup_waypoint",
        "entrance",
    ]
    index: int = 0


def _is_point_in_inflated_obstacle(px: float, py: float, rmap: RestaurantMap) -> bool:
    """Return True if (px, py) lies inside any wall, table, or chair inflated by INFLATION_RADIUS."""
    for wall in rmap.walls:
        if wall.contains_point(px, py, pad=INFLATION_RADIUS):
            return True
    for table in rmap.tables:
        if table.contains_point(px, py, pad=INFLATION_RADIUS):
            return True
        for chair in table.chairs:
            if chair.contains_point(px, py, pad=INFLATION_RADIUS):
                return True
    return False


class MapEditorCanvas(QWidget):
    """Interactive 2D canvas for designing restaurant maps in the Robotics World Frame."""

    map_changed = pyqtSignal()
    before_edit = pyqtSignal()
    selection_changed = pyqtSignal(object)
    cursor_world_moved = pyqtSignal(float, float)
    live_parking_preview = pyqtSignal(int)

    def __init__(
        self,
        rmap: RestaurantMap | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._rmap: RestaurantMap = rmap if rmap is not None else RestaurantMap()
        self._transform = CoordinateTransform(
            map_width=self._rmap.width,
            map_height=self._rmap.height,
            scale=DEFAULT_SCALE,
        )
        self._tool: EditorTool = EditorTool.SELECT
        self._snap_enabled: bool = True
        self._show_inflation: bool = False
        self._show_reachability: bool = False
        self._audit_report: MapAuditReport | None = None
        self._selected: SelectionRef | None = None

        # Table preset parameters
        self._table_w: float = 1.2
        self._table_h: float = 1.2
        self._chair_layout: str = "2_tb"
        self._wp_side: str = "left"

        # Hover & drag state
        self._hover_world: tuple[float, float] | None = None
        self._dragging: bool = False
        self._drag_started_edit: bool = False
        self._drag_start_world: tuple[float, float] = (0.0, 0.0)
        self._drag_current_world: tuple[float, float] = (0.0, 0.0)
        self._drag_obj_origin: tuple[float, float] = (0.0, 0.0)

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._update_canvas_size()
        self._update_cursor()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def selected(self) -> SelectionRef | None:
        """Return the currently selected object reference, or None."""
        return self._selected

    def set_map(self, rmap: RestaurantMap) -> None:
        """Replace the active RestaurantMap and refresh canvas geometry."""
        self._cancel_drag()
        self._rmap = rmap
        self._audit_report = None
        self._transform.map_width = rmap.width
        self._transform.map_height = rmap.height
        self._update_canvas_size()
        self.select(None)
        self.update()

    def set_tool(self, tool: EditorTool) -> None:
        """Switch the active editing tool."""
        self._cancel_drag()
        self._tool = tool
        self._update_cursor()
        self.update()

    def set_snap_enabled(self, enabled: bool) -> None:
        """Enable or disable 0.1m grid snapping."""
        self._snap_enabled = bool(enabled)

    def set_show_inflation(self, enabled: bool) -> None:
        """Toggle rendering of the 0.30m obstacle inflation halo layer."""
        self._show_inflation = bool(enabled)
        self.update()

    def set_audit_report(self, report: MapAuditReport | None) -> None:
        """Store a MapAuditReport for visual overlays and schedule a repaint."""
        self._audit_report = report
        self.update()

    def set_show_reachability(self, enabled: bool) -> None:
        """Toggle rendering of the grid reachability overlay."""
        self._show_reachability = bool(enabled)
        self.update()

    def select_by_target(self, target: str) -> SelectionRef | None:
        """Resolve a validator target string to a SelectionRef, select it, and return it."""
        ref: SelectionRef | None = None
        if target == "kitchen.parking_zone":
            if self._rmap.kitchen.parking_zone is not None:
                ref = SelectionRef("parking_zone", 0)
        elif m := re.fullmatch(r"wall\[(\d+)\]", target):
            idx = int(m.group(1))
            if 0 <= idx < len(self._rmap.walls):
                ref = SelectionRef("wall", idx)
        elif target.startswith("pickup:"):
            wp_id = target[len("pickup:") :]
            for idx, wp in enumerate(self._rmap.kitchen.pickup_waypoints):
                if wp.id == wp_id:
                    ref = SelectionRef("pickup_waypoint", idx)
                    break
        elif target.startswith("entrance:"):
            ent_id = target[len("entrance:") :]
            for idx, ent in enumerate(self._rmap.entrances):
                if ent.id == ent_id:
                    ref = SelectionRef("entrance", idx)
                    break
        elif m := re.fullmatch(r"table:(\d+)\.service_waypoint", target):
            tid = int(m.group(1))
            for idx, table in enumerate(self._rmap.tables):
                if table.id == tid:
                    ref = SelectionRef("service_waypoint", idx)
                    break
        elif m := re.fullmatch(r"table:(\d+)(?:\.chair\[\d+\])?", target):
            tid = int(m.group(1))
            for idx, table in enumerate(self._rmap.tables):
                if table.id == tid:
                    ref = SelectionRef("table", idx)
                    break

        if ref is not None:
            self.select(ref)
        return ref

    def set_table_preset(
        self,
        w: float,
        h: float,
        chair_layout: str,
        wp_side: str,
    ) -> None:
        """Configure dimensions, chair layout, and service waypoint side for new tables."""
        self._table_w = float(w)
        self._table_h = float(h)
        self._chair_layout = chair_layout
        self._wp_side = wp_side
        self.update()

    def set_scale(self, scale: float) -> None:
        """Set display scale in pixels per meter and resize the canvas widget."""
        clamped = min(max(float(scale), MIN_SCALE), MAX_SCALE)
        if math.isclose(clamped, self._transform.scale, abs_tol=1e-6):
            return
        self._transform.scale = clamped
        self._update_canvas_size()
        self.update()

    def fit_to_viewport(self, viewport_w: int, viewport_h: int, padding: int = 8) -> float:
        """Compute and apply the largest scale that fits the whole map inside viewport."""
        avail_w = max(1.0, float(viewport_w - padding) - 2.0 * self._transform.margin_x)
        avail_h = max(1.0, float(viewport_h - padding) - 2.0 * self._transform.margin_y)
        map_w = max(1e-3, self._transform.map_width)
        map_h = max(1e-3, self._transform.map_height)
        target = min(avail_w / map_w, avail_h / map_h, DEFAULT_SCALE)
        self.set_scale(target)
        return self._transform.scale

    def select(self, ref: SelectionRef | None) -> None:
        """Set the current selection and emit selection_changed if it changed."""
        if ref == self._selected:
            return
        self._selected = ref
        self.selection_changed.emit(ref)
        self.update()

    def delete_selected(self) -> bool:
        """Delete the currently selected object if deletable; return True if deleted."""
        if self._selected is None:
            return False
        ref = self._selected
        if ref.kind == "service_waypoint":
            # Never leave a table without a service_waypoint.
            return False

        if not self._is_valid_ref(ref):
            self.select(None)
            return False

        self.before_edit.emit()
        self._remove_ref(ref)
        self.select(None)
        self.map_changed.emit()
        self.update()
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_canvas_size(self) -> None:
        w_px, h_px = self._transform.canvas_size()
        self.setFixedSize(w_px, h_px)

    def _update_cursor(self) -> None:
        if self._tool == EditorTool.SELECT:
            self.setCursor(Qt.ArrowCursor)
        elif self._tool == EditorTool.DELETE:
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.setCursor(Qt.CrossCursor)

    def _cancel_drag(self) -> None:
        if self._dragging and self._tool == EditorTool.PARKING_ZONE:
            self.live_parking_preview.emit(-1)
        self._dragging = False
        self._drag_started_edit = False

    def _snap_val(self, val: float) -> float:
        if self._snap_enabled:
            return CoordinateTransform.snap(val, 0.1)
        return round(val, 3)

    def _snap_and_clamp(
        self,
        wx: float,
        wy: float,
        min_x: float = 0.0,
        min_y: float = 0.0,
        max_x: float | None = None,
        max_y: float | None = None,
    ) -> tuple[float, float]:
        hi_x = self._rmap.width if max_x is None else max_x
        hi_y = self._rmap.height if max_y is None else max_y
        if hi_x < min_x:
            hi_x = min_x
        if hi_y < min_y:
            hi_y = min_y
        sx = min(max(self._snap_val(wx), min_x), hi_x)
        sy = min(max(self._snap_val(wy), min_y), hi_y)
        return (sx, sy)

    def _clamp_table_center(self, wx: float, wy: float, w: float, h: float) -> tuple[float, float]:
        half_w = w / 2.0
        half_h = h / 2.0
        if self._rmap.width >= w and self._rmap.height >= h:
            return self._snap_and_clamp(
                wx,
                wy,
                min_x=half_w,
                min_y=half_h,
                max_x=self._rmap.width - half_w,
                max_y=self._rmap.height - half_h,
            )
        return self._snap_and_clamp(wx, wy)

    def _is_valid_ref(self, ref: SelectionRef) -> bool:
        if ref.kind == "wall":
            return 0 <= ref.index < len(self._rmap.walls)
        if ref.kind in ("table", "service_waypoint"):
            return 0 <= ref.index < len(self._rmap.tables)
        if ref.kind == "pickup_waypoint":
            return 0 <= ref.index < len(self._rmap.kitchen.pickup_waypoints)
        if ref.kind == "parking_zone":
            return self._rmap.kitchen.parking_zone is not None
        if ref.kind == "entrance":
            return 0 <= ref.index < len(self._rmap.entrances)
        return False

    def _remove_ref(self, ref: SelectionRef) -> None:
        if ref.kind == "wall":
            del self._rmap.walls[ref.index]
        elif ref.kind == "table":
            del self._rmap.tables[ref.index]
        elif ref.kind == "pickup_waypoint":
            del self._rmap.kitchen.pickup_waypoints[ref.index]
        elif ref.kind == "parking_zone":
            self._rmap.kitchen.parking_zone = None
        elif ref.kind == "entrance":
            del self._rmap.entrances[ref.index]

    def _hit_test(self, wx: float, wy: float) -> SelectionRef | None:
        tol = max(0.22, 10.0 / self._transform.scale)

        for idx in range(len(self._rmap.tables) - 1, -1, -1):
            sw = self._rmap.tables[idx].service_waypoint
            if math.hypot(wx - sw.x, wy - sw.y) <= tol:
                return SelectionRef("service_waypoint", idx)

        for idx in range(len(self._rmap.kitchen.pickup_waypoints) - 1, -1, -1):
            wp = self._rmap.kitchen.pickup_waypoints[idx]
            if math.hypot(wx - wp.x, wy - wp.y) <= tol:
                return SelectionRef("pickup_waypoint", idx)

        for idx in range(len(self._rmap.tables) - 1, -1, -1):
            table = self._rmap.tables[idx]
            if table.contains_point(wx, wy) or any(
                chair.contains_point(wx, wy) for chair in table.chairs
            ):
                return SelectionRef("table", idx)

        for idx in range(len(self._rmap.walls) - 1, -1, -1):
            if self._rmap.walls[idx].contains_point(wx, wy):
                return SelectionRef("wall", idx)

        for idx in range(len(self._rmap.entrances) - 1, -1, -1):
            if self._rmap.entrances[idx].contains_point(wx, wy):
                return SelectionRef("entrance", idx)

        pz = self._rmap.kitchen.parking_zone
        if pz is not None:
            x0, y0, x1, y1 = pz.bounds
            if x0 <= wx <= x1 and y0 <= wy <= y1:
                return SelectionRef("parking_zone", 0)

        return None

    def _rubber_band_world_rect(self) -> tuple[float, float, float, float]:
        x0, y0 = self._drag_start_world
        x1, y1 = self._drag_current_world
        return (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))

    # ------------------------------------------------------------------
    # Qt Events
    # ------------------------------------------------------------------

    def leaveEvent(self, event: object) -> None:
        self._hover_world = None
        self.update()
        super().leaveEvent(event)  # type: ignore[arg-type]

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.delete_selected():
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta != 0:
                step = 5.0 if delta > 0 else -5.0
                self.set_scale(self._transform.scale + step)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return

        wx, wy = self._transform.screen_to_world(event.x(), event.y())
        self.cursor_world_moved.emit(wx, wy)

        if self._tool == EditorTool.SELECT:
            hit = self._hit_test(wx, wy)
            self.select(hit)
            if hit is not None and self._is_valid_ref(hit):
                self._dragging = True
                self._drag_started_edit = False
                self._drag_start_world = (wx, wy)
                self._drag_current_world = (wx, wy)
                self._drag_obj_origin = self._get_ref_origin(hit)
            return

        if self._tool in (EditorTool.WALL, EditorTool.PARKING_ZONE, EditorTool.ENTRANCE):
            sx, sy = self._snap_and_clamp(wx, wy)
            self._dragging = True
            self._drag_started_edit = False
            self._drag_start_world = (sx, sy)
            self._drag_current_world = (sx, sy)
            if self._tool == EditorTool.PARKING_ZONE:
                self.live_parking_preview.emit(0)
            self.update()
            return

        if self._tool == EditorTool.TABLE:
            cx, cy = self._clamp_table_center(wx, wy, self._table_w, self._table_h)
            new_table = build_table_preset(
                table_id=self._rmap.next_table_id(),
                cx=cx,
                cy=cy,
                w=self._table_w,
                h=self._table_h,
                chair_layout=self._chair_layout,
                wp_side=self._wp_side,
            )
            self.before_edit.emit()
            self._rmap.tables.append(new_table)
            self.select(SelectionRef("table", len(self._rmap.tables) - 1))
            self.map_changed.emit()
            self.update()
            return

        if self._tool == EditorTool.PICKUP_WAYPOINT:
            px, py = self._snap_and_clamp(wx, wy)
            new_wp = PickupWaypoint(self._rmap.next_pickup_id(), px, py)
            self.before_edit.emit()
            self._rmap.kitchen.pickup_waypoints.append(new_wp)
            self.select(
                SelectionRef("pickup_waypoint", len(self._rmap.kitchen.pickup_waypoints) - 1)
            )
            self.map_changed.emit()
            self.update()
            return

        if self._tool == EditorTool.DELETE:
            hit = self._hit_test(wx, wy)
            if hit is None:
                return
            if hit.kind == "service_waypoint":
                # Do not leave a table without a service_waypoint; select parent table instead.
                self.select(SelectionRef("table", hit.index))
                return
            self.before_edit.emit()
            self._remove_ref(hit)
            self.select(None)
            self.map_changed.emit()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        wx, wy = self._transform.screen_to_world(event.x(), event.y())
        self._hover_world = (wx, wy)
        self.cursor_world_moved.emit(wx, wy)

        if not self._dragging:
            if self._tool == EditorTool.TABLE:
                self.update()
            return

        if self._tool == EditorTool.SELECT and self._selected is not None:
            self._drag_current_world = (wx, wy)
            self._apply_select_drag(wx, wy)
            self.update()
            return

        if self._tool in (EditorTool.WALL, EditorTool.PARKING_ZONE, EditorTool.ENTRANCE):
            sx, sy = self._snap_and_clamp(wx, wy)
            self._drag_current_world = (sx, sy)
            if self._tool == EditorTool.PARKING_ZONE:
                rx, ry, rw, rh = self._rubber_band_world_rect()
                if rw >= MIN_PARKING_SIZE and rh >= MIN_PARKING_SIZE:
                    slots = compute_parking_slots(
                        ParkingZone(rx, ry, rw, rh),
                        PARKING_SLOT_SPACING,
                        self._rmap.kitchen.pickup_waypoints,
                    )
                    self.live_parking_preview.emit(len(slots))
                else:
                    self.live_parking_preview.emit(0)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton or not self._dragging:
            super().mouseReleaseEvent(event)
            return

        wx, wy = self._transform.screen_to_world(event.x(), event.y())
        self._dragging = False

        if self._tool == EditorTool.SELECT:
            if self._drag_started_edit:
                self._drag_started_edit = False
                self.map_changed.emit()
            self.update()
            return

        if self._tool == EditorTool.WALL:
            sx, sy = self._snap_and_clamp(wx, wy)
            self._drag_current_world = (sx, sy)
            rx, ry, rw, rh = self._rubber_band_world_rect()
            if rw >= MIN_WALL_SIZE and rh >= MIN_WALL_SIZE:
                self.before_edit.emit()
                self._rmap.walls.append(Wall(rx, ry, rw, rh))
                self.select(SelectionRef("wall", len(self._rmap.walls) - 1))
                self.map_changed.emit()
            self.update()
            return

        if self._tool == EditorTool.ENTRANCE:
            sx, sy = self._snap_and_clamp(wx, wy)
            self._drag_current_world = (sx, sy)
            rx, ry, rw, rh = self._rubber_band_world_rect()
            if rw >= MIN_ENTRANCE_RECT_SIZE and rh >= MIN_ENTRANCE_RECT_SIZE:
                self.before_edit.emit()
                self._rmap.entrances.append(
                    Entrance(self._rmap.next_entrance_id(), rx, ry, rw, rh)
                )
                self.select(SelectionRef("entrance", len(self._rmap.entrances) - 1))
                self.map_changed.emit()
            self.update()
            return

        if self._tool == EditorTool.PARKING_ZONE:
            sx, sy = self._snap_and_clamp(wx, wy)
            self._drag_current_world = (sx, sy)
            rx, ry, rw, rh = self._rubber_band_world_rect()
            self.live_parking_preview.emit(-1)
            if rw >= MIN_PARKING_SIZE and rh >= MIN_PARKING_SIZE:
                self.before_edit.emit()
                self._rmap.kitchen.parking_zone = ParkingZone(rx, ry, rw, rh)
                self.select(SelectionRef("parking_zone", 0))
                self.map_changed.emit()
            self.update()

    def _get_ref_origin(self, ref: SelectionRef) -> tuple[float, float]:
        if ref.kind == "wall":
            w = self._rmap.walls[ref.index]
            return (w.x, w.y)
        if ref.kind == "table":
            t = self._rmap.tables[ref.index]
            return (t.x, t.y)
        if ref.kind == "service_waypoint":
            sw = self._rmap.tables[ref.index].service_waypoint
            return (sw.x, sw.y)
        if ref.kind == "pickup_waypoint":
            wp = self._rmap.kitchen.pickup_waypoints[ref.index]
            return (wp.x, wp.y)
        if ref.kind == "entrance":
            ent = self._rmap.entrances[ref.index]
            return (ent.x, ent.y)
        pz = self._rmap.kitchen.parking_zone
        assert pz is not None
        return (pz.x, pz.y)

    def _apply_select_drag(self, wx: float, wy: float) -> None:
        ref = self._selected
        if ref is None or not self._is_valid_ref(ref):
            return

        dx_raw = wx - self._drag_start_world[0]
        dy_raw = wy - self._drag_start_world[1]
        ox, oy = self._drag_obj_origin
        tx_raw = ox + dx_raw
        ty_raw = oy + dy_raw

        if ref.kind == "service_waypoint":
            nx, ny = self._snap_and_clamp(tx_raw, ty_raw)
            table = self._rmap.tables[ref.index]
            if math.isclose(nx, table.service_waypoint.x, abs_tol=1e-6) and math.isclose(
                ny, table.service_waypoint.y, abs_tol=1e-6
            ):
                return
            if not self._drag_started_edit:
                self.before_edit.emit()
                self._drag_started_edit = True
            table.service_waypoint = Point2D(nx, ny)
            return

        if ref.kind == "pickup_waypoint":
            nx, ny = self._snap_and_clamp(tx_raw, ty_raw)
            wp = self._rmap.kitchen.pickup_waypoints[ref.index]
            if math.isclose(nx, wp.x, abs_tol=1e-6) and math.isclose(ny, wp.y, abs_tol=1e-6):
                return
            if not self._drag_started_edit:
                self.before_edit.emit()
                self._drag_started_edit = True
            wp.x = nx
            wp.y = ny
            return

        if ref.kind == "table":
            table = self._rmap.tables[ref.index]
            nx, ny = self._clamp_table_center(tx_raw, ty_raw, table.w, table.h)
            if math.isclose(nx, table.x, abs_tol=1e-6) and math.isclose(ny, table.y, abs_tol=1e-6):
                return
            if not self._drag_started_edit:
                self.before_edit.emit()
                self._drag_started_edit = True
            table.move_by(nx - table.x, ny - table.y)
            return

        if ref.kind == "wall":
            wall = self._rmap.walls[ref.index]
            nx, ny = self._snap_and_clamp(
                tx_raw,
                ty_raw,
                max_x=self._rmap.width - wall.w,
                max_y=self._rmap.height - wall.h,
            )
            if math.isclose(nx, wall.x, abs_tol=1e-6) and math.isclose(ny, wall.y, abs_tol=1e-6):
                return
            if not self._drag_started_edit:
                self.before_edit.emit()
                self._drag_started_edit = True
            wall.x = nx
            wall.y = ny
            return

        if ref.kind == "parking_zone":
            pz = self._rmap.kitchen.parking_zone
            if pz is None:
                return
            nx, ny = self._snap_and_clamp(
                tx_raw,
                ty_raw,
                max_x=self._rmap.width - pz.w,
                max_y=self._rmap.height - pz.h,
            )
            if math.isclose(nx, pz.x, abs_tol=1e-6) and math.isclose(ny, pz.y, abs_tol=1e-6):
                return
            if not self._drag_started_edit:
                self.before_edit.emit()
                self._drag_started_edit = True
            pz.x = nx
            pz.y = ny
            return

        if ref.kind == "entrance":
            ent = self._rmap.entrances[ref.index]
            nx, ny = self._snap_and_clamp(
                tx_raw,
                ty_raw,
                max_x=self._rmap.width - ent.w,
                max_y=self._rmap.height - ent.h,
            )
            if math.isclose(nx, ent.x, abs_tol=1e-6) and math.isclose(ny, ent.y, abs_tol=1e-6):
                return
            if not self._drag_started_edit:
                self.before_edit.emit()
                self._drag_started_edit = True
            ent.x = nx
            ent.y = ny

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        # Outer margin background
        painter.fillRect(self.rect(), QColor("#ECEFF1"))

        # Map floor [0, W] x [0, H]
        floor_rect = self._transform.world_rect_to_screen(
            0.0, 0.0, self._rmap.width, self._rmap.height
        )
        painter.fillRect(floor_rect, QColor("#FAFAFA"))

        self._draw_grid_and_axes(painter, floor_rect)

        if self._show_reachability and self._audit_report is not None:
            self._draw_reachability_overlay(painter, floor_rect)

        if self._show_inflation:
            self._draw_inflation_layer(painter)

        severities = self._build_target_severities()
        self._draw_parking_zone(painter)
        self._draw_entrances(painter, severities)
        self._draw_walls(painter, severities)
        self._draw_tables(painter, severities)
        self._draw_pickup_waypoints(painter, severities)
        self._draw_too_close_connectors(painter)
        self._draw_rubber_band(painter)
        self._draw_table_ghost(painter)

        painter.end()

    def _draw_grid_and_axes(self, painter: QPainter, floor_rect: QRectF) -> None:
        w = self._rmap.width
        h = self._rmap.height
        scale = self._transform.scale

        # 0.1m ultra-fine grid when zoomed in >= 50 px/m
        if scale >= 50.0:
            painter.setPen(QPen(QColor(0, 0, 0, 14), 1.0))
            steps_x = int(round(w / 0.1))
            steps_y = int(round(h / 0.1))
            for i in range(1, steps_x):
                if i % 5 == 0:
                    continue
                x_val = i * 0.1
                p0 = self._transform.world_to_screen(x_val, 0.0)
                p1 = self._transform.world_to_screen(x_val, h)
                painter.drawLine(p0, p1)
            for j in range(1, steps_y):
                if j % 5 == 0:
                    continue
                y_val = j * 0.1
                p0 = self._transform.world_to_screen(0.0, y_val)
                p1 = self._transform.world_to_screen(w, y_val)
                painter.drawLine(p0, p1)

        # 0.5m minor grid
        painter.setPen(QPen(QColor("#E0E4E8"), 1.0))
        half_steps_x = int(math.floor(w / 0.5))
        half_steps_y = int(math.floor(h / 0.5))
        for i in range(1, half_steps_x + 1):
            if i % 2 == 0:
                continue
            x_val = i * 0.5
            painter.drawLine(
                self._transform.world_to_screen(x_val, 0.0),
                self._transform.world_to_screen(x_val, h),
            )
        for j in range(1, half_steps_y + 1):
            if j % 2 == 0:
                continue
            y_val = j * 0.5
            painter.drawLine(
                self._transform.world_to_screen(0.0, y_val),
                self._transform.world_to_screen(w, y_val),
            )

        # 1.0m major grid + tick labels
        painter.setPen(QPen(QColor("#C5CCD4"), 1.0))
        max_mx = int(math.floor(w))
        max_my = int(math.floor(h))
        for mx in range(1, max_mx + 1):
            painter.drawLine(
                self._transform.world_to_screen(float(mx), 0.0),
                self._transform.world_to_screen(float(mx), h),
            )
        for my in range(1, max_my + 1):
            painter.drawLine(
                self._transform.world_to_screen(0.0, float(my)),
                self._transform.world_to_screen(w, float(my)),
            )

        # Map border
        painter.setPen(QPen(QColor("#455A64"), 1.5))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(floor_rect)

        # Axis tick labels
        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor("#546E7A"))
        for mx in range(0, max_mx + 1):
            pt = self._transform.world_to_screen(float(mx), 0.0)
            lbl_rect = QRectF(pt.x() - 14.0, pt.y() + 4.0, 28.0, 16.0)
            painter.drawText(lbl_rect, Qt.AlignHCenter | Qt.AlignTop, str(mx))
        for my in range(0, max_my + 1):
            pt = self._transform.world_to_screen(0.0, float(my))
            lbl_rect = QRectF(pt.x() - 32.0, pt.y() - 8.0, 26.0, 16.0)
            painter.drawText(lbl_rect, Qt.AlignRight | Qt.AlignVCenter, str(my))

        # Origin (0, 0) Robotics axes arrows (+X red, +Y green)
        origin = self._transform.world_to_screen(0.0, 0.0)
        x_tip = self._transform.world_to_screen(0.8, 0.0)
        y_tip = self._transform.world_to_screen(0.0, 0.8)

        painter.setPen(QPen(QColor("#E53935"), 2.2))
        painter.drawLine(origin, x_tip)
        painter.drawLine(x_tip, QPointF(x_tip.x() - 6.0, x_tip.y() - 4.0))
        painter.drawLine(x_tip, QPointF(x_tip.x() - 6.0, x_tip.y() + 4.0))

        painter.setPen(QPen(QColor("#43A047"), 2.2))
        painter.drawLine(origin, y_tip)
        painter.drawLine(y_tip, QPointF(y_tip.x() - 4.0, y_tip.y() + 6.0))
        painter.drawLine(y_tip, QPointF(y_tip.x() + 4.0, y_tip.y() + 6.0))

    def _build_target_severities(self) -> dict[str, Literal["ERROR", "WARNING"]]:
        if self._audit_report is None:
            return {}
        severities: dict[str, Literal["ERROR", "WARNING"]] = {}
        for issue in self._audit_report.issues:
            if not issue.target:
                continue
            prev = severities.get(issue.target)
            if prev == "ERROR":
                continue
            if issue.severity == "ERROR" or prev is None:
                severities[issue.target] = issue.severity
        return severities

    def _draw_reachability_overlay(self, painter: QPainter, floor_rect: QRectF) -> None:
        assert self._audit_report is not None
        mask = self._audit_report.reachable_mask
        if mask.ndim != 2 or mask.size == 0:
            return
        rows, cols = mask.shape
        # Flip vertically so row 0 (world y=0..res) maps to the bottom of the Qt image
        flipped = np.flipud(mask)
        argb = np.zeros((rows, cols), dtype=np.uint32)
        argb[flipped] = np.uint32((48 << 24) | (38 << 16) | (166 << 8) | 154)
        argb_contig = np.ascontiguousarray(argb)
        img = QImage(
            argb_contig.data,
            cols,
            rows,
            cols * 4,
            QImage.Format_ARGB32,
        ).copy()
        painter.drawImage(floor_rect, img)

    def _draw_inflation_layer(self, painter: QPainter) -> None:
        pad = INFLATION_RADIUS
        scale = self._transform.scale
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(255, 152, 0, 70)))

        for wall in self._rmap.walls:
            rect = self._transform.world_rect_to_screen(
                wall.x - pad, wall.y - pad, wall.w + 2.0 * pad, wall.h + 2.0 * pad
            )
            painter.drawRoundedRect(rect, pad * scale * 0.4, pad * scale * 0.4)

        for table in self._rmap.tables:
            rect = self._transform.world_center_rect_to_screen(
                table.x, table.y, table.w + 2.0 * pad, table.h + 2.0 * pad
            )
            painter.drawRoundedRect(rect, pad * scale * 0.4, pad * scale * 0.4)
            for chair in table.chairs:
                cpt = self._transform.world_to_screen(chair.x, chair.y)
                r_px = (chair.r + pad) * scale
                painter.drawEllipse(cpt, r_px, r_px)

    def _draw_parking_zone(self, painter: QPainter) -> None:
        pz = self._rmap.kitchen.parking_zone
        if pz is None:
            return

        is_sel = self._selected == SelectionRef("parking_zone", 0)
        rect = self._transform.world_rect_to_screen(pz.x, pz.y, pz.w, pz.h)

        painter.setBrush(QBrush(QColor(33, 150, 243, 40)))
        border_color = QColor("#1565C0") if is_sel else QColor("#1E88E5")
        border_pen = QPen(border_color, 2.5 if is_sel else 1.5, Qt.DashLine)
        painter.setPen(border_pen)
        painter.drawRect(rect)

        slots = compute_parking_slots(
            pz, PARKING_SLOT_SPACING, self._rmap.kitchen.pickup_waypoints
        )
        blocked_slots = (
            self._audit_report.blocked_parking_slots
            if self._audit_report is not None
            else None
        )
        self._draw_parking_slots(painter, slots, blocked_slots=blocked_slots)

        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        painter.setPen(QColor("#0D47A1"))
        label_rect = QRectF(rect.left() + 4.0, rect.top() + 2.0, max(rect.width() - 8.0, 140.0), 18.0)
        painter.drawText(
            label_rect,
            Qt.AlignLeft | Qt.AlignTop,
            f"PARKING ZONE (N_max = {len(slots)})",
        )

    def _draw_parking_slots(
        self,
        painter: QPainter,
        slots: list[Point2D],
        blocked_slots: list[Point2D] | None = None,
    ) -> None:
        r_px = ROBOT_RADIUS * self._transform.scale
        slot_pen = QPen(QColor("#1976D2"), 1.2, Qt.DashLine)
        blocked_pen = QPen(QColor("#D32F2F"), 1.4, Qt.DashLine)
        cross_pen = QPen(QColor("#D32F2F"), 1.6)
        cross_d = r_px * 0.55
        painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
        for idx, pt in enumerate(slots, start=1):
            center = self._transform.world_to_screen(pt.x, pt.y)
            is_blocked = blocked_slots is not None and any(
                math.isclose(pt.x, b.x, abs_tol=1e-6)
                and math.isclose(pt.y, b.y, abs_tol=1e-6)
                for b in blocked_slots
            )
            if is_blocked:
                painter.setPen(blocked_pen)
                painter.setBrush(QBrush(QColor(211, 47, 47, 36)))
                painter.drawEllipse(center, r_px, r_px)
                painter.setPen(cross_pen)
                painter.drawLine(
                    QPointF(center.x() - cross_d, center.y() - cross_d),
                    QPointF(center.x() + cross_d, center.y() + cross_d),
                )
                painter.drawLine(
                    QPointF(center.x() - cross_d, center.y() + cross_d),
                    QPointF(center.x() + cross_d, center.y() - cross_d),
                )
            else:
                painter.setPen(slot_pen)
                painter.setBrush(QBrush(QColor(33, 150, 243, 28)))
                painter.drawEllipse(center, r_px, r_px)
                painter.setPen(QColor("#0D47A1"))
                painter.drawText(
                    QRectF(center.x() - r_px, center.y() - r_px, 2.0 * r_px, 2.0 * r_px),
                    Qt.AlignCenter,
                    str(idx),
                )

    def _draw_entrances(
        self,
        painter: QPainter,
        severities: dict[str, Literal["ERROR", "WARNING"]],
    ) -> None:
        for idx, ent in enumerate(self._rmap.entrances):
            is_sel = self._selected == SelectionRef("entrance", idx)
            rect = self._transform.world_rect_to_screen(ent.x, ent.y, ent.w, ent.h)
            sev = severities.get(f"entrance:{ent.id}")

            painter.setBrush(QBrush(QColor(0, 150, 136, 48)))
            if is_sel:
                painter.setPen(QPen(QColor("#004D40"), 2.5, Qt.DashLine))
            elif sev == "ERROR":
                painter.setPen(QPen(QColor("#D32F2F"), 2.4))
            elif sev == "WARNING":
                painter.setPen(QPen(QColor("#EF6C00"), 2.0, Qt.DashLine))
            else:
                painter.setPen(QPen(QColor("#00796B"), 1.8))
            painter.drawRect(rect)

            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.setPen(QColor("#004D40") if sev != "ERROR" else QColor("#B71C1C"))
            painter.drawText(rect, Qt.AlignCenter, f"{ent.id} (IN/OUT)")

            if sev == "ERROR":
                self._draw_error_badge(painter, QPointF(rect.right(), rect.top()))

    def _draw_walls(
        self,
        painter: QPainter,
        severities: dict[str, Literal["ERROR", "WARNING"]],
    ) -> None:
        for idx, wall in enumerate(self._rmap.walls):
            is_sel = self._selected == SelectionRef("wall", idx)
            rect = self._transform.world_rect_to_screen(wall.x, wall.y, wall.w, wall.h)
            painter.setBrush(QBrush(QColor("#455A64")))
            sev = severities.get(f"wall[{idx}]")
            if is_sel:
                painter.setPen(QPen(QColor("#FF9800"), 2.5))
            elif sev == "ERROR":
                painter.setPen(QPen(QColor("#D32F2F"), 2.4))
            elif sev == "WARNING":
                painter.setPen(QPen(QColor("#FFA000"), 2.0, Qt.DashLine))
            else:
                painter.setPen(QPen(QColor("#263238"), 1.2))
            painter.drawRect(rect)

    def _draw_tables(
        self,
        painter: QPainter,
        severities: dict[str, Literal["ERROR", "WARNING"]],
    ) -> None:
        scale = self._transform.scale
        for idx, table in enumerate(self._rmap.tables):
            t_sel = self._selected == SelectionRef("table", idx)
            sw_sel = self._selected == SelectionRef("service_waypoint", idx)
            t_sev = severities.get(f"table:{table.id}")
            sw_sev = severities.get(f"table:{table.id}.service_waypoint")
            self._draw_single_table(painter, table, scale, t_sel, sw_sel, t_sev, sw_sev)

    def _draw_single_table(
        self,
        painter: QPainter,
        table: Table,
        scale: float,
        table_selected: bool,
        sw_selected: bool,
        table_severity: Literal["ERROR", "WARNING"] | None = None,
        sw_severity: Literal["ERROR", "WARNING"] | None = None,
    ) -> None:
        t_center = self._transform.world_to_screen(table.x, table.y)

        # Max 1.2m service radius circle when table or its service_waypoint is selected
        if table_selected or sw_selected:
            rad_px = MAX_SERVICE_DISTANCE * scale
            painter.setPen(QPen(QColor(46, 125, 50, 170), 1.5, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(t_center, rad_px, rad_px)

        # Chairs
        for chair in table.chairs:
            c_pt = self._transform.world_to_screen(chair.x, chair.y)
            c_r_px = chair.r * scale
            painter.setBrush(QBrush(QColor("#8D6E63")))
            painter.setPen(QPen(QColor("#4E342E"), 1.2))
            painter.drawEllipse(c_pt, c_r_px, c_r_px)

        # Table body
        t_rect = self._transform.world_center_rect_to_screen(
            table.x, table.y, table.w, table.h
        )
        painter.setBrush(QBrush(QColor("#D7A86E")))
        if table_selected:
            painter.setPen(QPen(QColor("#1E88E5"), 2.5))
        elif table_severity == "ERROR":
            painter.setPen(QPen(QColor("#D32F2F"), 2.4))
        elif table_severity == "WARNING":
            painter.setPen(QPen(QColor("#FFA000"), 2.2, Qt.DashLine))
        else:
            painter.setPen(QPen(QColor("#795548"), 1.5))
        painter.drawRoundedRect(t_rect, 4.0, 4.0)

        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        painter.setPen(QColor("#3E2723"))
        painter.drawText(t_rect, Qt.AlignCenter, f"T{table.id}")

        if table_severity == "ERROR":
            self._draw_error_badge(painter, QPointF(t_rect.right(), t_rect.top()))

        # Dashed line from table center to service_waypoint
        sw = table.service_waypoint
        sw_pt = self._transform.world_to_screen(sw.x, sw.y)
        painter.setPen(QPen(QColor("#607D8B"), 1.2, Qt.DashLine))
        painter.drawLine(t_center, sw_pt)

        # Service waypoint validity check
        dist = math.hypot(sw.x - table.x, sw.y - table.y)
        in_bounds = 0.0 <= sw.x <= self._rmap.width and 0.0 <= sw.y <= self._rmap.height
        invalid = (
            not in_bounds
            or dist > MAX_SERVICE_DISTANCE + 1e-9
            or _is_point_in_inflated_obstacle(sw.x, sw.y, self._rmap)
        )
        fill = QColor("#E53935") if (invalid or sw_severity == "ERROR") else QColor("#43A047")
        outline = (
            QColor("#1E88E5")
            if sw_selected
            else QColor("#B71C1C" if (invalid or sw_severity == "ERROR") else "#1B5E20")
        )
        self._draw_diamond(painter, sw_pt, 7.0 if sw_selected else 6.0, fill, outline, 2.2 if sw_selected else 1.4)

        if sw_severity == "ERROR":
            painter.setPen(QPen(QColor("#D32F2F"), 2.0))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(sw_pt, 10.0, 10.0)
            self._draw_error_badge(painter, QPointF(sw_pt.x() + 8.0, sw_pt.y() - 8.0), radius=5.5)
        elif sw_severity == "WARNING":
            painter.setPen(QPen(QColor("#FFA000"), 1.8, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(sw_pt, 10.0, 10.0)

    def _draw_pickup_waypoints(
        self,
        painter: QPainter,
        severities: dict[str, Literal["ERROR", "WARNING"]],
    ) -> None:
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        for idx, wp in enumerate(self._rmap.kitchen.pickup_waypoints):
            is_sel = self._selected == SelectionRef("pickup_waypoint", idx)
            pt = self._transform.world_to_screen(wp.x, wp.y)
            in_inflation = _is_point_in_inflated_obstacle(wp.x, wp.y, self._rmap)
            sev = severities.get(f"pickup:{wp.id}")

            fill = QColor("#FB8C00")
            if is_sel:
                outline = QColor("#1E88E5")
            elif in_inflation or sev == "ERROR":
                outline = QColor("#D32F2F")
            else:
                outline = QColor("#E65100")

            self._draw_diamond(
                painter,
                pt,
                8.0 if is_sel else 7.0,
                fill,
                outline,
                2.5 if (is_sel or in_inflation or sev == "ERROR") else 1.5,
            )

            if sev == "ERROR":
                painter.setPen(QPen(QColor("#D32F2F"), 2.0))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(pt, 11.0, 11.0)
                self._draw_error_badge(painter, QPointF(pt.x() + 9.0, pt.y() - 9.0), radius=5.5)
            elif sev == "WARNING":
                painter.setPen(QPen(QColor("#FFA000"), 1.8, Qt.DashLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(pt, 11.0, 11.0)

            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.setPen(QColor("#BF360C") if not (in_inflation or sev == "ERROR") else QColor("#B71C1C"))
            painter.drawText(
                QRectF(pt.x() + 9.0, pt.y() - 9.0, 48.0, 18.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                wp.id,
            )

    def _draw_too_close_connectors(self, painter: QPainter) -> None:
        if self._audit_report is None:
            return
        line_pen = QPen(QColor("#F57C00"), 1.8, Qt.DashLine)
        label_font = QFont("Segoe UI", 7, QFont.Bold)
        for issue in self._audit_report.issues:
            if issue.location is None or issue.secondary_location is None:
                continue
            loc1, loc2 = issue.location, issue.secondary_location
            p1 = self._transform.world_to_screen(loc1.x, loc1.y)
            p2 = self._transform.world_to_screen(loc2.x, loc2.y)
            painter.setPen(line_pen)
            painter.drawLine(p1, p2)

            dist = math.hypot(loc2.x - loc1.x, loc2.y - loc1.y)
            mid = QPointF((p1.x() + p2.x()) * 0.5, (p1.y() + p2.y()) * 0.5)
            lbl_rect = QRectF(mid.x() - 20.0, mid.y() - 9.0, 40.0, 18.0)
            painter.setBrush(QBrush(QColor(255, 243, 224, 235)))
            painter.setPen(QPen(QColor("#F57C00"), 1.0))
            painter.drawRoundedRect(lbl_rect, 3.0, 3.0)
            painter.setFont(label_font)
            painter.setPen(QColor("#E65100"))
            painter.drawText(lbl_rect, Qt.AlignCenter, f"{dist:.2f}m")

    @staticmethod
    def _draw_error_badge(
        painter: QPainter,
        center: QPointF,
        radius: float = 6.5,
    ) -> None:
        painter.setBrush(QBrush(QColor("#D32F2F")))
        painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
        painter.drawEllipse(center, radius, radius)
        painter.setFont(QFont("Segoe UI", max(6, int(round(radius * 1.15))), QFont.Bold))
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(
            QRectF(center.x() - radius, center.y() - radius, 2.0 * radius, 2.0 * radius),
            Qt.AlignCenter,
            "!",
        )

    @staticmethod
    def _draw_diamond(
        painter: QPainter,
        center: QPointF,
        radius: float,
        fill: QColor,
        outline: QColor,
        pen_width: float = 1.5,
    ) -> None:
        poly = QPolygonF(
            [
                QPointF(center.x(), center.y() - radius),
                QPointF(center.x() + radius, center.y()),
                QPointF(center.x(), center.y() + radius),
                QPointF(center.x() - radius, center.y()),
            ]
        )
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(outline, pen_width))
        painter.drawPolygon(poly)

    def _draw_rubber_band(self, painter: QPainter) -> None:
        if not self._dragging or self._tool not in (
            EditorTool.WALL,
            EditorTool.PARKING_ZONE,
            EditorTool.ENTRANCE,
        ):
            return
        rx, ry, rw, rh = self._rubber_band_world_rect()
        rect = self._transform.world_rect_to_screen(rx, ry, rw, rh)

        if self._tool == EditorTool.WALL:
            painter.setBrush(QBrush(QColor(69, 90, 100, 110)))
            painter.setPen(QPen(QColor("#263238"), 1.5, Qt.DashLine))
            painter.drawRect(rect)
            badge = f"{rw:.1f} x {rh:.1f} m"
        elif self._tool == EditorTool.ENTRANCE:
            painter.setBrush(QBrush(QColor(0, 150, 136, 55)))
            painter.setPen(QPen(QColor("#00796B"), 1.8, Qt.DashLine))
            painter.drawRect(rect)
            badge = f"{rw:.1f}m × {rh:.1f}m"
        else:
            painter.setBrush(QBrush(QColor(33, 150, 243, 55)))
            painter.setPen(QPen(QColor("#1565C0"), 1.8, Qt.DashLine))
            painter.drawRect(rect)
            n_max = 0
            if rw >= MIN_PARKING_SIZE and rh >= MIN_PARKING_SIZE:
                slots = compute_parking_slots(
                    ParkingZone(rx, ry, rw, rh),
                    PARKING_SLOT_SPACING,
                    self._rmap.kitchen.pickup_waypoints,
                )
                n_max = len(slots)
                self._draw_parking_slots(painter, slots)
            badge = f"{rw:.1f} x {rh:.1f} m | N_max = {n_max}"

        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        badge_rect = QRectF(rect.left(), max(4.0, rect.top() - 22.0), 170.0, 18.0)
        painter.setBrush(QBrush(QColor(38, 50, 56, 210)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(badge_rect, 3.0, 3.0)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(badge_rect, Qt.AlignCenter, badge)

    def _draw_table_ghost(self, painter: QPainter) -> None:
        if self._tool != EditorTool.TABLE or self._hover_world is None:
            return
        wx, wy = self._hover_world
        cx, cy = self._clamp_table_center(wx, wy, self._table_w, self._table_h)
        ghost = build_table_preset(
            table_id=self._rmap.next_table_id(),
            cx=cx,
            cy=cy,
            w=self._table_w,
            h=self._table_h,
            chair_layout=self._chair_layout,
            wp_side=self._wp_side,
        )
        painter.save()
        painter.setOpacity(0.45)
        self._draw_single_table(painter, ghost, self._transform.scale, False, False)
        painter.restore()
