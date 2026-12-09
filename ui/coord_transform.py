"""Coordinate transformation utilities between Robotics World Frame and PyQt5 Screen Frame."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import QPointF, QRectF


@dataclass
class CoordinateTransform:
    """Bidirectional coordinate transform between world meters and PyQt5 screen pixels.

    World Frame (Robotics):
        Origin ``(0, 0)`` at bottom-left, ``+X`` right, ``+Y`` up, units in meters.
    Screen Frame (PyQt5):
        Origin ``(0, 0)`` at top-left, ``+X`` right, ``+Y`` down, units in pixels.
    """

    map_width: float = 20.0
    map_height: float = 14.0
    scale: float = 50.0
    margin_x: float = 40.0
    margin_y: float = 40.0

    def __post_init__(self) -> None:
        if self.map_width <= 0.0 or self.map_height <= 0.0:
            raise ValueError("map_width and map_height must be positive")
        if self.scale <= 0.0:
            raise ValueError("scale must be positive")
        if self.margin_x < 0.0 or self.margin_y < 0.0:
            raise ValueError("margin_x and margin_y must be non-negative")

    def world_to_screen(self, x: float, y: float) -> QPointF:
        """Convert world coordinates ``(x, y)`` in meters to screen ``QPointF`` in pixels."""
        x_px = self.margin_x + x * self.scale
        y_px = self.margin_y + (self.map_height - y) * self.scale
        return QPointF(x_px, y_px)

    def screen_to_world(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Convert screen pixel coordinates ``(x_px, y_px)`` to world ``(x, y)`` in meters."""
        x = (x_px - self.margin_x) / self.scale
        y = self.map_height - (y_px - self.margin_y) / self.scale
        return (x, y)

    def world_rect_to_screen(self, x: float, y: float, w: float, h: float) -> QRectF:
        """Convert a world-frame rectangle ``(x, y, w, h)`` to a screen-frame ``QRectF``.

        ``(x, y)`` is the bottom-left corner in the Robotics World Frame, with width ``w``
        along ``+X`` and height ``h`` along ``+Y``.
        """
        top_left = self.world_to_screen(x, y + h)
        return QRectF(top_left.x(), top_left.y(), w * self.scale, h * self.scale)

    def world_center_rect_to_screen(
        self, cx: float, cy: float, w: float, h: float
    ) -> QRectF:
        """Convert a center-anchored world-frame rectangle ``(cx, cy, w, h)`` to ``QRectF``."""
        return self.world_rect_to_screen(cx - w / 2.0, cy - h / 2.0, w, h)

    @staticmethod
    def snap(value: float, step: float = 0.1) -> float:
        """Snap a scalar value to the nearest ``step`` increment without float artifacts."""
        if step <= 0.0:
            raise ValueError("step must be positive")
        snapped = round(round(value / step) * step, 4)
        return 0.0 if snapped == 0.0 else snapped

    @staticmethod
    def snap_point(
        x: float,
        y: float,
        step: float = 0.1,
        clamp_width: float | None = None,
        clamp_height: float | None = None,
    ) -> tuple[float, float]:
        """Snap ``(x, y)`` to ``step`` and optionally clamp to ``[0, clamp_width/height]``."""
        sx = CoordinateTransform.snap(x, step)
        sy = CoordinateTransform.snap(y, step)
        if clamp_width is not None:
            sx = min(max(sx, 0.0), clamp_width)
        if clamp_height is not None:
            sy = min(max(sy, 0.0), clamp_height)
        return (sx, sy)

    def canvas_size(self) -> tuple[int, int]:
        """Return total canvas ``(width_px, height_px)`` including margins on all 4 sides."""
        width_px = round(self.map_width * self.scale + 2.0 * self.margin_x)
        height_px = round(self.map_height * self.scale + 2.0 * self.margin_y)
        return (width_px, height_px)
