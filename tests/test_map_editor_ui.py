"""Headless PyQt5 UI test suite for MapEditorWindow."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QApplication

from core.map_io import validate_map
from core.models import Wall
from map_editor import MapEditorWindow
from ui.map_editor_canvas import EditorTool, SelectionRef


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    """Provide a single shared QApplication instance for offscreen UI tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _mouse_event(
    event_type: QEvent.Type,
    pos,
    button: Qt.MouseButton,
    buttons: Qt.MouseButtons,
) -> QMouseEvent:
    return QMouseEvent(event_type, pos, button, buttons, Qt.NoModifier)


def _click_world(window: MapEditorWindow, wx: float, wy: float) -> None:
    pt = window.canvas._transform.world_to_screen(wx, wy)
    window.canvas.mousePressEvent(
        _mouse_event(QEvent.MouseButtonPress, pt, Qt.LeftButton, Qt.LeftButton)
    )
    window.canvas.mouseReleaseEvent(
        _mouse_event(QEvent.MouseButtonRelease, pt, Qt.LeftButton, Qt.NoButton)
    )


def _drag_world(
    window: MapEditorWindow,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> None:
    p0 = window.canvas._transform.world_to_screen(x0, y0)
    p1 = window.canvas._transform.world_to_screen(x1, y1)
    window.canvas.mousePressEvent(
        _mouse_event(QEvent.MouseButtonPress, p0, Qt.LeftButton, Qt.LeftButton)
    )
    window.canvas.mouseMoveEvent(
        _mouse_event(QEvent.MouseMove, p1, Qt.NoButton, Qt.LeftButton)
    )
    window.canvas.mouseReleaseEvent(
        _mouse_event(QEvent.MouseButtonRelease, p1, Qt.LeftButton, Qt.NoButton)
    )


def test_load_default_map_summary_and_validation(qapp: QApplication) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        assert len(window.rmap.tables) == 8
        assert len(window.rmap.kitchen.pickup_waypoints) == 2
        assert "N_max = 12 robots" in window.lbl_parking_capacity.text()
        assert validate_map(window.rmap) == []
        assert window.validation_list.count() == 1
        assert "OK" in window.validation_list.item(0).text()
    finally:
        window.close()


def test_canvas_tools_add_wall_table_parking_and_pickup(qapp: QApplication) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        initial_walls = len(window.rmap.walls)

        # 1. Add a Wall
        window._select_tool(EditorTool.WALL)
        _drag_world(window, 10.0, 1.0, 12.0, 1.5)
        assert len(window.rmap.walls) == initial_walls + 1
        assert window.canvas.selected == SelectionRef("wall", initial_walls)

        # 2. Add a Table (id == 9, chairs, service_waypoint)
        window._select_tool(EditorTool.TABLE)
        _click_world(window, 14.0, 2.5)
        assert len(window.rmap.tables) == 9
        new_table = window.rmap.tables[-1]
        assert new_table.id == 9
        assert len(new_table.chairs) == 2
        assert new_table.service_waypoint.x < new_table.x

        # 3. Draw a new ParkingZone (2.6m x 2.6m -> 2x2 = 4 slots at 0.90m spacing)
        window._select_tool(EditorTool.PARKING_ZONE)
        _drag_world(window, 0.5, 1.0, 3.1, 3.6)
        assert window.rmap.kitchen.parking_zone is not None
        assert "N_max = 4 robots" in window.lbl_parking_capacity.text()

        # 4. Add a PickupWaypoint (P3)
        window._select_tool(EditorTool.PICKUP_WAYPOINT)
        _click_world(window, 4.0, 2.0)
        assert len(window.rmap.kitchen.pickup_waypoints) == 3
        assert window.rmap.kitchen.pickup_waypoints[-1].id == "P3"
    finally:
        window.close()


def test_undo_and_redo_restore_and_reapply_state(qapp: QApplication) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        initial_walls = len(window.rmap.walls)

        window._select_tool(EditorTool.WALL)
        _drag_world(window, 9.0, 1.0, 11.0, 1.4)
        assert len(window.rmap.walls) == initial_walls + 1

        window._select_tool(EditorTool.TABLE)
        _click_world(window, 15.0, 2.5)
        assert len(window.rmap.tables) == 9

        # Undo table addition
        assert window.undo() is True
        assert len(window.rmap.tables) == 8
        assert len(window.rmap.walls) == initial_walls + 1

        # Undo wall addition
        assert window.undo() is True
        assert len(window.rmap.walls) == initial_walls

        # Redo wall and table
        assert window.redo() is True
        assert len(window.rmap.walls) == initial_walls + 1
        assert window.redo() is True
        assert len(window.rmap.tables) == 9
    finally:
        window.close()


def test_inspector_edit_updates_table_and_parking_capacity(qapp: QApplication) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        # Select Table 1 and edit its x coordinate via inspector
        window.canvas.select(SelectionRef("table", 0))
        assert window.inspector_stack.currentIndex() == 2
        window.spin_table_x.setValue(8.5)
        assert window.rmap.tables[0].x == pytest.approx(8.5)

        # Select ParkingZone and resize it to 1.3m x 1.3m (1x1 = 1 slot at 0.90m spacing)
        window.canvas.select(SelectionRef("parking_zone", 0))
        assert window.inspector_stack.currentIndex() == 3
        window.spin_pz_w.setValue(1.3)
        window.spin_pz_h.setValue(1.3)
        assert "N_max = 1 robots" in window.lbl_parking_capacity.text()

        # Verify validation updates cleanly
        assert window.validation_list.count() >= 1
    finally:
        window.close()


def test_export_and_load_roundtrip(qapp: QApplication, tmp_path: Path) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        window._select_tool(EditorTool.TABLE)
        _click_world(window, 14.0, 2.5)
        window._select_tool(EditorTool.PICKUP_WAYPOINT)
        _click_world(window, 4.8, 11.5)

        out_file = tmp_path / "out.json"
        window.export_to_path(out_file)
        assert out_file.exists()

        reloaded = MapEditorWindow()
        try:
            reloaded.load_from_path(out_file)
            assert len(reloaded.rmap.tables) == 9
            assert reloaded.rmap.tables[-1].id == 9
            assert len(reloaded.rmap.kitchen.pickup_waypoints) == 3
            assert reloaded.rmap.kitchen.pickup_waypoints[-1].id == "P3"
        finally:
            reloaded.close()
    finally:
        window.close()


def test_readiness_checklist_and_badge_on_default_map(qapp: QApplication) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        assert "READY FOR SIMULATION" in window.lbl_readiness_badge.text()
        assert window.chk_reachability.isChecked() is False
        assert window._last_audit is not None
        status_by_key = {c.key: c.status for c in window._last_audit.checklist}
        assert set(status_by_key) == {
            "perimeter",
            "parking",
            "pickup",
            "tables",
            "entrance",
            "reachability",
        }
        assert all(status == "PASS" for status in status_by_key.values())
    finally:
        window.close()


def test_blocking_kitchen_door_updates_checklist_and_click_to_focus(qapp: QApplication) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        window.rmap.walls.append(Wall(5.3, 10.1, 0.4, 2.8))
        window._refresh_all()

        assert "NOT READY" in window.lbl_readiness_badge.text()
        assert window._last_audit is not None
        status_by_key = {c.key: c.status for c in window._last_audit.checklist}
        assert status_by_key["reachability"] == "FAIL"

        error_items = [
            window.validation_list.item(i)
            for i in range(window.validation_list.count())
            if "[ERROR]" in window.validation_list.item(i).text()
        ]
        assert len(error_items) > 0

        unreachable_item = next(
            (
                item
                for item in error_items
                if (issue := item.data(Qt.UserRole)) is not None
                and issue.code == "UNREACHABLE_TABLE"
            ),
            None,
        )
        assert unreachable_item is not None
        window.validation_list.itemClicked.emit(unreachable_item)
        assert window.canvas.selected is not None
        assert window.canvas.selected.kind == "service_waypoint"
    finally:
        window.close()


def test_reachability_overlay_render_and_filter(qapp: QApplication) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        window.chk_reachability.setChecked(True)
        err_idx = window.combo_issue_filter.findData("errors")
        assert err_idx >= 0
        window.combo_issue_filter.setCurrentIndex(err_idx)
        pixmap = window.canvas.grab()
        assert not pixmap.isNull()
    finally:
        window.close()


def test_entrance_tool_inspector_and_roundtrip(qapp: QApplication, tmp_path: Path) -> None:
    window = MapEditorWindow(Path("config/maps/default_map.json"))
    try:
        assert len(window.rmap.entrances) == 1
        assert "Entrances: 1" in window.lbl_counts.text()

        # 1. Draw a new Entrance (E2) using EditorTool.ENTRANCE
        window._select_tool(EditorTool.ENTRANCE)
        _drag_world(window, 18.0, 0.0, 19.2, 0.4)
        assert len(window.rmap.entrances) == 2
        assert window.rmap.entrances[1].id == "E2"
        assert window.canvas.selected == SelectionRef("entrance", 1)
        assert window.inspector_stack.currentIndex() == 5
        assert window.edit_entrance_id.text() == "E2"
        assert "Entrances: 2" in window.lbl_counts.text()

        # 2. Edit spin_ent_w in Inspector and test undo/redo
        original_w = window.rmap.entrances[1].w
        window.spin_ent_w.setValue(1.8)
        assert window.rmap.entrances[1].w == pytest.approx(1.8)

        assert window.undo() is True
        assert window.rmap.entrances[1].w == pytest.approx(original_w)
        assert window.redo() is True
        assert window.rmap.entrances[1].w == pytest.approx(1.8)

        # 3. Export to temporary JSON and reload, verifying entrances round-trip
        out_file = tmp_path / "entrance_roundtrip.json"
        window.export_to_path(out_file)
        assert out_file.exists()

        reloaded = MapEditorWindow()
        try:
            reloaded.load_from_path(out_file)
            assert len(reloaded.rmap.entrances) == 2
            assert reloaded.rmap.entrances[1].id == "E2"
            assert reloaded.rmap.entrances[1].w == pytest.approx(1.8)

            # 4. Test select_by_target("entrance:E1") selects SelectionRef("entrance", 0)
            ref = reloaded.canvas.select_by_target("entrance:E1")
            assert ref == SelectionRef("entrance", 0)
            assert reloaded.canvas.selected == SelectionRef("entrance", 0)
            assert reloaded.inspector_stack.currentIndex() == 5
            assert reloaded.edit_entrance_id.text() == "E1"
        finally:
            reloaded.close()
    finally:
        window.close()
