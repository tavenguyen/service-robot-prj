"""Headless PyQt5 UI test suite for MainSimWindow."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QEvent, Qt, QTimer
from PyQt5.QtGui import QKeyEvent, QMouseEvent
from PyQt5.QtWidgets import QApplication, QDialog

from core.models import DishStatus, PlannerType, RobotState
from main_sim import MainSimWindow
from ui.order_dialog import OrderDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    """Provide a single shared QApplication instance for offscreen UI tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_window() -> MainSimWindow:
    return MainSimWindow(
        Path("config/maps/default_map.json"),
        Path("config/menu.json"),
        auto_start=False,
    )


def _click_world(window: MainSimWindow, wx: float, wy: float) -> None:
    pt = window.canvas.transform.world_to_screen(wx, wy)
    event = QMouseEvent(
        QEvent.MouseButtonPress,
        pt,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    window.canvas.mousePressEvent(event)


def _send_key(
    qapp: QApplication,
    window: MainSimWindow,
    event_type: QEvent.Type,
    key: int,
) -> None:
    ev = QKeyEvent(event_type, key, Qt.NoModifier)
    qapp.sendEvent(window, ev)


def test_startup_defaults_and_add_robot_capacity_lock(qapp: QApplication) -> None:
    window = _make_window()
    try:
        assert len(window.scheduler.robots) == 2
        r1 = window.scheduler.get_robot("R1")
        r2 = window.scheduler.get_robot("R2")
        assert r1 is not None and r1.planner_type == PlannerType.ASTAR
        assert r2 is not None and r2.planner_type == PlannerType.DIJKSTRA
        assert window.scheduler.n_max == 12

        panel = window.control_panel
        assert panel.chk_body_frame.isChecked() is True
        assert panel.chk_planned_path.isChecked() is True
        assert panel.chk_global_grid.isChecked() is False
        assert panel.chk_local_grid.isChecked() is False
        assert panel.chk_lidar.isChecked() is False
        assert panel.chk_dwa.isChecked() is False
        assert window.canvas.debug_layers.body_frame is True
        assert window.canvas.debug_layers.planned_path is True

        while len(window.scheduler.robots) < window.scheduler.n_max:
            assert panel.btn_add_robot.isEnabled() is True
            panel.btn_add_robot.click()

        assert len(window.scheduler.robots) == 12
        assert panel.btn_add_robot.isEnabled() is False
        assert panel.lbl_capacity.text() == "Robots: 12 / 12"
    finally:
        window.close()


def test_order_dialog_and_realtime_order_table(qapp: QApplication) -> None:
    window = _make_window()
    try:
        # Direct OrderDialog verification: 5 tabs, 26 items, spinbox selection
        dlg = OrderDialog(1, window.scheduler.menu_items, rng=window.scheduler.rng)
        assert dlg.tabs.count() == 5
        assert len(dlg._spinboxes) == 26
        assert dlg.btn_confirm.isEnabled() is False

        first_item = window.scheduler.menu_items[0]
        dlg._spinboxes[first_item.id].setValue(2)
        assert dlg.btn_confirm.isEnabled() is True
        dlg.btn_confirm.click()
        assert dlg.result() == QDialog.Accepted
        assert len(dlg.selected_items()) == 2

        # Direct Random Order verification
        dlg_rand = OrderDialog(2, window.scheduler.menu_items, rng=window.scheduler.rng)
        dlg_rand.btn_random.click()
        assert dlg_rand.result() == QDialog.Accepted
        assert 1 <= len(dlg_rand.selected_items()) <= 4

        # Full canvas click -> modal OrderDialog -> Random Order -> table_orders sync
        table1 = window.scheduler.rmap.tables[0]

        def _accept_modal_random() -> None:
            modal = QApplication.activeModalWidget()
            assert isinstance(modal, OrderDialog)
            modal.btn_random.click()

        QTimer.singleShot(0, _accept_modal_random)
        _click_world(window, table1.x, table1.y)

        orders_tbl = window.control_panel.table_orders
        assert orders_tbl.columnCount() == 4
        # Order is deferred until the spawned customer group finishes seating.
        assert table1.id in window.scheduler.pending_table_orders
        assert orders_tbl.rowCount() == 0
        for _ in range(700):
            window.step_once()
            if orders_tbl.rowCount() >= 1:
                break
        assert orders_tbl.rowCount() >= 1
        assert orders_tbl.item(0, 0).text() == f"Bàn {table1.id}"
        assert orders_tbl.item(0, 1).text() != ""
        assert orders_tbl.item(0, 2).text() != ""
        assert orders_tbl.item(0, 3).text() == "-"
    finally:
        window.close()


def test_midflight_planner_switch_updates_metrics(qapp: QApplication) -> None:
    window = _make_window()
    try:
        table1 = window.scheduler.rmap.tables[0]
        item = window.scheduler.menu_items[0]
        window.scheduler.place_order(table1.id, [item], spawn_customer_if_empty=False)

        r_moving = None
        for _ in range(250):
            window.step_once()
            for candidate in window.scheduler.robots:
                if candidate.state in (
                    RobotState.MOVING_TO_TABLE_ORDER,
                    RobotState.RETURNING_TO_PICKUP,
                    RobotState.DELIVERING_FOOD,
                ):
                    r_moving = candidate
                    break
            if r_moving is not None:
                break

        assert r_moving is not None
        r1 = r_moving
        panel = window.control_panel
        panel.combo_active_robot.setCurrentIndex(panel.combo_active_robot.findData(r1.id))

        dijkstra_idx = panel.combo_planner.findData(PlannerType.DIJKSTRA.value)
        panel.combo_planner.setCurrentIndex(dijkstra_idx)
        assert r1.planner_type == PlannerType.DIJKSTRA
        assert r1.last_visited_nodes > 0
        assert f"{r1.last_visited_nodes}" in panel.lbl_visited_nodes.text()
        assert f"{r1.last_plan_time_ms:.1f} ms" in panel.lbl_plan_time.text()

        astar_idx = panel.combo_planner.findData(PlannerType.ASTAR.value)
        panel.combo_planner.setCurrentIndex(astar_idx)
        assert r1.planner_type == PlannerType.ASTAR
        assert r1.last_visited_nodes > 0
        assert f"{r1.last_visited_nodes}" in panel.lbl_visited_nodes.text()
    finally:
        window.close()


def test_manual_mode_wasdqe_movement_and_restore(qapp: QApplication) -> None:
    window = _make_window()
    try:
        r1 = window.scheduler.get_robot("R1")
        assert r1 is not None
        prev_state = r1.state

        panel = window.control_panel
        panel.btn_toggle_manual.click()
        assert r1.is_manual is True
        assert r1.prev_state == prev_state
        assert "Manual:" in window.lbl_status_manual.text()

        start_x, start_y, start_theta = r1.x, r1.y, r1.theta

        # Rotate CCW with Q
        _send_key(qapp, window, QEvent.KeyPress, Qt.Key_Q)
        for _ in range(10):
            window.step_once()
        _send_key(qapp, window, QEvent.KeyRelease, Qt.Key_Q)
        assert not math.isclose(r1.theta, start_theta, abs_tol=1e-4)

        # Move forward/strafe with W/A/S/D/E and verify robot stays inside map bounds & wall-safe
        _send_key(qapp, window, QEvent.KeyPress, Qt.Key_W)
        for _ in range(12):
            window.step_once()
        _send_key(qapp, window, QEvent.KeyRelease, Qt.Key_W)
        assert math.hypot(r1.x - start_x, r1.y - start_y) > 0.01

        _send_key(qapp, window, QEvent.KeyPress, Qt.Key_D)
        _send_key(qapp, window, QEvent.KeyPress, Qt.Key_E)
        for _ in range(6):
            window.step_once()
        _send_key(qapp, window, QEvent.KeyRelease, Qt.Key_D)
        _send_key(qapp, window, QEvent.KeyRelease, Qt.Key_E)

        for wall in window.scheduler.rmap.walls:
            assert not wall.contains_point(r1.x, r1.y, pad=r1.radius - 0.02)

        # Exit Manual mode restores prev_state and clears pressed keys
        panel.btn_toggle_manual.click()
        assert r1.is_manual is False
        assert r1.state == prev_state
        assert window._pressed_keys == set()
        assert window.lbl_status_manual.text() == ""
    finally:
        window.close()


def test_served_dishes_counter_updates_and_resets(qapp: QApplication) -> None:
    window = _make_window()
    try:
        panel = window.control_panel
        assert panel.lbl_served_dishes.text() == "Đã phục vụ: 0 / 0 món"

        table1 = window.scheduler.rmap.tables[0]
        item = window.scheduler.menu_items[0]
        created = window.scheduler.place_order(
            table1.id, [item], spawn_customer_if_empty=False
        )
        order = created[0]
        window._sync_ui()
        assert panel.lbl_served_dishes.text() == "Đã phục vụ: 0 / 1 món"

        # Simulate completion of delivery via scheduler counter
        from core.models import DishStatus

        order.status = DishStatus.DELIVERED
        window.scheduler.delivered_count += 1
        window._sync_ui()
        assert panel.lbl_served_dishes.text() == "Đã phục vụ: 1 / 1 món"

        panel.btn_reset.click()
        assert window.scheduler.delivered_count == 0
        assert panel.lbl_served_dishes.text() == "Đã phục vụ: 0 / 0 món"
    finally:
        window.close()


def test_remove_robot_requeues_active_order(qapp: QApplication) -> None:
    window = _make_window()
    try:
        table1 = window.scheduler.rmap.tables[0]
        item = window.scheduler.menu_items[0]
        created = window.scheduler.place_order(
            table1.id, [item], spawn_customer_if_empty=False
        )
        order = created[0]

        for _ in range(300):
            window.step_once()
            if order.assigned_robot_id is not None:
                break

        assigned_id = order.assigned_robot_id
        assert assigned_id is not None

        panel = window.control_panel
        idx = panel.combo_active_robot.findData(assigned_id)
        panel.combo_active_robot.setCurrentIndex(idx)
        panel.btn_remove_robot.click()

        assert window.scheduler.get_robot(assigned_id) is None
        assert len(window.scheduler.robots) == 1
        assert order.assigned_robot_id is None
        assert order.status in (
            DishStatus.READY_FOR_DELIVERY,
            DishStatus.PENDING_PICKUP,
        )
        assert panel.table_orders.item(0, 3).text() == "-"
    finally:
        window.close()


def test_debug_layer_checkboxes_and_canvas_grab(qapp: QApplication) -> None:
    window = _make_window()
    try:
        panel = window.control_panel
        checkboxes = [
            panel.chk_global_grid,
            panel.chk_local_grid,
            panel.chk_planned_path,
            panel.chk_lidar,
            panel.chk_dwa,
            panel.chk_body_frame,
        ]
        for chk in checkboxes:
            chk.setChecked(True)

        layers = window.canvas.debug_layers
        assert layers.global_grid is True
        assert layers.local_grid is True
        assert layers.planned_path is True
        assert layers.lidar is True
        assert layers.dwa_trajectories is True
        assert layers.body_frame is True

        r1 = window.scheduler.get_robot("R1")
        assert r1 is not None
        r1.theta = math.pi / 4.0
        pixmap_on = window.canvas.grab()
        assert not pixmap_on.isNull()
        assert pixmap_on.width() > 0
        assert pixmap_on.height() > 0

        for chk in checkboxes:
            chk.setChecked(False)
        layers_off = window.canvas.debug_layers
        assert layers_off.global_grid is False
        assert layers_off.local_grid is False
        assert layers_off.planned_path is False
        assert layers_off.lidar is False
        assert layers_off.dwa_trajectories is False
        assert layers_off.body_frame is False

        pixmap_off = window.canvas.grab()
        assert not pixmap_off.isNull()
        assert pixmap_on.toImage() != pixmap_off.toImage()
    finally:
        window.close()


def test_pause_start_reset_and_scenario_controls(qapp: QApplication) -> None:
    window = _make_window()
    try:
        panel = window.control_panel
        panel.slider_roaming_people.setValue(4)
        assert len(window.scheduler.roaming_people) == 4

        panel.chk_auto_customer_flow.setChecked(True)
        panel.chk_auto_random_order.setChecked(True)
        assert window.scheduler.auto_customer_flow is True
        assert window.scheduler.auto_random_order is True

        table1 = window.scheduler.rmap.tables[0]
        item = window.scheduler.menu_items[0]
        created = window.scheduler.place_order(
            table1.id, [item], spawn_customer_if_empty=False
        )
        order = created[0]
        for _ in range(5):
            window.step_once()

        r1 = window.scheduler.get_robot("R1")
        r2 = window.scheduler.get_robot("R2")
        assert r1 is not None and r2 is not None

        # Pause freezes sim_time, cooking timer, and robot pose; canvas clicks still work
        panel.btn_pause.click()
        assert window.scheduler.is_paused is True
        t0 = window.scheduler.sim_time
        prep0 = order.remaining_prep_time
        pose0 = (r1.x, r1.y, r1.theta)

        for _ in range(5):
            window.step_once()
        assert window.scheduler.sim_time == t0
        assert order.remaining_prep_time == prep0
        assert (r1.x, r1.y, r1.theta) == pose0

        _click_world(window, r2.x, r2.y)
        assert window._active_robot_id == "R2"

        # Start resumes stepping
        panel.btn_start.click()
        assert window.scheduler.is_paused is False
        window.step_once()
        assert window.scheduler.sim_time > t0

        # Reset clears orders/people, returns robots to parking, resets roaming slider to 0
        panel.btn_reset.click()
        assert window.scheduler.orders == []
        assert window.scheduler.all_people() == []
        assert window.scheduler.sim_time == 0.0
        assert panel.slider_roaming_people.value() == 0
        for robot in window.scheduler.robots:
            assert robot.state == RobotState.IDLE_IN_PARKING
    finally:
        window.close()


def test_fleet_profile_cache_display_and_flexible_user_add_remove(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    from core.fleet_optimizer import (
        CandidateFleetMetrics,
        FleetProfile,
        compute_map_fingerprint,
        save_fleet_profile,
    )
    from core.map_io import load_map

    cache_file = tmp_path / "fleet_profiles.json"
    rmap = load_map("config/maps/default_map.json")

    # 1. Without cache, panel shows uncached status and disables apply button.
    window = MainSimWindow(
        Path("config/maps/default_map.json"),
        Path("config/menu.json"),
        auto_start=False,
        fleet_profiles_path=cache_file,
    )
    try:
        panel = window.control_panel
        assert "Chưa có" in panel.lbl_recommended_robots.text()
        assert panel.btn_apply_recommended.isEnabled() is False
    finally:
        window.close()

    # 2. With cached R* = 6, panel shows recommendation immediately and lets user apply or override.
    profile = FleetProfile(
        map_hash=compute_map_fingerprint(rmap),
        map_name="default_map.json",
        n_max=12,
        scenario="normal",
        planner="A*",
        seeds=(1, 2, 3),
        duration_s=60.0,
        drain_s=100.0,
        recommended_robots=6,
        candidates=(
            CandidateFleetMetrics(
                n_robots=6,
                seeds=3,
                completion_rate=0.95,
                avg_delivered=11.4,
                avg_orders_created=12.0,
                avg_uncompleted=0.6,
                avg_wait_s=50.0,
                avg_stuck=1.0,
                avg_dist_per_order=25.0,
                total_collisions=0,
                avg_step_ms=4.0,
                score=70.0,
            ),
        ),
        updated_at="2026-12-21T00:00:00Z",
        git_commit="test",
    )
    save_fleet_profile(profile, cache_path=cache_file)

    window2 = MainSimWindow(
        Path("config/maps/default_map.json"),
        Path("config/menu.json"),
        auto_start=False,
        fleet_profiles_path=cache_file,
    )
    try:
        panel = window2.control_panel
        assert "R* = 6" in panel.lbl_recommended_robots.text()
        assert panel.btn_apply_recommended.isEnabled() is True

        panel.btn_apply_recommended.click()
        assert len(window2.scheduler.robots) == 6

        # User can still freely add more robots beyond R* up to n_max.
        panel.btn_add_robot.click()
        assert len(window2.scheduler.robots) == 7
        assert panel.btn_add_robot.isEnabled() is True
    finally:
        window2.close()


def test_local_map_dialog_open_toggle_and_update(qapp: QApplication) -> None:
    window = _make_window()
    try:
        assert window._local_map_dialog is None

        window.control_panel.btn_open_local_map.click()
        dlg = window._local_map_dialog
        assert dlg is not None
        assert dlg.isVisible() is True
        assert dlg.isModal() is False

        active_id = window._active_robot_id
        assert active_id is not None
        assert active_id in dlg.lbl_summary.text()

        window.step_once()
        assert dlg.local_widget.hit_count >= 0
        assert active_id in dlg.lbl_summary.text()

        heading_up_idx = dlg.combo_orientation.findData(True)
        assert heading_up_idx >= 0
        dlg.combo_orientation.setCurrentIndex(heading_up_idx)
        assert dlg.local_widget.heading_up is True

        for chk in (dlg.chk_lidar, dlg.chk_dwa_path, dlg.chk_safety_rings):
            initial = chk.isChecked()
            chk.setChecked(not initial)
            chk.setChecked(initial)

        dlg.close()
        assert dlg.isVisible() is False
    finally:
        window.close()


def test_slam_phase_locks_controls_and_dual_map_updates(qapp: QApplication) -> None:
    from core.task_scheduler import SimPhase

    window = _make_window()
    try:
        panel = window.control_panel
        assert not window.slam_map_widget.isHidden()
        assert window.action_toggle_slam_map.isChecked() is True
        assert window.scheduler.phase == SimPhase.SERVICE
        assert panel.btn_skip_slam.isEnabled() is False

        window.scheduler.start_slam_mapping()
        window._sync_ui()

        assert window.scheduler.phase == SimPhase.MAPPING
        assert panel.chk_auto_customer_flow.isEnabled() is False
        assert panel.chk_auto_random_order.isEnabled() is False
        assert panel.slider_roaming_people.isEnabled() is False
        assert panel.slider_order_interval.isEnabled() is False
        assert panel.btn_skip_slam.isEnabled() is True

        for _ in range(5):
            window.step_once()
        window.slam_map_widget.refresh()
        assert "Đang quét:" in window.slam_map_widget.header_text
        slam_pix = window.slam_map_widget.grab()
        assert not slam_pix.isNull()

        panel.btn_skip_slam.click()
        assert window.scheduler.phase == SimPhase.SERVICE
        assert panel.btn_skip_slam.isEnabled() is False
        assert panel.chk_auto_customer_flow.isEnabled() is True
        assert panel.chk_auto_random_order.isEnabled() is True
        assert panel.slider_roaming_people.isEnabled() is True
        assert panel.slider_order_interval.isEnabled() is True
    finally:
        window.close()


def test_speed_multiplier_substepping_and_manual_cap(qapp: QApplication) -> None:
    from core.models import SIM_DT

    window = _make_window()
    try:
        panel = window.control_panel
        idx_4x = panel.combo_speed.findData(4.0)
        assert idx_4x >= 0
        panel.combo_speed.setCurrentIndex(idx_4x)
        assert window._speed_multiplier == 4.0
        assert "4x" in window.lbl_status_speed.text()

        t0 = window.scheduler.sim_time
        window.step_once()
        assert math.isclose(
            window.scheduler.sim_time - t0, 4.0 * SIM_DT, abs_tol=1e-9
        )
        assert window._last_steps_executed == 4

        # Manual mode caps substepping to 1x while preserving selected speed.
        panel.btn_toggle_manual.click()
        t1 = window.scheduler.sim_time
        window.step_once()
        assert math.isclose(window.scheduler.sim_time - t1, SIM_DT, abs_tol=1e-9)
        assert window._last_steps_executed == 1
        assert window._speed_multiplier == 4.0
    finally:
        window.close()


def test_speed_multiplier_budget_throttle(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import main_sim
    from core.models import SIM_DT

    monkeypatch.setattr(main_sim, "MAX_STEP_BUDGET_MS", 0.0)
    window = _make_window()
    try:
        idx_4x = window.control_panel.combo_speed.findData(4.0)
        assert idx_4x >= 0
        window.control_panel.combo_speed.setCurrentIndex(idx_4x)

        t0 = window.scheduler.sim_time
        window.step_once()
        assert math.isclose(window.scheduler.sim_time - t0, SIM_DT, abs_tol=1e-9)
        assert window._last_steps_executed == 1
        assert window._speed_throttled is True
        assert "throttled" in window.lbl_status_speed.text()
    finally:
        window.close()


def test_speed_resets_to_1x_on_slam_finish(qapp: QApplication) -> None:
    from core.task_scheduler import SimPhase

    window = _make_window()
    try:
        window.scheduler.start_slam_mapping()
        assert window.scheduler.phase == SimPhase.MAPPING

        idx_4x = window.control_panel.combo_speed.findData(4.0)
        assert idx_4x >= 0
        window.control_panel.combo_speed.setCurrentIndex(idx_4x)
        assert window._speed_multiplier == 4.0

        orig_step = window.scheduler.step
        call_count = 0

        def _fake_step(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            res = orig_step(*args, **kwargs)
            if call_count == 2:
                window.scheduler.skip_slam_mapping()
            return res

        window.scheduler.step = _fake_step  # type: ignore[method-assign]
        window.step_once()

        assert call_count == 2
        assert window._last_steps_executed == 2
        assert window.scheduler.phase == SimPhase.SERVICE
        assert window._speed_multiplier == 1.0
        assert window.control_panel.combo_speed.currentData() == 1.0
        assert window.lbl_status_speed.text() == "Speed: 1x"
    finally:
        window.close()


def test_post_slam_hint_shows_and_quick_enables_scenario(qapp: QApplication) -> None:
    from core.task_scheduler import SimPhase

    window = _make_window()
    try:
        window.show()
        panel = window.control_panel
        assert panel.post_slam_hint.isVisible() is False

        # Start SLAM then skip -> banner stays hidden
        window.scheduler.start_slam_mapping()
        window._sync_ui()
        panel.btn_skip_slam.click()
        assert window.scheduler.phase == SimPhase.SERVICE
        assert panel.post_slam_hint.isVisible() is False

        # Start SLAM again and transition MAPPING -> SERVICE inside step_once()
        panel.btn_start_slam.click()
        assert window.scheduler.phase == SimPhase.MAPPING
        assert panel.post_slam_hint.isVisible() is False
        assert window.scheduler.slam_mapper is not None
        # Keep the test fast: avoid exporting an unscanned all-unknown SLAM grid
        # (which leaves zero valid spawn cells for roaming people).
        window.scheduler.slam_mapper.export_global_grid = (  # type: ignore[method-assign]
            lambda **_kw: window.scheduler._ground_truth_grid
        )

        orig_step = window.scheduler.step

        def _fake_step(*args, **kwargs):
            res = orig_step(*args, **kwargs)
            window.scheduler.finish_slam_mapping()
            return res

        window.scheduler.step = _fake_step  # type: ignore[method-assign]
        window.step_once()

        assert window.scheduler.phase == SimPhase.SERVICE
        assert panel.post_slam_hint.isVisible() is True

        # Clicking quick-enable enables auto scenario controls, spawns 4 roaming people, hides banner
        panel.btn_enable_auto_scenario.click()
        assert window.scheduler.auto_customer_flow is True
        assert window.scheduler.auto_random_order is True
        assert len(window.scheduler.roaming_people) == 4
        assert panel.post_slam_hint.isVisible() is False
    finally:
        window.close()
