"""PyQt5 Map Editor application for restaurant_robot_sim."""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QKeySequence, QShowEvent
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.map_io import (
    MapFormatError,
    build_table_preset,
    compute_parking_slots,
    create_perimeter_walls,
    load_map,
    save_map,
)
from core.map_validator import MapAuditReport, ValidationIssue, audit_map
from core.models import (
    PARKING_SLOT_SPACING,
    ParkingZone,
    Point2D,
    RestaurantMap,
)
from ui.map_editor_canvas import (
    EditorTool,
    MapEditorCanvas,
    SelectionRef,
)

DEFAULT_MAP_PATH = Path("config/maps/default_map.json")
MAX_UNDO_HISTORY = 50


class MapEditorWindow(QMainWindow):
    """Main window for designing and validating restaurant maps."""

    def __init__(self, initial_map_path: Path | str | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Restaurant Robot Map Editor")
        self.resize(1400, 860)

        self._current_path: Path | None = None
        self._rmap: RestaurantMap = self._load_initial_map(initial_map_path)
        self._undo_stack: list[RestaurantMap] = []
        self._redo_stack: list[RestaurantMap] = []
        self._updating_inspector: bool = False
        self._current_tool: EditorTool = EditorTool.SELECT
        self._last_audit: MapAuditReport | None = None
        self._initial_fit_done: bool = False

        self.canvas = MapEditorCanvas(self._rmap, self)

        self._init_actions()
        self._init_menus_and_toolbar()
        self._init_central_layout()
        self._init_status_bar()
        self._connect_signals()

        self._refresh_all()

    @property
    def rmap(self) -> RestaurantMap:
        """Return the active RestaurantMap instance."""
        return self._rmap

    @property
    def current_path(self) -> Path | None:
        """Return the currently associated map file path, if any."""
        return self._current_path

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _load_initial_map(self, initial_map_path: Path | str | None) -> RestaurantMap:
        if initial_map_path is not None:
            path = Path(initial_map_path)
            self._current_path = path
            return load_map(path)
        if DEFAULT_MAP_PATH.exists():
            self._current_path = DEFAULT_MAP_PATH
            return load_map(DEFAULT_MAP_PATH)
        return RestaurantMap(walls=create_perimeter_walls())

    def _init_actions(self) -> None:
        self.action_new_blank = QAction("New Blank", self)
        self.action_new_blank.triggered.connect(self.new_blank_map)

        self.action_new_perimeter = QAction("New (Perimeter)", self)
        self.action_new_perimeter.triggered.connect(self.new_perimeter_map)

        self.action_load = QAction("Load JSON...", self)
        self.action_load.setShortcut(QKeySequence("Ctrl+O"))
        self.action_load.triggered.connect(self._on_load_dialog)

        self.action_save = QAction("Save", self)
        self.action_save.setShortcut(QKeySequence("Ctrl+S"))
        self.action_save.triggered.connect(self._on_save)

        self.action_export = QAction("Export JSON...", self)
        self.action_export.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.action_export.triggered.connect(self._on_export_dialog)

        self.action_undo = QAction("Undo", self)
        self.action_undo.setShortcut(QKeySequence("Ctrl+Z"))
        self.action_undo.triggered.connect(self.undo)

        self.action_redo = QAction("Redo", self)
        self.action_redo.setShortcut(QKeySequence("Ctrl+Y"))
        self.action_redo.triggered.connect(self.redo)

        self.action_delete = QAction("Delete Selected", self)
        self.action_delete.setShortcut(QKeySequence(Qt.Key_Delete))
        self.action_delete.triggered.connect(self.delete_selected)

        self.action_add_perimeter = QAction("Add Perimeter Walls", self)
        self.action_add_perimeter.triggered.connect(self.add_perimeter_walls)

    def _init_menus_and_toolbar(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("&File")
        file_menu.addAction(self.action_new_blank)
        file_menu.addAction(self.action_new_perimeter)
        file_menu.addSeparator()
        file_menu.addAction(self.action_load)
        file_menu.addAction(self.action_save)
        file_menu.addAction(self.action_export)

        edit_menu = menu_bar.addMenu("&Edit")
        edit_menu.addAction(self.action_undo)
        edit_menu.addAction(self.action_redo)
        edit_menu.addSeparator()
        edit_menu.addAction(self.action_delete)
        edit_menu.addAction(self.action_add_perimeter)

        toolbar = QToolBar("Main Toolbar", self)
        toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        toolbar.addAction(self.action_new_blank)
        toolbar.addAction(self.action_new_perimeter)
        toolbar.addAction(self.action_load)
        toolbar.addAction(self.action_save)
        toolbar.addAction(self.action_export)
        toolbar.addSeparator()
        toolbar.addAction(self.action_undo)
        toolbar.addAction(self.action_redo)
        toolbar.addAction(self.action_delete)
        toolbar.addAction(self.action_add_perimeter)
        toolbar.addSeparator()

        self.chk_snap = QCheckBox("Snap 0.1m", self)
        self.chk_snap.setChecked(True)
        self.chk_snap.toggled.connect(self.canvas.set_snap_enabled)
        toolbar.addWidget(self.chk_snap)

        self.chk_inflation = QCheckBox("Preview Inflation 0.30m", self)
        self.chk_inflation.setChecked(False)
        self.chk_inflation.toggled.connect(self.canvas.set_show_inflation)
        toolbar.addWidget(self.chk_inflation)

        self.chk_reachability = QCheckBox("Show Reachability", self)
        self.chk_reachability.setChecked(False)
        self.chk_reachability.toggled.connect(self.canvas.set_show_reachability)
        toolbar.addWidget(self.chk_reachability)

        self.btn_zoom_reset = QPushButton("Fit View", self)
        self.btn_zoom_reset.clicked.connect(self.fit_map_to_view)
        toolbar.addWidget(self.btn_zoom_reset)

    def _init_central_layout(self) -> None:
        central = QWidget(self)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        root_layout.addWidget(self._build_left_panel())

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidget(self.canvas)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.scroll_area.setWidgetResizable(False)
        root_layout.addWidget(self.scroll_area, stretch=1)

        root_layout.addWidget(self._build_right_panel())

        self.setCentralWidget(central)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget(self)
        panel.setFixedWidth(210)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        tools_group = QGroupBox("Tools", panel)
        tools_layout = QVBoxLayout(tools_group)
        tools_layout.setSpacing(4)

        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self._tool_buttons: dict[EditorTool, QPushButton] = {}

        tool_specs = [
            (EditorTool.SELECT, "Select / Move (1)", "1"),
            (EditorTool.WALL, "Wall (2)", "2"),
            (EditorTool.TABLE, "Table + Chairs (3)", "3"),
            (EditorTool.PARKING_ZONE, "Parking Zone (4)", "4"),
            (EditorTool.PICKUP_WAYPOINT, "Pickup Waypoint (5)", "5"),
            (EditorTool.ENTRANCE, "Entrance (6)", "6"),
            (EditorTool.DELETE, "Delete (7)", "7"),
        ]
        for tool, label, shortcut in tool_specs:
            btn = QPushButton(label, tools_group)
            btn.setCheckable(True)
            btn.setShortcut(QKeySequence(shortcut))
            btn.clicked.connect(lambda _checked, t=tool: self._select_tool(t))
            self.tool_group.addButton(btn)
            tools_layout.addWidget(btn)
            self._tool_buttons[tool] = btn

        self._tool_buttons[EditorTool.SELECT].setChecked(True)
        layout.addWidget(tools_group)

        preset_group = QGroupBox("Table Preset", panel)
        preset_layout = QVBoxLayout(preset_group)
        preset_form = QFormLayout()

        self.spin_preset_w = QDoubleSpinBox(preset_group)
        self.spin_preset_w.setRange(0.5, 4.0)
        self.spin_preset_w.setSingleStep(0.1)
        self.spin_preset_w.setDecimals(2)
        self.spin_preset_w.setValue(1.2)
        preset_form.addRow("Width (m):", self.spin_preset_w)

        self.spin_preset_h = QDoubleSpinBox(preset_group)
        self.spin_preset_h.setRange(0.5, 4.0)
        self.spin_preset_h.setSingleStep(0.1)
        self.spin_preset_h.setDecimals(2)
        self.spin_preset_h.setValue(1.2)
        preset_form.addRow("Height (m):", self.spin_preset_h)

        quick_row = QHBoxLayout()
        self.btn_preset_12 = QPushButton("1.2 x 1.2", preset_group)
        self.btn_preset_12.clicked.connect(lambda: self._apply_preset_size(1.2, 1.2))
        self.btn_preset_16 = QPushButton("1.6 x 1.0", preset_group)
        self.btn_preset_16.clicked.connect(lambda: self._apply_preset_size(1.6, 1.0))
        quick_row.addWidget(self.btn_preset_12)
        quick_row.addWidget(self.btn_preset_16)
        preset_form.addRow("Quick:", quick_row)

        self.combo_chair_layout = QComboBox(preset_group)
        self.combo_chair_layout.addItem("2 ghế Trên/Dưới", "2_tb")
        self.combo_chair_layout.addItem("2 ghế Trái/Phải", "2_lr")
        self.combo_chair_layout.addItem("4 ghế 4 cạnh", "4_sides")
        self.combo_chair_layout.addItem("4 ghế 2+2", "4_tb")
        preset_form.addRow("Chair Layout:", self.combo_chair_layout)

        self.combo_wp_side = QComboBox(preset_group)
        for side in ("left", "right", "top", "bottom"):
            self.combo_wp_side.addItem(side, side)
        preset_form.addRow("WP Side:", self.combo_wp_side)

        preset_layout.addLayout(preset_form)
        layout.addWidget(preset_group)
        layout.addStretch(1)

        self.spin_preset_w.valueChanged.connect(self._sync_table_preset)
        self.spin_preset_h.valueChanged.connect(self._sync_table_preset)
        self.combo_chair_layout.currentIndexChanged.connect(self._sync_table_preset)
        self.combo_wp_side.currentIndexChanged.connect(self._sync_table_preset)

        return panel

    def _build_right_panel(self) -> QWidget:
        outer = QScrollArea(self)
        outer.setWidgetResizable(True)
        outer.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        outer.setMinimumWidth(260)
        outer.setMaximumWidth(320)

        panel = QWidget(outer)
        outer.setWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # 1. Map Summary & Parking Capacity
        summary_group = QGroupBox("Map Summary & Parking Capacity", panel)
        summary_layout = QVBoxLayout(summary_group)

        self.lbl_map_size = QLabel(summary_group)
        self.lbl_map_size.setWordWrap(True)
        self.lbl_counts = QLabel(summary_group)
        self.lbl_counts.setWordWrap(True)

        self.lbl_parking_capacity = QLabel(summary_group)
        self.lbl_parking_capacity.setAlignment(Qt.AlignCenter)
        self.lbl_parking_capacity.setWordWrap(True)
        self.lbl_parking_capacity.setStyleSheet(
            "QLabel { background-color: #E3F2FD; color: #0D47A1; "
            "font-weight: bold; font-size: 13px; padding: 6px; "
            "border: 1px solid #90CAF9; border-radius: 4px; }"
        )

        summary_layout.addWidget(self.lbl_map_size)
        summary_layout.addWidget(self.lbl_counts)
        summary_layout.addWidget(self.lbl_parking_capacity)
        layout.addWidget(summary_group)

        # 2. Selected Object Inspector
        inspector_group = QGroupBox("Selected Object Inspector", panel)
        inspector_layout = QVBoxLayout(inspector_group)
        self.inspector_stack = QStackedWidget(inspector_group)

        # Page 0: None
        lbl_none = QLabel(
            "Select a wall, table, service waypoint, parking zone, pickup waypoint, "
            "or entrance on the canvas.",
            inspector_group,
        )
        lbl_none.setWordWrap(True)
        lbl_none.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.inspector_stack.addWidget(lbl_none)

        # Page 1: Wall
        self.inspector_stack.addWidget(self._build_wall_inspector())
        # Page 2: Table / Service Waypoint
        self.inspector_stack.addWidget(self._build_table_inspector())
        # Page 3: Parking Zone
        self.inspector_stack.addWidget(self._build_parking_inspector())
        # Page 4: Pickup Waypoint
        self.inspector_stack.addWidget(self._build_pickup_inspector())
        # Page 5: Entrance
        self.inspector_stack.addWidget(self._build_entrance_inspector())

        inspector_layout.addWidget(self.inspector_stack)
        layout.addWidget(inspector_group)

        # 3. Map Readiness & Validation Panel
        validation_group = QGroupBox("Map Readiness & Validation", panel)
        validation_layout = QVBoxLayout(validation_group)
        validation_layout.setSpacing(4)

        self.lbl_readiness_badge = QLabel(validation_group)
        self.lbl_readiness_badge.setAlignment(Qt.AlignCenter)
        self.lbl_readiness_badge.setWordWrap(True)
        validation_layout.addWidget(self.lbl_readiness_badge)

        self.checklist_labels: dict[str, QLabel] = {}
        for key in ("perimeter", "parking", "pickup", "tables", "entrance", "reachability"):
            lbl = QLabel(validation_group)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("QLabel { font-size: 11px; padding: 1px 2px; }")
            self.checklist_labels[key] = lbl
            validation_layout.addWidget(lbl)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Issues:", validation_group))
        self.combo_issue_filter = QComboBox(validation_group)
        self.combo_issue_filter.addItem("All Issues", "all")
        self.combo_issue_filter.addItem("Errors Only", "errors")
        self.combo_issue_filter.currentIndexChanged.connect(self._populate_validation_list)
        filter_row.addWidget(self.combo_issue_filter, stretch=1)
        validation_layout.addLayout(filter_row)

        self.validation_list = QListWidget(validation_group)
        self.validation_list.setWordWrap(True)
        self.validation_list.itemClicked.connect(self._on_validation_item_clicked)
        validation_layout.addWidget(self.validation_list)
        layout.addWidget(validation_group, stretch=1)

        return outer

    @staticmethod
    def _make_double_spin(
        minimum: float = -100.0,
        maximum: float = 100.0,
        step: float = 0.1,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(2)
        return spin

    def _build_wall_inspector(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.spin_wall_x = self._make_double_spin(0.0, 100.0)
        self.spin_wall_y = self._make_double_spin(0.0, 100.0)
        self.spin_wall_w = self._make_double_spin(0.1, 100.0)
        self.spin_wall_h = self._make_double_spin(0.1, 100.0)
        form.addRow("x (m):", self.spin_wall_x)
        form.addRow("y (m):", self.spin_wall_y)
        form.addRow("w (m):", self.spin_wall_w)
        form.addRow("h (m):", self.spin_wall_h)
        for spin in (self.spin_wall_x, self.spin_wall_y, self.spin_wall_w, self.spin_wall_h):
            spin.valueChanged.connect(self._on_wall_inspector_changed)
        return w

    def _build_table_inspector(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()

        self.spin_table_id = QSpinBox(w)
        self.spin_table_id.setRange(1, 9999)
        self.spin_table_x = self._make_double_spin(0.0, 100.0)
        self.spin_table_y = self._make_double_spin(0.0, 100.0)
        self.spin_table_w = self._make_double_spin(0.2, 10.0)
        self.spin_table_h = self._make_double_spin(0.2, 10.0)
        self.spin_table_wp_x = self._make_double_spin(0.0, 100.0)
        self.spin_table_wp_y = self._make_double_spin(0.0, 100.0)

        form.addRow("id:", self.spin_table_id)
        form.addRow("x (m):", self.spin_table_x)
        form.addRow("y (m):", self.spin_table_y)
        form.addRow("w (m):", self.spin_table_w)
        form.addRow("h (m):", self.spin_table_h)
        form.addRow("wp_x (m):", self.spin_table_wp_x)
        form.addRow("wp_y (m):", self.spin_table_wp_y)

        layout.addLayout(form)

        self.btn_regen_table = QPushButton("Regenerate Chairs & WP from Preset", w)
        self.btn_regen_table.clicked.connect(self._on_regenerate_table_preset)
        layout.addWidget(self.btn_regen_table)

        self.spin_table_id.valueChanged.connect(self._on_table_inspector_changed)
        for spin in (
            self.spin_table_x,
            self.spin_table_y,
            self.spin_table_w,
            self.spin_table_h,
            self.spin_table_wp_x,
            self.spin_table_wp_y,
        ):
            spin.valueChanged.connect(self._on_table_inspector_changed)
        return w

    def _build_parking_inspector(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.spin_pz_x = self._make_double_spin(0.0, 100.0)
        self.spin_pz_y = self._make_double_spin(0.0, 100.0)
        self.spin_pz_w = self._make_double_spin(0.2, 100.0)
        self.spin_pz_h = self._make_double_spin(0.2, 100.0)
        form.addRow("x (m):", self.spin_pz_x)
        form.addRow("y (m):", self.spin_pz_y)
        form.addRow("w (m):", self.spin_pz_w)
        form.addRow("h (m):", self.spin_pz_h)
        for spin in (self.spin_pz_x, self.spin_pz_y, self.spin_pz_w, self.spin_pz_h):
            spin.valueChanged.connect(self._on_parking_inspector_changed)
        return w

    def _build_pickup_inspector(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.edit_pickup_id = QLineEdit(w)
        self.spin_pickup_x = self._make_double_spin(0.0, 100.0)
        self.spin_pickup_y = self._make_double_spin(0.0, 100.0)
        form.addRow("id:", self.edit_pickup_id)
        form.addRow("x (m):", self.spin_pickup_x)
        form.addRow("y (m):", self.spin_pickup_y)
        self.edit_pickup_id.textChanged.connect(self._on_pickup_inspector_changed)
        self.spin_pickup_x.valueChanged.connect(self._on_pickup_inspector_changed)
        self.spin_pickup_y.valueChanged.connect(self._on_pickup_inspector_changed)
        return w

    def _build_entrance_inspector(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.edit_entrance_id = QLineEdit(w)
        self.spin_ent_x = self._make_double_spin(0.0, 100.0)
        self.spin_ent_y = self._make_double_spin(0.0, 100.0)
        self.spin_ent_w = self._make_double_spin(0.2, 100.0)
        self.spin_ent_h = self._make_double_spin(0.2, 100.0)
        form.addRow("id:", self.edit_entrance_id)
        form.addRow("x (m):", self.spin_ent_x)
        form.addRow("y (m):", self.spin_ent_y)
        form.addRow("w (m):", self.spin_ent_w)
        form.addRow("h (m):", self.spin_ent_h)
        self.edit_entrance_id.textChanged.connect(self._on_entrance_inspector_changed)
        for spin in (self.spin_ent_x, self.spin_ent_y, self.spin_ent_w, self.spin_ent_h):
            spin.valueChanged.connect(self._on_entrance_inspector_changed)
        return w

    def _init_status_bar(self) -> None:
        self.lbl_status_cursor = QLabel("Cursor: (0.00 m, 0.00 m)", self)
        self.lbl_status_tool = QLabel("Tool: select", self)
        self.lbl_status_file = QLabel("File: (unsaved)", self)
        status = self.statusBar()
        status.addWidget(self.lbl_status_cursor)
        status.addWidget(self.lbl_status_tool)
        status.addPermanentWidget(self.lbl_status_file)

    def _connect_signals(self) -> None:
        self.canvas.before_edit.connect(self._push_undo_snapshot)
        self.canvas.map_changed.connect(self._on_canvas_map_changed)
        self.canvas.selection_changed.connect(self._on_selection_changed)
        self.canvas.cursor_world_moved.connect(self._on_cursor_moved)
        self.canvas.live_parking_preview.connect(self._on_live_parking_preview)

    # ------------------------------------------------------------------
    # Tool & Preset Handlers
    # ------------------------------------------------------------------

    def _select_tool(self, tool: EditorTool) -> None:
        self._current_tool = tool
        self._tool_buttons[tool].setChecked(True)
        self.canvas.set_tool(tool)
        self.lbl_status_tool.setText(f"Tool: {tool.value}")

    def _apply_preset_size(self, w: float, h: float) -> None:
        self.spin_preset_w.blockSignals(True)
        self.spin_preset_h.blockSignals(True)
        self.spin_preset_w.setValue(w)
        self.spin_preset_h.setValue(h)
        self.spin_preset_w.blockSignals(False)
        self.spin_preset_h.blockSignals(False)
        self._sync_table_preset()

    def _sync_table_preset(self) -> None:
        self.canvas.set_table_preset(
            w=self.spin_preset_w.value(),
            h=self.spin_preset_h.value(),
            chair_layout=str(self.combo_chair_layout.currentData()),
            wp_side=str(self.combo_wp_side.currentData()),
        )

    # ------------------------------------------------------------------
    # Undo / Redo & Map Actions
    # ------------------------------------------------------------------

    def _push_undo_snapshot(self) -> None:
        self._undo_stack.append(self._rmap.clone())
        if len(self._undo_stack) > MAX_UNDO_HISTORY:
            del self._undo_stack[0]
        self._redo_stack.clear()
        self._update_undo_redo_actions()

    def _update_undo_redo_actions(self) -> None:
        self.action_undo.setEnabled(bool(self._undo_stack))
        self.action_redo.setEnabled(bool(self._redo_stack))

    def undo(self) -> bool:
        """Restore the previous map state from the undo stack."""
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._rmap.clone())
        self._rmap = self._undo_stack.pop()
        self.canvas.set_map(self._rmap)
        self._refresh_all()
        return True

    def redo(self) -> bool:
        """Reapply a previously undone map state."""
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._rmap.clone())
        self._rmap = self._redo_stack.pop()
        self.canvas.set_map(self._rmap)
        self._refresh_all()
        return True

    def delete_selected(self) -> bool:
        """Delete the currently selected object on the canvas."""
        return self.canvas.delete_selected()

    def add_perimeter_walls(self) -> None:
        """Add 4 perimeter walls around the current map bounds."""
        self._push_undo_snapshot()
        self._rmap.walls.extend(
            create_perimeter_walls(self._rmap.width, self._rmap.height)
        )
        self.canvas.update()
        self._refresh_all()

    def new_blank_map(self) -> None:
        """Replace the active map with an empty 20m x 14m map."""
        self._reset_with_map(RestaurantMap(), path=None)

    def new_perimeter_map(self) -> None:
        """Replace the active map with a 20m x 14m map enclosed by perimeter walls."""
        self._reset_with_map(RestaurantMap(walls=create_perimeter_walls()), path=None)

    def load_from_path(self, path: Path | str) -> None:
        """Load a RestaurantMap from JSON at the given path."""
        target = Path(path)
        rmap = load_map(target)
        self._reset_with_map(rmap, path=target)

    def export_to_path(self, path: Path | str) -> None:
        """Save the active RestaurantMap to JSON at the given path without dialogs."""
        target = Path(path)
        save_map(self._rmap, target)
        self._current_path = target
        self._update_file_status()

    def fit_map_to_view(self) -> None:
        """Scale canvas so the entire map fits inside the scroll viewport."""
        vp = self.scroll_area.viewport()
        if vp.width() > 50 and vp.height() > 50:
            self.canvas.fit_to_viewport(vp.width(), vp.height())

    def showEvent(self, event: QShowEvent) -> None:
        """Auto-fit the map on first show once viewport geometry is finalized."""
        super().showEvent(event)
        if not self._initial_fit_done:
            self._initial_fit_done = True
            QTimer.singleShot(0, self.fit_map_to_view)

    def _reset_with_map(self, rmap: RestaurantMap, path: Path | None) -> None:
        self._rmap = rmap
        self._current_path = path
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.canvas.set_map(self._rmap)
        self.fit_map_to_view()
        self._refresh_all()

    def _on_load_dialog(self) -> None:
        start_dir = str(self._current_path.parent) if self._current_path else "config"
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Restaurant Map JSON", start_dir, "JSON Files (*.json)"
        )
        if not file_path:
            return
        try:
            self.load_from_path(file_path)
        except (OSError, MapFormatError) as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load map:\n{exc}")

    def _confirm_save_with_validation(self) -> bool:
        report = self._last_audit if self._last_audit is not None else audit_map(self._rmap)
        if report.error_count == 0:
            return True
        errors = [issue for issue in report.issues if issue.severity == "ERROR"]
        msg = "\n".join(f"- {err.message}" for err in errors[:5])
        reply = QMessageBox.warning(
            self,
            "Validation Errors",
            f"The map has {report.error_count} validation ERROR(s):\n{msg}\n\nSave anyway?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return reply == QMessageBox.Yes

    def _on_save(self) -> None:
        if self._current_path is None:
            self._on_export_dialog()
            return
        if not self._confirm_save_with_validation():
            return
        try:
            self.export_to_path(self._current_path)
        except OSError as exc:
            QMessageBox.critical(self, "Save Error", f"Failed to save map:\n{exc}")

    def _on_export_dialog(self) -> None:
        if not self._confirm_save_with_validation():
            return
        start_dir = str(self._current_path) if self._current_path else "config/map.json"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Restaurant Map JSON", start_dir, "JSON Files (*.json)"
        )
        if not file_path:
            return
        try:
            self.export_to_path(file_path)
        except OSError as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export map:\n{exc}")

    # ------------------------------------------------------------------
    # Refresh & Signal Callbacks
    # ------------------------------------------------------------------

    def _on_canvas_map_changed(self) -> None:
        self._refresh_summary_and_validation()
        self._populate_inspector(self.canvas.selected)

    def _on_selection_changed(self, ref: SelectionRef | None) -> None:
        self._populate_inspector(ref)

    def _on_cursor_moved(self, wx: float, wy: float) -> None:
        self.lbl_status_cursor.setText(f"Cursor: ({wx:.2f} m, {wy:.2f} m)")

    def _on_live_parking_preview(self, slot_count: int) -> None:
        if slot_count >= 0:
            self.lbl_parking_capacity.setStyleSheet(
                "QLabel { background-color: #E3F2FD; color: #0D47A1; "
                "font-weight: bold; font-size: 13px; padding: 6px; "
                "border: 1px solid #90CAF9; border-radius: 4px; }"
            )
            self.lbl_parking_capacity.setText(f"N_max = {slot_count} robots (preview)")
        else:
            self._update_parking_capacity_label()

    def _refresh_all(self) -> None:
        self._update_undo_redo_actions()
        self._update_file_status()
        self._refresh_summary_and_validation()
        self._populate_inspector(self.canvas.selected)

    def _update_file_status(self) -> None:
        label = str(self._current_path) if self._current_path is not None else "(unsaved)"
        self.lbl_status_file.setText(f"File: {label}")

    def _update_parking_capacity_label(self) -> None:
        if self._last_audit is not None:
            usable = len(self._last_audit.usable_parking_slots)
            blocked = len(self._last_audit.blocked_parking_slots)
            total = usable + blocked
            if blocked > 0:
                self.lbl_parking_capacity.setStyleSheet(
                    "QLabel { background-color: #FFF8E1; color: #E65100; "
                    "font-weight: bold; font-size: 13px; padding: 6px; "
                    "border: 1px solid #FFB74D; border-radius: 4px; }"
                )
                self.lbl_parking_capacity.setText(
                    f"Parking Capacity: Usable {usable} / {total} robots"
                )
                return
        else:
            slots = compute_parking_slots(
                self._rmap.kitchen.parking_zone,
                PARKING_SLOT_SPACING,
                self._rmap.kitchen.pickup_waypoints,
            )
            total = len(slots)

        self.lbl_parking_capacity.setStyleSheet(
            "QLabel { background-color: #E3F2FD; color: #0D47A1; "
            "font-weight: bold; font-size: 13px; padding: 6px; "
            "border: 1px solid #90CAF9; border-radius: 4px; }"
        )
        self.lbl_parking_capacity.setText(f"Parking Capacity: N_max = {total} robots")

    def _refresh_summary_and_validation(self) -> None:
        self.lbl_map_size.setText(
            f"Size: {self._rmap.width:.1f}m × {self._rmap.height:.1f}m "
            f"({self._rmap.resolution:.1f}m/cell)"
        )
        self.lbl_counts.setText(
            f"Walls: {len(self._rmap.walls)} | "
            f"Tables: {len(self._rmap.tables)} | "
            f"Pickup Waypoints: {len(self._rmap.kitchen.pickup_waypoints)} | "
            f"Entrances: {len(self._rmap.entrances)}"
        )

        self._last_audit = audit_map(self._rmap)
        self.canvas.set_audit_report(self._last_audit)
        self._update_parking_capacity_label()
        self._update_readiness_panel(self._last_audit)
        self._populate_validation_list()

    def _update_readiness_panel(self, report: MapAuditReport) -> None:
        err_cnt = report.error_count
        warn_cnt = report.warning_count
        if err_cnt == 0 and warn_cnt == 0:
            self.lbl_readiness_badge.setText("READY FOR SIMULATION")
            self.lbl_readiness_badge.setStyleSheet(
                "QLabel { background-color: #E8F5E9; color: #1B5E20; "
                "font-weight: bold; font-size: 12px; padding: 5px; "
                "border: 1px solid #A5D6A7; border-radius: 4px; }"
            )
        elif err_cnt == 0:
            self.lbl_readiness_badge.setText(f"READY WITH WARNINGS ({warn_cnt})")
            self.lbl_readiness_badge.setStyleSheet(
                "QLabel { background-color: #FFF8E1; color: #E65100; "
                "font-weight: bold; font-size: 12px; padding: 5px; "
                "border: 1px solid #FFE082; border-radius: 4px; }"
            )
        else:
            self.lbl_readiness_badge.setText(
                f"NOT READY — {err_cnt} ERROR(S), {warn_cnt} WARNING(S)"
            )
            self.lbl_readiness_badge.setStyleSheet(
                "QLabel { background-color: #FFEBEE; color: #B71C1C; "
                "font-weight: bold; font-size: 12px; padding: 5px; "
                "border: 1px solid #EF9A9A; border-radius: 4px; }"
            )

        status_styles = {
            "PASS": ("✅ PASS", "#1B5E20"),
            "WARN": ("⚠️ WARN", "#E65100"),
            "FAIL": ("❌ FAIL", "#B71C1C"),
        }
        for check in report.checklist:
            lbl = self.checklist_labels.get(check.key)
            if lbl is None:
                continue
            prefix, color = status_styles.get(check.status, ("•", "#333333"))
            lbl.setText(f"{prefix} {check.label}: {check.detail}")
            lbl.setStyleSheet(
                f"QLabel {{ color: {color}; font-size: 11px; padding: 1px 2px; }}"
            )

    def _populate_validation_list(self) -> None:
        self.validation_list.clear()
        report = self._last_audit
        if report is None:
            return

        if not report.issues:
            ok_item = QListWidgetItem("OK — Bản đồ hợp lệ cho mô phỏng")
            ok_item.setForeground(QColor("#2E7D32"))
            self.validation_list.addItem(ok_item)
            return

        mode = str(self.combo_issue_filter.currentData())
        issues = (
            [i for i in report.issues if i.severity == "ERROR"]
            if mode == "errors"
            else report.issues
        )

        for issue in issues:
            text = f"[{issue.severity}] {issue.message}"
            if issue.hint:
                text += f"\n   ↳ {issue.hint}"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, issue)
            if issue.hint:
                item.setToolTip(issue.hint)
            if issue.severity == "ERROR":
                item.setForeground(QColor("#C62828"))
            else:
                item.setForeground(QColor("#E65100"))
            self.validation_list.addItem(item)

    def _on_validation_item_clicked(self, item: QListWidgetItem) -> None:
        issue = item.data(Qt.UserRole)
        if isinstance(issue, ValidationIssue) and issue.target:
            self.canvas.select_by_target(issue.target)

    # ------------------------------------------------------------------
    # Inspector Synchronization & Editing
    # ------------------------------------------------------------------

    def _populate_inspector(self, ref: SelectionRef | None) -> None:
        self._updating_inspector = True
        try:
            if ref is None:
                self.inspector_stack.setCurrentIndex(0)
                return

            if ref.kind == "wall" and 0 <= ref.index < len(self._rmap.walls):
                wall = self._rmap.walls[ref.index]
                self.spin_wall_x.setValue(wall.x)
                self.spin_wall_y.setValue(wall.y)
                self.spin_wall_w.setValue(wall.w)
                self.spin_wall_h.setValue(wall.h)
                self.inspector_stack.setCurrentIndex(1)
                return

            if ref.kind in ("table", "service_waypoint") and 0 <= ref.index < len(self._rmap.tables):
                table = self._rmap.tables[ref.index]
                self.spin_table_id.setValue(table.id)
                self.spin_table_x.setValue(table.x)
                self.spin_table_y.setValue(table.y)
                self.spin_table_w.setValue(table.w)
                self.spin_table_h.setValue(table.h)
                self.spin_table_wp_x.setValue(table.service_waypoint.x)
                self.spin_table_wp_y.setValue(table.service_waypoint.y)
                self.inspector_stack.setCurrentIndex(2)
                return

            if ref.kind == "parking_zone" and self._rmap.kitchen.parking_zone is not None:
                pz = self._rmap.kitchen.parking_zone
                self.spin_pz_x.setValue(pz.x)
                self.spin_pz_y.setValue(pz.y)
                self.spin_pz_w.setValue(pz.w)
                self.spin_pz_h.setValue(pz.h)
                self.inspector_stack.setCurrentIndex(3)
                return

            if (
                ref.kind == "pickup_waypoint"
                and 0 <= ref.index < len(self._rmap.kitchen.pickup_waypoints)
            ):
                wp = self._rmap.kitchen.pickup_waypoints[ref.index]
                self.edit_pickup_id.setText(wp.id)
                self.spin_pickup_x.setValue(wp.x)
                self.spin_pickup_y.setValue(wp.y)
                self.inspector_stack.setCurrentIndex(4)
                return

            if ref.kind == "entrance" and 0 <= ref.index < len(self._rmap.entrances):
                ent = self._rmap.entrances[ref.index]
                self.edit_entrance_id.setText(ent.id)
                self.spin_ent_x.setValue(ent.x)
                self.spin_ent_y.setValue(ent.y)
                self.spin_ent_w.setValue(ent.w)
                self.spin_ent_h.setValue(ent.h)
                self.inspector_stack.setCurrentIndex(5)
                return

            self.inspector_stack.setCurrentIndex(0)
        finally:
            self._updating_inspector = False

    def _on_wall_inspector_changed(self) -> None:
        if self._updating_inspector:
            return
        ref = self.canvas.selected
        if ref is None or ref.kind != "wall" or not (0 <= ref.index < len(self._rmap.walls)):
            return
        self._push_undo_snapshot()
        wall = self._rmap.walls[ref.index]
        wall.x = self.spin_wall_x.value()
        wall.y = self.spin_wall_y.value()
        wall.w = self.spin_wall_w.value()
        wall.h = self.spin_wall_h.value()
        self.canvas.update()
        self._refresh_summary_and_validation()

    def _on_table_inspector_changed(self) -> None:
        if self._updating_inspector:
            return
        ref = self.canvas.selected
        if (
            ref is None
            or ref.kind not in ("table", "service_waypoint")
            or not (0 <= ref.index < len(self._rmap.tables))
        ):
            return
        self._push_undo_snapshot()
        table = self._rmap.tables[ref.index]
        table.id = self.spin_table_id.value()
        table.x = self.spin_table_x.value()
        table.y = self.spin_table_y.value()
        table.w = self.spin_table_w.value()
        table.h = self.spin_table_h.value()
        table.service_waypoint = Point2D(
            self.spin_table_wp_x.value(),
            self.spin_table_wp_y.value(),
        )
        self.canvas.update()
        self._refresh_summary_and_validation()

    def _on_regenerate_table_preset(self) -> None:
        ref = self.canvas.selected
        if (
            ref is None
            or ref.kind not in ("table", "service_waypoint")
            or not (0 <= ref.index < len(self._rmap.tables))
        ):
            return
        self._push_undo_snapshot()
        old = self._rmap.tables[ref.index]
        rebuilt = build_table_preset(
            table_id=old.id,
            cx=old.x,
            cy=old.y,
            w=old.w,
            h=old.h,
            chair_layout=str(self.combo_chair_layout.currentData()),
            wp_side=str(self.combo_wp_side.currentData()),
        )
        self._rmap.tables[ref.index] = rebuilt
        self.canvas.update()
        self._refresh_summary_and_validation()
        self._populate_inspector(ref)

    def _on_parking_inspector_changed(self) -> None:
        if self._updating_inspector:
            return
        ref = self.canvas.selected
        if ref is None or ref.kind != "parking_zone" or self._rmap.kitchen.parking_zone is None:
            return
        self._push_undo_snapshot()
        self._rmap.kitchen.parking_zone = ParkingZone(
            x=self.spin_pz_x.value(),
            y=self.spin_pz_y.value(),
            w=self.spin_pz_w.value(),
            h=self.spin_pz_h.value(),
        )
        self.canvas.update()
        self._refresh_summary_and_validation()

    def _on_pickup_inspector_changed(self) -> None:
        if self._updating_inspector:
            return
        ref = self.canvas.selected
        if (
            ref is None
            or ref.kind != "pickup_waypoint"
            or not (0 <= ref.index < len(self._rmap.kitchen.pickup_waypoints))
        ):
            return
        new_id = self.edit_pickup_id.text().strip()
        if not new_id:
            return
        self._push_undo_snapshot()
        wp = self._rmap.kitchen.pickup_waypoints[ref.index]
        wp.id = new_id
        wp.x = self.spin_pickup_x.value()
        wp.y = self.spin_pickup_y.value()
        self.canvas.update()
        self._refresh_summary_and_validation()

    def _on_entrance_inspector_changed(self) -> None:
        if self._updating_inspector:
            return
        ref = self.canvas.selected
        if (
            ref is None
            or ref.kind != "entrance"
            or not (0 <= ref.index < len(self._rmap.entrances))
        ):
            return
        new_id = self.edit_entrance_id.text().strip()
        if not new_id:
            return
        self._push_undo_snapshot()
        ent = self._rmap.entrances[ref.index]
        ent.id = new_id
        ent.x = self.spin_ent_x.value()
        ent.y = self.spin_ent_y.value()
        ent.w = self.spin_ent_w.value()
        ent.h = self.spin_ent_h.value()
        self.canvas.update()
        self._refresh_summary_and_validation()


def main(argv: list[str] | None = None) -> int:
    """Launch the Map Editor GUI application."""
    args = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(args)
    initial_path = args[1] if len(args) > 1 else None
    window = MapEditorWindow(initial_map_path=initial_path)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
