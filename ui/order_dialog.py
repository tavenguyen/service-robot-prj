"""PyQt5 order selection dialog for restaurant_robot_sim."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.menu_io import group_menu_by_category
from core.models import DishOrder, DishStatus, MenuItem


class OrderDialog(QDialog):
    """Modal dialog for selecting menu items (or a 1-click random order) for a table."""

    def __init__(
        self,
        table_id: int,
        menu_items: Sequence[MenuItem],
        existing_orders: Sequence[DishOrder] = (),
        rng: np.random.Generator | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._table_id = table_id
        self._menu_items: list[MenuItem] = list(menu_items)
        self._rng: np.random.Generator = rng if rng is not None else np.random.default_rng()
        self._spinboxes: dict[str, QSpinBox] = {}
        self._items_by_id: dict[str, MenuItem] = {}
        self._selected_items: list[MenuItem] = []

        self.setWindowTitle(f"Đặt món — Bàn {table_id}")
        self.setModal(True)
        self.resize(580, 480)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(8)

        # Header
        header_label = QLabel(f"Chọn món cho Bàn {table_id}")
        header_label.setStyleSheet("font-size: 15px; font-weight: bold;")
        root_layout.addWidget(header_label)

        # Optional active-orders banner
        active_count = sum(
            1 for order in existing_orders if order.status != DishStatus.DELIVERED
        )
        if active_count > 0:
            banner = QLabel(
                f"Bàn đang có {active_count} món chưa giao — món mới sẽ được cộng dồn"
            )
            banner.setWordWrap(True)
            banner.setStyleSheet(
                "background-color: #FFF3CD; color: #856404; "
                "border: 1px solid #FFEEBA; border-radius: 4px; padding: 6px 8px;"
            )
            root_layout.addWidget(banner)

        # Category tabs
        self.tabs = QTabWidget()
        self._populate_tabs()
        root_layout.addWidget(self.tabs, stretch=1)

        # Bottom summary + action bar
        bottom_bar = QHBoxLayout()
        bottom_bar.setSpacing(8)

        self.lbl_summary = QLabel("Đã chọn: 0 món")
        self.lbl_summary.setStyleSheet("font-weight: bold;")
        bottom_bar.addWidget(self.lbl_summary)
        bottom_bar.addStretch(1)

        self.btn_random = QPushButton("Random Order")
        self.btn_random.setEnabled(len(self._menu_items) > 0)
        self.btn_random.clicked.connect(self._on_random_order)
        bottom_bar.addWidget(self.btn_random)

        self.btn_confirm = QPushButton("Xác nhận đặt món")
        self.btn_confirm.setEnabled(False)
        self.btn_confirm.setDefault(True)
        self.btn_confirm.clicked.connect(self._on_confirm)
        bottom_bar.addWidget(self.btn_confirm)

        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.clicked.connect(self.reject)
        bottom_bar.addWidget(self.btn_cancel)

        root_layout.addLayout(bottom_bar)

    def _populate_tabs(self) -> None:
        """Create one scrollable tab per menu category."""
        grouped = group_menu_by_category(self._menu_items)
        for category, items in grouped.items():
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)

            container = QWidget()
            rows_layout = QVBoxLayout(container)
            rows_layout.setContentsMargins(8, 8, 8, 8)
            rows_layout.setSpacing(6)

            for item in items:
                self._items_by_id[item.id] = item
                rows_layout.addWidget(self._build_item_row(item))

            rows_layout.addStretch(1)
            scroll.setWidget(container)
            self.tabs.addTab(scroll, category)

    def _build_item_row(self, item: MenuItem) -> QWidget:
        """Build a single menu-item row with name, prep-time badge, and quantity spinbox."""
        row_widget = QFrame()
        row_widget.setFrameShape(QFrame.StyledPanel)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(8, 6, 8, 6)
        row_layout.setSpacing(8)

        name_label = QLabel(item.name)
        name_label.setWordWrap(True)
        row_layout.addWidget(name_label, stretch=1)

        prep_badge = QLabel(f"{item.prep_time:.1f}s")
        prep_badge.setAlignment(Qt.AlignCenter)
        prep_badge.setStyleSheet(
            "background-color: #E9ECEF; color: #495057; "
            "border-radius: 4px; padding: 2px 6px; font-size: 11px;"
        )
        row_layout.addWidget(prep_badge)

        spin = QSpinBox()
        spin.setRange(0, 10)
        spin.setValue(0)
        spin.setFixedWidth(60)
        spin.valueChanged.connect(self._update_summary)
        self._spinboxes[item.id] = spin
        row_layout.addWidget(spin)

        return row_widget

    def _update_summary(self) -> None:
        """Update the selected count label and confirm button state."""
        total = sum(spin.value() for spin in self._spinboxes.values())
        self.lbl_summary.setText(f"Đã chọn: {total} món")
        self.btn_confirm.setEnabled(total > 0)

    def _on_random_order(self) -> None:
        """Pick 1..4 random menu items and accept immediately."""
        if not self._menu_items:
            return
        count = int(self._rng.integers(1, 5))
        indices = self._rng.integers(0, len(self._menu_items), size=count)
        self._selected_items = [self._menu_items[int(idx)] for idx in indices]
        self.accept()

    def _on_confirm(self) -> None:
        """Collect selected items from spinboxes and accept the dialog."""
        selected: list[MenuItem] = []
        for item_id, spin in self._spinboxes.items():
            qty = spin.value()
            if qty > 0:
                selected.extend([self._items_by_id[item_id]] * qty)
        self._selected_items = selected
        self.accept()

    def selected_items(self) -> list[MenuItem]:
        """Return the list of selected MenuItem objects."""
        return list(self._selected_items)
