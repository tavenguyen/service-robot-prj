"""Unit tests for core.menu_io, config/menu.json, and runtime models in core.models."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from core.menu_io import (
    MenuFormatError,
    group_menu_by_category,
    load_menu,
    menu_from_dict,
    menu_to_dict,
)
from core.models import (
    CircleObstacle,
    DishOrder,
    DishStatus,
    MenuItem,
    Person,
    PersonState,
    PlannerType,
    Point2D,
    RobotState,
)

CATEGORY_PREP_RANGES: dict[str, tuple[float, float]] = {
    "Tráng miệng & Đồ uống": (2.0, 4.5),
    "Khai vị & Gỏi": (5.5, 9.0),
    "Canh & Món rau": (5.5, 10.0),
    "Món nước, Cơm & Lẩu": (3.5, 19.0),
    "Món chính": (10.0, 15.5),
}


def test_load_default_menu_and_round_trip() -> None:
    items = load_menu("config/menu.json")
    assert len(items) == 26

    ids = [item.id for item in items]
    assert len(set(ids)) == 26

    categories = {item.category for item in items}
    assert categories == set(CATEGORY_PREP_RANGES.keys())

    for item in items:
        low, high = CATEGORY_PREP_RANGES[item.category]
        assert low <= item.prep_time <= high, (
            f"{item.id} prep_time={item.prep_time} outside [{low}, {high}]"
        )

    serialized = menu_to_dict(items)
    round_tripped = menu_from_dict(serialized)
    assert round_tripped == items


def test_group_menu_by_category_preserves_order_and_counts() -> None:
    items = load_menu("config/menu.json")
    grouped = group_menu_by_category(items)

    expected_categories = [
        "Khai vị & Gỏi",
        "Món chính",
        "Canh & Món rau",
        "Món nước, Cơm & Lẩu",
        "Tráng miệng & Đồ uống",
    ]
    assert list(grouped.keys()) == expected_categories
    assert tuple(len(grouped[cat]) for cat in expected_categories) == (5, 6, 4, 4, 7)

    flattened = [item for cat in expected_categories for item in grouped[cat]]
    assert flattened == items


def test_load_menu_error_cases(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_menu(missing)

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{bad json", encoding="utf-8")
    with pytest.raises(MenuFormatError):
        load_menu(malformed)

    non_object = tmp_path / "list.json"
    non_object.write_text("[]", encoding="utf-8")
    with pytest.raises(MenuFormatError):
        load_menu(non_object)


@pytest.mark.parametrize(
    "payload",
    [
        "not a mapping",
        {},
        {"items": []},
        {"items": "not a list"},
        {"items": ["not a dict"]},
        {"items": [{"id": "", "name": "Pho", "category": "Main", "prep_time": 5.0}]},
        {"items": [{"id": "pho", "name": "   ", "category": "Main", "prep_time": 5.0}]},
        {"items": [{"id": "pho", "name": "Pho", "category": "", "prep_time": 5.0}]},
        {"items": [{"id": "pho", "name": "Pho", "category": "Main", "prep_time": True}]},
        {"items": [{"id": "pho", "name": "Pho", "category": "Main", "prep_time": False}]},
        {"items": [{"id": "pho", "name": "Pho", "category": "Main", "prep_time": -1.0}]},
        {"items": [{"id": "pho", "name": "Pho", "category": "Main", "prep_time": 0.0}]},
        {"items": [{"id": "pho", "name": "Pho", "category": "Main", "prep_time": float("nan")}]},
        {
            "items": [
                {"id": "dup", "name": "Item 1", "category": "Cat", "prep_time": 2.0},
                {"id": "dup", "name": "Item 2", "category": "Cat", "prep_time": 3.0},
            ]
        },
    ],
)
def test_menu_from_dict_rejects_invalid_payloads(payload: object) -> None:
    with pytest.raises(MenuFormatError):
        menu_from_dict(payload)  # type: ignore[arg-type]


def test_runtime_enums() -> None:
    assert len(RobotState) == 9
    assert len(DishStatus) == 6
    assert len(PersonState) == 5
    assert len(PlannerType) == 2
    assert PlannerType.ASTAR.value == "A*"
    assert PlannerType.DIJKSTRA.value == "Dijkstra"


def test_menu_item_immutability_and_validation() -> None:
    item = MenuItem(id="tra_da", name="Trà đá", category="Tráng miệng & Đồ uống", prep_time=2.0)
    with pytest.raises(AttributeError):
        item.prep_time = 3.0  # type: ignore[misc]

    with pytest.raises(ValueError):
        MenuItem(id="", name="Trà đá", category="Drink", prep_time=2.0)
    with pytest.raises(ValueError):
        MenuItem(id="tra_da", name="Trà đá", category="Drink", prep_time=0.0)
    with pytest.raises(ValueError):
        MenuItem(id="tra_da", name="Trà đá", category="Drink", prep_time=math.inf)


def test_dish_order_lifecycle_and_ui_status_text() -> None:
    item = MenuItem(id="pho_bun", name="Phở bò", category="Món nước, Cơm & Lẩu", prep_time=10.5)
    order = DishOrder.from_menu_item(order_id=1, table_id=3, item=item)

    assert order.id == 1
    assert order.table_id == 3
    assert order.menu_item_id == "pho_bun"
    assert order.dish_name == "Phở bò"
    assert order.category == "Món nước, Cơm & Lẩu"
    assert order.prep_time == pytest.approx(10.5)
    assert order.remaining_prep_time == pytest.approx(10.5)
    assert order.status == DishStatus.PENDING_PICKUP
    assert order.assigned_robot_id is None
    assert order.ui_status_text() == "Chờ nhận order"

    # advance_cooking does nothing until status is COOKING
    assert order.advance_cooking(1.0) is False
    assert order.remaining_prep_time == pytest.approx(10.5)

    order.status = DishStatus.ORDER_COLLECTED
    assert order.ui_status_text() == "Chờ nhận order"
    assert order.advance_cooking(1.0) is False

    order.status = DishStatus.COOKING
    assert order.advance_cooking(2.1) is False
    assert order.remaining_prep_time == pytest.approx(8.4)
    assert order.ui_status_text() == "Đang nấu (9s)"

    assert order.advance_cooking(8.4) is True
    assert order.remaining_prep_time == pytest.approx(0.0)
    assert order.status == DishStatus.READY_FOR_DELIVERY
    assert order.ui_status_text() == "Chờ giao"

    order.status = DishStatus.IN_TRANSIT
    assert order.ui_status_text() == "Đang giao"

    order.status = DishStatus.DELIVERED
    assert order.ui_status_text() == "Đã giao"

    with pytest.raises(ValueError):
        order.advance_cooking(-0.5)


def test_person_properties_and_validation() -> None:
    p_entering = Person(id="P1", x=1.5, y=2.5, state=PersonState.ENTERING)
    assert p_entering.position == Point2D(1.5, 2.5)
    assert p_entering.is_dynamic_obstacle is True
    assert p_entering.is_active is True

    p_exiting = Person(id="P2", x=3.0, y=4.0, state=PersonState.EXITING)
    assert p_exiting.is_dynamic_obstacle is True
    assert p_exiting.is_active is True

    for state in (PersonState.SEATED_WAITING, PersonState.EATING):
        p_seated = Person(id="P3", x=5.0, y=6.0, state=state)
        assert p_seated.is_dynamic_obstacle is False
        assert p_seated.is_active is True

    p_exited = Person(id="P4", x=7.0, y=8.0, state=PersonState.EXITED)
    assert p_exited.is_dynamic_obstacle is False
    assert p_exited.is_active is False

    p_roaming = Person(id="R1", x=2.0, y=2.0, state=PersonState.EXITED, is_roaming=True)
    assert p_roaming.is_dynamic_obstacle is True
    assert p_roaming.is_active is True

    with pytest.raises(ValueError):
        Person(id=" ", x=0.0, y=0.0)
    with pytest.raises(ValueError):
        Person(id="P5", x=0.0, y=0.0, radius=0.0)


def test_circle_obstacle_frozen_and_validation() -> None:
    obs = CircleObstacle(x=1.0, y=2.0, radius=0.25)
    assert obs.x == pytest.approx(1.0)
    assert obs.y == pytest.approx(2.0)
    assert obs.radius == pytest.approx(0.25)

    with pytest.raises(AttributeError):
        obs.radius = 0.5  # type: ignore[misc]

    with pytest.raises(ValueError):
        CircleObstacle(x=math.nan, y=0.0, radius=0.25)
    with pytest.raises(ValueError):
        CircleObstacle(x=0.0, y=0.0, radius=0.0)
