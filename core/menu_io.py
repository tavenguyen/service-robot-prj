"""Menu JSON I/O, schema validation, and category grouping."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core.models import MenuItem


class MenuFormatError(ValueError):
    """Raised when a menu JSON payload has an invalid schema or value."""


def _as_mapping(obj: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise MenuFormatError(f"Expected object for {context}, got {type(obj).__name__}")
    return obj


def _as_non_empty_str(mapping: Mapping[str, Any], key: str, context: str) -> str:
    if key not in mapping:
        raise MenuFormatError(f"Missing required field '{key}' in {context}")
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        raise MenuFormatError(
            f"Field '{key}' in {context} must be a non-empty string, got {val!r}"
        )
    return val


def _as_positive_float(mapping: Mapping[str, Any], key: str, context: str) -> float:
    if key not in mapping:
        raise MenuFormatError(f"Missing required field '{key}' in {context}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise MenuFormatError(
            f"Field '{key}' in {context} must be a number, got {type(val).__name__}"
        )
    result = float(val)
    if not math.isfinite(result) or result <= 0.0:
        raise MenuFormatError(
            f"Field '{key}' in {context} must be finite and > 0, got {val!r}"
        )
    return result


def menu_from_dict(data: Mapping[str, Any]) -> list[MenuItem]:
    """Deserialize and validate a menu mapping into a list of MenuItem objects."""
    root = _as_mapping(data, "menu root")
    if "items" not in root:
        raise MenuFormatError("Missing required field 'items' in menu root")
    raw_items = root["items"]
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        raise MenuFormatError("Field 'items' in menu root must be a non-empty list")

    items: list[MenuItem] = []
    seen_ids: set[str] = set()
    for idx, raw_item in enumerate(raw_items):
        ctx = f"items[{idx}]"
        item_map = _as_mapping(raw_item, ctx)
        item_id = _as_non_empty_str(item_map, "id", ctx)
        if item_id in seen_ids:
            raise MenuFormatError(f"Duplicate menu item id {item_id!r} in {ctx}")
        seen_ids.add(item_id)

        name = _as_non_empty_str(item_map, "name", ctx)
        category = _as_non_empty_str(item_map, "category", ctx)
        prep_time = _as_positive_float(item_map, "prep_time", ctx)

        try:
            items.append(
                MenuItem(
                    id=item_id,
                    name=name,
                    category=category,
                    prep_time=prep_time,
                )
            )
        except ValueError as exc:
            raise MenuFormatError(f"Invalid {ctx}: {exc}") from exc

    return items


def menu_to_dict(items: Sequence[MenuItem]) -> dict[str, Any]:
    """Serialize a sequence of MenuItem objects into a JSON-compatible dict."""
    return {
        "items": [
            {
                "id": item.id,
                "name": item.name,
                "category": item.category,
                "prep_time": float(item.prep_time),
            }
            for item in items
        ]
    }


def load_menu(path: Path | str = "config/menu.json") -> list[MenuItem]:
    """Read and parse a menu from a UTF-8 JSON file."""
    source = Path(path)
    raw_text = source.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MenuFormatError(f"Malformed JSON in {source}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise MenuFormatError(f"Top-level JSON in {source} must be an object")
    return menu_from_dict(data)


def group_menu_by_category(items: Sequence[MenuItem]) -> dict[str, list[MenuItem]]:
    """Group menu items by category while preserving category and item order."""
    grouped: dict[str, list[MenuItem]] = {}
    for item in items:
        grouped.setdefault(item.category, []).append(item)
    return grouped
