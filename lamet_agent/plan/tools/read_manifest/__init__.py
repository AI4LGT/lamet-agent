"""Read the current in-memory manifest."""

from __future__ import annotations

from typing import Any, Mapping

from .._schema import OFFSET, object_schema

PARAMETERS = object_schema({"path": {"type": "string"}, "offset": OFFSET})


def run(state: Any, arguments: Mapping[str, Any]) -> dict[str, Any]:
    path = arguments.get("path", "")
    if not isinstance(path, str):
        return {"ok": False, "error": "path must be a JSON Pointer string"}
    return state.read_page(path, arguments.get("offset", 0))
