"""Return the current page of validator issues."""

from __future__ import annotations

from typing import Any, Mapping

from .._schema import OFFSET, object_schema

PARAMETERS = object_schema({"offset": OFFSET})


def run(state: Any, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {"ok": True, **state.issue_page(arguments.get("offset", 0))}
