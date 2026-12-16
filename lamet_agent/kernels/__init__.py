"""Lexical discovery of matching kernels.

Public kernel ids are immediate non-private Python file stems.  There is no
registry or metadata object; ``load_kernel`` imports exactly the requested file.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping


_SAFE_TOKEN = re.compile(r"[a-z][a-z0-9]*")
_SAFE_SCHEME = re.compile(r"(?:[a-z][a-z0-9]*|ri_mom)")
_VALID_GAUGES = frozenset({"gi", "cg"})
_VALID_SCHEMES = frozenset({"ratio", "hybrid", "msbar", "ri_mom"})
_VALID_RESUMMATIONS = frozenset({"", "rgr", "lrr", "rgr_lrr", "rgr_tr", "rgr_lrr_tr"})


def _root(root: str | Path | None) -> Path:
    return Path(root).expanduser().resolve() if root is not None else Path(__file__).parent.resolve()


def list_kernel_ids(root: str | Path | None = None) -> list[str]:
    """Return paired public kernel implementation/document stems."""
    directory = _root(root)
    return sorted(
        path.stem
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix == ".py"
        and path.name != "__init__.py"
        and not path.stem.startswith("z_msbar_")
        and path.stem.isidentifier()
        and (directory / f"{path.stem}.md").is_file()
    )


def matching_kernel_id(
    attrs: Mapping[str, Any],
    *,
    order: str,
    resummation: str = "",
) -> str:
    """Build one matching kernel id from upstream provenance and stage choices."""
    parton = attrs.get("parton")
    observable = attrs.get("target_observable", attrs.get("observable"))
    gauge = attrs.get("gfix")
    operator = attrs.get("kernel_operator", attrs.get("operator"))
    scheme = attrs.get("renormalization_scheme")
    values = {
        "parton": parton,
        "observable": observable,
        "gfix": gauge,
        "kernel_operator": operator,
        "renormalization_scheme": scheme,
        "order": order,
    }
    for name, value in values.items():
        pattern = _SAFE_SCHEME if name == "renormalization_scheme" else _SAFE_TOKEN
        if not isinstance(value, str) or not pattern.fullmatch(value.strip().lower()):
            raise ValueError(f"matching provenance '{name}' must be a lowercase-safe token")
    parton = str(parton).strip().lower()
    observable = str(observable).strip().lower()
    gauge = str(gauge).strip().lower()
    operator = str(operator).strip().lower()
    scheme = str(scheme).strip().lower()
    order = str(order).strip().lower()
    resummation = str(resummation).strip().lower()
    if observable == "gpd" and str(attrs.get("polarization", "unpolarized")).strip().lower() != "unpolarized":
        raise ValueError("available GPD matching kernels support unpolarized vector data only")
    if (
        observable == "gpd"
        and parton == "quark"
        and gauge == "gi"
        and operator == "gt"
        and scheme == "hybrid"
        and float(attrs.get("xi", float("nan"))) == 0.0
    ):
        observable = "pdf"
    if gauge not in _VALID_GAUGES:
        raise ValueError(f"matching provenance gfix must be 'gi' or 'cg', got {gauge!r}")
    if scheme not in _VALID_SCHEMES:
        raise ValueError(f"matching scheme is not supported: {scheme!r}")
    if scheme == "ri_mom":
        if (parton, observable, gauge, operator) != ("quark", "gpd", "gi", "gt") or float(
            attrs.get("xi", float("nan"))
        ) != 0.0:
            raise ValueError("RI/MOM GPD matching supports quark GI gamma-t inputs at xi=0 only")
        if order != "nlo" or resummation:
            raise ValueError("RI/MOM GPD matching supports order='nlo' with empty resummation only")
        return "quark_gpd_gi_gt_ri_mom_nlo"
    if order not in {"nlo", "nnlo"}:
        raise ValueError(f"matching order is not supported: {order!r}; use 'nlo' or 'nnlo'")
    if order == "nnlo" and (parton, observable, gauge, operator, scheme) != (
        "quark",
        "pdf",
        "gi",
        "gt",
        "hybrid",
    ):
        raise ValueError("NNLO is available only for the GI gamma-t hybrid nonsinglet quark PDF")
    if order == "nnlo" and resummation not in {"", "rgr", "rgr_lrr", "rgr_tr", "rgr_lrr_tr"}:
        raise ValueError("NNLO supports fixed-order, rgr, rgr_lrr, rgr_tr or rgr_lrr_tr matching only")
    if resummation not in _VALID_RESUMMATIONS:
        raise ValueError(
            f"resummation must be '', 'rgr', 'lrr', 'rgr_lrr', 'rgr_tr', or 'rgr_lrr_tr', got {resummation!r}"
        )
    if resummation in {"rgr_tr", "rgr_lrr_tr"} and (parton, observable, gauge, operator, scheme) != (
        "quark", "pdf", "gi", "gt", "hybrid",
    ):
        raise ValueError("RGR+TR is available only for the GI gamma-t hybrid nonsinglet quark PDF")
    if resummation == "rgr_lrr" and (parton, observable, gauge, operator, scheme) != (
        "quark", "pdf", "gi", "gt", "hybrid",
    ):
        raise ValueError("Combined RGR+LRR is available only for the GI gamma-t hybrid nonsinglet quark PDF")
    tokens = [parton, observable, gauge, operator, scheme, order]
    if resummation:
        tokens.append(resummation)
    general_nonsinglet = parton == "quark" and observable == "pdf" and operator in {"gt", "gz"}
    if resummation in {"rgr", "rgr_lrr", "rgr_tr", "rgr_lrr_tr"} and general_nonsinglet:
        component = str(attrs.get("source_component", "")).strip().lower()
        if component not in {"re", "im", "both"}:
            raise ValueError("Nonsinglet RGR requires source_component='re', 'im', or 'both'")
    if resummation == "rgr" and not general_nonsinglet:
        source_component = str(attrs.get("source_component", "")).strip().lower()
        if source_component not in {"re", "im"}:
            raise ValueError(
                f"rgr kernels require upstream source_component='re' or 'im'; got {source_component or '<missing>'!r}"
            )
        tokens.append(source_component)
    return "_".join(tokens)


def _load_module(path: Path) -> ModuleType:
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
    name = f"_lamet_agent_kernel_{path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load kernel '{path.stem}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_kernel(kernel_id: str, root: str | Path | None = None) -> Any:
    """Load the exact public kernel stem and return its ``kernel`` callable."""
    if not isinstance(kernel_id, str) or not kernel_id or not kernel_id.isidentifier() or kernel_id.startswith("_"):
        raise ValueError("kernel_id must be an exact public filename stem")
    directory = _root(root)
    path = directory / f"{kernel_id}.py"
    if not path.is_file() or not (directory / f"{kernel_id}.md").is_file():
        raise ValueError(f"kernel '{kernel_id}' is not available")
    function = getattr(_load_module(path), "kernel", None)
    if not callable(function):
        raise TypeError(f"kernel file '{kernel_id}.py' must export kernel()")
    return function


def load_renormalization_kernel(kernel_id: str, root: str | Path | None = None) -> Any:
    """Load one explicit renormalization formula callable by filename stem."""
    if not isinstance(kernel_id, str) or not kernel_id or not kernel_id.isidentifier() or kernel_id.startswith("_"):
        raise ValueError("renormalization kernel_id must be an exact public filename stem")
    path = _root(root) / f"{kernel_id}.py"
    if not path.is_file():
        raise ValueError(f"renormalization kernel '{kernel_id}' is not available")
    module = importlib.import_module(f"{__package__}.{kernel_id}") if root is None else _load_module(path)
    function = getattr(module, "kernel", None)
    if not callable(function):
        raise TypeError(f"renormalization kernel file '{kernel_id}.py' must export kernel()")
    return function


def load_kernel_document(kernel_id: str, root: str | Path | None = None) -> str:
    """Read the formula document paired with an exact kernel filename stem."""
    if not isinstance(kernel_id, str) or not kernel_id or not kernel_id.isidentifier() or kernel_id.startswith("_"):
        raise ValueError("kernel_id must be an exact public filename stem")
    path = _root(root) / f"{kernel_id}.md"
    if not path.is_file():
        raise ValueError(f"kernel '{kernel_id}' has no formula document")
    document = path.read_text(encoding="utf-8").strip()
    if not document:
        raise ValueError(f"kernel '{kernel_id}' has an empty formula document")
    return document


__all__ = [
    "list_kernel_ids",
    "matching_kernel_id",
    "load_kernel",
    "load_renormalization_kernel",
    "load_kernel_document",
]
