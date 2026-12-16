"""Recommend a measured-separation cutoff for a Backus–Gilbert job."""

import json
from pathlib import Path

import gvar as gv
import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.stages.fourier_transform.physics import bg_lattice_coordinates, load_data


def recommend_zmax(context: ToolContext, session: LlmSession) -> int:
    data = load_data(context.inputs["input"])
    if "gpd" in data.dims and context.params.get("gpd_component", "all") != "all":
        data = data.at("gpd", context.params["gpd_component"])
    if "flavor" in data.dims and context.params.get("gpd_flavor", "all") != "all":
        data = data.at("flavor", context.params["gpd_flavor"])
    z = bg_lattice_coordinates(data)
    mode = str(context.manifest["metadata"]["sample_error_mode"])
    real, imag = (component.average(mode) for component in (data.real, data.imag))
    signal = np.hypot(gv.mean(real), gv.mean(imag))
    error = np.hypot(gv.sdev(real), gv.sdev(imag))
    ratio = np.divide(signal, error, out=np.full_like(signal, np.nan, dtype=float), where=error > 0)
    columns = np.moveaxis(ratio, data.dims.index("z"), -1).reshape(-1, len(z)).T
    quality = [float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else None for col in columns]
    schema = {
        "type": "object",
        "properties": {"zmax": {"type": "integer", "minimum": 1, "maximum": int(z[-1])}},
        "required": ["zmax"],
        "additionalProperties": False,
    }
    response = session.complete(
        label="Backus–Gilbert cutoff recommendation",
        user_message=json.dumps({
            "z_over_a": z.tolist(), "median_signal_to_error": quality,
            "xc_bg": context.params["xc_bg"], "rho": context.params["rho"],
        }),
        response_schema={"name": "backus_gilbert_cutoff", "schema": schema},
        ask_prompt_key="backus_gilbert_parameters_ask",
        ask_prompt=Path(__file__).with_name("prompt.md").read_text(encoding="utf-8"),
    )
    if response.structured is None:
        raise RuntimeError("Backus–Gilbert recommendation returned no structured response")
    cutoff = response.structured["zmax"]
    if type(cutoff) is not int or not 1 <= cutoff <= int(z[-1]):
        raise ValueError("Backus–Gilbert cutoff must be a measured positive integer z/a")
    return cutoff
