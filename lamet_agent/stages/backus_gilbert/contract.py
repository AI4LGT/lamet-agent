"""Manifest contract for Backus-Gilbert reconstruction jobs."""

from __future__ import annotations

import math

from lamet_agent.contract import CheckContext, Depends, Issue, Recommends, Source, Value, stage_job_rules
from lamet_agent.stages.backus_gilbert.ask import rho as recommend_rho
from lamet_agent.stages.backus_gilbert.ask import xc_bg as recommend_xc_bg
from lamet_agent.stages.backus_gilbert.ask import zmax as recommend_zmax


def _positive_int(value: int) -> bool:
    return not isinstance(value, bool) and value > 0


def _positive(value: float) -> bool:
    return not isinstance(value, bool) and math.isfinite(value) and value > 0


def _positive_list(value: list) -> bool:
    return bool(value) and all(isinstance(item, (int, float)) and not isinstance(item, bool) and item > 0
                               for item in value)


PARAM_RULES = (
    Depends("", "pz", physics="Longitudinal momentum in units of 2 pi / L; the Ioffe time is nu = z * Pz."),
    Value("pz", int, physics="Positive integer momentum, e.g. 3 for Pz = 3 * 2 pi / 32.", validator=_positive_int),
    Depends("", "spatial_extent", physics="Spatial lattice extent L; one momentum unit is 2 pi / L."),
    Value("spatial_extent", int, physics="Positive integer extent.", validator=_positive_int),
    Recommends("", "x_min", default=-1.0, physics="Lower end of the x grid of the reconstruction."),
    Value("x_min", (int, float), physics="Finite x value.", validator=math.isfinite),
    Recommends("", "x_max", default=1.0, physics="Upper end of the x grid of the reconstruction."),
    Value("x_max", (int, float), physics="Finite x value.", validator=math.isfinite),
    Recommends("", "x_count", default=201, physics="Number of x points, including both ends."),
    Value("x_count", int, physics="At least two points.", validator=lambda value: value >= 2),
    Recommends("", "zmax_min", default=7,
               physics="Smallest zmax offered to the model; candidates run up to the last z."),
    Value("zmax_min", int, physics="Positive integer z/a.", validator=_positive_int),
    Recommends("", "xc_bg_candidates", default=[2.0, 3.0, 4.0],
               physics="Kernel integration supports offered to the model."),
    Value("xc_bg_candidates", list, physics="Positive values.", validator=_positive_list),
    Recommends("", "rho_candidates", default=[1e-4, 1e-3, 1e-2], physics="Regulator values offered to the model."),
    Value("rho_candidates", list, physics="Positive values.", validator=_positive_list),
    Recommends("", "input_imag_sign", default=1,
               physics="Factor applied to Im f(nu) before the reconstruction; +1 uses the renormalized input "
               "unchanged, as in BG_mode.py."),
    Value("input_imag_sign", int, physics="+1 or -1.", validator=lambda value: value in (1, -1)),
    Recommends("", "compare_reference", default=False,
               physics="Overlay the reference f(x) of input 'reference' on additional comparison plots."),
    Value("compare_reference", bool, physics="Switch for the reference comparison."),
    Recommends("", "reference_zmax", default=9,
               physics="Which reference curve the results are compared with: <group>/<gpd>/zmax<n>; 9 is the "
               "published choice of arXiv:2209.05373 (z_max = 9a, Fig. 13)."),
    Value("reference_zmax", int, physics="Positive integer z/a present in the reference file.",
          validator=lambda value: value > 0),
    Recommends("", "reference_group", default="quasi",
               physics="Group of the reference file holding <gpd>/zmax<n>/{x, value, error} (build_reference.py)."),
    Value("reference_group", str, physics="HDF5 group name; empty for the file root."),
    Depends("", "zmax", physics="Largest z/a used. Omit it to let the model choose.", null_hook=recommend_zmax),
    Value("zmax", int, physics="Positive integer z/a.", validator=_positive_int),
    Depends("", "xc_bg", physics="Kernel integration support. Omit it to let the model choose.",
            null_hook=recommend_xc_bg),
    Value("xc_bg", (int, float), physics="Positive support.", validator=_positive),
    Depends("", "rho", physics="Backus-Gilbert regulator. Omit it to let the model choose.", null_hook=recommend_rho),
    Value("rho", (int, float), physics="Positive regulator.", validator=_positive),
)

INPUT_RULES = (
    Depends("", "data", physics="Renormalized H and E with dims (gpd, flavor, z), z/a = 0, 1, 2, ..."),
    Source("data", physics="An earlier job (e.g. the RI/MOM renormalization) or a NetCDF artifact."),
    Recommends("", "reference", default=None,
               physics="Optional HDF5 file with reference f(x): <gpd>/zmax<n>/{x, value, error} (dat_to_hdf5.py)."),
    Value("reference", (str, dict), physics="External-file object of the reference results."),
    Source("reference", physics="An external HDF5 file.", allow_job=False),
)

JOB_RULES = stage_job_rules(PARAM_RULES, INPUT_RULES)


def check_support(context: CheckContext) -> list[Issue]:
    params = context.params
    reach = max(abs(float(params.get("x_min", -1.0))), abs(float(params.get("x_max", 1.0))))
    candidates = [params["xc_bg"]] if isinstance(params.get("xc_bg"), (int, float)) else \
        params.get("xc_bg_candidates", [2.0, 3.0, 4.0])
    if any(float(value) <= reach for value in candidates):
        return [Issue("xc_bg_candidates", f"every xc_bg must exceed the largest |x| = {reach}",
                      "The reconstruction is only defined for |x| below the kernel support xc_bg.")]
    if float(params.get("x_min", -1.0)) >= float(params.get("x_max", 1.0)):
        return [Issue("x_max", "must be larger than x_min", "The x grid runs from x_min to x_max.")]
    return []


def check_reference(context: CheckContext) -> list[Issue]:
    if context.params.get("compare_reference") is True and context.inputs.get("reference") in (None, {}):
        return [Issue("compare_reference", "compare_reference is true but no 'reference' input is given",
                      "The comparison overlays the f(x) stored in the reference file.")]
    return []


CHECKS = (check_support, check_reference)
