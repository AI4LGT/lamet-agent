"""Manifest contract for nucleon GPD ratio, plateau, amplitude decomposition and H/E jobs."""

from __future__ import annotations

import math

from lamet_agent.contract import CheckContext, Depends, Issue, Recommends, Source, Value, stage_job_rules
from lamet_agent.stages.gpd_decomposition.ask import tau_cut as recommend_tau_cut


def _positive_int(value: int) -> bool:
    return not isinstance(value, bool) and value > 0


def _positive_float(value: float) -> bool:
    return not isinstance(value, bool) and math.isfinite(value) and value > 0


PARAM_RULES = (
    Depends("", "tsep", physics="Source-sink separation in lattice units; the 3pt tau axis must hold tau = 0..tsep."),
    Value("tsep", int, physics="Positive integer source-sink separation.", validator=_positive_int),
    Depends(
        "",
        "tau_cut",
        physics=(
            "Symmetric plateau cut: every ratio is averaged over tau in [tau_cut, tsep - tau_cut] with "
            "inverse-variance weights. Omit it to let the model choose from the ratio evidence."
        ),
        null_hook=recommend_tau_cut,
    ),
    Value("tau_cut", int, physics="At least one, leaving two or more insertion times.", validator=_positive_int),
    Depends("", "lattice_spacing_fm", physics="Lattice spacing in fm for the decomposition kinematics."),
    Value("lattice_spacing_fm", (int, float), physics="Positive lattice spacing.", validator=_positive_float),
    Depends("", "spatial_extent", physics="Spatial lattice extent L; one momentum unit is 2 pi / L."),
    Value("spatial_extent", int, physics="Positive integer extent.", validator=_positive_int),
    Depends("", "nucleon_mass_lattice", physics="Nucleon mass in lattice units used by the kinematic coefficients."),
    Value("nucleon_mass_lattice", (int, float), physics="Positive nucleon mass a*m_N.", validator=_positive_float),
    Recommends("", "stout", default=5, physics="Stout-smearing level of the Wilson line stored in the input file."),
    Recommends(
        "",
        "i_phase_correction",
        default=False,
        physics=(
            "Multiply proj4/g0, proj5/g0 and proj13/g1-g3 by i (the oper step of the reference MEs.py). "
            "Whether a data set needs it is tested by the phase_check diagnostic: at z = 0 the amplitudes "
            "must be real."
        ),
    ),
    Value("i_phase_correction", bool, physics="Whether to apply the i phase to the listed channels."),
    Recommends(
        "",
        "amplitude_phase",
        default=True,
        physics=(
            "Reference phase.py convention applied to the amplitudes before averaging: A -> conj(A) * "
            "exp(-i s z (Pf_z - Pi_z) pi / L), s = +1 for z+ and -1 for z-. At zero skewness only the "
            "conjugation remains, which flips the sign of Im H and Im E."
        ),
    ),
    Value("amplitude_phase", bool, physics="Whether to apply the phase.py amplitude convention."),
    Recommends(
        "",
        "flavors",
        default=["u-d", "u+d"],
        physics="Flavor combinations to analyse and publish, a nonempty subset of ['u-d', 'u+d'].",
    ),
    Value(
        "flavors",
        list,
        physics="Nonempty list without repetitions, drawn from 'u-d' and 'u+d'.",
        validator=lambda value: bool(value) and len(set(value)) == len(value)
        and all(item in ("u-d", "u+d") for item in value),
    ),
    Recommends(
        "",
        "compare_reference",
        default=False,
        physics="Overlay the reference H and E (input 'reference') on the H and E figures and report the deviations.",
    ),
    Value("compare_reference", bool, physics="Switch for the reference comparison."),
    Recommends(
        "",
        "reference_key",
        default="quasi/P3_Q2_{gpd}_{flavor}",
        physics="Dataset path in the reference file; {gpd} becomes H or E and {flavor} u-d or u+d.",
    ),
    Value("reference_key", str, physics="Template containing {gpd} and {flavor}.",
          validator=lambda value: "{gpd}" in value and "{flavor}" in value),
    Recommends(
        "",
        "reference_imag_sign",
        default=-1,
        physics="Factor applied to the reference imaginary part to bring it to this stage's sign convention.",
    ),
    Value("reference_imag_sign", int, physics="+1 or -1.", validator=lambda value: value in (1, -1)),
    Recommends(
        "",
        "plot_all_plateaus",
        default=True,
        physics="Draw ratio-versus-tau figures for every case, flavor, direction and channel in plots/plateau/.",
    ),
    Value("plot_all_plateaus", bool, physics="Whether to draw the full set of plateau figures."),
    Recommends(
        "",
        "he_definition",
        default="lorentz_invariant",
        physics=(
            "Quasi-GPD definition: 'lorentz_invariant' (Eqs. (41)-(42) of arXiv:2209.05373, HE.py "
            "Lorentz_invariant) or 'standard' (HE.py standard, gamma0-based)."
        ),
    ),
    Value(
        "he_definition",
        str,
        physics="One of 'lorentz_invariant' or 'standard'.",
        validator=lambda value: value in ("lorentz_invariant", "standard"),
    ),
    Value("stout", int, physics="Nonnegative smearing step.", validator=lambda value: value >= 0),
)

INPUT_RULES = (
    Depends("", "data", physics="Standardized HDF5 file with conf_list, 2pt_sink and per-case 3pt/2pt_source data."),
    Recommends(
        "",
        "reference",
        default=None,
        physics="Optional HDF5 file with reference H and E (sample, z, re/im) to overlay when compare_reference is on.",
    ),
    Value("reference", (str, dict), physics="External-file object of the reference H/E results."),
    Source("reference", physics="An external HDF5 file with reference H and E.", allow_job=False),
    Source(
        "data",
        physics="An external standardized HDF5 file (layout in notes/nucleon_gpd_decomposition.md).",
        allow_job=False,
    ),
)

JOB_RULES = stage_job_rules(PARAM_RULES, INPUT_RULES)


def check_plateau_window(context: CheckContext) -> list[Issue]:
    tsep, tau_cut = context.params.get("tsep"), context.params.get("tau_cut")
    if not isinstance(tsep, int) or not isinstance(tau_cut, int) or isinstance(tau_cut, bool):
        return []
    if tsep - 2 * tau_cut < 1:
        return [
            Issue(
                "tau_cut",
                f"tau_cut={tau_cut} leaves fewer than two insertion times for tsep={tsep}",
                "The plateau window [tau_cut, tsep - tau_cut] needs at least two tau points.",
            )
        ]
    return []


def check_reference(context: CheckContext) -> list[Issue]:
    if context.params.get("compare_reference") is True and context.inputs.get("reference") in (None, {}):
        return [
            Issue(
                "compare_reference",
                "compare_reference is true but no 'reference' input is given",
                "The comparison overlays the H and E stored in the reference file.",
            )
        ]
    return []


CHECKS = (check_plateau_window, check_reference)
