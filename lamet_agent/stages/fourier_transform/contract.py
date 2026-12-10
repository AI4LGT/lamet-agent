"""Manifest contract for Fourier transformation."""

from __future__ import annotations

import math
import re
from typing import Literal

from lamet_agent.contract import (
    CheckContext,
    Depends,
    Issue,
    List,
    Provides,
    Recommends,
    Source,
    Suggests,
    Value,
    _scope_rules,
    stage_job_rules,
)
from lamet_agent.stages._priors import valid_prior_overrides
from lamet_agent.stages.fourier_transform.ask import zmax_fm as recommend_zmax_fm
from lamet_agent.stages.fourier_transform.ask import zmin_fm as recommend_zmin_fm


def _positive(value: int | float) -> bool:
    return math.isfinite(value) and value > 0


def _finite(value: int | float) -> bool:
    return math.isfinite(value)


def _nonnegative(value: int | float) -> bool:
    return math.isfinite(value) and value >= 0


def _valid_grid(value: object) -> bool:
    if isinstance(value, list):
        return bool(value) and all(
            isinstance(left, (int, float))
            and not isinstance(left, bool)
            and isinstance(right, (int, float))
            and not isinstance(right, bool)
            and right > left
            for left, right in zip(value, value[1:])
        )
    if not isinstance(value, dict) or set(value) != {"start", "stop", "num"}:
        return False
    return (
        isinstance(value["start"], (int, float))
        and not isinstance(value["start"], bool)
        and isinstance(value["stop"], (int, float))
        and not isinstance(value["stop"], bool)
        and value["stop"] > value["start"]
        and isinstance(value["num"], int)
        and not isinstance(value["num"], bool)
        and value["num"] > 1
    )


def _nonempty(value: list[object]) -> bool:
    return len(value) > 0


def _unit_interval(value: int | float) -> bool:
    return math.isfinite(value) and 0 <= value <= 1


def _safe_systematics_id(value: str) -> bool:
    return bool(re.fullmatch(r"[a-z][a-z0-9_]*", value))


def _nonzero(value: int) -> bool:
    return value != 0


# ruff: disable[E501]
# fmt: off
TAIL_RULES = (
    Recommends("", "priors", physics="Optional named tail-prior overrides shared by all ranges and LA/NLA models; missing parameters retain the fixed defaults and unused names are ignored.", default={}),
    Value("priors", dict, physics="Each override is a gvar string such as 1.0(0.3), with a physical-parameter mean and a positive sdev in the bounded internal coordinate, preserving the existing tail-prior convention. Names include A2, phi2, Lambda and n, not positional u indices.", validator=valid_prior_overrides),
    Depends("tmdwf", "tmdwf_projection", physics="Select the midpoint component before endpoint rotation."),
    Value("tmdwf.tmdwf_projection", Literal["real", "imag"], physics="Two paired jobs retain the complex TMDWF."),
    Depends("tmdwf", "negative_z", physics="Explicit negative-z convention of the midpoint amplitude."),
    Value("tmdwf.negative_z", Literal["even_both_notebook"], physics="Both midpoint components are assumed even."),
    Provides("", "tmdwf", "$.metadata.target_observable", physics="Explicit reuse of the native DA tail for each real even midpoint component at fixed transverse separation."),
    Depends("tmdwf", "tmdwf_profile", physics="Requires two separately prepared midpoint components; this is a tail ansatz choice, not DA matching."),
    Value("tmdwf.tmdwf_profile", Literal["pion_da_components"], physics="Fit each even midpoint component with the existing light-light DA tail. Supply real_projection to the imaginary job to publish the complex quasi-TMDWF."),
    Depends("", "quasi_y_ls", physics="Dimensionless quasi momentum-fraction grid y for P_z/(2 pi hbar c) sum_z w_z exp(+i y P_z z/(hbar c)) h(z), with z and w_z in fm and full endpoint weights on a uniform grid; it becomes the downstream matching input grid, so its range and spacing set numerical coverage but add no lattice information."),
    Depends("", "zmin_fm", physics="Candidate lower separations for the long-distance tail fit in fm; positive-z data with zmin <= z <= zmax constrain the tail, and one common range is selected from the sample-average data before resample fits.", null_hook=recommend_zmin_fm),
    Depends("", "zmax_fm", physics="Candidate upper separations of measured data entering the tail fit in fm; varying zmax tests the balance between large-|z| asymptotic validity and deteriorating lattice signal, independently of the later extension endpoint.", null_hook=recommend_zmax_fm),
    Recommends("", "tail_window_step_offset", physics="Shifts every zmin_fm by this many intervals on the measured physical z grid while keeping zmax_fm fixed. Zero uses the original window. For GPD, every effective lower boundary after this shift must be at least 0.5 fm.", default=0),
    Depends("", "smooth", physics="Connection of measured/interpolated data to the fitted tail: linear ramps the data weight from one at selected zmin to zero at selected zmax; none assigns unit data weight through requested zmax_ext_fm and tail weight beyond it, so only a rounded-up outer grid point can use the tail."),
    Depends("", "zmax_ext_fm", physics="Requested maximum |z| in fm for the finite Fourier sum; it must cover the input and fit boundaries, while the actual endpoint is rounded to the nearest input-grid step."),
    Depends("", "scheme_scan", physics="Tail-model scan combining LA/NLA orders and internal-coordinate posterior-prior scales after one sample-average range is selected; q_min guides range and best-model choices, while model averaging uses all numerically valid finite-logGBF candidates."),
    Provides("", "da", "$.metadata.target_observable", physics="For target_observable=da, enables midpoint phase/symmetry projection and ordered endpoint flavor classes used to constrain meson-DA tail amplitudes; these controls do not apply to PDF or GPD jobs."),
    Provides("", "gpd", "$.metadata.target_observable", physics="For target_observable=gpd, enables paired-flow Hermitian completion for non-forward matrix elements and the phase/endpoint convention selected by phase_transfer_gpd."),
    Recommends("gpd", "phase_transfer_gpd", physics="Selects the endpoint convention used before Hermitian pairing of exchanged positive-z flows: mid_at_0 applies opposite half-transfer phases, barpsi_at_0 applies no phase transfer, and psi_at_0 conjugates the exchanged ordering; all produce one explicit signed-z input for the Fourier kernel.", default="mid_at_0"),
    Depends("da", "phase_transfer_da", physics="For a meson DA, optionally rotates h(z) by exp(+i P_z z/(2 hbar c)), projects onto the real midpoint-symmetric channel, and rotates back before tail fitting and Fourier transformation; false retains the input complex samples."),
    Depends("da", "psi1_flavor_class", physics="Light/heavy class of the first ordered meson endpoint psi1; together with psi2 it selects charge-conjugation relations for light-light tails or the amplitude removed by a light-heavy ordering."),
    Depends("da", "psi2_flavor_class", physics="Light/heavy class of the second ordered endpoint psi2; swapping psi1 and psi2 swaps which endpoint amplitude is constrained for an asymmetric heavy-light meson."),
    Depends("scheme_scan", "order", physics="Asymptotic truncations compared at the selected range: LA retains the leading large-|z| structure, while NLA adds the next inverse-distance contribution and its fit parameters."),
    Depends("scheme_scan", "sector", physics="The transform needs a partonic sector: quark-PDF/GPD sectors select the configured signed-x projections, while full retains the complete complex result; DA permits only full."),
    Depends("scheme_scan", "Lambda0_gev", physics="Fixed nonnegative infrared offset in exp[-(Lambda+Lambda0)|z|/(hbar c)], with Lambda fitted; it changes the tail decay parameterization, not the perturbative matching scale."),
    Depends("scheme_scan", "posterior_prior_error_scale", physics="Positive multipliers of sample-average posterior widths in the bounded internal fit coordinates, with a 1e-8 floor, used to define resample-fit priors; multiple values form separate tail candidates and test regularization sensitivity."),
    Depends("scheme_scan", "model_average", physics="At a fixed tail range, false publishes the single LA/NLA and prior-width model selected from the sample-average data and applies that same model to every resample; true forms normalized exp(logGBF-max(logGBF)) weighted means over all numerically valid candidates, without Q filtering or an explicit between-model variance term."),
    Recommends("scheme_scan", "q_min", physics="Preferred lsqfit-Q threshold for sample-average range selection and the non-averaged center model choice; after the recommendation budget is exhausted, publication falls back to the numerically valid center model with maximum Q.", default=0.05),
    Recommends("scheme_scan", "max_schemes", physics="Computational cap on the deterministic model-zmin-zmax candidates used for sample-average range selection; it does not limit order/prior models refitted after the range is fixed.", default=200),
    List("zmin_fm", "zmin", physics="Nonempty ordered lower-bound candidates in fm; authored order is retained for reproducible Cartesian pairing, while the measured coordinate grid and zmin < zmax determine admissibility.", validator=_nonempty),
    List("zmax_fm", "zmax", physics="Nonempty ordered upper-bound candidates in fm, paired with admissible lower bounds to test how much measured long-distance information constrains the tail.", validator=_nonempty),
    List("scheme_scan.order", "order", physics="At least one asymptotic truncation is required; authored order fixes reproducible construction and labeling of the LA/NLA candidate set.", validator=_nonempty),
    List("scheme_scan.posterior_prior_error_scale", "width", physics="At least one posterior-width multiplier is required; authored order is retained when constructing and labeling tail-model candidates.", validator=_nonempty),
    Value("quasi_y_ls", (list, dict), physics="A strictly increasing dimensionless y grid, given explicitly or by start/stop/num; density controls Fourier and matching quadrature resolution but does not add lattice information.", validator=_valid_grid),
    Value("zmin_fm.zmin", (int, float), physics="Each lower tail boundary is a finite nonnegative distance in fm and must match a measured nonnegative z coordinate after any z-grid offset.", validator=_nonnegative),
    Value("zmax_fm.zmax", (int, float), physics="Each upper tail boundary is a finite positive distance in fm on the measured z grid and must exceed the retained lower boundary.", validator=_positive),
    Value("tail_window_step_offset", int, physics="Signed count of measured z-grid intervals. For consecutive displacements along (1,1,0), each interval is sqrt(2) times a_s."),
    Value("smooth", Literal["linear", "none"], physics="linear blends data and tail over [selected zmin,selected zmax]; none keeps data weight one for |z| <= requested zmax_ext_fm and uses the tail only at any rounded-up outer endpoint."),
    Value("zmax_ext_fm", (int, float), physics="Finite positive requested extent in fm that covers the input and all fit candidates; the represented largest |z| is the nearest input-spacing multiple.", validator=_positive),
    Value("scheme_scan.order.order", Literal["LA", "NLA"], physics="LA/NLA truncation within the GI or CG tail family selected by upstream gfix provenance: LA keeps the leading structure and NLA adds the next inverse-|z| term."),
    Value("scheme_scan.sector", Literal["sea", "valence", "singlet", "full"], physics="'sea', 'valence', and 'singlet' select the corresponding quark combination, while 'full' keeps both complex channels; sea is available only for GPD, whose non-full projection is applied after the signed-y transform, while DA allows only full."),
    Value("scheme_scan.Lambda0_gev", (int, float), physics="Finite nonnegative offset in GeV added to the fitted decay rate, making the suppression exponent (Lambda+Lambda0_gev)|z|/(hbar c).", validator=_nonnegative),
    Value("scheme_scan.posterior_prior_error_scale.width", (int, float), physics="Finite positive multiplier of bounded-internal-coordinate posterior widths; zero and negative values are rejected.", validator=_positive),
    Value("scheme_scan.model_average", bool, physics="false publishes the window-selected LA/NLA and prior-width model for every resample; true forms per-resample evidence-weighted means over valid models, without Q filtering or a separate between-model variance term."),
    Value("scheme_scan.q_min", (int, float), physics="Preferred threshold in [0,1] for the chi-square upper-tail probability Q; a numerically valid maximum-Q center model may be published below it after recommendation retries are exhausted, and evidence averaging does not apply it.", validator=_unit_interval),
    Value("scheme_scan.max_schemes", int, physics="Positive number of ordered model-and-range candidates retained for sample-average range selection; it bounds cost without changing any evaluated tail formula.", validator=_positive),
    Value("da.phase_transfer_da", bool, physics="true applies midpoint phase rotation, real-channel symmetry projection, and inverse rotation before extension; false leaves the complex coordinate-space samples unchanged."),
    Value("da.psi1_flavor_class", Literal["light", "heavy"], physics="Ordered light/heavy mass class of psi1; it changes allowed DA tail amplitudes, not the Fourier kernel."),
    Value("da.psi2_flavor_class", Literal["light", "heavy"], physics="Independent light/heavy mass class of psi2, completing the ordered endpoint assignment for light-light, light-heavy, heavy-light, or heavy-heavy tail constraints."),
    Value("gpd.phase_transfer_gpd", Literal["mid_at_0", "barpsi_at_0", "psi_at_0"], physics="'mid_at_0' multiplies primary and exchanged positive-z flows by opposite exp(+-i Delta P_z z/(2 hbar c)) phases; 'barpsi_at_0' leaves both unchanged; 'psi_at_0' conjugates and exchanges their endpoint ordering before explicit signed-z completion."),
)

INPUT_RULES = (
    Recommends("", "real_projection", physics="For a TMDWF imaginary projection, combine with its paired real Fourier output.", default=None),
    Value("real_projection", str, physics="Earlier native real-projection Fourier job ID."),
    Depends("", "input", physics="One coordinate-space matrix element on a nonnegative-z or signed-z grid supplies the resampled signal and provenance; PDF/DA nonnegative data use real-even/imaginary-odd completion, while a non-forward GPD can use an exchanged-flow partner for explicit signed-z completion."),
    Recommends("", "hermitian_partner", physics="Optional exchanged-flow input for a non-forward GPD; its source and sink momenta are reversed relative to input so Hermiticity supplies the negative-z branch.", default=None),
    Value("hermitian_partner", (str, dict), physics="Upstream job id or external-file object for the exchanged GPD flow; the data must share ensemble, resampling, fm z grid, and compatible samples with input."),
    Source("input", physics="The input may reference an upstream renormalization job or an external file obeying the same coordinate-space data and metadata contract."),
)

SYSTEMATICS_RULES = (
    Recommends("", "defaults", physics="Optional common values inherited by Fourier systematic variants, avoiding repeated authoring without changing the central jobs.", default={}),
    Recommends("", "variants", physics="Optional tail-window variations; each clones every central Fourier job with a distinct nonzero shift of zmin in measured z-grid intervals.", default=[]),
    Value("defaults", dict, physics="Object of shared variant fields applied before variant-specific values, so an explicit variant value remains authoritative."),
    List("variants", "variant", physics="For each central job, authored variant order fixes the relative order of its clones; central-job order remains outermost, and each id determines its suffix and downstream label order."),
    Suggests("", "defaults", "variants.variant", physics="Missing fields in each Fourier variant are supplied from defaults before the concrete shifted-window job is generated."),
    Depends("variants.variant", "id", physics="Stable label identifying the tail-window variation in generated job IDs, artifacts, and systematics provenance."),
    Depends("variants.variant", "tail_window_step_offset", physics="Nonzero signed shift applied to every central zmin_fm as offset times the measured z-grid spacing, while zmax_fm and all other Fourier parameters remain unchanged."),
    Value("variants.variant.id", str, physics="Lowercase identifier beginning with a letter and containing only letters, digits, or underscores, suitable for reproducible job suffixes.", validator=_safe_systematics_id),
    Value("variants.variant.tail_window_step_offset", int, physics="Nonzero integer count of measured z-grid intervals; positive and negative values move the tail-fit onset later or earlier in |z|.", validator=_nonzero),
)
# fmt: on
# ruff: enable[E501]


def check_tail_ranges(context: CheckContext) -> Issue | None:
    physics = "Tail ranges must be positive, ordered, and contained in the transform extent."
    lower = context.params.get("zmin_fm")
    upper = context.params.get("zmax_fm")
    if not isinstance(lower, list) or not isinstance(upper, list):
        return None
    extent = context.params["zmax_ext_fm"]
    if any(value > extent for value in [*lower, *upper]):
        return Issue("zmax_ext_fm", "must contain every tail candidate range", physics)
    if lower and upper and any(left >= max(upper) for left in lower):
        return Issue("zmin_fm", "every lower candidate needs an authored upper candidate above it", physics)
    return None


def check_observable_sector(context: CheckContext) -> Issue | None:
    scan = context.params.get("scheme_scan")
    if scan is None:
        return None
    observable = str(context.manifest["metadata"]["target_observable"]).lower()
    if observable in {"da", "tmdwf"} and scan["sector"] != "full":
        return Issue(
            "scheme_scan.sector",
            "must be full for a DA",
            "The migrated DA transform retains the full complex distribution.",
        )
    if observable == "pdf" and scan["sector"] == "sea":
        return Issue(
            "scheme_scan.sector",
            "must be valence, singlet, or full for a PDF",
            "The PDF transform has no standalone sea projection; sea is a GPD-only sector.",
        )
    return None


PARAM_RULES = (
    Recommends(
        "", "strategy", physics="Select fitted collinear tails or the measured TMD transform.", default="tail_fit"
    ),
    Value("strategy", Literal["tail_fit", "tmd"], physics="TMD uses direct or tapered measured data."),
    Provides("", "tail_fit", "strategy", physics="Existing fitted-tail Fourier workflow."),
    Provides("", "tmd", "strategy", physics="TMD wave functions and beam functions have explicit geometry."),
    *_scope_rules("tail_fit", TAIL_RULES),
    Depends("tmd", "observable", physics="Select the centered WF or valence PDF Fourier convention."),
    Value("tmd.observable", Literal["tmdwf", "tmdpdf"], physics="The job observable determines the Fourier shift."),
    Recommends(
        "tmd",
        "quasi_y_ls",
        physics="Momentum-fraction grid for the measured Fourier sum.",
        default={"start": -1.0, "stop": 2.0, "num": 301},
    ),
    Value("tmd.quasi_y_ls", (list, dict), physics="Increasing finite momentum-fraction grid.", validator=_valid_grid),
    Recommends("tmd", "projection", default="real_even",
               physics="real_even retains the centered WF or valence PDF; hermitian keeps both fitted PDF channels."),
    Value("tmd.projection", Literal["real_even", "hermitian"],
          physics="Hermitian PDF reflection gives Re(h) cos + Im(h) sin and requires both input components."),
    Recommends("tmd", "taper_start", physics="PDF longitudinal site at which the linear taper starts.", default=13),
    Recommends(
        "tmd", "taper_stop", physics="PDF longitudinal site at which the linear taper reaches zero.", default=20
    ),
    Value(
        "tmd.taper_start",
        int,
        physics="Nonnegative site index, independent of physical lattice spacing.",
        validator=_nonnegative,
    ),
    Value("tmd.taper_stop", int, physics="Positive site index delimiting the Fourier signal.", validator=_positive),
)


def check_tmd(context: CheckContext) -> Issue | None:
    if context.params.get("strategy") != "tmd":
        return None
    if context.params.get("projection", "real_even") == "hermitian" and context.params["observable"] != "tmdpdf":
        return Issue("projection", "hermitian requires observable='tmdpdf'",
                     "The centered WF keeps its real projection.")
    if context.params["taper_start"] >= context.params["taper_stop"]:
        return Issue("taper_stop", "must exceed taper_start", "The taper must have a positive extent.")
    if context.manifest["metadata"]["target_observable"] != "tmd":
        return Issue("observable", "TMD Fourier jobs require target_observable='tmd'", "Explicit observable routing.")
    return None


JOB_RULES = stage_job_rules(PARAM_RULES, INPUT_RULES)

CHECKS = (check_tail_ranges, check_observable_sector, check_tmd)


def check_systematics(context: CheckContext) -> list[Issue]:
    variants = context.params["variants"]
    labels = [variant["id"] for variant in variants]
    offsets = [variant["tail_window_step_offset"] for variant in variants]
    issues = []
    if len(set(labels)) != len(labels):
        issues.append(Issue("variants", "ids must be unique", "Every variation creates one job suffix."))
    if len(set(offsets)) != len(offsets):
        issues.append(
            Issue("variants", "tail-window offsets must be unique", "Duplicate shifts create duplicate analyses.")
        )
    return issues


SYSTEMATICS_CHECKS = (check_systematics,)
