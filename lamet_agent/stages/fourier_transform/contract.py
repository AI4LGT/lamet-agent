"""Manifest contract for Fourier transformation."""

from __future__ import annotations

import math
import re
from typing import Literal

import numpy as np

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
from lamet_agent.stages.fourier_transform.ask import bg_zmax as recommend_bg_zmax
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
RECONSTRUCTION_RULES = (
    Recommends("", "method", physics="Select the Fourier reconstruction algorithm; asymptotic_analysis retains the existing tail-fit pipeline, while backus_gilbert reconstructs directly from measured correlator samples.", default="asymptotic_analysis"),
    Value("method", Literal["asymptotic_analysis", "backus_gilbert"], physics="Opt in to the direct Backus-Gilbert reconstruction without an asymptotic tail fit."),
    Provides("", "asymptotic_analysis", "method", physics="Run the existing fitted-tail Fourier pipeline."),
    Provides("", "backus_gilbert", "method", physics="Run direct Backus-Gilbert reconstruction without tail-fit parameters."),
    Depends("backus_gilbert", "zmax", physics="Maximum nonnegative z/a entering the reconstruction; samples beyond it are excluded.", null_hook=recommend_bg_zmax),
    Value("backus_gilbert.zmax", int, physics="Positive maximum lattice separation entering Backus-Gilbert reconstruction.", validator=_positive),
    Recommends("backus_gilbert", "xc_bg", physics="Upper integration bound for the dimensionless x support of the BG resolution function.", default=3.0),
    Recommends("backus_gilbert", "rho", physics="Positive Tikhonov regulator in the BG moment matrix.", default=0.001),
    Recommends("backus_gilbert", "input_imag_sign", physics="Sign multiplying the measured imaginary part in the reference Backus-Gilbert sine contribution.", default=1),
    Value("backus_gilbert.input_imag_sign", Literal[-1, 1], physics="The sign multiplying Im h(z); 1 preserves the input imaginary part and reproduces the PR #46 Q200 reference route."),
    Value("backus_gilbert.xc_bg", (int, float), physics="Finite positive BG support endpoint in dimensionless x.", validator=_positive),
    Value("backus_gilbert.rho", (int, float), physics="Finite positive Tikhonov regulator.", validator=_positive),
    Depends("tmdwf", "tmdwf_projection", physics="Select the midpoint component before endpoint rotation."),
    Value("tmdwf.tmdwf_projection", Literal["real", "imag"], physics="Two paired jobs retain the complex TMDWF."),
    Depends("tmdwf", "negative_z", physics="Explicit negative-z convention of the midpoint amplitude."),
    Value("tmdwf.negative_z", Literal["even_both_notebook"], physics="Both midpoint components are assumed even."),
    Provides("", "tmdwf", "$.metadata.target_observable", physics="Explicit reuse of the native DA tail for each real even midpoint component at fixed transverse separation."),
    Depends("tmdwf", "tmdwf_profile", physics="Requires two separately prepared midpoint components; this is a tail ansatz choice, not DA matching."),
    Value("tmdwf.tmdwf_profile", Literal["pion_da_components"], physics="Fit each even midpoint component with the existing light-light DA tail. Supply real_projection to the imaginary job to publish the complex quasi-TMDWF."),
    Depends("asymptotic_analysis", "quasi_y_ls", physics="Dimensionless quasi momentum-fraction grid y for P_z/(2 pi hbar c) sum_z w_z exp(+i y P_z z/(hbar c)) h(z), with z and w_z in fm and full endpoint weights on a uniform grid; it becomes the downstream matching input grid, so its range and spacing set numerical coverage but add no lattice information."),
    Recommends("backus_gilbert", "quasi_y_ls", default={"start": -1.0, "stop": 1.0, "num": 200}, physics="Default even grid omits x=0 and supports RI/MOM; explicit grids remain supported."),
    Depends("backus_gilbert", "quasi_y_ls", physics="BG output momentum-fraction grid."),
    Depends("asymptotic_analysis", "zmin_fm", physics="Candidate lower separations for the long-distance tail fit in fm; positive-z data with zmin <= z <= zmax constrain the tail, and one common range is selected from the sample-average data before resample fits.", null_hook=recommend_zmin_fm),
    Depends("asymptotic_analysis", "zmax_fm", physics="Candidate upper separations of measured data entering the tail fit in fm; varying zmax tests the balance between large-|z| asymptotic validity and deteriorating lattice signal, independently of the later extension endpoint.", null_hook=recommend_zmax_fm),
    Recommends("asymptotic_analysis", "tail_window_step_offset", physics="Shifts every zmin_fm by this many intervals on the measured physical z grid while keeping zmax_fm fixed. Zero uses the original window. The effective lower bound is 0.5 fm unless a GPD explicitly sets gpd_min_zmin_fm.", default=0),
    Depends("asymptotic_analysis", "smooth", physics="Connection of measured/interpolated data to the fitted tail: linear ramps the data weight from one at selected zmin to zero at selected zmax; none assigns unit data weight through requested zmax_ext_fm and tail weight beyond it, so only a rounded-up outer grid point can use the tail."),
    Depends("asymptotic_analysis", "zmax_ext_fm", physics="Requested maximum |z| in fm for the finite Fourier sum; it must cover the input and fit boundaries, while the actual endpoint is rounded to the nearest input-grid step."),
    Depends("asymptotic_analysis", "scheme_scan", physics="Tail-model scan combining LA/NLA orders and internal-coordinate posterior-prior scales after one sample-average range is selected; q_min guides range and best-model choices, while model averaging uses all numerically valid finite-logGBF candidates."),
    Provides("asymptotic_analysis", "da", "$.metadata.target_observable", physics="For target_observable=da, enables midpoint phase/symmetry projection and ordered endpoint flavor classes used to constrain meson-DA tail amplitudes; these controls do not apply to PDF or GPD jobs."),
    Provides("", "gpd", "$.metadata.target_observable", physics="For target_observable=gpd, enables paired-flow Hermitian completion for non-forward matrix elements and the phase/endpoint convention selected by phase_transfer_gpd."),
    Recommends("gpd", "gpd_component", physics="Select one vector, axial or tensor form factor; all preserves an already single-lane or explicitly multidimensional input.", default="all"),
    Value("gpd.gpd_component", Literal["all", "H", "E", "Htilde", "Etilde", "HT", "ET", "HtildeT", "EtildeT"], physics="Optional GPD coordinate selected before the Fourier transform."),
    Recommends("gpd", "gpd_flavor", physics="Select one flavor lane when the input carries multiple GPD flavor combinations; all preserves an already single-lane or explicitly multidimensional input.", default="all"),
    Value("gpd.gpd_flavor", Literal["all", "u-d", "u+d"], physics="Optional flavor coordinate selected before the Fourier transform."),
    Provides("asymptotic_analysis", "gpd", "$.metadata.target_observable", physics="GPD tail-fit window."),
    Recommends("asymptotic_analysis.gpd", "gpd_min_zmin_fm", physics="Minimum effective onset of a GPD tail fit in fm, including systematic offsets; the default retains the shared 0.5 fm Fourier minimum.", default=0.5),
    Value("asymptotic_analysis.gpd.gpd_min_zmin_fm", (int, float), physics="Finite nonnegative lower bound in fm on the measured grid after a tail-window offset.", validator=lambda value: math.isfinite(value) and value >= 0),
    Recommends("asymptotic_analysis", "priors", physics="Optional named Gaussian overrides for the selected Fourier tail model.", default={}),
    Value("asymptotic_analysis.priors", dict, physics="Partial tail-parameter overrides using gvar strings; means use each physical parameter and widths use its existing bounded internal coordinate.", validator=valid_prior_overrides),
    Recommends("gpd", "phase_transfer_gpd", physics="Selects the endpoint convention used before Hermitian pairing of exchanged positive-z flows: mid_at_0 applies opposite half-transfer phases, barpsi_at_0 applies no phase transfer, and psi_at_0 conjugates the exchanged ordering; only the tail route completes negative z.", default="mid_at_0"),
    Depends("asymptotic_analysis.da", "phase_transfer_da", physics="For a meson DA, optionally rotates h(z) by exp(+i P_z z/(2 hbar c)), projects onto the real midpoint-symmetric channel, and rotates back before tail fitting and Fourier transformation; false retains the input complex samples."),
    Depends("asymptotic_analysis.da", "psi1_flavor_class", physics="Light/heavy class of the first ordered meson endpoint psi1; together with psi2 it selects charge-conjugation relations for light-light tails or the amplitude removed by a light-heavy ordering."),
    Depends("asymptotic_analysis.da", "psi2_flavor_class", physics="Light/heavy class of the second ordered endpoint psi2; swapping psi1 and psi2 swaps which endpoint amplitude is constrained for an asymmetric heavy-light meson."),
    Depends("asymptotic_analysis.scheme_scan", "order", physics="Asymptotic truncations compared at the selected range: LA retains the leading large-|z| structure, while NLA adds the next inverse-distance contribution and its fit parameters."),
    Depends("asymptotic_analysis.scheme_scan", "sector", physics="The transform needs a partonic sector: quark-PDF/GPD sectors select the configured signed-x projections, while full retains the complete complex result; DA permits only full."),
    Depends("asymptotic_analysis.scheme_scan", "Lambda0_gev", physics="Fixed nonnegative infrared offset in exp[-(Lambda+Lambda0)|z|/(hbar c)], with Lambda fitted; the total mass gap has a Gaussian 0.5 +/- 0.3 GeV prior and must be positive. Lambda may be negative if the offset is large; this is not the perturbative matching scale."),
    Depends("asymptotic_analysis.scheme_scan", "posterior_prior_error_scale", physics="Positive multipliers of sample-average posterior widths in the bounded internal fit coordinates, with a 1e-8 floor, used to define resample-fit priors; multiple values form separate tail candidates and test regularization sensitivity."),
    Depends("asymptotic_analysis.scheme_scan", "model_average", physics="At a fixed tail range, false publishes the single LA/NLA and prior-width model selected from the sample-average data and applies that same model to every resample; true forms normalized exp(logGBF-max(logGBF)) weighted means over all numerically valid candidates, without Q filtering or an explicit between-model variance term."),
    Recommends("asymptotic_analysis.scheme_scan", "q_min", physics="Preferred lsqfit-Q threshold for sample-average range selection and the non-averaged center model choice; after the recommendation budget is exhausted, publication falls back to the numerically valid center model with maximum Q.", default=0.05),
    Recommends("asymptotic_analysis.scheme_scan", "max_schemes", physics="Computational cap on the deterministic model-zmin-zmax candidates used for sample-average range selection; it does not limit order/prior models refitted after the range is fixed.", default=200),
    List("asymptotic_analysis.zmin_fm", "zmin", physics="Nonempty ordered lower-bound candidates in fm; authored order is retained for reproducible Cartesian pairing, while the measured coordinate grid and zmin < zmax determine admissibility.", validator=_nonempty),
    List("asymptotic_analysis.zmax_fm", "zmax", physics="Nonempty ordered upper-bound candidates in fm, paired with admissible lower bounds to test how much measured long-distance information constrains the tail.", validator=_nonempty),
    List("asymptotic_analysis.scheme_scan.order", "order", physics="At least one asymptotic truncation is required; authored order fixes reproducible construction and labeling of the LA/NLA candidate set.", validator=_nonempty),
    List("asymptotic_analysis.scheme_scan.posterior_prior_error_scale", "width", physics="At least one posterior-width multiplier is required; authored order is retained when constructing and labeling tail-model candidates.", validator=_nonempty),
    Value("quasi_y_ls", (list, dict), physics="A strictly increasing dimensionless y grid, given explicitly or by start/stop/num; density controls Fourier and matching quadrature resolution but does not add lattice information.", validator=_valid_grid),
    Value("asymptotic_analysis.zmin_fm.zmin", (int, float), physics="Each lower tail boundary is a finite nonnegative distance in fm and must match a measured nonnegative z coordinate after any z-grid offset; the effective minimum defaults to 0.5 fm.", validator=_nonnegative),
    Value("asymptotic_analysis.zmax_fm.zmax", (int, float), physics="Each upper tail boundary is a finite positive distance in fm on the measured z grid and must exceed the retained lower boundary.", validator=_positive),
    Value("asymptotic_analysis.tail_window_step_offset", int, physics="Signed count of measured z-grid intervals. For consecutive displacements along (1,1,0), each interval is sqrt(2) times a_s."),
    Value("asymptotic_analysis.smooth", Literal["linear", "none"], physics="linear blends data and tail over [selected zmin,selected zmax]; none keeps data weight one for |z| <= requested zmax_ext_fm and uses the tail only at any rounded-up outer endpoint."),
    Value("asymptotic_analysis.zmax_ext_fm", (int, float), physics="Finite positive requested extent in fm that covers the input and all fit candidates; the represented largest |z| is the nearest input-spacing multiple.", validator=_positive),
    Value("asymptotic_analysis.scheme_scan.order.order", Literal["LA", "NLA"], physics="LA/NLA truncation within the GI or CG tail family selected by upstream gfix provenance: LA keeps the leading structure and NLA adds the next inverse-|z| term."),
    Value("asymptotic_analysis.scheme_scan.sector", Literal["sea", "valence", "singlet", "full"], physics="'sea', 'valence', and 'singlet' select the corresponding quark combination, while 'full' keeps both complex channels; sea is available only for GPD, whose non-full projection is applied after the signed-y transform, while DA allows only full."),
    Value("asymptotic_analysis.scheme_scan.Lambda0_gev", (int, float), physics="Finite nonnegative offset in GeV added to the fitted decay rate, making the suppression exponent (Lambda+Lambda0_gev)|z|/(hbar c).", validator=_nonnegative),
    Value("asymptotic_analysis.scheme_scan.posterior_prior_error_scale.width", (int, float), physics="Finite positive multiplier of bounded-internal-coordinate posterior widths; zero and negative values are rejected.", validator=_positive),
    Value("asymptotic_analysis.scheme_scan.model_average", bool, physics="false publishes the window-selected LA/NLA and prior-width model for every resample; true forms per-resample evidence-weighted means over valid models, without Q filtering or a separate between-model variance term."),
    Value("asymptotic_analysis.scheme_scan.q_min", (int, float), physics="Preferred threshold in [0,1] for the chi-square upper-tail probability Q; a numerically valid maximum-Q center model may be published below it after recommendation retries are exhausted, and evidence averaging does not apply it.", validator=_unit_interval),
    Value("asymptotic_analysis.scheme_scan.max_schemes", int, physics="Positive number of ordered model-and-range candidates retained for sample-average range selection; it bounds cost without changing any evaluated tail formula.", validator=_positive),
    Value("asymptotic_analysis.da.phase_transfer_da", bool, physics="true applies midpoint phase rotation, real-channel symmetry projection, and inverse rotation before extension; false leaves the complex coordinate-space samples unchanged."),
    Value("asymptotic_analysis.da.psi1_flavor_class", Literal["light", "heavy"], physics="Ordered light/heavy mass class of psi1; it changes allowed DA tail amplitudes, not the Fourier kernel."),
    Value("asymptotic_analysis.da.psi2_flavor_class", Literal["light", "heavy"], physics="Independent light/heavy mass class of psi2, completing the ordered endpoint assignment for light-light, light-heavy, heavy-light, or heavy-heavy tail constraints."),
    Value("gpd.phase_transfer_gpd", Literal["mid_at_0", "barpsi_at_0", "psi_at_0"], physics="'mid_at_0' multiplies primary and exchanged positive-z flows by opposite exp(+-i Delta P_z z/(2 hbar c)) phases; 'barpsi_at_0' leaves both unchanged; 'psi_at_0' conjugates and exchanges their endpoint ordering before reconstruction."),
)

INPUT_RULES = (
    Recommends("", "real_projection", physics="For a TMDWF imaginary projection, combine with its paired real Fourier output.", default=None),
    Value("real_projection", str, physics="Earlier native real-projection Fourier job ID."),
    Depends("", "input", physics="One coordinate-space matrix element on a nonnegative-z or signed-z grid supplies the resampled signal and provenance; PDF/DA nonnegative data use real-even/imaginary-odd completion, while a non-forward GPD can use an exchanged-flow partner for explicit signed-z completion. For measured signed-z GPD input, phase_transfer_gpd records the source endpoint phase; if absent, the existing raw-input default is barpsi_at_0."),
    Recommends("", "hermitian_partner", physics="Exchanges source and sink momenta. At nonzero skewness, mid_at_0 averages exchanged unpolarized pion flows per replica for BG and asymptotic analysis. Omit for a single flow.", default=None),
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


def check_fourier_ranges(context: CheckContext) -> Issue | None:
    if context.params.get("method") == "backus_gilbert":
        grid = context.params.get("quasi_y_ls", [])
        if isinstance(grid, dict):
            reach = max(abs(float(grid["start"])), abs(float(grid["stop"])))
        else:
            reach = max(abs(float(value)) for value in grid)
        xc = float(context.params.get("xc_bg", 3.0))
        if xc < reach:
            return Issue(
                "xc_bg",
                f"must cover the largest |x| = {reach}",
                "Backus-Gilbert reconstruction is supported for |x| within the closed interval [-xc_bg, xc_bg].",
            )
        coefficient_grid = np.arange(0.005, xc + 0.006, 0.01)
        if int(reach / 0.01) + 1 >= coefficient_grid.size + 1:
            return Issue(
                "quasi_y_ls",
                f"requires BG interpolation indices through {int(reach / 0.01) + 1}, "
                f"but the coefficient grid has {coefficient_grid.size + 1} rows",
                "Every |x| must map to two available rows on the reference half-grid interpolation.",
            )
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
    *_scope_rules("tail_fit", RECONSTRUCTION_RULES),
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

CHECKS = (check_fourier_ranges, check_observable_sector, check_tmd)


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
