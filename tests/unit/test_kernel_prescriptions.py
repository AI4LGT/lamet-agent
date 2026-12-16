"""Every matching kernel must stay on the plus prescription it was built for.

The two prescriptions are not interchangeable: the column-sum one is second order
and smooth, but cannot reproduce the MSbar counterterm whose ``int_0^2`` tail leaves
any finite y grid; the row-wise ksi integral does reproduce it, but is first order and
puts grid-scale noise on the hybrid Wilson-line term. Moving a kernel to the other
builder is silent -- the matrix stays finite and the report reads normally -- so the
assignment is pinned here.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest

import lamet_agent.kernels.implementation as implementation
from lamet_agent.kernels import list_kernel_ids, load_kernel

COLUMN_PLUS = frozenset(
    {
        "quark_da_cg_gtg5_hybrid_nlo",
        "quark_da_cg_gtg5_ratio_nlo",
        "quark_da_cg_gzg5_hybrid_nlo",
        "quark_da_cg_gzg5_ratio_nlo",
        "quark_da_gi_gtg5_hybrid_nlo_lrr",
        "quark_da_gi_gtg5_hybrid_nlo",
        "quark_da_gi_gtg5_ratio_nlo",
        "quark_da_gi_gzg5_hybrid_nlo_lrr",
        "quark_da_gi_gzg5_hybrid_nlo",
        "quark_da_gi_gzg5_ratio_nlo",
        "quark_pdf_cg_gt_hybrid_nlo",
        "quark_pdf_cg_gt_hybrid_nlo_rgr_re",
        "quark_pdf_cg_gt_ratio_nlo",
        "quark_pdf_cg_gtg5_hybrid_nlo",
        "quark_pdf_cg_gtg5_hybrid_nlo_rgr_re",
        "quark_pdf_cg_gtg5_ratio_nlo",
        "quark_pdf_cg_gtgpg5_hybrid_nlo",
        "quark_pdf_cg_gtgpg5_hybrid_nlo_rgr_re",
        "quark_pdf_cg_gtgpg5_msbar_nlo",
        "quark_pdf_cg_gtgpg5_msbar_nlo_rgr_im",
        "quark_pdf_cg_gtgpg5_ratio_nlo",
        "quark_pdf_cg_gz_hybrid_nlo",
        "quark_pdf_cg_gz_hybrid_nlo_rgr_re",
        "quark_pdf_cg_gz_ratio_nlo",
        "quark_pdf_cg_gzg5_hybrid_nlo",
        "quark_pdf_cg_gzg5_hybrid_nlo_rgr_re",
        "quark_pdf_cg_gzg5_ratio_nlo",
        "quark_pdf_gi_gt_hybrid_nlo_lrr",
        "quark_pdf_gi_gt_hybrid_nlo",
        "quark_pdf_gi_gt_hybrid_nnlo",
        "quark_pdf_gi_gt_ratio_nlo",
        "quark_pdf_gi_gtg5_hybrid_nlo_lrr",
        "quark_pdf_gi_gtg5_hybrid_nlo",
        "quark_pdf_gi_gtg5_ratio_nlo",
        "quark_pdf_gi_gtgpg5_hybrid_nlo_lrr",
        "quark_pdf_gi_gtgpg5_hybrid_nlo",
        "quark_pdf_gi_gtgpg5_ratio_nlo",
        "quark_pdf_gi_gz_hybrid_nlo_lrr",
        "quark_pdf_gi_gz_hybrid_nlo",
        "quark_pdf_gi_gz_ratio_nlo",
        "quark_pdf_gi_gzg5_hybrid_nlo_lrr",
        "quark_pdf_gi_gzg5_hybrid_nlo",
        "quark_pdf_gi_gzg5_ratio_nlo",
    }
)

# MSbar only: Eq. (2.14)'s 1/(2|1-ksi|) is plus-prescribed over ksi in [0, 2] alone, and
# that tail leaves the y grid, so the subtraction has to be the ksi integral rather than
# a column sum. CG transversity is absent because MSbar equals the ratio kernel there.
ROW_PLUS = frozenset(
    {
        "quark_pdf_cg_gt_msbar_nlo",
        "quark_pdf_cg_gt_msbar_nlo_rgr_im",
        "quark_pdf_cg_gtg5_msbar_nlo",
        "quark_pdf_cg_gtg5_msbar_nlo_rgr_im",
        "quark_pdf_cg_gz_msbar_nlo",
        "quark_pdf_cg_gz_msbar_nlo_rgr_im",
        "quark_pdf_cg_gzg5_msbar_nlo",
        "quark_pdf_cg_gzg5_msbar_nlo_rgr_im",
    }
)

GENERAL_RGR = frozenset(
    [
        "quark_pdf_cg_gt_hybrid_nlo_rgr",
        "quark_pdf_cg_gt_msbar_nlo_rgr",
        "quark_pdf_cg_gt_ratio_nlo_rgr",
        "quark_pdf_cg_gz_hybrid_nlo_rgr",
        "quark_pdf_cg_gz_msbar_nlo_rgr",
        "quark_pdf_cg_gz_ratio_nlo_rgr",
        "quark_pdf_gi_gt_hybrid_nlo_rgr",
        "quark_pdf_gi_gt_ratio_nlo_rgr",
        "quark_pdf_gi_gz_hybrid_nlo_rgr",
        "quark_pdf_gi_gz_ratio_nlo_rgr",
        "quark_pdf_gi_gt_hybrid_nnlo_rgr",
        "quark_pdf_gi_gt_hybrid_nlo_rgr_lrr",
        "quark_pdf_gi_gt_hybrid_nnlo_rgr_lrr",
    ]
)

BUILDERS = ("build_matching_matrix_column_plus", "build_matching_matrix_row_plus")

THRESHOLD_RGR = frozenset({"quark_pdf_gi_gt_hybrid_nlo_rgr_tr", "quark_pdf_gi_gt_hybrid_nnlo_rgr_tr",
                           "quark_pdf_gi_gt_hybrid_nlo_rgr_lrr_tr", "quark_pdf_gi_gt_hybrid_nnlo_rgr_lrr_tr"})

# These GPD kernels build their own matrices instead of calling the generic
# builders instrumented below. Hybrid and ratio integrate a common finite
# window with a cutoff. RI/MOM subtracts each full-grid column sum.
GPD_MATRIX_KERNELS = frozenset({
    "quark_gpd_gi_gt_hybrid_nlo",
    "quark_gpd_gi_gt_ratio_nlo",
    "quark_gpd_gi_gt_ri_mom_nlo",
})


def _builders_used(kernel_id: str, grid: np.ndarray) -> set[str]:
    used: set[str] = set()
    originals = {name: getattr(implementation, name) for name in BUILDERS}

    def spy(name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> Any:
            used.add(name)
            return originals[name](*args, **kwargs)

        return record

    for name in BUILDERS:
        setattr(implementation, name, spy(name))
    try:
        kernel = load_kernel(kernel_id)
        arguments: dict[str, Any] = {"momentum_gev": 2.0, "scale_gev": 2.0}
        if "zs_fm" in inspect.signature(kernel).parameters:
            arguments["zs_fm"] = 0.3
        kernel(grid, grid, **arguments)
    finally:
        for name, original in originals.items():
            setattr(implementation, name, original)
    return used


def test_every_kernel_declares_one_plus_prescription() -> None:
    assert not COLUMN_PLUS & ROW_PLUS
    assert set(list_kernel_ids()) == (
        COLUMN_PLUS | ROW_PLUS | GENERAL_RGR | THRESHOLD_RGR | GPD_MATRIX_KERNELS | {"tmdwf_gi_unlo"}
    )


def test_gpd_ratio_matches_the_zero_switch_limit_of_hybrid() -> None:
    x_in = np.array([-0.8, -0.6, -0.3, 0.0, 0.3, 0.5, 0.8])
    x_out = np.array([-0.23, 0.05, 0.38])
    parameters = {"momentum_gev": 2.0, "scale_gev": 2.0, "skewness": 0.3}
    ratio = load_kernel("quark_gpd_gi_gt_ratio_nlo")
    hybrid = load_kernel("quark_gpd_gi_gt_hybrid_nlo")
    np.testing.assert_allclose(
        ratio(x_out, x_in, **parameters),
        hybrid(x_out, x_in, zs_fm=1e-10, **parameters),
        rtol=0.0,
        atol=1e-9,
    )


@pytest.mark.parametrize("kernel_id", sorted(COLUMN_PLUS | ROW_PLUS))
def test_kernel_stays_on_its_plus_prescription(kernel_id: str) -> None:
    expected = "build_matching_matrix_row_plus" if kernel_id in ROW_PLUS else "build_matching_matrix_column_plus"
    grid = np.linspace(-1.0, 1.0, 9) + 1.0 / 8
    assert _builders_used(kernel_id, grid) == {expected}
