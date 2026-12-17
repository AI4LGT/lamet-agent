"""Wilson HDF5 loading preserves table coordinates and fixed-center fits."""

import hashlib

import h5py
import numpy as np
import pytest

from lamet_agent.stages.renormalization._wilson_factor import wilson_factor
from lamet_agent.stages.renormalization._wilson_io import GROUP, load_wilson, parse_text


def table(tmp_path):
    rng = np.random.default_rng(21)
    indices = np.indices((12, 3, 26, 11))
    length = indices[2]
    values = 1.2 * np.exp(-0.08 * length) * (1 + 0.2 * np.exp(-0.3 * length))
    values *= rng.normal(1, 0.02, values.shape)
    data = np.column_stack([100 + indices[0].ravel(), indices[1].ravel(), indices[2].ravel(),
                            indices[3].ravel(), values.ravel()])
    path = tmp_path / "wilson.txt"
    np.savetxt(path, data, fmt=["%d", "%d", "%d", "%d", "%.17g"])
    h5 = tmp_path / "combined.h5"
    with h5py.File(h5, "w") as handle:
        group = handle.create_group(GROUP)
        group.attrs["sample_kind"] = "raw_configuration"
        group.attrs["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        group["raw"] = values
        group["configuration"] = np.arange(100, 112)
        group["direction"] = np.arange(3)
        group["length_lattice"] = np.arange(26)
        group["b_perp_lattice"] = np.arange(11)
    return path, h5, values


def test_wilson_hdf5_matches_text_values_and_provenance(tmp_path):
    path, h5, expected = table(tmp_path)
    values, provenance = load_wilson(h5)
    np.testing.assert_array_equal(values, expected)
    assert provenance["source_sha256"] == load_wilson(path)[1]["source_sha256"]


def test_wilson_hdf5_produces_identical_fixed_center_factors(tmp_path):
    path, h5, _ = table(tmp_path)
    cfg = {"b": 1, "a_fm": 0.1053, "L": 6, "ZO": 0.92208, "fit_start": 5, "fit_stop": 20,
           "priors": {"c": [0, 10], "E": [0, 10], "c1": [10, 10], "delta_E": [1, 1]}, "svdcut": 1e-8}
    text, text_diag = wilson_factor(path, cfg, 20)
    stored, h5_diag = wilson_factor(h5, cfg, 20)
    np.testing.assert_array_equal(stored.values, text.values)
    np.testing.assert_array_equal(stored.values, np.broadcast_to(stored.values[0], stored.values.shape))
    assert stored.attrs["factor_uncertainty"] == "fixed_central_value_not_propagated"
    assert stored.attrs["wilson_error_estimator"] == "leave_one_out_jackknife"
    assert h5_diag["fit_mode"] == "single_mean_fit_with_diagonal_errors"
    assert h5_diag["parameters"] == text_diag["parameters"]
    assert h5_diag["Q"] == text_diag["Q"]


def test_wilson_rejects_bad_row_order_or_hdf5_coordinates(tmp_path):
    path, h5, _ = table(tmp_path)
    lines = path.read_text().splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    with pytest.raises(ValueError, match="axis order"):
        parse_text("\n".join(lines).encode())
    with h5py.File(h5, "a") as handle:
        handle[GROUP + "/direction"][0] = 1
    with pytest.raises(ValueError, match="coordinate mismatch"):
        load_wilson(h5)
