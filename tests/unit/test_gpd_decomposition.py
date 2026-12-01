"""Tests for the nucleon GPD ratio -> plateau -> amplitude -> H/E stage."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from lamet_agent.agent import create_session
from lamet_agent.data import EnsembleData
from lamet_agent.llm import _AssistantResponse
from lamet_agent.manifest import load_manifest
from lamet_agent.stages.gpd_decomposition import physics

FIXTURE = Path(__file__).parent / "fixtures" / "gpd-decomposition-reference.json"
LATTICE = {"lattice_spacing_fm": 0.093, "spatial_extent": 32, "nucleon_mass_lattice": 0.5}


# ----------------------------------------------------------------------------
# Physics against the reference scripts
# ----------------------------------------------------------------------------
def test_coefficients_match_non_zero_reference() -> None:
    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for entry in reference["non_zero"]:
        matrix = physics.coefficient_matrix(entry["kinematics"])
        np.testing.assert_allclose(matrix, np.asarray(entry["coefficients"]), rtol=1e-13, atol=1e-13)


def test_pall_kinematics_give_full_rank_decomposition() -> None:
    kin = physics.kinematics_gev((2, 0, 3), 3, **LATTICE)
    assert kin["Qx"] == pytest.approx(-2 * 2 * np.pi / (32 * 0.093) * physics.HBAR_C_GEV_FM)
    assert kin["Qz"] == 0
    assert np.linalg.matrix_rank(physics.coefficient_matrix(kin)) == 8


def test_he_coefficients_match_he_standard() -> None:
    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for entry in reference["he_standard"]:
        h, e = physics.he_coefficients(
            tuple(entry["source_momentum"]), entry["sink_pz"], spatial_extent=32, nucleon_mass_lattice=0.5,
            definition="standard",
        )
        # HE.py rounds 2 pi / 32 to 0.196350.
        np.testing.assert_allclose(h, entry["H"], rtol=2e-5, atol=1e-12)
        np.testing.assert_allclose(e, entry["E"], rtol=2e-5, atol=1e-12)


def test_lorentz_invariant_he_matches_he_script_and_paper() -> None:
    for q_perp, qz in (((2, 0), 0), ((1, 1), 2), ((2, 2), -1)):
        pfz_int, piz_int = 3, 3 - qz
        h, e = physics.he_coefficients((-q_perp[0], -q_perp[1], piz_int), pfz_int, spatial_extent=32,
                                       nucleon_mass_lattice=0.5)
        # HE.py::Lorentz_invariant (momentum unit rounded to 0.196350 there).
        pfz, piz = pfz_int * 0.196350, piz_int * 0.196350
        h_ref = [1, 0, 2 * (pfz - piz) / (pfz + piz), 0, 0, 0, 0, 0]
        e_ref = [-1, 0, -2 * (pfz - piz) / (pfz + piz), 0, 2, pfz + piz, 0, 2 * (pfz - piz)]
        np.testing.assert_allclose(h, h_ref, rtol=2e-5, atol=1e-12)
        np.testing.assert_allclose(e, e_ref, rtol=2e-5, atol=1e-12)
    # arXiv:2209.05373 Eqs. (113)-(114) at zero skewness: H = A1, E = -A1 + 2 A5 + 2 z P3 A6.
    h, e = physics.he_coefficients((2, 0, 3), 3, spatial_extent=32, nucleon_mass_lattice=0.5)
    np.testing.assert_allclose(h, [1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(e, [-1, 0, 0, 0, 2, 2 * 3 * 2 * np.pi / 32, 0, 0])


def test_ratio_factor_matches_mes_script() -> None:
    rng = np.random.default_rng(0)
    tsep, n_sample = 10, 7
    source = np.exp(-0.4 * np.arange(64)) * rng.uniform(0.9, 1.1, (n_sample, 64))
    sink = np.exp(-0.3 * np.arange(64)) * rng.uniform(0.9, 1.1, (n_sample, 64))
    # MEs.py, with c2_* broadcast over tau.
    c2_0 = np.broadcast_to(sink[:, tsep], (tsep + 1, n_sample)).T
    c2_1 = source[:, : tsep + 1][:, ::-1]
    c2_2 = sink[:, : tsep + 1]
    c2_3 = c2_0
    c2_4 = sink[:, : tsep + 1][:, ::-1]
    c2_5 = source[:, : tsep + 1]
    c2_6 = np.broadcast_to(source[:, tsep], (tsep + 1, n_sample)).T
    expected = 1 / c2_0 * abs(c2_1 * c2_2 * c2_3 / c2_4 / c2_5 / c2_6) ** 0.5
    np.testing.assert_allclose(physics.ratio_factor(source, sink, tsep), expected, rtol=1e-13)


def test_phase_convention_is_mes_oper() -> None:
    values = np.array([1.5 - 0.25j, -2.0 + 3.0j])
    packed = np.stack([values.real, values.imag], axis=-1)
    oper = packed[..., ::-1].copy()
    oper[..., 0] = -oper[..., 0]
    for channel in physics.CHANNELS:
        result = physics.apply_phase_convention(values, channel)
        if channel in physics.I_PHASE_CHANNELS:
            np.testing.assert_allclose(result, oper[..., 0] + 1j * oper[..., 1])
        else:
            np.testing.assert_array_equal(result, values)


def test_plateau_average_matches_mes_weighted_average() -> None:
    rng = np.random.default_rng(1)
    samples = rng.normal(1.0, 0.1, (50, 11, 3)) * np.linspace(1, 2, 3)  # (sample, tau, z)
    tau = physics.plateau_window(10, 2)
    sigma = samples[:, tau].std(0)
    weight = (1 / sigma**2) / (1 / sigma**2).sum(0)
    expected = (samples[:, tau] * weight).sum(1)
    result = physics.plateau_average(samples + 0j, tau, "bootstrap", tau_axis=-2)
    np.testing.assert_allclose(result.real, expected, rtol=1e-12)
    np.testing.assert_allclose(result.imag, 0)


def test_flavor_combinations_follow_column_layout() -> None:
    raw = np.arange(8.0).reshape(1, 1, 8)  # (tau, z, 8) with one tau and one z
    combined = physics.flavor_combinations(raw)  # (flavor, direction, tau, z)
    d_plus, d_minus, u_plus, u_minus = 0 + 1j, 2 + 3j, 4 + 5j, 6 + 7j
    assert combined[0, 0, 0, 0] == u_plus - d_plus
    assert combined[1, 0, 0, 0] == u_plus + d_plus
    assert combined[0, 1, 0, 0] == u_minus - d_minus
    assert combined[1, 1, 0, 0] == u_minus + d_minus


def test_resample_weights_reproduce_ensemble_bootstrap() -> None:
    values = np.random.default_rng(2).normal(size=(20, 3))
    weights = physics.resample_weights(20, "bootstrap", n_bootstrap=9, seed=5)
    expected = EnsembleData(None, "raw", list(values), ["x"], {"x": [0, 1, 2]}).bootstrap(9, seed=5)
    np.testing.assert_allclose(physics.resample(values, weights), expected.values, rtol=1e-13)
    jack = physics.resample(values, physics.resample_weights(20, "jackknife"))
    expected_jack = EnsembleData(None, "raw", list(values), ["x"], {"x": [0, 1, 2]}).jackknife()
    np.testing.assert_allclose(jack, expected_jack.values, rtol=1e-13)


def test_plateau_window_bounds() -> None:
    np.testing.assert_array_equal(physics.plateau_window(10, 4), [4, 5, 6])
    assert physics.max_tau_cut(10) == 4
    with pytest.raises(ValueError):
        physics.plateau_window(10, 5)


def test_case_average_matches_a_ave_script() -> None:
    rng = np.random.default_rng(4)
    n_conf, zmax = 6, 5
    raw = {(case, d): rng.normal(size=(n_conf, zmax, 8, 2)) for case in range(1, 9) for d in ("z+", "z-")}
    # A_ave.py, first part, for one Pi.
    list_0, list_1 = [0, 2, 4, 6], [1, 3, 5, 7]
    a_all = np.zeros((8, n_conf, zmax, 2))
    for case in range(1, 9):
        zp, zm = raw[(case, "z+")], raw[(case, "z-")]
        a = np.zeros((8, n_conf, zmax, 2))
        a[:, :, :, 0] += (zp[:, :, :, 0] + zm[:, :, :, 0]).transpose(2, 0, 1) / 2
        a[:, :, :, 1] += (zp[:, :, :, 1] - zm[:, :, :, 1]).transpose(2, 0, 1) / 2
        if case in [1, 2, 3, 4]:
            a_all[..., 0] += a[..., 0] / 8
            a_all[..., 1] += a[..., 1] / 8
        else:
            a_all[list_0, :, :, 0] += a[list_0, :, :, 0] / 8
            a_all[list_0, :, :, 1] += -a[list_0, :, :, 1] / 8
            a_all[list_1, :, :, 0] += -a[list_1, :, :, 0] / 8
            a_all[list_1, :, :, 1] += a[list_1, :, :, 1] / 8
    expected = np.moveaxis(a_all[..., 0] + 1j * a_all[..., 1], 0, -1)  # (conf, z, amplitude)
    ours = []
    for case in range(1, 9):
        both = np.stack([raw[(case, d)][..., 0] + 1j * raw[(case, d)][..., 1] for d in physics.DIRECTIONS], axis=1)
        ours.append(physics.to_reference_convention(both, 3 if case <= 4 else -3))
    np.testing.assert_allclose(np.mean(ours, axis=0), expected, rtol=1e-13, atol=1e-15)


def test_amplitude_phase_matches_phase_script() -> None:
    rng = np.random.default_rng(6)
    a, zmax = 0.093, 21
    mom_unit = 2 * np.pi / a / 32 * 0.197327
    for pi_label, sink_sign in (("Pi=+2_+0_+3", 1), ("Pi=+2_+0_+1", 1), ("Pi=-1_+0_-4", -1)):
        both = []
        expected = []
        for pmz in ("z+", "z-"):
            data = rng.normal(size=(4, zmax, 8, 2))
            # phase.py, literally.
            cmp = +1 if pmz == "z+" else -1
            pi3 = int(pi_label[9:])
            coe = 1 if pi3 > 0 else -1
            q3 = coe * 3 - pi3
            new = np.zeros(data.shape)
            for iz in range(zmax):
                phase = -1j * cmp * iz * a / 0.197327 * q3 * mom_unit / 2
                value = (data[:, iz, :, 0] - 1j * data[:, iz, :, 1]) * np.exp(phase)
                new[:, iz, :, 0], new[:, iz, :, 1] = value.real, value.imag
            both.append(data[..., 0] + 1j * data[..., 1])
            expected.append(new[..., 0] + 1j * new[..., 1])
        ours = physics.reference_amplitude_phase(np.stack(both, axis=1), q3=sink_sign * 3 - int(pi_label[9:]),
                                                 spatial_extent=32)
        np.testing.assert_allclose(ours, np.stack(expected, axis=1), rtol=1e-12, atol=1e-14)


def test_he_amplitudes_are_the_nonzero_he_coefficients() -> None:
    h, e = physics.he_coefficients((2, 0, 3), 3, spatial_extent=32, nucleon_mass_lattice=0.5, definition="standard")
    nonzero = tuple(index for index in range(8) if h[index] != 0 or e[index] != 0)
    assert nonzero == physics.H_E_AMPLITUDES


def test_equivalent_momenta_follow_a_ave_pi_tran() -> None:
    images = [physics.equivalent_source_momentum((2, 0, 3), case) for case in range(1, 9)]
    assert images == [(2, 0, 3), (-2, 0, 3), (0, 2, 3), (0, -2, 3), (2, 0, -3), (-2, 0, -3), (0, 2, -3), (0, -2, -3)]


# ----------------------------------------------------------------------------
# End to end on synthetic data with planted amplitudes
# ----------------------------------------------------------------------------
CASES = {
    1: ((2, 0, 3), (0, 0, 3)),
    2: ((-2, 0, 3), (0, 0, 3)),
    3: ((0, 2, 3), (0, 0, 3)),
    5: ((2, 0, -3), (0, 0, -3)),
}
TSEP, N_Z, N_T, N_CONF = 10, 4, 24, 40


def _planted_amplitudes() -> np.ndarray:
    """Averaged amplitudes A[flavor, z, amplitude] in the case-1 convention (real at z=0)."""
    rng = np.random.default_rng(10)
    amps = rng.normal(size=(2, N_Z, 8)) + 1j * rng.normal(size=(2, N_Z, 8))
    amps[:, 0] = amps[:, 0].real
    return amps


def _case_amplitudes(amps: np.ndarray, sink_pz: int) -> np.ndarray:
    """Per-direction amplitudes [flavor, direction, z, amplitude] that average back to ``amps``."""
    symmetric = physics.reflect_sink_momentum(amps) if sink_pz < 0 else amps
    return np.stack([symmetric, np.conj(symmetric)], axis=1)


def _write_synthetic(path: Path, *, i_phase: bool = False) -> np.ndarray:
    """Standardized file whose ratios equal CC @ A_true plus noise and a removable excited state."""
    rng = np.random.default_rng(11)
    amps = _planted_amplitudes()
    t = np.arange(N_T)
    with h5py.File(path, "w") as handle:
        handle["conf_list"] = np.arange(N_CONF) * 2 + 200
        two_point = np.exp(-0.5 * t) * (1 + 0.002 * rng.normal(size=(N_CONF, N_T)))
        handle["2pt_sink"] = two_point
        for case, (pi, pf) in CASES.items():
            group = handle.create_group(f"case{case}")
            group.attrs["Pi"], group.attrs["Pf"] = list(pi), list(pf)
            label = "Pi=" + "_".join(f"{v:+d}" for v in pi)
            group[f"2pt_source/{label}"] = two_point  # equal 2pt: ratio = C3 / C2(tsep)
            cc = physics.coefficient_matrix(physics.kinematics_gev(pi, pf[2], **LATTICE))
            me = np.einsum("ca,fdza->cfdz", cc, _case_amplitudes(amps, pf[2]))  # (channel, flavor, direction, z)
            tau = np.arange(TSEP + 1)
            excited = 0.3 * (np.exp(-1.2 * tau) + np.exp(-1.2 * (TSEP - tau)))
            for index, channel in enumerate(physics.CHANNELS):
                target = me[index] / (1j if i_phase and channel in physics.I_PHASE_CHANNELS else 1)
                # u = (u+d + u-d)/2, d = (u+d - (u-d))/2 for each direction.
                up, down = (target[1] + target[0]) / 2, (target[1] - target[0]) / 2
                raw = np.zeros((N_CONF, TSEP + 1, N_Z, 8))
                shape = (1 + excited)[None, :, None] * two_point[:, TSEP][:, None, None]
                for (flavor, direction), (re, im) in physics.RAW_COLUMNS.items():
                    value = (up if flavor == "u" else down)[physics.DIRECTIONS.index(direction)]
                    noise = 1 + 1e-4 * rng.normal(size=(N_CONF, TSEP + 1, N_Z))
                    raw[..., re] = value.real[None, None, :] * shape * noise
                    raw[..., im] = value.imag[None, None, :] * shape * noise
                group[f"3pt/stout5/proj{channel[0]}/{channel[1]}/{label}"] = raw
    return amps


def _manifest(tmp_path: Path, params: dict, *, workers: int = 1, inputs: dict | None = None) -> Path:
    params = {"plot_all_plateaus": False, **params}  # the full figure set is tested separately
    document = {
        "metadata": {
            "run_id": "gpd-toy",
            "root_directory": str(tmp_path),
            "artifacts_directory": "runs",
            "random_seed": 3,
            "workers": workers,
            "target_observable": "gpd",
            "resample_mode": "bootstrap",
            "samples": 30,
            "sample_error_mode": "variance",
            "bin_size": 1,
        },
        "stages": {
            "gpd_decomposition": {
                "jobs": [
                    {
                        "id": "q200",
                        "tsep": TSEP,
                        **LATTICE,
                        **params,
                        "inputs": {"data": {"file": "toy.hdf5"}, **(inputs or {})},
                    }
                ]
            }
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


class _Scripted:
    identity = "scripted:test"

    def __init__(self, responses):
        self.responses, self.schemas, self.messages = list(responses), [], []

    def complete(self, *, messages, tools, prompt_digest, response_schema=None):
        self.schemas.append(response_schema)
        self.messages.append(list(messages))
        if not self.responses:
            raise RuntimeError("no scripted response left")
        return self.responses.pop(0)


def _expected_he(amps: np.ndarray) -> np.ndarray:
    """H and E of the planted amplitudes; the default phase.py convention conjugates them at xi = 0."""
    pi, pf = CASES[1]
    h, e = physics.he_coefficients(pi, pf[2], spatial_extent=32, nucleon_mass_lattice=0.5)  # Lorentz invariant
    return np.conj(np.stack([amps @ h, amps @ e]))  # (gpd, flavor, z)


def test_end_to_end_model_selects_plateau_and_recovers_planted_h_e(tmp_path: Path) -> None:
    amps = _write_synthetic(tmp_path / "toy.hdf5")
    backend = _Scripted([_AssistantResponse("", structured={"tau_cut": 3, "rationale": "flat beyond tau=3"})])
    result = create_session(backend).run_manifest(load_manifest(_manifest(tmp_path, {})))

    summary = result["summaries"]["q200"]
    assert summary["decisions"]["tau_cut"] == 3
    assert summary["decisions"]["tau_cut_source"] == "model"
    assert summary["decisions"]["plateau_tau"] == [3, 7]
    schema = backend.schemas[0]["schema"]
    assert schema["properties"]["tau_cut"]["enum"] == [1, 2, 3, 4]
    assert "window_quality_over_all_channels" in backend.messages[0][-1].content

    job_directory = next((tmp_path / "runs").glob("*_gpd_decomposition/q200"))
    for artifact in summary["artifacts"]:
        assert (job_directory / artifact).is_file()
    output = EnsembleData.from_netcdf(job_directory / "output.nc")
    assert output.dims == ["gpd", "flavor", "z"]
    values = np.asarray(output.values).mean(axis=0)
    expected = _expected_he(amps)
    # Residual excited state at tau_cut=3 is 0.3*(e^-3.6+e^-8.4) ~ 0.8 %.
    np.testing.assert_allclose(values, expected, rtol=0, atol=0.03 * np.abs(expected).max())
    by_case = EnsembleData.from_netcdf(job_directory / "he_by_case.nc")
    assert by_case.dims == ["gpd", "case", "flavor", "z"]
    for index in range(len(CASES)):
        np.testing.assert_allclose(
            np.asarray(by_case.values).mean(axis=0)[:, index], expected, rtol=0, atol=0.03 * np.abs(expected).max()
        )


def test_authored_tau_cut_skips_the_model(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5")
    backend = _Scripted([])
    result = create_session(backend).run_manifest(load_manifest(_manifest(tmp_path, {"tau_cut": 4})))
    assert result["summaries"]["q200"]["decisions"]["tau_cut_source"] == "manifest"
    assert backend.schemas == []


def test_contract_rejects_too_large_tau_cut(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5")
    issues = load_manifest(_manifest(tmp_path, {"tau_cut": 5})).validate()
    assert any(issue.path.endswith("tau_cut") and "fewer than two" in issue.message for issue in issues)
    assert not load_manifest(_manifest(tmp_path, {"tau_cut": 4})).validate()


def test_inequivalent_case_is_rejected(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5")
    with h5py.File(tmp_path / "toy.hdf5", "a") as handle:
        handle["case2"].attrs["Pf"] = [0, 0, -3]  # case 2 must share the sink momentum of case 1
    with pytest.raises(ValueError, match="not equivalent to case1"):
        create_session(_Scripted([])).run_manifest(load_manifest(_manifest(tmp_path, {"tau_cut": 2})))


def test_optional_i_phase_correction_recovers_planted_h_e(tmp_path: Path) -> None:
    amps = _write_synthetic(tmp_path / "toy.hdf5", i_phase=True)
    params = {"tau_cut": 3, "i_phase_correction": True}
    result = create_session(_Scripted([])).run_manifest(load_manifest(_manifest(tmp_path, params)))
    assert result["summaries"]["q200"]["decisions"]["tau_cut"] == 3
    job_directory = next((tmp_path / "runs").glob("*_gpd_decomposition/q200"))
    values = np.asarray(EnsembleData.from_netcdf(job_directory / "output.nc").values).mean(axis=0)
    expected = _expected_he(amps)
    np.testing.assert_allclose(values, expected, rtol=0, atol=0.03 * np.abs(expected).max())


def test_phase_check_flags_the_wrong_i_phase_setting(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5", i_phase=True)
    wrong = create_session(_Scripted([])).run_manifest(load_manifest(_manifest(tmp_path, {"tau_cut": 3})))
    check = wrong["summaries"]["q200"]["diagnostics"]["phase_check"]
    assert check["used"] == "without_i_phase" and check["warning"]
    assert check["with_i_phase"]["fraction_above_3_sigma"] < 0.1


def test_phase_check_is_quiet_for_the_right_setting(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5")
    result = create_session(_Scripted([])).run_manifest(load_manifest(_manifest(tmp_path, {"tau_cut": 3})))
    check = result["summaries"]["q200"]["diagnostics"]["phase_check"]
    assert check["warning"] is None
    assert check["without_i_phase"]["fraction_above_3_sigma"] < 0.1


def test_selected_flavor_and_full_plateau_figures(tmp_path: Path) -> None:
    amps = _write_synthetic(tmp_path / "toy.hdf5")
    params = {"tau_cut": 3, "flavors": ["u+d"], "plot_all_plateaus": True}
    result = create_session(_Scripted([])).run_manifest(load_manifest(_manifest(tmp_path, params, workers=2)))
    summary = result["summaries"]["q200"]
    assert list(summary["diagnostics"]["H_E_z0_real"]) == ["u+d"]
    job_directory = next((tmp_path / "runs").glob("*_gpd_decomposition/q200"))
    output = EnsembleData.from_netcdf(job_directory / "output.nc")
    assert output.coords["flavor"] == ["u+d"]
    expected = _expected_he(amps)[:, 1:2]  # the u+d slice
    values = np.asarray(output.values).mean(axis=0)
    np.testing.assert_allclose(values, expected, rtol=0, atol=0.03 * np.abs(expected).max())
    index = json.loads((job_directory / "plots" / "plateau" / "index.json").read_text(encoding="utf-8"))
    assert len(index) == len(CASES) * len(physics.DIRECTIONS) * len(physics.CHANNELS)
    assert all((job_directory / "plots" / "plateau" / name).is_file() for name in index)
    assert (job_directory / "plots" / "H.png").is_file() and (job_directory / "plots" / "E.png").is_file()


def _write_reference(path: Path, amps: np.ndarray, *, n_sample: int = 50, n_z: int = N_Z - 1) -> None:
    """Reference file like bare_MEs.hdf5: quasi/P3_Q2_<gpd>_<flavor>, (sample, z, 2), opposite Im sign."""
    rng = np.random.default_rng(12)
    expected = _expected_he(amps)  # (gpd, flavor, z), this stage's convention
    with h5py.File(path, "w") as handle:
        for gpd_index, gpd in enumerate(("H", "E")):
            for flavor_index, flavor in enumerate(physics.FLAVORS):
                center = expected[gpd_index, flavor_index, :n_z]
                noise = 1e-3 * rng.normal(size=(n_sample, n_z, 2))
                handle[f"quasi/P3_Q2_{gpd}_{flavor}"] = np.stack([center.real, -center.imag], axis=-1) + noise


def test_reference_comparison_switch(tmp_path: Path) -> None:
    amps = _write_synthetic(tmp_path / "toy.hdf5")
    _write_reference(tmp_path / "bare_MEs.hdf5", amps)
    inputs = {"reference": {"file": "bare_MEs.hdf5"}}
    params = {"tau_cut": 3, "compare_reference": True}
    result = create_session(_Scripted([])).run_manifest(load_manifest(_manifest(tmp_path, params, inputs=inputs)))
    summary = result["summaries"]["q200"]
    comparison = summary["diagnostics"]["reference_comparison"]
    assert set(comparison) == {f"{g}/{f}/{p}" for g in ("H", "E") for f in physics.FLAVORS for p in ("real", "imag")}
    job_directory = next((tmp_path / "runs").glob("*_gpd_decomposition/q200"))
    table = json.loads((job_directory / "reference_comparison.json").read_text(encoding="utf-8"))
    # The planted reference agrees with the recovered H and E up to the ~1% residual excited state.
    for key, entry in table.items():
        scale = max(abs(v) for v in entry["reference"]) or 1.0
        assert max(abs(a - b) for a, b in zip(entry["ours"], entry["reference"])) < 0.03 * scale, key
        assert len(entry["z"]) == N_Z - 1
    with h5py.File(job_directory / "H_E.hdf5", "r") as handle:
        assert handle["H_u-d"].shape[1:] == (N_Z, 2)
    with h5py.File(job_directory / "amplitudes_averaged.hdf5", "r") as handle:
        assert sorted(handle) == sorted([f"A{i}_{f}" for i in range(1, 9) for f in physics.FLAVORS] + ["z"])
        # Planted amplitudes, conjugated by the default phase.py convention at zero skewness.
        recovered = handle["A1_u-d"][...].mean(0)
        expected = np.conj(amps[0, :, 0])
        np.testing.assert_allclose(recovered[:, 0] + 1j * recovered[:, 1], expected, atol=0.03 * np.abs(amps).max())
    # Switched off: no comparison, even with the reference input present.
    params["compare_reference"] = False
    for old in (tmp_path / "runs").iterdir():
        shutil.rmtree(old)
    result = create_session(_Scripted([])).run_manifest(load_manifest(_manifest(tmp_path, params, inputs=inputs)))
    assert result["summaries"]["q200"]["diagnostics"]["reference_comparison"] is None


def test_compare_without_reference_input_is_rejected(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5")
    issues = load_manifest(_manifest(tmp_path, {"tau_cut": 3, "compare_reference": True})).validate()
    assert any(issue.path.endswith("compare_reference") for issue in issues)
