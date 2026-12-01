"""Backus-Gilbert stage: identity with BG_mode.py and the three-stage chain."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from lamet_agent.agent import create_session
from lamet_agent.data import EnsembleData
from lamet_agent.llm import _AssistantResponse
from lamet_agent.manifest import load_manifest
from lamet_agent.stages.backus_gilbert import physics

from test_gpd_decomposition import N_Z, _manifest, _Scripted, _write_synthetic
from test_renormalization_ri_mom import _write_z_factor

PZ, L = 3, 32


def test_weights_reproduce_bg_reconstruct() -> None:
    nu = np.arange(5) * PZ * 2 * np.pi / L
    fz = np.exp(-0.4 * np.arange(5)) * np.exp(-0.3j * np.arange(5))
    x = np.linspace(-1, 1, 41)
    reference = physics.bg_reconstruct(x, nu, fz, xc_bg=2.0, rho=1e-3)
    (u_c, m_c), (u_s, m_s) = physics.kernel_moments(nu, 2.0, False), physics.kernel_moments(nu, 2.0, True)
    w_re, w_im = physics.reconstruction_weights(x, physics.coefficient_grid(u_c, m_c, 1e-3, 5),
                                                physics.coefficient_grid(u_s, m_s, 1e-3, 5))
    np.testing.assert_allclose(w_re @ fz.real + w_im @ fz.imag, reference, rtol=0, atol=1e-13)


def _chain(tmp_path: Path, bg_job: dict) -> Path:
    _write_synthetic(tmp_path / "toy.hdf5")
    _write_z_factor(tmp_path / "z.dat", N_Z)
    path = _manifest(tmp_path, {"tau_cut": 3})
    document = json.loads(path.read_text(encoding="utf-8"))
    document["stages"]["renormalization"] = {"jobs": [{
        "id": "q200_ri", "strategy": "ri_mom", "normalization": False,
        "inputs": {"target": "q200", "z_factor": {"file": "z.dat"}}}]}
    document["stages"]["backus_gilbert"] = {"jobs": [{
        "id": "q200_bg", "pz": PZ, "spatial_extent": L, "x_count": 41, "zmax_min": 2,
        "xc_bg_candidates": [2.0, 3.0], "rho_candidates": [1e-3, 1e-2], **bg_job,
        "inputs": {"data": "q200_ri"}}]}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_three_stage_chain_with_model_choice(tmp_path: Path) -> None:
    answer = {"zmax": 3, "xc_bg": 2.0, "rho": 1e-3, "rationale": "converged and significant"}
    backend = _Scripted([_AssistantResponse("", structured=answer)])
    manifest = load_manifest(_chain(tmp_path, {}))
    assert not manifest.validate()
    result = create_session(backend).run_manifest(manifest)
    summary = result["summaries"]["q200_bg"]
    assert summary["decisions"]["source"] == {"zmax": "model", "xc_bg": "model", "rho": "model"}
    assert summary["decisions"]["rationale"] == "converged and significant"
    schema = backend.schemas[0]["schema"]["properties"]
    assert schema["zmax"]["enum"] == [2, 3] and schema["rho"]["enum"] == [1e-3, 1e-2]
    assert "candidate_quality" in backend.messages[0][-1].content
    bg_dir = next((tmp_path / "runs").glob("*_backus_gilbert/q200_bg"))
    for artifact in summary["artifacts"]:
        assert (bg_dir / artifact).is_file(), artifact
    renormalized = EnsembleData.from_netcdf(next((tmp_path / "runs").glob("*_renormalization/q200_ri")) / "output.nc")
    output = EnsembleData.from_netcdf(bg_dir / "output.nc")
    assert output.dims == ["gpd", "flavor", "x"] and len(output.coords["x"]) == 41
    nu = np.arange(4) * PZ * 2 * np.pi / L
    x = np.linspace(-1, 1, 41)
    first = np.asarray(renormalized.values)[0, 0, 0, :4]  # sample 0, H, u-d
    expected = physics.bg_reconstruct(x, nu, first, xc_bg=2.0, rho=1e-3)  # default input_imag_sign = +1
    np.testing.assert_allclose(np.asarray(output.values)[0, 0, 0], expected, rtol=0, atol=1e-12)
    with h5py.File(bg_dir / "quasi_gpd.hdf5", "r") as handle:
        assert handle["H_u-d"].shape == (np.asarray(output.values).shape[0], 41)


def test_authored_parameters_skip_the_model(tmp_path: Path) -> None:
    backend = _Scripted([])
    result = create_session(backend).run_manifest(
        load_manifest(_chain(tmp_path, {"zmax": 2, "xc_bg": 3.0, "rho": 1e-2})))
    assert result["summaries"]["q200_bg"]["decisions"]["source"] == {
        "zmax": "manifest", "xc_bg": "manifest", "rho": "manifest"}
    assert backend.schemas == []


def test_support_must_exceed_x_range(tmp_path: Path) -> None:
    issues = load_manifest(_chain(tmp_path, {"xc_bg_candidates": [1.0, 3.0]})).validate()
    assert any(issue.path.endswith("xc_bg_candidates") for issue in issues)


def test_reference_comparison(tmp_path: Path) -> None:
    params = {"zmax": 3, "xc_bg": 2.0, "rho": 1e-3}
    create_session(_Scripted([])).run_manifest(load_manifest(_chain(tmp_path, params)))
    bg_dir = next((tmp_path / "runs").glob("*_backus_gilbert/q200_bg"))
    output = np.asarray(EnsembleData.from_netcdf(bg_dir / "output.nc").values)
    x = np.linspace(-1, 1, 41)
    with h5py.File(tmp_path / "ref.hdf5", "w") as handle:  # layout of dat_to_hdf5.py
        for g, gpd in enumerate(("H", "E")):
            for zmax in (2, 3):
                group = handle.create_group(f"quasi/{gpd}/zmax{zmax}")
                group["x"], group["value"] = x, output[:, g, 0].mean(0)
                group["error"] = output[:, g, 0].std(0)
    shutil.rmtree(tmp_path / "runs")
    document = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    job = document["stages"]["backus_gilbert"]["jobs"][0]
    job.update(params | {"compare_reference": True, "reference_zmax": 3})
    job["inputs"]["reference"] = {"file": "ref.hdf5"}
    (tmp_path / "manifest.json").write_text(json.dumps(document), encoding="utf-8")
    result = create_session(_Scripted([])).run_manifest(load_manifest(tmp_path / "manifest.json"))
    summary = result["summaries"]["q200_bg"]
    table = summary["diagnostics"]["reference_comparison"]
    assert table["this_run"] == {"zmax": 3, "xc_bg": 2.0, "rho": 1e-3} and table["reference_zmax"] == 3
    assert table["H"]["max_abs_pull"] < 1e-6 and table["E"]["max_abs_pull"] < 1e-6  # same data, same parameters
    bg_dir = next((tmp_path / "runs").glob("*_backus_gilbert/q200_bg"))
    assert (bg_dir / "plots" / "H_x_compare.png").is_file() and (bg_dir / "plots" / "E_x_compare.png").is_file()
    assert (bg_dir / "plots" / "H_x.png").is_file()


def test_compare_without_reference_is_rejected(tmp_path: Path) -> None:
    issues = load_manifest(_chain(tmp_path, {"compare_reference": True})).validate()
    assert any(issue.path.endswith("compare_reference") for issue in issues)
