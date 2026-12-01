"""RI/MOM matrix matching in the matching stage (reference RM_match.py)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from lamet_agent.agent import create_session
from lamet_agent.data import EnsembleData
from lamet_agent.manifest import load_manifest
from lamet_agent.stages.matching import ri_mom

from test_backus_gilbert import _chain
from test_gpd_decomposition import _Scripted

RI_MOM = {"lattice_spacing_fm": 0.094, "mu_r_lattice": 1.95145938007, "pz_r_lattice": 1.0471975512, "alpha_s": 0.4044}
MU_LATTICE = 2.0 * 0.094 / ri_mom.HBAR_C_GEV_FM  # mu = 2 GeV


def _four_stage(tmp_path: Path, matching_job: dict) -> Path:
    path = _chain(tmp_path, {"zmax": 3, "xc_bg": 2.0, "rho": 1e-3, "x_count": 40})  # even count: no x = 0
    document = json.loads(path.read_text(encoding="utf-8"))
    document["stages"]["matching"] = {"jobs": [{
        "id": "q200_match", "method": "ri_mom", "order": "nlo", "mu": 2.0,
        "lc_x_ls": {"start": -1.0, "stop": 1.0}, **RI_MOM, **matching_job, "inputs": {"quasi": "q200_bg"}}]}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_four_stage_chain_matches_by_matrix_inversion(tmp_path: Path) -> None:
    manifest = load_manifest(_four_stage(tmp_path, {}))
    assert not manifest.validate()
    result = create_session(_Scripted([])).run_manifest(manifest)
    summary = result["summaries"]["q200_match"]
    assert summary["decisions"]["method"] == "ri_mom" and summary["decisions"]["inversion"] == "inverse"
    match_dir = next((tmp_path / "runs").glob("*_matching/q200_match"))
    for artifact in summary["artifacts"]:
        assert (match_dir / artifact).is_file(), artifact
    quasi = EnsembleData.from_netcdf(next((tmp_path / "runs").glob("*_backus_gilbert/q200_bg")) / "output.nc")
    matched = EnsembleData.from_netcdf(match_dir / "output.nc")
    x = np.asarray(quasi.coords["x"], dtype=float)
    pz = 3 * 2 * np.pi / 32
    matrix = ri_mom.matching_matrix(x, pz, MU_LATTICE, pzR=RI_MOM["pz_r_lattice"],
                                    muR=RI_MOM["mu_r_lattice"], alphas=RI_MOM["alpha_s"])
    q = np.asarray(quasi.values)[0, 0, 0]  # sample 0, H, u-d
    np.testing.assert_allclose(matrix @ np.asarray(matched.values)[0, 0, 0], q, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.load(match_dir / "matching_matrix.npy"), matrix)


def test_first_order_option(tmp_path: Path) -> None:
    manifest = load_manifest(_four_stage(tmp_path, {"inversion": "first_order"}))
    result = create_session(_Scripted([])).run_manifest(manifest)
    assert result["summaries"]["q200_match"]["decisions"]["inversion"] == "first_order"


def test_grid_rounding_is_accepted_but_gaps_are_not() -> None:
    ri_mom.check_grid(np.round(np.linspace(-1, 1, 1000), 10))
    with pytest.raises(ValueError, match="uniform"):
        ri_mom.check_grid(np.delete(np.linspace(-1, 1, 1000), 400))


def test_grid_with_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="without x = 0"):
        ri_mom.check_grid(np.linspace(-1, 1, 41))


def test_missing_ri_mom_parameters_are_reported(tmp_path: Path) -> None:
    path = _four_stage(tmp_path, {})
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["stages"]["matching"]["jobs"][0]["alpha_s"]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert any("alpha_s" in issue.path for issue in load_manifest(path).validate())


def test_lightcone_comparison_with_the_reference(tmp_path: Path) -> None:
    create_session(_Scripted([])).run_manifest(load_manifest(_four_stage(tmp_path, {})))
    runs = tmp_path / "runs"
    quasi = np.asarray(EnsembleData.from_netcdf(next(runs.glob("*_backus_gilbert/q200_bg")) / "output.nc").values)
    matched = EnsembleData.from_netcdf(next(runs.glob("*_matching/q200_match")) / "output.nc")
    x = np.asarray(matched.coords["x"], dtype=float)
    with h5py.File(tmp_path / "ref.hdf5", "w") as handle:  # layout of build_reference.py
        for g, gpd in enumerate(("H", "E")):
            for branch, values in (("quasi", quasi), ("lightcone", np.asarray(matched.values))):
                group = handle.create_group(f"{branch}/{gpd}/zmax3")
                group["x"], group["value"], group["error"] = x, values[:, g, 0].mean(0), values[:, g, 0].std(0)
    shutil.rmtree(runs)
    document = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    bg = document["stages"]["backus_gilbert"]["jobs"][0]
    bg.update({"compare_reference": True, "reference_zmax": 3})
    bg["inputs"]["reference"] = {"file": "ref.hdf5"}
    match = document["stages"]["matching"]["jobs"][0]
    match.update({"compare_reference": True, "reference_zmax": 3})
    match["inputs"]["reference"] = {"file": "ref.hdf5"}
    (tmp_path / "manifest.json").write_text(json.dumps(document), encoding="utf-8")
    manifest = load_manifest(tmp_path / "manifest.json")
    assert not manifest.validate()
    result = create_session(_Scripted([])).run_manifest(manifest)
    table = result["summaries"]["q200_match"]["diagnostics"]["reference_comparison"]
    assert table["this_run"] == {"zmax": 3, "xc_bg": 2.0, "rho": 1e-3, "inversion": "inverse"}
    assert table["H"]["max_abs_pull"] < 1e-6 and table["E"]["max_abs_pull"] < 1e-6  # same data, same parameters
    match_dir = next(runs.glob("*_matching/q200_match"))
    assert (match_dir / "plots" / "H_lightcone_compare.png").is_file()
    assert (match_dir / "reference_comparison.json").is_file()


def test_matching_scale_follows_mu(tmp_path: Path) -> None:
    """Changing the physical scale changes the RI/MOM kernel (scale variations are not empty)."""
    matrices = {}
    for mu in (2.0, 4.0):
        run = tmp_path / f"mu{mu}"
        run.mkdir()
        path = _four_stage(run, {"mu": mu})
        document = json.loads(path.read_text(encoding="utf-8"))
        document["metadata"]["root_directory"] = str(run)
        path.write_text(json.dumps(document), encoding="utf-8")
        create_session(_Scripted([])).run_manifest(load_manifest(path))
        match_dir = next((run / "runs").glob("*_matching/q200_match"))
        matrices[mu] = np.load(match_dir / "matching_matrix.npy")
        summary = json.loads((match_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["decisions"]["mu_lattice"] == pytest.approx(mu * 0.094 / ri_mom.HBAR_C_GEV_FM)
    assert not np.allclose(matrices[2.0], matrices[4.0])


@pytest.mark.parametrize("settings", [{"order": "nnlo"}, {"order": "nll"}, {"resummation": "rgr"}])
def test_unsupported_order_is_rejected(tmp_path: Path, settings: dict) -> None:
    issues = load_manifest(_four_stage(tmp_path, settings)).validate()
    assert any(issue.path.endswith("order") for issue in issues)
