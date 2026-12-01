"""RI/MOM strategy of the renormalization stage (reference renormal.py)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from lamet_agent.agent import create_session
from lamet_agent.data import EnsembleData
from lamet_agent.manifest import load_manifest
from lamet_agent.stages.renormalization._ri_mom import apply_ri_mom, load_ri_mom_factor

from test_gpd_decomposition import N_Z, _manifest, _Scripted, _write_synthetic


def _write_z_factor(path: Path, n_rows: int) -> np.ndarray:
    """Table like the RI file: (scale, z/a, Re Z, Im Z, dRe Z, dIm Z)."""
    z = np.arange(n_rows)
    values = (0.7 + 0.2 * z) - 0.05j * z
    table = np.column_stack([np.full(n_rows, 3.8082), z, values.real, values.imag,
                             np.full(n_rows, 1e-3), np.full(n_rows, 1e-3)])
    np.savetxt(path, table, fmt="%.6f")
    return values


def test_apply_ri_mom_matches_renormal_script(tmp_path: Path) -> None:
    _write_z_factor(tmp_path / "z.dat", 19)
    npr = np.loadtxt(tmp_path / "z.dat")[0:19, 2:4]
    npr = npr[:, 0] + 1j * npr[:, 1]
    h_bare = np.random.default_rng(3).normal(size=(7, 21, 2))
    clipped = h_bare[:, 0:19, :]
    expected = (clipped[..., 0] - 1j * clipped[..., 1]) * npr[np.newaxis, :]  # renormal.py, literally
    target = EnsembleData(None, "bootstrap", list(h_bare[..., 0] + 1j * h_bare[..., 1]), ["z"],
                          {"z": list(range(21))})
    result = apply_ri_mom(target, load_ri_mom_factor(tmp_path / "z.dat"))
    assert result.coords["z"] == list(range(19))
    np.testing.assert_allclose(np.asarray(result.values), expected, rtol=1e-12)


def test_z_table_rows_must_be_ordered(tmp_path: Path) -> None:
    np.savetxt(tmp_path / "bad.dat", [[1, 1, 0.7, 0, 0, 0], [1, 0, 0.8, 0, 0, 0]])
    with pytest.raises(ValueError, match="z/a = 0, 1, 2"):
        load_ri_mom_factor(tmp_path / "bad.dat")


def _two_stage_manifest(tmp_path: Path, renormalization_job: dict) -> Path:
    path = _manifest(tmp_path, {"tau_cut": 3})
    document = json.loads(path.read_text(encoding="utf-8"))
    document["stages"]["renormalization"] = {"jobs": [renormalization_job]}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_gpd_output_is_renormalized_in_the_renormalization_stage(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5")
    z_values = _write_z_factor(tmp_path / "z.dat", N_Z - 1)
    job = {"id": "q200_ri", "strategy": "ri_mom", "normalization": False,
           "inputs": {"target": "q200", "z_factor": {"file": "z.dat"}}}
    manifest = load_manifest(_two_stage_manifest(tmp_path, job))
    assert not manifest.validate()
    result = create_session(_Scripted([])).run_manifest(manifest)
    summary = result["summaries"]["q200_ri"]
    assert summary["decisions"] == {"strategy": "ri_mom", "type": "apply", "conjugate": True}
    bare_dir = next((tmp_path / "runs").glob("*_gpd_decomposition/q200"))
    ri_dir = next((tmp_path / "runs").glob("*_renormalization/q200_ri"))
    for artifact in summary["artifacts"]:
        assert (ri_dir / artifact).is_file(), artifact
    bare = EnsembleData.from_netcdf(bare_dir / "output.nc")
    renormalized = EnsembleData.from_netcdf(ri_dir / "output.nc")
    assert renormalized.dims == ["gpd", "flavor", "z"] and renormalized.coords["z"] == list(range(N_Z - 1))
    expected = np.conj(np.asarray(bare.values)[..., : N_Z - 1]) * z_values
    np.testing.assert_allclose(np.asarray(renormalized.values), expected, rtol=1e-6, atol=1e-9)
    with h5py.File(ri_dir / "renormalized.hdf5", "r") as handle:
        assert handle["H_u-d"].shape[1:] == (N_Z - 1, 2)
    assert (ri_dir / "plots" / "H_u-d_renormalized.png").is_file()


def test_ri_mom_validation(tmp_path: Path) -> None:
    _write_synthetic(tmp_path / "toy.hdf5")
    _write_z_factor(tmp_path / "z.dat", N_Z - 1)
    missing = {"id": "q200_ri", "strategy": "ri_mom", "normalization": False, "inputs": {"target": "q200"}}
    assert any("z_factor" in issue.path or "z_factor" in issue.message
               for issue in load_manifest(_two_stage_manifest(tmp_path, missing)).validate())
    normalized = {"id": "q200_ri", "strategy": "ri_mom", "normalization": True,
                  "inputs": {"target": "q200", "z_factor": {"file": "z.dat"}}}
    assert any(issue.path.endswith("normalization")
               for issue in load_manifest(_two_stage_manifest(tmp_path, normalized)).validate())
