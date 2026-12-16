"""Public-layout smoke using generated HDF5 values, with no Q200 measurements."""

import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from lamet_agent import __main__ as cli
from lamet_agent.data import EnsembleData
from lamet_agent.llm import _AssistantResponse, _ToolCall


def review_backend(output, document):
    (output / "paper.txt").write_text("Synthetic LaMET evidence.", encoding="utf-8")
    catalog = output / "catalog.json"
    catalog.write_text(json.dumps({"papers": [{
        "id": "q200_fixture", "title": "Q200 fixture", "authors": ["A. Author"], "year": "2026",
        "abstract": "A local review fixture.", "source": "https://arxiv.org/abs/q200_fixture",
        "text_path": "paper.txt", "review_topics": ["target_observable=gpd", "parton=quark"],
    }]}))
    document["stages"]["review"] = {"jobs": [{
        "id": "q200_review", "catalog": str(catalog), "max_papers": 1, "report_language": "en",
        "checks": ["identity", "resampling"], "inputs": {"results": ["q200_bare", "q200_match"]},
    }]}
    calls = []
    bg_requests = []

    def complete(*, messages, response_schema=None, **_kwargs):
        if response_schema is not None:
            assert response_schema["name"] == "backus_gilbert_cutoff"
            bg_requests.append(json.loads(messages[-1].content))
            return _AssistantResponse("", structured={"zmax": 9})
        calls.append(messages)
        if len(calls) == 1:
            return _AssistantResponse("", _ToolCall("read", "read_papers", {"paper_ids": ["q200_fixture"]}))
        fields = (
            "title", "scope_and_provenance", "workflow_summary", "data_and_parameter_coverage",
            "consistency_analysis", "physical_analysis", "systematics_and_limitations",
            "literature_comparison", "conclusion",
        )
        arguments = {field: "Synthetic evidence." for field in fields}
        return _AssistantResponse("", _ToolCall("write", "write_review", arguments))

    return SimpleNamespace(identity="synthetic-review", complete=complete), calls, bg_requests


@pytest.mark.parametrize(
    "archived_plan,paired_window,legacy_bootstrap_metadata",
    [(False, False, False), (True, False, False), (True, False, True), (False, True, False)],
)
def test_q200_cli(tmp_path, monkeypatch, archived_plan, paired_window, legacy_bootstrap_metadata):
    repo = Path(__file__).resolve().parents[2]
    module = runpy.run_path(str(repo / "scripts" / "prepare_proton_gpd_gi.py"))
    data_root = tmp_path / "data_proton_gpd_gi"
    correlators = data_root / "correlators"
    base = correlators / "ETMC_L32T64_m260"
    case = base / "case1"
    for path in (case / "2pt", case / "3pt", base / "2pt", correlators / "renormalization"):
        path.mkdir(parents=True)
    ids = [f"synthetic-{index}" for index in range(269)]
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, 269, (100, 269))
    n_t = 16
    initial, final = [2, 0, 3], [0, 0, 3]
    metadata = {
        "selections": {"Q200": {
            "configuration_ids": ids,
            "cases": {
                "case1": {"Pi": initial, "Pf": final},
                "case2": {"Pi": [-2, 0, 3], "Pf": final},
            },
        }},
        "bootstrap_index": {"configuration_ids": ids, "indices": indices.tolist()},
    }
    (correlators / "metadata.json").write_text(json.dumps(metadata))
    records = []
    for name, dataset, filename, momentum in [
        ("source", "source/case1/Pi=+2_+0_+3", base / "2pt" / "proton_2pt.h5", initial),
        ("sink", "P3/cfg269_86764912", case / "2pt" / "sink_2pt.h5", final),
    ]:
        with h5py.File(filename, "w") as handle:
            handle[dataset] = np.exp(-0.3 * np.arange(n_t)[:, None]) * rng.uniform(0.9, 1.1, (n_t, 269))
        records.append({
            "id": name, "path": str(filename), "dataset": dataset, "correlator_type": "two_point",
            "source_momentum": momentum, "sink_momentum": momentum, "current": None,
            "dataset_dims": ["t", "configuration"], "dims": ["configuration", "t"],
            "coords": {"t": list(range(n_t))}, "source_sink_separation": None,
        })
    filename = case / "3pt" / "proton_3pt.h5"
    with h5py.File(filename, "w") as handle:
        for gamma in ("g0", "g1", "g2", "g3"):
            for flavor in ("u", "d"):
                for direction in ("plus", "minus"):
                    dataset = f"3pt/stout{{stout}}/proj{{projection}}/{gamma}/Pi=+2_+0_+3/{flavor}/{direction}"
                    for projection in (4, 5, 6, 13):
                        raw = rng.normal(0, 0.01, (11, 21, 269)) + 0.02j * rng.normal(size=(11, 21, 269))
                        handle[dataset.format(stout=5, projection=projection)] = raw
                    records.append({
                        "id": f"{gamma}_{flavor}_{direction}", "path": str(filename), "dataset": dataset,
                        "correlator_type": "three_point", "source_momentum": initial, "sink_momentum": final,
                        "dataset_dims": ["tau", "z", "configuration"], "source_sink_separation": 10,
                        "dims": ["configuration", "stout", "projection", "tau", "z"],
                        "coords": {"stout": [0, 5, 10], "projection": [4, 5, 6, 13], "tau": list(range(11)),
                                   "z": [z if direction == "plus" else -z for z in range(21)]},
                        "current": {"kernel_operator": "gt", "parton": "quark", "renormalization_scheme": "bare"},
                    })
    for record in records:
        record.update(
            format="hdf5", count=269, hadron={"name": "nucleon"},
            ensemble={"series": "synthetic", "id": "q200-test", "a_s": 0.093, "a_t": 0.093,
                      "L_s": 32, "L_t": 64, "m_pi": 0.26},
            selectors={"gfix": "GI", "configuration_ids": ids},
        )
    (case / "descriptor_cfg269_86764912.json").write_text(json.dumps({"correlators": records}))
    case2 = base / "case2"
    case2.mkdir()
    case2_records = json.loads(json.dumps(records))
    with h5py.File(base / "2pt" / "proton_2pt.h5", "a") as handle:
        handle["source/case2/Pi=-2_+0_+3"] = handle["source/case1/Pi=+2_+0_+3"][()]
    with h5py.File(case / "3pt" / "proton_3pt.h5", "a") as handle:
        for record in case2_records:
            if record["correlator_type"] == "two_point":
                record["id"] = f"case2_{record['id']}"
                if record["dataset"].startswith("source/"):
                    record["dataset"] = "source/case2/Pi=-2_+0_+3"
                    record["source_momentum"] = [-2, 0, 3]
                    record["sink_momentum"] = [-2, 0, 3]
                continue
            old_dataset = record["dataset"]
            record["dataset"] = old_dataset.replace("Pi=+2_+0_+3", "Pi=-2_+0_+3")
            record["id"] = f"case2_{record['id']}"
            record["source_momentum"] = [-2, 0, 3]
            for projection in (4, 5, 6, 13):
                old_leaf = old_dataset.format(stout=5, projection=projection)
                new_leaf = record["dataset"].format(stout=5, projection=projection)
                handle[new_leaf] = handle[old_leaf][()]
    (case2 / "descriptor_cfg269_86764912.json").write_text(json.dumps({"correlators": case2_records}))
    np.savetxt(
        correlators / "renormalization" / module["Z_TABLE"],
        np.column_stack([np.full(19, 3.8), np.arange(19), np.ones(19), np.zeros(19)]),
    )
    output = tmp_path / "run"
    manifest = module["prepare"](data_root, output, [1, 2], archived_plan=archived_plan)
    if archived_plan:
        draws = json.loads((output / "bootstrap_draws.json").read_text())
        assert draws["configuration_ids"] == ids
        assert np.array_equal(np.asarray(draws["indices"]), indices)
    descriptor = output / "proton_gpd_gi_correlators.json"
    document = json.loads(descriptor.read_text())
    for record in document["correlators"]:
        selectors = record["selectors"]
        selectors.pop("configuration_ids")
        selectors["configuration_ids_from"] = {
            "json": str(correlators / "metadata.json"),
            "keys": ["selections", "Q200", "configuration_ids"],
        }
    descriptor.write_text(json.dumps(document))
    document = json.loads(manifest.read_text())
    document["metadata"]["workers"] = 1
    if paired_window:
        document["metadata"]["samples"] = 8
        pair = {"initial": {"tmin": 3, "tmax": 10}, "final": {"tmin": 4, "tmax": 10}}
        document["stages"]["correlator_analysis"]["jobs"][0]["pt2_windows_non_forward"] = [pair]
    agent_review = not archived_plan and not paired_window
    if agent_review:
        fourier_jobs = document["stages"]["fourier_transform"]["jobs"]
        fourier_jobs[0].pop("quasi_y_ls")
        fourier_jobs[0]["zmax"] = None
        backend, review_calls, bg_requests = review_backend(output, document)
    if legacy_bootstrap_metadata:
        document["stages"]["correlator_analysis"]["jobs"][0]["inputs"]["bootstrap_metadata"] = {
            "file": str(correlators / "metadata.json")
        }
    manifest.write_text(json.dumps(document))
    assert cli.main(["validate", str(manifest)]) == 0
    options = ["--provider", "synthetic"] if agent_review else ["--offline"]
    if agent_review:
        monkeypatch.setattr(cli, "create_backend", lambda *a, **kw: backend)
    else:
        def unexpected_backend(*_args, **_kwargs):
            pytest.fail("offline mode started a provider")
        monkeypatch.setattr(cli, "create_backend", unexpected_backend)
    assert cli.main(["run", str(manifest), *options, "--progress", "none"]) == 0
    review_path = output / "artifacts/05_review/q200_review/review.md"
    assert review_path.is_file()
    if agent_review:
        assert len(bg_requests) == 1 and bg_requests[0]["z_over_a"] == list(range(19))
        assert len(review_calls) == 2
        evidence = json.loads(review_calls[0][-1].content.split("\n\n", 1)[1])["review_context"]
        assert len(evidence["reports"]) == 4 and all(item["available"] for item in evidence["reports"])
        bare_summary = next(row for row in evidence["results"] if row["job_id"] == "q200_bare")
        diagnostics = bare_summary["diagnostics"]
        assert not any(key.startswith("plateau_") for key in diagnostics)
    else:
        report = review_path.read_text(encoding="utf-8")
        assert "Offline numerical Review" in report
        assert "plateau_comparisons" not in report
        assert "[../../04_matching/report.md]" in report
        consistency = json.loads((review_path.parent / "consistency.json").read_text())
        assert consistency["findings"] == []

    datasets = {p.parent.name: EnsembleData.from_netcdf(p) for p in (output / "artifacts").rglob("output.nc")}
    assert {"q200_bare", "q200_ri", "q200_bg", "q200_match"} <= datasets.keys()
    bare, renormalized, quasi, matched = (datasets[name] for name in ("q200_bare", "q200_ri", "q200_bg", "q200_match"))
    assert bare.dims == renormalized.dims == ["gpd", "flavor", "z"]
    assert quasi.dims == matched.dims == ["gpd", "flavor", "x"]
    assert quasi.coords["x"] == matched.coords["x"]
    assert len(quasi.coords["x"]) == (300 if archived_plan or paired_window else 200)
    assert bare.attrs["i_phase_correction"] == 1
    assert bare.attrs["amplitude_phase"] == 0
    summary = json.loads((output / "artifacts/01_correlator_analysis/q200_bare/summary.json").read_text())
    assert summary["decisions"]["method"] == "lsqfit"
    gpd_plot = output / "artifacts/01_correlator_analysis/q200_bare/plots/result_real.pdf"
    assert gpd_plot.is_file()
    assert "plots/result_real.pdf" in summary["artifacts"]
    assert bare.coords["gpd"] == ["H", "E"]
    assert bare.attrs["target_observable"] == "gpd"
    assert bare.attrs["phase_convention"] == "Q200 PT z-direction symmetrization and selected-case averaging"
    assert bare.attrs["polarization"] == "unpolarized"
    assert bare.attrs["he_definition"] == "lorentz_invariant"
    assert bare.attrs["nucleon_mass_lattice"] == 0.5
    assert bare.attrs["gpd_case_count"] == 2
    assert bare.attrs["gpd_case_coverage"] == "selected_q200_subset"
    assert json.loads(bare.attrs["gpd_case_ids"]) == [1, 2]
    assert json.loads(bare.attrs["gpd_case_momenta"])[0]["source"] == [2, 0, 3]
    assert bare.attrs["gpd_fit_candidate"] == summary["decisions"]["candidate_id"]
    assert quasi.attrs["ri_mom_conjugate_bare"] == 1
    expected_draw_hash = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest() if archived_plan else None
    assert quasi.attrs["renormalization_scheme"] == "ri_mom"
    assert quasi.attrs["coord_unit"] == "dimensionless"
    assert matched.attrs["renormalization_scheme"] == "msbar"
    assert matched.attrs["coord_unit"] == "dimensionless"
    assert matched.attrs["target_scale_gev"] == 2
    if paired_window:
        candidate = next(
            row for row in summary["diagnostics"]["candidates"]
            if row["candidate_id"] == summary["decisions"]["candidate_id"]
        )
        assert candidate["window"]["pt2_by_state"] == pair
        assert candidate["tune_z_values"] == [2, 4, 8]
    elif not archived_plan:
        report = (output / "artifacts/03_fourier_transform/report.md").read_text()
        assert "q200_bg" in report
    for item in (bare, renormalized, quasi, matched):
        assert item.attrs["configuration_ids"] == bare.attrs["configuration_ids"]
        assert item.attrs.get("bootstrap_indices_sha256") == expected_draw_hash
        assert item.attrs["resample_id"] == bare.attrs["resample_id"]
        assert np.isfinite(item.values).all()
