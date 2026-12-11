"""Prepare ordinary LaMET manifests from the user-supplied Q200 case descriptors."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from lamet_agent.stages.correlator_analysis._input import load_descriptor

Z_TABLE = "cA211b.30.32_stout5_g0_Z_scale5444_RI_pslash_quadratic_fit_sub0_csw1.dat"
THREE_POINT = re.compile(r"/(g[0-3])/Pi=[^/]+/(u|d)/(plus|minus)$")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def case_records(data, case, geometry, configuration_ids):
    base = data / "correlators" / "ETMC_L32T64_m260" / f"case{case}"
    files = sorted(base.rglob("descriptor_cfg269_86764912.json"))
    if len(files) != 1:
        raise ValueError(f"expected one descriptor_cfg269_86764912.json under {base}; found {len(files)}")
    descriptor = files[0]
    records = read_json(descriptor)["correlators"]
    selected, channels = [], set()
    source, sink = geometry["Pi"], geometry["Pf"]
    for record in records:
        dataset = record["dataset"]
        kind = record["correlator_type"]
        momenta = record["source_momentum"], record["sink_momentum"]
        if kind == "two_point":
            is_source = dataset.startswith(f"source/case{case}/Pi=") and momenta == (source, source)
            is_sink = dataset == "P3/cfg269_86764912" and momenta == (sink, sink)
            if not (is_source or is_sink):
                continue
            expected_dims = ["configuration", "t"]
        elif kind == "three_point":
            match = THREE_POINT.search(dataset)
            if match is None or momenta != (source, sink):
                continue
            gamma, flavor, direction = match.groups()
            if (gamma, flavor, direction) in channels:
                raise ValueError(f"case {case} has duplicate channel {match.groups()}")
            channels.add((gamma, flavor, direction))
            expected_dims = ["configuration", "stout", "projection", "tau", "z"]
            coords = record["coords"]
            z = list(range(21))
            signed_z = z if direction == "plus" else [-value for value in z]
            if (5 not in coords["stout"] or sorted(coords["projection"]) != [4, 5, 6, 13]
                    or coords["tau"] != list(range(11)) or coords["z"] not in (z, signed_z)
                    or record["source_sink_separation"] != 10):
                raise ValueError(f"unexpected Q200 grid in {record['id']}")
            # The HDF5 datasets already list separations in increasing |z| order.
            coords.update(stout=[5], z=z)
            record["selectors"].update(gamma=gamma, gpd_flavor=flavor, gpd_direction=direction)
        else:
            continue
        expected_leaf = ["t", "configuration"] if kind == "two_point" else ["tau", "z", "configuration"]
        if (record["dims"] != expected_dims or record["dataset_dims"] != expected_leaf
                or record["count"] != len(configuration_ids) or record.get("sampling") is not None):
            raise ValueError(f"unexpected raw Q200 axes/count in {record['id']}")
        selectors = record["selectors"]
        ids = selectors.get("configuration_ids")
        if ids is not None and list(map(str, ids)) != configuration_ids:
            raise ValueError(f"stored IDs disagree with Q200 metadata in {record['id']}")
        selectors.update(gpd_case=case, resample_group="q200_cfg269", configuration_ids=configuration_ids)
        record["path"] = str((descriptor.parent / record["path"]).resolve(strict=True))
        selected.append(record)
    if len(channels) != 16 or len(selected) != 18:
        raise ValueError(f"case {case} needs 16 three-point and 2 two-point records; found {len(selected)} total")
    return selected


def prepare(data, output, cases, archived_plan, *, plateau=False):
    metadata_path = data / "correlators" / "metadata.json"
    metadata = read_json(metadata_path)
    selection = metadata["selections"]["Q200"]
    ids = list(map(str, selection["configuration_ids"]))
    if len(ids) != 269 or len(set(ids)) != 269:
        raise ValueError("expected 269 distinct ordered Q200 configuration IDs")
    bootstrap_indices = None
    if archived_plan:
        bootstrap = metadata["bootstrap_index"]
        if list(map(str, bootstrap["configuration_ids"])) != ids:
            raise ValueError("archived draws and selected records require the same configuration order")
        bootstrap_indices = np.asarray(bootstrap["indices"])
        if (bootstrap_indices.shape != (100, 269) or bootstrap_indices.dtype.kind not in "iu"
                or np.any((bootstrap_indices < 0) | (bootstrap_indices >= 269))):
            raise ValueError("archive metadata needs a valid 100 x 269 zero-based bootstrap matrix")
    selected = [
        record for case in cases for record in case_records(data, case, selection["cases"][f"case{case}"], ids)
    ]
    table = (data / "correlators" / "renormalization" / Z_TABLE).resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    descriptor = output / "proton_gpd_gi_correlators.json"
    write_json(descriptor, {"correlators": selected})
    # Exercise the same descriptor reader as the numerical job, including every selected HDF5 leaf.
    load_descriptor(descriptor)
    manifest = read_json(Path(__file__).resolve().parents[1] / "examples" / "proton_gpd_gi_manifest.json")
    manifest["metadata"]["root_directory"] = str(output)
    manifest["metadata"]["artifacts_directory"] = str(output / "artifacts")
    correlator_jobs = manifest["stages"]["correlator_analysis"]["jobs"]
    if plateau:
        fitted, = correlator_jobs
        window, = fitted["pt3_windows"]
        tsep, = window["tsep_ls"]
        correlator_jobs[0] = {
            "id": fitted["id"], "analysis_method": "gpd_decomposition", "component": fitted["component"],
            "tsep": tsep, "tau_cut": window["tau_cut"], **fitted["decompose_gpd"], "inputs": fitted["inputs"],
        }
    ca_inputs = correlator_jobs[0]["inputs"]
    ca_inputs["correlators"] = [{"json": descriptor.name, "id": row["id"]} for row in selected]
    manifest["stages"]["renormalization"]["jobs"][0]["inputs"]["z_factor"] = {"file": str(table)}
    if archived_plan:
        bootstrap_path = output / "bootstrap_draws.json"
        write_json(bootstrap_path, {"configuration_ids": ids, "indices": bootstrap_indices.tolist()})
        ca_inputs["bootstrap_metadata"] = {"file": str(bootstrap_path.resolve())}
    path = output / "proton_gpd_gi_manifest.json"
    write_json(path, manifest)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="path to the extracted data_proton_gpd_gi directory")
    parser.add_argument("--output", type=Path, required=True, help="directory for generated manifest and results")
    parser.add_argument("--cases", type=int, nargs="+", choices=range(1, 9), default=[1])
    parser.add_argument("--use-archived-draws", action="store_true",
                        help="replay verified archived draws on the ordinary smoke x grid")
    parser.add_argument("--plateau", action="store_true", help="select the archived ratio-plateau estimator")
    args = parser.parse_args()
    if len(args.cases) != len(set(args.cases)):
        parser.error("--cases must be unique")
    try:
        print(prepare(args.data.resolve(), args.output.resolve(), args.cases, args.use_archived_draws,
                      plateau=args.plateau))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Q200 preflight: {exc}\n")


if __name__ == "__main__":
    main()
