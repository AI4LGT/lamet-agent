"""Strict correlator descriptor validation and HDF5 loading.

A dataset path may contain coordinate placeholders such as ``{tsep}`` and
``{z}``.  ``dataset_dims`` states the leaf-array axis order explicitly; the
loader never guesses axes from shapes. For ``lsqfit`` with ``decompose_gpd``,
raw three-point records use dimensions ``configuration,tau,z,packed_component``
with ``packed_component=[0,1,2,3,4,5,6,7]`` and selectors ``gpd_case``,
``projector``, ``gamma``, and ``stout``. The GPD polarization fixes the kernel
operator; gamma labels the actual current in each projection. Standard two-point records have equal
source and sink momenta. All selected records share one ``resample_group``;
optional real ``configuration_ids`` identify and align raw configuration rows.
``configuration_ids_from`` can point to an ordered JSON list in local metadata.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.stages.correlator_analysis.physics import GPD_OPERATORS


_GPD_GAMMA_ALIASES = {
    "g0": "gt", "g1": "gx", "g2": "gy", "g3": "gz", "g3g5": "gzg5", "s31": "gzgx", "s32": "gzgy",
}


def _c32p23_input_transform(values, record, ensemble):
    """Project the local denominator or rotate a GI numerator into the midpoint convention."""
    selectors = record["selectors"]
    transform = selectors["input_transform"]
    if ensemble.id != "C32P23" or selectors.get("gfix") != "GI":
        raise ValueError("C32P23 input transforms require C32P23 GI correlators")
    if transform == "c32p23_local_real":
        if record["correlator_type"] != "two_point" or record["dims"] != ["bootstrap", "t"] or selectors["bT"] != 0:
            raise ValueError("the C32P23 real denominator requires a local two-point function")
        denominator = values.real
        if not np.isfinite(denominator).all() or np.any(denominator == 0):
            raise ValueError("nonfinite or zero C32P23 local denominator")
        return denominator
    if transform != "c32p23_midpoint":
        raise ValueError(f"unknown input_transform: {transform!r}")
    if record["correlator_type"] != "qda" or record["dims"] != ["bootstrap", "t", "z"]:
        raise ValueError("the midpoint phase requires a bootstrap, t, z C32P23 numerator")
    if selectors.get("phase_convention") != "midpoint" or selectors["zdir"] not in (0, 1):
        raise ValueError("the midpoint phase requires the signed lattice direction zdir=0 or 1")
    pz = record["source_momentum"][2]
    if selectors["p1"] - selectors["p2"] != pz:
        raise ValueError("C32P23 midpoint rotation requires p1 - p2 = Pz")
    z = np.asarray(record["coords"]["z"])
    theta = 2 * np.pi * (selectors["p1"] - pz / 2) * z / ensemble.L_s * (-1) ** selectors["zdir"]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite C32P23 numerator")
    return values * np.exp(1j * theta)[None, None, :]


def _read_correlator_values(handle, record, configuration_count, sample_dim):
    dataset_dims = record["dataset_dims"]
    placeholders = re.findall(r"{([A-Za-z][A-Za-z0-9_]*)}", record["dataset"])
    if len(placeholders) != len(set(placeholders)) or any(
        dim not in record["dims"] or dim not in record["coords"] or dim in dataset_dims for dim in placeholders
    ):
        raise ValueError("dataset placeholders must be unique coordinate dimensions outside dataset_dims")
    remaining_dims = [dim for dim in record["dims"] if dim not in placeholders]
    if set(remaining_dims) != set(dataset_dims):
        raise ValueError("dataset_dims plus dataset placeholders must cover dims exactly")
    shape = [configuration_count if dim == sample_dim else len(record["coords"].get(dim, [])) for dim in record["dims"]]
    if any(size == 0 for size in shape):
        raise ValueError("every non-configuration dimension needs nonempty coordinates")
    values = None
    coordinate_products = itertools.product(*(record["coords"][dim] for dim in placeholders)) if placeholders else [()]
    for coordinate_values in coordinate_products:
        selected = dict(zip(placeholders, coordinate_values))
        dataset_name = record["dataset"].format(**selected)
        if dataset_name not in handle:
            raise ValueError(f"HDF5 dataset does not exist: {dataset_name}")
        leaf = np.asarray(handle[dataset_name])
        if leaf.ndim != len(dataset_dims):
            raise ValueError(f"dataset rank does not match dataset_dims: {dataset_name}")
        sizes = dict(zip(dataset_dims, leaf.shape))
        if sizes.get(sample_dim) != configuration_count:
            raise ValueError(f"configuration count does not match descriptor: {dataset_name}")
        for dim, size in sizes.items():
            if (record["selectors"].get("gpd_case") is not None and dim != sample_dim
                    and size != len(record["coords"][dim])):
                raise ValueError(f"Q200 coordinate {dim} length does not match {dataset_name}")
            if dim != sample_dim and size > len(record["coords"][dim]):
                raise ValueError(f"dataset is longer than declared coordinate {dim}: {dataset_name}")
        if values is None:
            values = np.zeros(shape, dtype=leaf.dtype)
        elif values.dtype != leaf.dtype:
            raise ValueError("templated HDF5 datasets must share one dtype")
        target_dims = [dim for dim in record["dims"] if dim not in placeholders]
        leaf = np.transpose(leaf, [dataset_dims.index(dim) for dim in target_dims])
        selection = []
        for dim in record["dims"]:
            if dim in selected:
                selection.append(record["coords"][dim].index(selected[dim]))
            elif dim == sample_dim:
                selection.append(slice(None))
            else:
                selection.append(slice(0, sizes[dim]))
        values[tuple(selection)] = leaf
    assert values is not None
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError("HDF5 correlator datasets must be real or complex numeric arrays")
    return values


def _c32p23_partition_mean(handle, record, ensemble, count):
    """Encode the mean of paired, individually normalized midpoint ratios for wf_over_2pt."""
    selectors = record["selectors"]
    partitions = selectors.get("momentum_partitions")
    pz = record["source_momentum"][2]
    if (
        not isinstance(partitions, list)
        or len(partitions) < 2
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(p) is not int for p in pair)
            or pair[0] - pair[1] != pz
            for pair in partitions
        )
        or len({tuple(pair) for pair in partitions}) != len(partitions)
        or "p1" in selectors
        or "p2" in selectors
    ):
        raise ValueError("a partition mean requires distinct [p1,p2] pairs with p1 - p2 = Pz")
    template = record["dataset"]
    local_template = selectors.get("partition_local_dataset")
    if not isinstance(local_template, str) or any(
        "{p1}" not in path or "{p2}" not in path for path in (template, local_template)
    ):
        raise ValueError("both numerator and local dataset paths must identify each momentum partition")
    ratios = []
    reference_local = None
    for p1, p2 in partitions:
        num = {
            **record,
            "dataset": template.replace("{p1}", str(p1)).replace("{p2}", str(p2)),
            "selectors": {**selectors, "input_transform": "c32p23_midpoint", "p1": p1, "p2": p2},
        }
        local = {
            **record,
            "dataset": local_template.format(p1=p1, p2=p2),
            "dims": ["bootstrap", "t"],
            "coords": {"t": record["coords"]["t"]},
            "correlator_type": "two_point",
            "selectors": {**selectors, "input_transform": "c32p23_local_real", "bT": 0},
        }
        rotated = _c32p23_input_transform(_read_correlator_values(handle, num, count, "bootstrap"), num, ensemble)
        denominator = _c32p23_input_transform(
            _read_correlator_values(handle, local, count, "bootstrap"), local, ensemble
        )
        if reference_local is None:
            reference_local = denominator
        ratios.append(rotated / denominator[..., None])
    # wf_over_2pt divides by this same measured real correlator. Its fit likelihood
    # then contains exactly the pointwise arithmetic mean of the individual ratios.
    values = np.mean(ratios, axis=0) * reference_local[..., None]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite C32P23 partition mean")
    return values


def _resolve_configuration_ids(records: list[dict[str, Any]], descriptor_directory: Path) -> None:
    metadata: dict[Path, Any] = {}
    for record in records:
        selectors = record.get("selectors")
        if not isinstance(selectors, dict) or "configuration_ids_from" not in selectors:
            continue
        ref = selectors["configuration_ids_from"]
        if ("configuration_ids" in selectors or not isinstance(ref, dict) or set(ref) != {"json", "keys"}
                or not isinstance(ref["json"], str) or not isinstance(ref["keys"], list)
                or not ref["keys"] or not all(isinstance(part, str) for part in ref["keys"])):
            raise ValueError("configuration_ids_from requires a JSON path and a nonempty list of object keys")
        path = (descriptor_directory / ref["json"]).resolve()
        if path.suffix.lower() != ".json":
            raise ValueError("configuration_ids_from must point to a .json file")
        if path not in metadata:
            metadata[path] = json.loads(path.read_text(encoding="utf-8"))
        ids = metadata[path]
        for key in ref["keys"]:
            if not isinstance(ids, dict) or key not in ids:
                raise ValueError("configuration_ids_from keys do not identify a metadata list")
            ids = ids[key]
        if (not isinstance(ids, list) or len(ids) != record["count"]
                or any(not isinstance(item, (int, str)) or isinstance(item, bool) for item in ids)
                or len(set(map(str, ids))) != len(ids)):
            raise ValueError("configuration_ids_from must identify each raw configuration uniquely in order")
        selectors["configuration_ids"] = list(map(str, ids))


def load_descriptor(path: Path, *, selected_ids: set[str] | None = None) -> dict[str, Any]:
    """Load the selected ensemble from one project correlator descriptor."""
    if path.suffix.lower() != ".json" or not path.is_file():
        raise ValueError(f"correlator descriptor must be an existing .json file: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"correlators"}:
        raise ValueError("project correlator descriptor requires exactly one correlators list")
    records = document["correlators"]
    if not isinstance(records, list) or not records or any(not isinstance(record, dict) for record in records):
        raise ValueError("project correlator descriptor requires a nonempty correlators list")
    record_ids = [record.get("id") for record in records]
    if any(not isinstance(value, str) or not value for value in record_ids) or len(set(record_ids)) != len(record_ids):
        raise ValueError("project correlator ids must be nonempty and unique")
    requested = set(record_ids) if selected_ids is None else selected_ids
    selected = [record for record in records if record["id"] in requested]
    if {record["id"] for record in selected} != requested:
        raise ValueError("selected record ids are not present in the project descriptor")
    ensembles = [record.get("ensemble") for record in selected]
    counts = [record.get("count") for record in selected]
    if any(not isinstance(value, dict) for value in ensembles) or any(value != ensembles[0] for value in ensembles[1:]):
        raise ValueError("selected correlators must share exactly one ensemble")
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 2 for value in counts):
        raise ValueError("correlator count must be an integer of at least two")
    if any(value != counts[0] for value in counts[1:]):
        raise ValueError("selected correlators must share one configuration count")
    _resolve_configuration_ids(selected, path.parent)
    descriptor = {
        "ensemble": ensembles[0],
        "configuration_count": counts[0],
        "correlators": [
            {key: value for key, value in record.items() if key not in {"ensemble", "count"}} for record in selected
        ],
    }
    try:
        ensemble = EnsembleInfo(**descriptor["ensemble"])
    except (TypeError, ValueError) as exc:
        raise ValueError("ensemble must contain exactly the EnsembleInfo fields") from exc
    configuration_count = descriptor["configuration_count"]
    if not isinstance(configuration_count, int) or isinstance(configuration_count, bool) or configuration_count < 2:
        raise ValueError("configuration_count must be an integer of at least two")
    configuration_ids = [str(index) for index in range(configuration_count)]
    output: dict[str, Any] = {"descriptor": descriptor, "configuration_ids": list(configuration_ids), "correlators": {}}
    for record in descriptor["correlators"]:
        if not isinstance(record, dict):
            raise ValueError("each correlator record must be an object")
        required = {
            "id",
            "format",
            "path",
            "dataset",
            "dataset_dims",
            "dims",
            "coords",
            "selectors",
            "correlator_type",
            "hadron",
            "source_momentum",
            "sink_momentum",
            "current",
            "source_sink_separation",
        }
        if set(record) - {"sampling"} != required:
            raise ValueError(f"correlator record must contain exactly: {sorted(required)}")
        sampling = record.get("sampling")
        if sampling is not None and (
            not isinstance(sampling, dict)
            or set(sampling) != {"mode", "resample_id"}
            or sampling["mode"] != "bootstrap"
            or not isinstance(sampling["resample_id"], str)
            or not sampling["resample_id"].strip()
        ):
            raise ValueError("sampling requires mode=bootstrap and a nonempty paired resample_id")
        if sampling is not None and "resample_group" in record.get("selectors", {}):
            raise ValueError("precomputed bootstrap inputs cannot declare a raw resample_group")
        sample_dim = "bootstrap" if sampling is not None else "configuration"
        if (
            not isinstance(record["id"], str)
            or not record["id"]
            or not isinstance(record["path"], str)
            or not isinstance(record["dataset"], str)
        ):
            raise ValueError("correlator id, path, and dataset must be strings")
        if record["id"] in output["correlators"]:
            raise ValueError(f"correlator id is repeated: {record['id']}")
        if (
            record["format"] != "hdf5"
            or not isinstance(record["dims"], list)
            or not record["dims"]
            or record["dims"][0] != sample_dim
        ):
            raise ValueError(f"HDF5 descriptor first dimension must be {sample_dim}")
        if any(not isinstance(dim, str) or not dim or dim == "resample" for dim in record["dims"]) or len(
            set(record["dims"])
        ) != len(record["dims"]):
            raise ValueError("descriptor dimensions must be unique nonempty names")
        if (
            not isinstance(record["coords"], dict)
            or not isinstance(record["dataset_dims"], list)
            or not isinstance(record["selectors"], dict)
        ):
            raise ValueError("coords, dataset_dims, and selectors must be explicit objects/lists")
        dataset_dims = record["dataset_dims"]
        if any(not isinstance(dim, str) or dim not in record["dims"] for dim in dataset_dims) or len(
            set(dataset_dims)
        ) != len(dataset_dims):
            raise ValueError("dataset_dims must be unique names from dims")
        if record["correlator_type"] not in {"two_point", "three_point", "qda"}:
            raise ValueError("correlator_type must be two_point, three_point, or qda")
        momenta = [record["source_momentum"], record["sink_momentum"]]
        if any(not isinstance(momentum, list) or len(momentum) != 3 for momentum in momenta) or any(
            not isinstance(value, int) or isinstance(value, bool) for momentum in momenta for value in momentum
        ):
            raise ValueError("source and sink momenta must be integer triples")
        if record["correlator_type"] == "two_point" and record["current"] is not None:
            raise ValueError("two-point correlators must have current=null")
        if record["correlator_type"] != "two_point" and not isinstance(record["current"], dict):
            raise ValueError("three-point and qDA correlators require a current object")
        selectors = record["selectors"]
        if record["correlator_type"] == "three_point" and "gpd_case" in selectors:
            if record["current"].get("kernel_operator") is None:
                polarization = str(selectors.get("polarization", "unpolarized")).lower()
                record["current"]["kernel_operator"] = GPD_OPERATORS.get(polarization)
            for key in ("gamma", "current_operator"):
                if selectors.get(key) is not None:
                    gamma = str(selectors[key]).lower()
                    selectors[key] = _GPD_GAMMA_ALIASES.get(gamma, gamma)
        if isinstance(record["current"], dict) and set(record["current"]) != {
            "kernel_operator",
            "parton",
            "renormalization_scheme",
        }:
            raise ValueError("current must contain exactly kernel_operator, parton, and renormalization_scheme")
        if record["source_sink_separation"] is not None and (
            not isinstance(record["source_sink_separation"], int)
            or isinstance(record["source_sink_separation"], bool)
            or record["source_sink_separation"] < 0
        ):
            raise ValueError("source_sink_separation must be a nonnegative integer or null")
        if (
            record["source_sink_separation"] is None
            and "tsep" not in record["dims"]
            and record["correlator_type"] == "three_point"
        ):
            raise ValueError("a null source_sink_separation requires an explicit tsep dimension")
        if not isinstance(record["hadron"], dict):
            raise ValueError("hadron must be an object")
        hdf5_path = Path(record["path"])
        if not hdf5_path.is_absolute():
            hdf5_path = path.parent / hdf5_path
        if not hdf5_path.is_file():
            raise ValueError(f"correlator HDF5 input does not exist: {hdf5_path.resolve()}")
        import h5py

        with h5py.File(hdf5_path, "r") as handle:
            if "input_transform" in record["selectors"] and (
                sampling is None
                or handle.attrs.get("resample_mode") != "bootstrap"
                or sampling["resample_id"] != handle.attrs.get("source_sha256")
            ):
                raise ValueError("C32P23 input transform requires the declared paired bootstrap source")
            if record["selectors"].get("input_transform") == "c32p23_midpoint_partition_mean":
                values = _c32p23_partition_mean(handle, record, ensemble, configuration_count)
            else:
                values = _read_correlator_values(handle, record, configuration_count, sample_dim)
        if record["selectors"].get("input_transform") not in {None, "c32p23_midpoint_partition_mean"}:
            values = _c32p23_input_transform(values, record, ensemble)
        dims = list(record["dims"])
        coords = record["coords"]
        if values.ndim != len(dims) or values.shape[0] != len(configuration_ids):
            raise ValueError(f"dataset shape does not match descriptor for {record['id']}")
        for dim, size in zip(dims[1:], values.shape[1:]):
            if dim not in coords or not isinstance(coords[dim], list) or len(coords[dim]) != size:
                raise ValueError(f"coordinate length does not match dimension {dim}")
        current = record.get("current") if isinstance(record.get("current"), dict) else {}
        attrs = {
            "correlator_id": record["id"],
            "correlator_type": record["correlator_type"],
            "hadron": record.get("hadron", {}).get("name")
            if isinstance(record.get("hadron"), dict)
            else record.get("hadron"),
            "source_momentum": json.dumps(record["source_momentum"]),
            "sink_momentum": json.dumps(record["sink_momentum"]),
            "momentum_gev": float(np.linalg.norm(record["sink_momentum"]) * ensemble.k_s),
            "units": json.dumps({"values": "dimensionless", **{dim: "lattice" for dim in dims[1:]}}),
            "coord_unit": "lattice",
        }
        for key in (
            "gfix",
            "volume",
            "source_operator",
            "sink_operator",
            "current_operator",
            "polarization",
            "bz_direction",
            "bT",
            "momentum",
            "zdir",
            "p1",
            "p2",
            "phase_convention",
            "input_transform",
            "resample_group",
            "observable",
            "bT_fm",
            "momentum_index",
            "gpd_case",
            "projector",
            "gamma",
            "stout",
            "gpd_flavor",
            "gpd_direction",
        ):
            if key in record["selectors"]:
                attrs[key] = record["selectors"][key]
        if attrs.get("input_transform") == "c32p23_local_real":
            attrs["local_dataset"] = record["dataset"]
        elif attrs.get("input_transform") == "c32p23_midpoint_partition_mean":
            parts = record["selectors"]["momentum_partitions"]
            attrs.update(
                momentum_partitions=json.dumps(parts),
                p1=json.dumps([pair[0] for pair in parts]),
                p2=json.dumps([pair[1] for pair in parts]),
                partition_combination="equal mean of separately midpoint-rotated local ratios per bootstrap and t",
                partition_reference_local_dataset=record["selectors"]["partition_local_dataset"].format(
                    p1=parts[0][0], p2=parts[0][1]
                ),
            )
        direction = record["selectors"].get("longitudinal_direction")
        if direction is not None:
            direction = np.asarray(direction, dtype=float)
            if direction.shape != (3,) or not np.all(np.isfinite(direction)) or np.linalg.norm(direction) == 0:
                raise ValueError("longitudinal_direction must be a finite nonzero three-vector")
            step = float(ensemble.a_s * np.linalg.norm(direction))
            authored_step = record["selectors"].get("bz_step_fm", step)
            if not np.isclose(float(authored_step), step, rtol=0.0, atol=1e-12):
                raise ValueError("bz_step_fm conflicts with lattice spacing and longitudinal_direction")
            attrs["longitudinal_direction"] = json.dumps(direction.tolist())
            attrs["bz_step_fm"] = step
            attrs["momentum_gev"] = float(
                ensemble.k_s * abs(np.dot(record["sink_momentum"], direction / np.linalg.norm(direction)))
            )
        if record["source_sink_separation"] is not None:
            attrs["source_sink_separation"] = int(record["source_sink_separation"])
        for key in ("kernel_operator", "parton", "renormalization_scheme"):
            value = record.get(key, current.get(key))
            if value is not None:
                attrs[key] = value
        if sampling is not None:
            attrs["resample_id"] = sampling["resample_id"]
            attrs["sampling_origin"] = "precomputed_bootstrap"
        raw = EnsembleData(
            ensemble,
            "bootstrap" if sampling is not None else "raw",
            [values[index] for index in range(values.shape[0])],
            dims[1:],
            {dim: coords[dim] for dim in dims[1:]},
            attrs=attrs,
            name=record["id"],
        )
        output["correlators"][record["id"]] = raw
    return output


def resample_correlators(
    raw: dict[str, Any],
    *,
    mode: str,
    group: str,
    bin_size: int,
    n_boot: int | None,
    seed: int,
    tracked: bool = False,
    bootstrap_indices: np.ndarray | None = None,
) -> dict[str, EnsembleData]:
    """Apply one explicit plan to every configuration-aligned correlator."""
    data = raw["correlators"]
    first = next(iter(data.values()))
    n_configurations = first.n_sample
    if any(item.n_sample != n_configurations for item in data.values()):
        raise ValueError("configuration counts differ inside one resample group")
    modes = {item.resample for item in data.values()}
    if modes != {"raw"}:
        if modes != {"bootstrap"}:
            raise ValueError("cannot mix raw configurations and precomputed bootstrap samples")
        if mode != "bootstrap" or bin_size != 1 or n_boot != n_configurations:
            raise ValueError("precomputed bootstrap requires bootstrap mode, bin_size=1 and matching samples")
        identifiers = {item.attrs.get("resample_id") for item in data.values()}
        if len(identifiers) != 1 or not next(iter(identifiers)):
            raise ValueError("precomputed bootstrap inputs require one matching nonempty resample_id")
        return dict(data)
    if bin_size < 1 or n_configurations // bin_size < 2:
        raise ValueError("bin_size leaves fewer than two configurations")
    plan_seed: int | None = None
    if mode == "bootstrap":
        plan_seed = int(seed)
        if tracked:
            digest = hashlib.sha256(f"lamet-bootstrap-v1:{seed}:{group}".encode()).digest()
            plan_seed = int.from_bytes(digest[:8], "little")
    elif mode != "jackknife":
        raise ValueError("resampling must be bootstrap or jackknife")
    explicit_digest = None
    if bootstrap_indices is not None:
        if (not tracked or mode != "bootstrap" or bin_size != 1
                or bootstrap_indices.shape != (n_boot, n_configurations)
                or bootstrap_indices.dtype.kind not in "iu"
                or np.any((bootstrap_indices < 0) | (bootstrap_indices >= n_configurations))):
            raise ValueError("explicit bootstrap indices require a tracked, unbinned plan of valid zero-based rows")
        explicit_digest = hashlib.sha256(bootstrap_indices.astype("<i8").tobytes()).hexdigest()
        plan_seed = None
    plan_header = json.dumps(
        {
            "group": group,
            "configurations": raw.get("configuration_ids", []),
            "bin_size": bin_size,
            "mode": mode,
            "n_boot": n_boot if mode == "bootstrap" else None,
            "seed": plan_seed,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if explicit_digest is not None:
        plan_header += explicit_digest.encode()
    resample_id = hashlib.sha256(plan_header).hexdigest()
    result: dict[str, EnsembleData] = {}
    for correlator_id, item in data.items():
        prepared = item.bin(bin_size) if bin_size > 1 else item
        if bootstrap_indices is not None:
            values = [np.asarray(prepared.values)[row].mean(axis=0) for row in bootstrap_indices]
            sampled = EnsembleData(prepared.ensemble, "bootstrap", values, prepared.dims, prepared.coords,
                                   attrs=prepared.attrs, name=prepared.name)
        elif mode == "bootstrap":
            sampled = prepared.bootstrap(int(n_boot), seed=plan_seed)
        else:
            sampled = prepared.jackknife()
        attrs = sampled.attrs
        attrs.update({"resample_id": resample_id, "resample_group": group})
        if tracked:
            frame_header = json.dumps(
                {"algorithm": "group-bootstrap-v1", "seed": int(seed), "samples": int(n_boot)}
                if mode == "bootstrap"
                else {"algorithm": "group-jackknife-v1"},
                sort_keys=True,
            )
            attrs.update(
                {
                    "replica_frame_id": hashlib.sha256(frame_header.encode()).hexdigest(),
                    "resample_lineage": json.dumps({group: resample_id}, sort_keys=True, separators=(",", ":")),
                    "configuration_ids": json.dumps(raw.get("configuration_ids", [])),
                }
            )
            if explicit_digest is not None:
                attrs["bootstrap_indices_sha256"] = explicit_digest
                attrs["replica_frame_id"] = resample_id
            if mode == "jackknife":
                attrs["jackknife_groups"] = json.dumps({group: sampled.n_sample}, sort_keys=True, separators=(",", ":"))
                attrs["central_estimator"] = "mean_native_jackknife"
        result[correlator_id] = EnsembleData(
            sampled.ensemble,
            sampled.resample,
            [sample for sample in sampled.values],
            sampled.dims,
            sampled.coords,
            attrs=attrs,
            name=sampled.name,
        )
    return result


def _finite_fit_configurations(data: EnsembleData, params: dict[str, Any]) -> np.ndarray:
    """Check only the authored likelihood domain, including all published z."""
    physical_shape = np.asarray(data.values).shape[1:]
    domain = np.ones(physical_shape, dtype=bool)
    scopes = set("+".join(params.get("fit_scope", [])).split("+"))
    if "t" in data.dims:
        times = np.asarray(data.coords["t"], dtype=float)
        is_qda = data.attrs.get("correlator_type") == "qda"
        if "ff" in scopes and is_qda and "z" not in data.dims:
            chosen = [0.5 * float(tsep) for window in params.get("pt3_windows", []) for tsep in window["tsep_ls"]]
            keep = np.isin(times, chosen) if chosen else np.ones(times.shape, dtype=bool)
        else:
            windows = [params["qda_window"]] if is_qda and params.get("qda_window") else params.get("pt2_windows", [])
            keep = np.zeros(times.shape, dtype=bool) if windows else np.ones(times.shape, dtype=bool)
            for window in windows:
                keep |= (times >= window["tmin"]) & (times < window["tmax"])
            if not is_qda and scopes & {"3pt_over_2pt", "FH"}:
                # The ratio likelihood also consumes measured two-point
                # values outside the spectral fit window.
                for window in params.get("pt3_windows", []):
                    keep |= np.isin(times, window["tsep_ls"])
                    if params.get("fitting_form") == "NonBreit":
                        for tsep in window["tsep_ls"]:
                            keep |= (times >= window["tau_cut"]) & (times <= tsep - window["tau_cut"])
        shape = [1] * len(data.dims)
        shape[data.dims.index("t")] = len(times)
        if is_qda and "z" in data.dims and params.get("qda_windows_by_z"):
            from ._qda_windows import qda_time_masks

            windows = [params["qda_window"]] if params.get("qda_window") else params.get("pt2_windows", [])
            if not windows:
                raise ValueError("qda_windows_by_z requires an explicit default time window")
            keep_by_z = np.zeros((len(times), len(data.coords["z"])), dtype=bool)
            for window in windows:
                keep_by_z |= qda_time_masks(times, data.coords["z"], window, params["qda_windows_by_z"])
            shape[data.dims.index("z")] = len(data.coords["z"])
            if data.dims.index("t") > data.dims.index("z"):
                keep_by_z = keep_by_z.T
            domain &= keep_by_z.reshape(shape)
        else:
            domain &= keep.reshape(shape)
    single_tsep = data.attrs.get("source_sink_separation") if params.get("decompose_gpd") is not None else None
    if "tau" in data.dims and ("tsep" in data.dims or single_tsep is not None):
        has_tsep_axis = "tsep" in data.dims
        tseps = np.asarray(data.coords["tsep"] if has_tsep_axis else [single_tsep], dtype=float)
        taus = np.asarray(data.coords["tau"], dtype=float)
        windows = params.get("pt3_windows", [])
        if not has_tsep_axis and windows and not any(single_tsep in window["tsep_ls"] for window in windows):
            return np.ones(data.n_sample, dtype=bool)
        keep = np.full((len(tseps), len(taus)), not bool(windows), dtype=bool)
        for window in windows:
            cut = int(window["tau_cut"])
            keep |= (
                np.isin(tseps, window["tsep_ls"])[:, None]
                & (taus[None, :] >= cut)
                & (taus[None, :] <= tseps[:, None] - cut)
            )
        shape = [1] * len(data.dims)
        shape[data.dims.index("tau")] = len(taus)
        if has_tsep_axis:
            shape[data.dims.index("tsep")] = len(tseps)
            if data.dims.index("tsep") > data.dims.index("tau"):
                keep = keep.T
        domain &= keep.reshape(shape)
    if not np.any(domain):
        raise ValueError("authored fit windows select no raw correlator data")
    values = np.asarray(data.values)[:, domain]
    # Ratios divide complex correlators before selecting a fitted component.
    # A nonfinite imaginary operand can therefore contaminate the real ratio.
    complex_arithmetic = params.get("tmd_phase_rotation") or bool(
        scopes & {"3pt_over_2pt", "3pt_over_3pt", "FH", "wf_over_2pt"}
    )
    if not complex_arithmetic and params.get("decompose_gpd") is None:
        if params.get("component") == "re":
            values = values.real
        elif params.get("component") == "im":
            values = values.imag
    return np.all(np.isfinite(values), axis=1)


def prepare_resampling_groups(document: dict[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    """Freeze one common configuration mask before any correlated job is fitted.

    The union is over every authored job's fit domain, so later branch choices
    cannot silently change the sampling plan of an already fitted observable.
    """
    block = document.get("stages", {}).get("correlator_analysis", {})
    groups: dict[str, dict[str, Any]] = {}
    masks: dict[str, np.ndarray] = {}
    exclusion_reasons: dict[str, dict[str, list[dict[str, str]]]] = {}
    for job in block.get("jobs", []):
        params = {**block.get("defaults", {}), **job}
        gpd_enabled = params.get("decompose_gpd") is not None
        sources = []
        for source in job.get("inputs", {}).get("correlators", []):
            path = Path(source["json"])
            if not path.is_absolute():
                path = root / path
            # Inspect selectors before loading large legacy datasets.
            records = json.loads(path.read_text(encoding="utf-8"))["correlators"]
            record = next(record for record in records if record["id"] == source["id"])
            sources.append((path, record))
        state_windows = params.get("pt2_windows_non_forward")
        if state_windows:
            initial_momenta = {
                tuple(record["source_momentum"]) for _, record in sources if record["correlator_type"] == "three_point"
            }
            final_momenta = {
                tuple(record["sink_momentum"]) for _, record in sources if record["correlator_type"] == "three_point"
            }
        for path, record in sources:
            group = record.get("selectors", {}).get("resample_group")
            if group is None:
                continue
            if not isinstance(group, str) or not group:
                raise ValueError("resample_group must be a nonempty string")
            loaded = load_descriptor(path, selected_ids={record["id"]})
            selectors = record["selectors"]
            if "configuration_ids_from" in selectors:
                loaded_record, = loaded["descriptor"]["correlators"]
                selectors = loaded_record["selectors"]
            identities = selectors.get("configuration_ids")
            data = loaded["correlators"][record["id"]]
            count = data.n_sample
            explicit = identities is not None
            identities = identities if explicit else list(range(count))
            if not isinstance(identities, list) or len(identities) != count or len(set(map(str, identities))) != count:
                raise ValueError("configuration_ids must uniquely identify every raw configuration in order")
            identities = list(map(str, identities))
            geometry = tuple(getattr(data.ensemble, name) for name in ("a_s", "a_t", "L_s", "L_t"))
            if group in groups:
                earlier = groups[group]
                same_ids = earlier["all_configuration_ids"] == identities
                if gpd_enabled and explicit and earlier["explicit_ids"]:
                    same_ids = set(earlier["all_configuration_ids"]) == set(identities)
                if not same_ids or earlier["geometry"] != geometry or earlier["explicit_ids"] != explicit:
                    raise ValueError(f"resample_group '{group}' has inconsistent configuration ordering or lattice")
            else:
                groups[group] = {
                    "all_configuration_ids": identities,
                    "canonical_configuration_ids": identities,
                    "geometry": geometry,
                    "explicit_ids": explicit,
                }
                masks[group] = np.ones(count, dtype=bool)
                exclusion_reasons[group] = {}
            if gpd_enabled and explicit and identities != groups[group]["canonical_configuration_ids"]:
                index_by_id = {identity: index for index, identity in enumerate(identities)}
                identities = groups[group]["canonical_configuration_ids"]
                order = [index_by_id[identity] for identity in identities]
                data = EnsembleData(
                    data.ensemble,
                    data.resample,
                    list(np.asarray(data.values)[order]),
                    data.dims,
                    data.coords,
                    attrs=data.attrs,
                    name=data.name,
                )
            fit_params = params
            if state_windows and record["correlator_type"] == "two_point":
                momentum = tuple(record["sink_momentum"])
                windows = []
                windows.extend(
                    pair[state]
                    for pair in state_windows
                    for state, momenta in (("initial", initial_momenta), ("final", final_momenta))
                    if momentum in momenta and pair[state] not in windows
                )
                fit_params = {
                    **params,
                    "pt2_windows": windows,
                }
            finite = _finite_fit_configurations(data, fit_params)
            masks[group] &= finite
            for index in np.flatnonzero(~finite):
                exclusion_reasons[group].setdefault(str(index), []).append(
                    {
                        "configuration_id": identities[index],
                        "job_id": job["id"],
                        "correlator_id": record["id"],
                        "reason": "nonfinite_in_authored_fit_domain",
                    }
                )
    for group, entry in groups.items():
        mask = masks[group]
        retained = np.flatnonzero(mask).tolist()
        if len(retained) // int(document["metadata"]["bin_size"]) < 2:
            raise ValueError(f"resample_group '{group}' has fewer than two valid configuration bins")
        entry.update(
            {
                "retained_indices": retained,
                "excluded_indices": np.flatnonzero(~mask).tolist(),
                "configuration_ids": [entry["canonical_configuration_ids"][index] for index in retained],
                "exclusion_reasons": {
                    index: sorted(reasons, key=lambda reason: (reason["job_id"], reason["correlator_id"]))
                    for index, reasons in sorted(exclusion_reasons[group].items(), key=lambda item: int(item[0]))
                },
            }
        )
    return groups


def ensure_raw_correlators(
    context: Any,
    selected_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Load the selected configuration-level correlators once for a job."""
    existing = context.state.get("raw_correlators")
    if isinstance(existing, dict):
        if selected_ids is not None and set(selected_ids) != set(existing):
            raise ValueError("correlators were already prepared with a different selection")
        return existing

    source = context.inputs["correlators"]
    if not isinstance(source, list):
        raise TypeError("correlators input must be a list of descriptor record selections")
    selections = source
    requested = set(selected_ids if selected_ids is not None else [item["id"] for item in selections])
    if not selections or not requested:
        raise ValueError("at least one correlator must be selected")

    by_path: dict[Path, list[str]] = {}
    for selection in selections:
        if not isinstance(selection, dict) or set(selection) != {"json", "id"}:
            raise TypeError("each correlator input must contain exactly json and id")
        path = selection["json"]
        identifier = selection["id"]
        if not isinstance(path, Path) or not isinstance(identifier, str):
            raise TypeError("correlator json must resolve to a Path and id must be a string")
        if identifier in requested:
            by_path.setdefault(path, []).append(identifier)
    selected: dict[str, Any] = {}
    records: dict[str, Any] = {}
    loaded_paths: list[Path] = []
    configuration_ids: list[str] | None = None
    ensemble: dict[str, Any] | None = None
    configuration_count: int | None = None
    for path, ids in by_path.items():
        loaded = load_descriptor(path, selected_ids=set(ids))
        loaded_paths.append(path)
        descriptor = loaded["descriptor"]
        current_ensemble = descriptor["ensemble"]
        current_count = descriptor["configuration_count"]
        if ensemble is None:
            ensemble = current_ensemble
            configuration_count = current_count
            configuration_ids = list(loaded["configuration_ids"])
        elif current_ensemble != ensemble or current_count != configuration_count:
            raise ValueError("selected correlators must share one ensemble and configuration count")
        selected.update(loaded["correlators"])
        records.update({record["id"]: record for record in descriptor["correlators"]})
    if set(selected) != requested:
        raise ValueError(
            f"selected correlator ids are not present in the project descriptors: {sorted(requested - set(selected))}"
        )
    context.state["correlator_descriptor_path"] = loaded_paths[0] if len(loaded_paths) == 1 else loaded_paths
    explicit_groups = {item.attrs.get("resample_group") for item in selected.values()}
    tracked = any(value is not None for value in explicit_groups)
    if tracked and (len(explicit_groups) != 1 or None in explicit_groups):
        raise ValueError("one correlator fit must use exactly one explicit resample_group")
    group = str(next(iter(explicit_groups))) if tracked else str((ensemble or {}).get("id", context.job_id))
    if tracked:
        shared = context.state.setdefault("stage_shared", {})
        groups = shared.get("resampling_groups", context.state.get("resampling_groups"))
        if groups is None:
            root = Path(context.manifest["metadata"]["root_directory"])
            if not root.is_absolute():
                root = context.manifest_path.parent / root
            groups = prepare_resampling_groups(context.manifest, root)
        shared["resampling_groups"] = groups
        context.state["resampling_groups"] = groups
        if group not in groups:
            raise ValueError(f"resampling group '{group}' was not preflighted")
        plan = groups[group]
        retained = np.asarray(plan["retained_indices"], dtype=int)
        configuration_ids = list(plan["configuration_ids"])
        gpd_enabled = getattr(context, "params", {}).get("decompose_gpd") is not None
        for identifier, item in selected.items():
            indices = retained
            if gpd_enabled:
                identities = records[identifier].get("selectors", {}).get("configuration_ids")
                if identities is not None:
                    index_by_id = {str(identity): index for index, identity in enumerate(identities)}
                    indices = [index_by_id[identity] for identity in configuration_ids]
            selected[identifier] = EnsembleData(
                item.ensemble,
                "raw",
                list(np.asarray(item.values)[indices]),
                item.dims,
                item.coords,
                attrs={
                    **item.attrs,
                    "excluded_configurations": json.dumps(plan["excluded_indices"]),
                    "excluded_configuration_reasons": json.dumps(plan["exclusion_reasons"], sort_keys=True),
                },
                name=item.name,
            )
    context.state["correlator_resample_group"] = group
    context.state["correlator_tracked_resampling"] = tracked
    context.state["correlator_records"] = records
    context.state["correlator_configuration_ids"] = configuration_ids or []
    context.state["raw_correlators"] = selected
    return selected


def ensure_correlators(
    context: Any,
    selected_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Load and resample the selected correlators once for a job."""
    existing = context.state.get("correlators")
    if isinstance(existing, dict):
        if selected_ids is not None and set(selected_ids) != set(existing):
            raise ValueError("correlators were already prepared with a different selection")
        return existing

    raw = ensure_raw_correlators(context, selected_ids)
    bootstrap_indices = None
    archive_path = context.inputs.get("bootstrap_metadata")
    if archive_path is not None:
        archive = json.loads(Path(archive_path).read_text(encoding="utf-8"))
        draw_plan = archive.get("bootstrap_index", archive)
        archive_ids = list(map(str, draw_plan["configuration_ids"]))
        if archive_ids != context.state.get("correlator_configuration_ids"):
            raise ValueError("bootstrap draw IDs must match the retained ordered correlator configuration IDs")
        bootstrap_indices = np.asarray(draw_plan["indices"])
    resampled = resample_correlators(
        {
            "correlators": raw,
            "configuration_ids": context.state.get("correlator_configuration_ids", []),
        },
        mode=context.manifest["metadata"]["resample_mode"],
        group=str(context.state.get("correlator_resample_group", context.job_id)),
        bin_size=context.manifest["metadata"]["bin_size"],
        n_boot=context.manifest["metadata"].get("samples"),
        seed=int(context.manifest["metadata"]["random_seed"]),
        tracked=bool(context.state.get("correlator_tracked_resampling", False)),
        bootstrap_indices=bootstrap_indices,
    )
    context.state["correlators"] = resampled
    return resampled


__all__ = [
    "ensure_correlators",
    "ensure_raw_correlators",
    "load_descriptor",
    "resample_correlators",
    "prepare_resampling_groups",
]
