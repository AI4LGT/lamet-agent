"""Adapt descriptor channels to the GPD correlator analysis."""

from __future__ import annotations

import json

import numpy as np

from lamet_agent.data import EnsembleData
from . import physics


def gpd_two_points(two, case, source, sink):
    matches = []
    for momentum in (source, sink):
        candidates = [
            item for item in two
            if all(tuple(json.loads(item.attrs[key])) == momentum for key in ("source_momentum", "sink_momentum"))
            and item.attrs.get("gpd_case", case) == case
        ]
        if len(candidates) != 1:
            raise ValueError(f"case {case} requires one two-point record for momentum {momentum}")
        matches.append(candidates[0])
    return tuple(matches)


def gpd_three_points(records, z_coords):
    """Return ordinary sample,tsep,tau,z correlators for the projected GPD fit lanes."""
    template = records[0]
    rows = physics.GPD_CHANNELS[str(template.attrs.get("polarization", "unpolarized")).lower()]
    source = tuple(json.loads(template.attrs["source_momentum"]))
    sink = tuple(json.loads(template.attrs["sink_momentum"]))
    tseps = sorted({int(record.attrs["source_sink_separation"]) for record in records})
    if z_coords[0] != 0 or any(right <= left for left, right in zip(z_coords, z_coords[1:])):
        raise ValueError("Q200 GPD records require one increasing z grid starting at zero")
    for record in records:
        if (tuple(json.loads(record.attrs["source_momentum"])) != source
                or tuple(json.loads(record.attrs["sink_momentum"])) != sink
                or record.attrs.get("gpd_case") != template.attrs.get("gpd_case")):
            raise ValueError(f"inconsistent GPD momenta or case on {record.name}")
        if any(record.attrs.get(key) != template.attrs.get(key) for key in (
            "resample_id", "resample_group", "replica_frame_id", "resample_lineage", "configuration_ids"
        )) or not np.array_equal(record.array.coords["resample"], template.array.coords["resample"]):
            raise ValueError(f"inconsistent GPD resampling identity on {record.name}")
        if (record.attrs.get("current_operator") is not None
                and str(record.attrs["current_operator"]).lower() != str(record.attrs.get("gamma", "")).lower()):
            raise ValueError(f"Q200 current_operator and gamma selectors disagree on {record.name}")
        tsep = int(record.attrs["source_sink_separation"])
        if list(record.coords["tau"]) != list(range(tsep + 1)) or list(record.coords["z"]) != z_coords:
            raise ValueError(f"inconsistent tau, z or tsep on {record.name}")
    if all(record.dims == ["tau", "z", "packed_component"] for record in records):
        channels = {
            (int(item.attrs["source_sink_separation"]), item.attrs["projector"], item.attrs["gamma"]): item
            for item in records
        }
        expected = {(tsep, projector, gamma) for tsep in tseps for projector, gamma in rows}
        if len(records) != len(expected) or set(channels) != expected:
            raise ValueError("packed Q200 inputs require one record per tsep, projector and current")
        if any(list(item.coords["packed_component"]) != list(range(8)) for item in records):
            raise ValueError("packed Q200 inputs require eight ordered real/imaginary components")
        values_by_tsep = [
            physics.flavor_combinations(np.stack([channels[(tsep, *key)].values for key in rows], axis=1))
            for tsep in tseps
        ]
    else:
        leaves = {}
        for item in records:
            if (item.dims != ["stout", "projection", "tau", "z"] or len(item.coords["stout"]) != 1
                    or set(item.coords["projection"]) != set(physics.PROJECTORS)):
                raise ValueError("Q200 separated inputs require one stout level and all four projectors")
            key = (int(item.attrs["source_sink_separation"]), item.attrs["gamma"],
                   item.attrs["gpd_flavor"], item.attrs["gpd_direction"])
            if key in leaves:
                raise ValueError(f"duplicate Q200 channel {key}")
            leaves[key] = item
        expected = {(tsep, gamma, flavor, direction) for tsep in tseps for _, gamma in rows
                    for flavor in ("u", "d") for direction in ("plus", "minus")}
        if set(leaves) != expected or len({item.coords["stout"][0] for item in records}) != 1:
            raise ValueError("Q200 requires every tsep/current/flavor/direction and one common stout level")
        values_by_tsep = []
        for tsep in tseps:
            packed_channels = []
            for proj, gamma in rows:
                packed = []
                for flavor, direction in physics.RAW_COLUMNS:
                    item = leaves[tsep, gamma, flavor, "plus" if direction == "z+" else "minus"]
                    raw = np.asarray(item.values)[:, 0, list(item.coords["projection"]).index(proj)]
                    packed.extend((raw.real, raw.imag))
                packed_channels.append(np.stack(packed, axis=-1))
            values_by_tsep.append(physics.flavor_combinations(np.stack(packed_channels, axis=1)))
    values = np.zeros(
        (template.n_sample, len(rows), len(physics.FLAVORS), len(physics.DIRECTIONS),
         len(tseps), max(tseps) + 1, len(z_coords)),
        dtype=complex,
    )
    for index, tsep in enumerate(tseps):
        values[:, :, :, :, index, :tsep + 1, :] = values_by_tsep[index]
    lanes = {}
    for channel in range(len(rows)):
        for flavor in range(len(physics.FLAVORS)):
            for direction in range(len(physics.DIRECTIONS)):
                lane = EnsembleData(
                    template.ensemble,
                    template.resample,
                    list(values[:, channel, flavor, direction, :, :, :]),
                    ["tsep", "tau", "z"],
                    {"tsep": tseps, "tau": list(range(max(tseps) + 1)), "z": z_coords},
                    attrs={
                        **{k: v for k, v in template.attrs.items() if k != "current_operator"},
                        "source_sink_separation": None,
                        "source_sink_separations": json.dumps(tseps),
                        "projector": rows[channel][0],
                        "gamma": rows[channel][1],
                        "gpd_flavor": physics.FLAVORS[flavor],
                        "gpd_direction": physics.DIRECTIONS[direction],
                    },
                    name=template.name,
                )
                lane.array = lane.array.assign_coords(resample=template.array.coords["resample"])
                lanes[(channel, flavor, direction)] = lane
    return lanes
