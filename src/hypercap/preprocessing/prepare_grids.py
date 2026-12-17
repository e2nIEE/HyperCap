"""Loading and normalization of grid data (CSV/xlsx import,
coordinate matching between carriers).
"""
import pandapower as ppo
import pandapipes as ppi
import numpy as np
import ast
import json

import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from hypercap.toolbox.toolbox import convert_geodata_to_geojson_pps


# Known column pairs for junction references in branch tables
_JUNCTION_COLUMN_CANDIDATES = [
    ("from_junction", "to_junction"),
    ("junction", "element"),
]


def _get_junction_columns(df, table_name):
    """Return the start and end junction columns of a branch table."""
    for col_a, col_b in _JUNCTION_COLUMN_CANDIDATES:
        if col_a in df.columns and col_b in df.columns:
            return col_a, col_b
    raise KeyError(
        f"Table '{table_name}' has none of the known junction column "
        f"pairs {_JUNCTION_COLUMN_CANDIDATES}. Available columns: {list(df.columns)}"
    )


def _fallback_diameter(net, fallback_diameter_from_net):
    """Fallback diameter for elements without a valid diameter_m."""
    if fallback_diameter_from_net and "pipe" in net and not net.pipe.empty:
        return float(net.pipe.diameter_m.max())
    return 1.0  # safe default


def _replace_branches_with_pipes(
    net,
    table_name,
    short_length_m,
    fallback_diameter,
    remove_elements,
    name_prefix,
):
    """
    Replace all elements of a branch table (e.g. valve, flow_control)
    by very short pipes.

    Returns
    -------
    list
        Indices of the newly created pipes.
    """
    if table_name not in net or net[table_name].empty:
        return []

    df = net[table_name]
    col_from, col_to = _get_junction_columns(df, table_name)

    missing = set(df[col_from]).union(df[col_to]) - set(net.junction.index)
    if missing:
        raise ValueError(
            f"Table '{table_name}' references non-existing junctions: "
            f"{sorted(missing)}"
        )

    new_pipes = []
    for idx, elem in df.iterrows():
        diameter = elem["diameter_m"] if "diameter_m" in df.columns else None
        if diameter is None or pd.isna(diameter):
            diameter = fallback_diameter

        in_service = bool(elem["in_service"]) if "in_service" in df.columns else True

        pipe_idx = ppi.create_pipe_from_parameters(
            net,
            from_junction=int(elem[col_from]),
            to_junction=int(elem[col_to]),
            length_km=short_length_m / 1000,
            diameter_m=float(diameter),
            name=f"{name_prefix}_{idx}",
            in_service=in_service,
        )
        new_pipes.append(pipe_idx)

    if remove_elements:
        net[table_name].drop(net[table_name].index, inplace=True)
        net[table_name].reset_index(drop=True, inplace=True)

    return new_pipes


def replace_valves_with_pipes(
    net,
    short_length_m=1e-3,
    fallback_diameter_from_net=True,
    remove_valves=True,
    include_flow_controls=True,
):
    """
    Replaces all pandapipes valves (and optionally flow controls) by very short pipes.

    Parameters
    ----------
    net : pandapipesNet
    short_length_m : float
        Length of the replacement pipes [m]
    fallback_diameter_from_net : bool
        If True, use max(net.pipe.diameter_m) when diameter is missing
    remove_valves : bool
        If True, drop replaced valves / flow controls from their tables
    include_flow_controls : bool
        If True, also replace all elements in net.flow_control.
        Note: the controlled mass flow is lost, the replacement pipe
        behaves like a normal hydraulic connection.

    Returns
    -------
    dict
        {"valve": [...], "flow_control": [...]} with indices of the new pipes.
    """
    # Determine once up front, before any replacement (original pipes only)
    fallback = _fallback_diameter(net, fallback_diameter_from_net)

    created = {
        "valve": _replace_branches_with_pipes(
            net,
            "valve",
            short_length_m,
            fallback,
            remove_valves,
            name_prefix="replacement_pipe_valve",
        )
    }

    if include_flow_controls:
        created["flow_control"] = _replace_branches_with_pipes(
            net,
            "flow_control",
            short_length_m,
            fallback,
            remove_valves,
            name_prefix="replacement_pipe_flow_control",
        )

    return created


def replace_flow_controls_with_pipes(
    net,
    short_length_m=1e-3,
    fallback_diameter_from_net=True,
    remove_flow_controls=True,
):
    """
    Replaces all pandapipes flow controls by very short pipes.

    Returns
    -------
    list
        Indices of the newly created pipes.
    """
    fallback = _fallback_diameter(net, fallback_diameter_from_net)
    return _replace_branches_with_pipes(
        net,
        "flow_control",
        short_length_m,
        fallback,
        remove_flow_controls,
        name_prefix="replacement_pipe_flow_control",
    )


def replace_switches_with_lines(
    net,
    short_length_km=1e-6,
    remove_switches=True,
):
    """
    Replaces bus-bus switches with very short lines.

    Parameters
    ----------
    net : pandapowerNet
    short_length_km : float
        Length of the replacement line [km]
    remove_switches : bool
        If True, drop switches after replacement
    """

    if net.switch.empty:
        return

    if not net.line.empty:
        max_current = net.line.max_i_ka.max()
        candidate_lines = net.line[net.line.max_i_ka == max_current]
        std_type = candidate_lines.iloc[0].std_type
    else:
        std_type = "NAYY 4x150 SE"  # safe fallback

    switch_indices = []

    for idx, sw in net.switch.iterrows():
        if sw.et != "b":
            continue  # only bus-bus switches

        from_bus = sw.bus
        to_bus = sw.element

        line_idx = ppo.create_line(
            net,
            from_bus=from_bus,
            to_bus=to_bus,
            length_km=short_length_km,
            std_type=std_type,
            name=f"replacement_line_switch_{idx}",
        )

        switch_indices.append(idx)

    if remove_switches and switch_indices:
        net.switch.drop(switch_indices, inplace=True)
        net.switch.reset_index(drop=True, inplace=True)


def _parse_geo(geo):
    """Extract (x, y) coordinates from a geo field (dict or JSON/Python string)."""
    if geo is None or (isinstance(geo, float) and pd.isna(geo)):
        return None

    if isinstance(geo, dict):
        data = geo
    elif isinstance(geo, str):
        try:
            data = json.loads(geo)
        except (json.JSONDecodeError, TypeError):
            try:
                data = ast.literal_eval(geo)
            except (ValueError, SyntaxError):
                return None
    else:
        return None

    coords = data.get("coordinates")
    if not coords:
        return None
    return float(coords[0]), float(coords[1])


def create_house_indices(net_power, net_heat, mode="index", max_distance=None):
    """
    Create a shared "house_id" for sink-junctions (net_heat) and load-buses (net_power).

    Parameters
    ----------
    mode : {"index", "geo"}
        "index" : match by identical junction/bus indices (original logic).
        "geo"   : match by minimal geographic distance (column "geo").
    max_distance : float, optional
        Only for mode="geo": matches with larger distance are discarded.
    """
    net_heat.junction["to_house"] = None
    net_power.bus["from_house"] = None

    if mode == "index":
        _assign_by_index(net_power, net_heat)
    elif mode == "geo":
        _assign_by_geo(net_power, net_heat, max_distance=max_distance)
    else:
        raise ValueError(f"Unknown mode {mode!r}, allowed are 'index' or 'geo'.")


def _assign_by_index(net_power, net_heat):
    """Assign house ids by matching identical junction/bus indices."""
    house_id = 0
    for _, sink in net_heat.sink.iterrows():
        j_idx = sink["junction"]
        net_heat.junction.at[j_idx, "to_house"] = house_id
        house_id += 1

    for bus_idx, _ in net_power.bus.iterrows():
        loads_at_bus = net_power.load[net_power.load.bus == bus_idx]
        if len(loads_at_bus) == 0:
            continue

        if bus_idx in net_heat.junction.index:
            house_id = net_heat.junction.at[bus_idx, "to_house"]
            if house_id is not None:
                net_power.bus.at[bus_idx, "from_house"] = house_id


def _assign_by_geo(net_power, net_heat, max_distance=None):
    """Assign house ids by optimal geographic matching of sinks and loads.

    Computes a distance matrix between heat-junctions (with sinks) and
    power-buses (with loads) and uses the Hungarian algorithm to obtain a
    global 1:1 assignment minimizing the total distance. Pairs farther
    than ``max_distance`` are skipped.

    Parameters
    ----------
    net_power : pandapower.pandapowerNet
        Power network whose load buses are matched.
    net_heat : pandapipes.pandapipesNet
        Heating network whose sink junctions are matched.
    max_distance : float, optional
        Maximum allowed matching distance; matches above it are skipped.
    """
    # Junctions with connected sink + their coordinates
    sink_junction_ids = net_heat.sink["junction"].unique()
    junction_coords = {}
    for j_idx in sink_junction_ids:
        coords = _parse_geo(net_heat.junction.at[j_idx, "geo"])
        if coords is not None:
            junction_coords[j_idx] = coords

    # Buses with connected load + their coordinates
    load_bus_ids = net_power.load["bus"].unique()
    bus_coords = {}
    for bus_idx in load_bus_ids:
        coords = _parse_geo(net_power.bus.at[bus_idx, "geo"])
        if coords is not None:
            bus_coords[bus_idx] = coords

    if not junction_coords or not bus_coords:
        return

    junction_ids = list(junction_coords.keys())
    bus_ids = list(bus_coords.keys())

    junction_xy = np.array([junction_coords[j] for j in junction_ids])
    bus_xy = np.array([bus_coords[b] for b in bus_ids])

    # Distance matrix (n_junctions x n_buses) + globally optimal 1:1 assignment
    # (minimizes the total distance; also works with unequal counts)
    dist_matrix = cdist(junction_xy, bus_xy)
    row_ind, col_ind = linear_sum_assignment(dist_matrix)

    house_id = 0
    for r, c in zip(row_ind, col_ind):
        dist = dist_matrix[r, c]
        if max_distance is not None and dist > max_distance:
            continue

        j_idx = junction_ids[r]
        bus_idx = bus_ids[c]

        net_heat.junction.at[j_idx, "to_house"] = house_id
        net_power.bus.at[bus_idx, "from_house"] = house_id
        house_id += 1