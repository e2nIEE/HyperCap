"""Split a pandapipes net at its active pressure controllers into sub-nets.

A net with several pressure levels is coupled by pressure controllers
(``press_control`` elements). This module cuts the net at the *active*
pressure controllers (``in_service=True`` and ``control_active=True``).
Every connected part is a pressure zone. After the cut, the zones are
hydraulically independent and can be optimized separately, e.g. with
:func:`hypercap.run.run_full_job`.

Per active controller:

- a virtual "regulator" sink at its ``from_junction`` (upstream zone)
  carries the aggregated demand of all sinks fed through the controller,
  including the virtual sinks of cascaded downstream controllers,
- a virtual ext_grid (slack) at its ``controlled_junction`` supplies the
  downstream zone with the controller's pressure set point. If the
  controlled junction lies on the upstream side, the ``to_junction`` is
  used instead. The virtual rows are flagged with an extra column
  ``virtual_slack`` in ``net.ext_grid``.

``group_by`` bundles the zones into sub-nets: per nominal pressure tier
(default), per controller cascade level (``"level"``) or one sub-net per
zone (``"zone"``). The report dataframe has one row per active controller.
It documents the junction topology, the groups and nominal pressures, the
set point, and which sinks were assigned to the controller.

Out-of-service controllers are dropped (closed branch). Controllers that
are in service but have an inactive control act as open hydraulic branches
and are replaced by short pipes. Their ``loss_coefficient`` cannot be
represented, so a warning is issued. The input net is not modified.

The junction reference columns of the branch tables are detected per
table, because they differ between pandapipes versions and net sources
(e.g. valves with ``from_junction``/``to_junction`` or with
``junction``/``element``).

Example
-------
>>> from hypercap.preprocessing.split_pressure_levels import (
...     GAS_PRESSURE_TIERS, split_by_pressure_levels)
>>> from hypercap.run import run_full_job
>>> sub_nets, report = split_by_pressure_levels(net, tiers=GAS_PRESSURE_TIERS)
>>> results = {tier: run_full_job(sub_net)  # highest -> lowest pressure
...            for tier, sub_net in sub_nets.items()}
"""

import copy
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pandapipes as ppi

#: Length of the short pipes replacing open, inactive pressure controllers [km].
SHORT_REPLACEMENT_LENGTH_KM = 1e-6

#: Example tiers for gas distribution: ``(label, inclusive upper bound of the
#: gauge pressure in bar)``, i.e. LP <= 100 mbar < MP <= 1 bar < HP.
GAS_PRESSURE_TIERS = (("LP", 0.1), ("MP", 1.0), ("HP", np.inf))

#: Branch tables that hydraulically connect two junctions.
_BRANCH_TABLES = ("pipe", "valve", "pump", "compressor", "flow_control",
                  "heat_exchanger", "circ_pump_mass", "circ_pump_pressure")

#: Node element tables that reference one junction via ``junction``.
_NODE_TABLES = ("sink", "source", "ext_grid")

#: Possible junction reference columns of a branch table, in order of
#: preference: standard branches, circulation pumps, and valve tables that
#: are modelled like pandapower switches.
_BRANCH_COLUMN_CANDIDATES = (
    ("from_junction", "to_junction"),
    ("return_junction", "flow_junction"),
    ("junction", "element"),
)

#: Geodata tables and the element table their index refers to.
_GEODATA_PARENTS = (
    ("pipe_geodata", "pipe"),
    ("junction_geodata", "junction"),
    ("valve_geodata", "valve"),
)

_GROUP_BY_OPTIONS = ("nominal_pressure", "level", "zone")
_PRESSURE_SOURCES = ("set_point", "pn_bar")

_REPORT_COLUMNS = [
    "press_control_id",
    "from_group",
    "to_group",
    "from_level",
    "to_level",
    "from_p_nom_bar",
    "to_p_nom_bar",
    "from_junction",
    "to_junction",
    "controlled_junction",
    "controlled_p_bar",
    "n_assigned_sinks",
    "mirrored_mdot_kg_per_s",
    "assigned_sinks",
    "cascaded_press_controls",
]


def _sink_load(sink, sink_id):
    """Return ``(mdot_kg_per_s, scaling_vector or None)`` of one sink."""
    mdot = sink.at[sink_id, "mdot_kg_per_s"]
    mdot = 0.0 if pd.isna(mdot) else float(mdot)
    vector = None
    if "scaling_loadcases" in sink.columns:
        raw = sink.at[sink_id, "scaling_loadcases"]
        if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) > 0:
            vector = [float(x) for x in raw]
    return mdot, vector


def _aggregate_loads(loads):
    """Aggregate ``[(mdot, scaling_vector or None), ...]`` into one load.

    The scaling vector is None unless at least one load carries one; then
    it is the demand-weighted elementwise average (missing vectors count as
    1.0 per loadcase).
    """
    total = float(sum(mdot for mdot, _ in loads))
    lengths = {len(vector) for _, vector in loads if vector is not None}
    if not lengths:
        return total, None
    if len(lengths) > 1:
        raise ValueError(
            "Assigned loads have scaling_loadcases vectors of different "
            f"lengths {sorted(lengths)}; cannot build a mirrored sink.")
    n_loadcases = lengths.pop()
    if total == 0.0:
        return total, [1.0] * n_loadcases
    scaling = [0.0] * n_loadcases
    for mdot, vector in loads:
        vector = vector if vector is not None else [1.0] * n_loadcases
        for k in range(n_loadcases):
            scaling[k] += mdot * vector[k]
    return total, [value / total for value in scaling]


def _bool_column(df, column, default=True):
    """Return a boolean series for ``column``, filling NaN with ``default``."""
    if column not in df.columns or df[column].isna().all():
        return pd.Series(default, index=df.index, dtype=bool)
    return df[column].fillna(default).astype(bool)


def _table(net, name):
    """Return the dataframe behind ``net[name]`` or None if missing/empty."""
    if name not in net:
        return None
    df = net[name]
    return df if df is not None and len(df) > 0 else None


def _junction_columns(df, table):
    """Return the columns through which ``table`` references junctions.

    Node elements use ``junction``. For branch tables, the first pair of
    :data:`_BRANCH_COLUMN_CANDIDATES` that exists in ``df`` is used.
    """
    if table in _NODE_TABLES:
        return ("junction",)
    for columns in _BRANCH_COLUMN_CANDIDATES:
        if all(col in df.columns for col in columns):
            return columns
    raise ValueError(
        f"Table {table!r} has none of the junction reference column pairs "
        f"{list(_BRANCH_COLUMN_CANDIDATES)}; its columns are "
        f"{list(df.columns)}.")


def _resolve_press_controls(net, in_service, control_active):
    """Resolve the press_control table on ``net`` in place.

    Closed controllers (out of service) are dropped. Open controllers with
    an inactive control are replaced by short pipes; their
    ``loss_coefficient`` cannot be represented (warning). Afterwards the
    ``press_control`` table is empty.
    """
    pc = net["press_control"]
    if pc is None or len(pc) == 0:
        return

    open_inactive = pc.index[in_service & ~control_active]
    if len(open_inactive) > 0:
        if _table(net, "pipe") is not None:
            fallback_diameter_m = float(net.pipe["diameter_m"].max())
        else:
            fallback_diameter_m = 1.0

        for idx in open_inactive:
            row = pc.loc[idx]
            diameter_m = fallback_diameter_m
            if "inner_diameter_mm" in pc.columns:
                inner_mm = row["inner_diameter_mm"]
                if not pd.isna(inner_mm):
                    diameter_m = float(inner_mm) / 1000.0
            if row["from_junction"] == row["to_junction"]:
                warnings.warn(
                    f"press_control {idx} connects identical junctions and "
                    f"is dropped instead of converted to a pipe.")
                continue
            ppi.create_pipe_from_parameters(
                net,
                from_junction=int(row["from_junction"]),
                to_junction=int(row["to_junction"]),
                length_km=SHORT_REPLACEMENT_LENGTH_KM,
                diameter_m=diameter_m,
                name=f"replacement_pipe_press_control_{idx}",
            )
            warnings.warn(
                f"press_control {idx} is in service with an inactive control "
                f"and is replaced by a short pipe. Its loss_coefficient is "
                f"not represented.")

    pc.drop(pc.index, inplace=True)


def _connectivity_graph(net):
    """Junction graph of all hydraulically connecting elements.

    Pipes are weighted with their ``length_km`` (used for the sink-to-
    regulator assignment); all zero-length branch elements (valves, pumps,
    ...) get weight 0. Parallel elements keep the smallest weight. The
    ``in_service`` status of pipes and branch elements is deliberately not
    evaluated: their physical presence is enough to keep zones connected.
    """
    graph = nx.Graph()
    graph.add_nodes_from(net.junction.index)

    for table in _BRANCH_TABLES:
        df = _table(net, table)
        if df is None:
            continue
        col_a, col_b = _junction_columns(df, table)
        for col in (col_a, col_b):
            unknown = df.index[~df[col].isin(net.junction.index)]
            if len(unknown) > 0:
                raise ValueError(
                    f"{len(unknown)} {table} rows (e.g. "
                    f"{list(unknown[:5])}) reference ids in column {col!r} "
                    f"that are not junctions. If {col!r} points to other "
                    f"elements (e.g. pipes), the {table!r} table needs "
                    f"dedicated handling.")

        if table == "pipe":
            weights = df["length_km"].fillna(0.0).astype(float)
        else:
            weights = [0.0] * len(df)

        for from_j, to_j, weight in zip(df[col_a], df[col_b], weights):
            if from_j == to_j:
                continue
            if graph.has_edge(from_j, to_j):
                weight = min(weight, graph[from_j][to_j]["weight"])
            graph.add_edge(from_j, to_j, weight=float(weight))

    return graph


def _filter_sub_net(net, keep_junctions):
    """Drop all elements that do not belong to ``keep_junctions`` in place.

    Indices are never reset so that cross-references between tables survive.
    """
    junctions = net.junction
    drop_junctions = junctions.index[~junctions.index.isin(keep_junctions)]
    if len(drop_junctions) > 0:
        junctions.drop(drop_junctions, inplace=True)

    for table in _BRANCH_TABLES + _NODE_TABLES:
        df = _table(net, table)
        if df is None:
            continue
        mask = np.ones(len(df), dtype=bool)
        for col in _junction_columns(df, table):
            mask &= df[col].isin(keep_junctions).values
        drop_rows = df.index[~mask]
        if len(drop_rows) > 0:
            df.drop(drop_rows, inplace=True)

    for geodata, parent in _GEODATA_PARENTS:
        gd = _table(net, geodata)
        if gd is None:
            continue
        parent_df = net[parent] if parent in net else None
        valid = set(parent_df.index) if parent_df is not None \
            and len(parent_df) else set()
        drop_rows = gd.index[~gd.index.isin(valid)]
        if len(drop_rows) > 0:
            gd.drop(drop_rows, inplace=True)


def _zone_nominal_pressures(net, components, zone_graph, regulators,
                            pressure_source="set_point"):
    """Return ``{zone: nominal pressure [bar]}``; NaN if unknown.

    ``"set_point"``: highest set point of the feeding controllers and of the
    ext_grids in the zone. ``"pn_bar"`` (also the fallback): median junction
    ``pn_bar`` of the zone.
    """
    ext_grid = _table(net, "ext_grid")
    if ext_grid is not None and "p_bar" not in ext_grid.columns:
        ext_grid = None
    if "pn_bar" in net.junction.columns:
        pn_bar = net.junction["pn_bar"]
    else:
        pn_bar = pd.Series(np.nan, index=net.junction.index)

    p_nom = {}
    for zone in zone_graph.nodes:
        values = []
        if pressure_source == "set_point":
            values = [regulators[k]["controlled_p_bar"]
                      for _, _, k in zone_graph.in_edges(zone, keys=True)]
            if ext_grid is not None:
                in_zone = ext_grid["junction"].isin(components[zone])
                values += ext_grid.loc[in_zone, "p_bar"].dropna().tolist()
        if not values:
            values = [pn_bar.loc[list(components[zone])].median()]
        p_nom[zone] = float(max(values))
    return p_nom


def _group_zones(level_of, p_nom, group_by, tiers=None, decimals=3):
    """Return ``({zone: group}, [groups from highest to lowest pressure])``."""
    if group_by == "level":
        group_of = dict(level_of)
    elif group_by == "zone":
        group_of = {zone: zone for zone in level_of}
    elif tiers is None:  # one group per distinct nominal pressure
        group_of = {zone: round(p, decimals) for zone, p in p_nom.items()}
    else:  # nominal pressure binned into tiers
        items = tiers.items() if isinstance(tiers, dict) else tiers
        bounds = sorted(items, key=lambda tier: tier[1])
        group_of = {}
        for zone, p in p_nom.items():
            label = next((name for name, p_max in bounds if p <= p_max),
                         None)
            if label is None:
                raise ValueError(
                    f"Nominal pressure {p:g} bar lies above all tiers; add "
                    f"a tier with p_max_bar=np.inf.")
            group_of[zone] = label

    # Order: highest pressure first ("level"/"zone": cascade level first).
    rank = {}
    for zone, group in group_of.items():
        p_desc = np.inf if np.isnan(p_nom[zone]) else -p_nom[zone]
        key = ((p_desc, level_of[zone]) if group_by == "nominal_pressure"
               else (level_of[zone], p_desc))
        rank[group] = min(rank.get(group, key), key)
    return group_of, sorted(rank, key=rank.get)


def split_by_pressure_levels(net, group_by="nominal_pressure", tiers=GAS_PRESSURE_TIERS,
                             pressure_source="set_point", decimals=3):
    """Cut a net at its active pressure controllers into independent sub-nets.

    Cutting all active ``press_control`` elements yields pressure zones.
    Each controller is a directed edge from-zone -> to-zone; this zone
    graph must be acyclic. The level of a zone is the length of the longest
    controller cascade from a zone without upstream controller (level 0 =
    top zone, must contain an ext_grid).

    Per controller, a virtual ext_grid (``virtual_slack=True``) is added in
    the downstream zone and a virtual sink at its ``from_junction`` in the
    upstream zone. Demands are cascaded bottom-up: a virtual sink also
    contains the virtual sinks of all downstream controllers assigned to
    it. The zones are then bundled into sub-nets according to
    ``group_by``. Zones within one sub-net stay hydraulically independent
    because each has its own slack.

    Parameters
    ----------
    net : pandapipesNet
        Net with ``press_control`` elements (not modified).
    group_by : {"nominal_pressure", "level", "zone"}
        ``"nominal_pressure"``: one sub-net per nominal pressure tier,
        ``"level"``: one sub-net per cascade level (previous behaviour),
        ``"zone"``: one sub-net per pressure zone.
    tiers : sequence of (label, p_max_bar) or dict {label: p_max_bar}
        Only for ``"nominal_pressure"``: tiers with inclusive upper bounds
        of the gauge pressure, e.g. :data:`GAS_PRESSURE_TIERS`. If None,
        every distinct nominal pressure (rounded to ``decimals``) forms its
        own tier.
    pressure_source : {"set_point", "pn_bar"}
        Nominal pressure of a zone: highest set point of the feeding
        controllers (top zones: ext_grid ``p_bar``) or median junction
        ``pn_bar``. ``pn_bar`` is also the fallback for ``"set_point"``.
    decimals : int
        Rounding of the nominal pressures if ``tiers`` is None.

    Returns
    -------
    tuple
        ``(sub_nets, report_df)``. ``sub_nets`` is a dict ``{group: net}``
        ordered from the highest to the lowest pressure. For ``"level"``
        and ``"zone"``, the cascade level is sorted first. The keys are the
        tier labels or nominal pressures [bar], the levels, or the zone
        ids. ``report_df`` has one row per active controller.

    Raises
    ------
    ValueError
        Raised if:

        - an option is invalid,
        - there is no active controller,
        - a branch table has unknown junction reference columns or
          references ids that are not junctions,
        - a controller does not separate two zones,
        - controllers form a cycle,
        - a top zone has no ext_grid,
        - a set point is missing,
        - a zone without controller carries loads,
        - (``"nominal_pressure"`` only) a zone has no nominal pressure or
          lies above all ``tiers``.
    """
    if group_by not in _GROUP_BY_OPTIONS:
        raise ValueError(f"Unknown group_by {group_by!r}; expected one of "
                         f"{_GROUP_BY_OPTIONS}.")
    if pressure_source not in _PRESSURE_SOURCES:
        raise ValueError(f"Unknown pressure_source {pressure_source!r}; "
                         f"expected one of {_PRESSURE_SOURCES}.")
    if tiers is not None and group_by != "nominal_pressure":
        warnings.warn(f"tiers is ignored for group_by={group_by!r}.")

    pc = _table(net, "press_control")
    if pc is None:
        raise ValueError(
            "net contains no press_control elements; there is nothing to "
            "split by pressure level.")

    in_service = _bool_column(pc, "in_service")
    control_active = _bool_column(pc, "control_active")
    active = in_service & control_active
    if not active.any():
        raise ValueError(
            "net contains no active press_control element (in_service and "
            "control_active both True); there is nothing to split by "
            "pressure level.")

    valid_junctions = set(net.junction.index)
    for col in ("from_junction", "to_junction", "controlled_junction"):
        missing = pc.index[active & ~pc[col].isin(valid_junctions)
                           & ~pc[col].isna()]
        if len(missing) > 0:
            raise ValueError(
                f"press_control rows {list(missing)} reference unknown "
                f"junctions in column {col!r}.")

    regulators = {}
    for idx in pc.index[active]:
        row = pc.loc[idx]
        from_j = int(row["from_junction"])
        to_j = int(row["to_junction"])
        if pd.isna(row["controlled_junction"]):
            controlled_j = to_j
        else:
            controlled_j = int(row["controlled_junction"])
        if pd.isna(row["controlled_p_bar"]):
            raise ValueError(
                f"press_control {idx} is active but has no controlled_p_bar "
                f"set point.")
        regulators[idx] = {
            "from_junction": from_j,
            "to_junction": to_j,
            "controlled_junction": controlled_j,
            "controlled_p_bar": float(row["controlled_p_bar"]),
        }

    # NB: pandapipesNet.copy() returns a plain dict in pandapipes 0.13,
    # whereas copy.deepcopy() preserves the net type.
    resolved = copy.deepcopy(net)
    _resolve_press_controls(resolved, in_service, control_active)

    graph = _connectivity_graph(resolved)
    components = [frozenset(comp) for comp in nx.connected_components(graph)]
    comp_of = {j: cid for cid, comp in enumerate(components) for j in comp}

    # ── Zone graph: one directed edge (from-zone -> to-zone) per controller
    zone_graph = nx.MultiDiGraph()
    for pc_id in sorted(regulators):
        info = regulators[pc_id]
        comp_from = comp_of[info["from_junction"]]
        comp_to = comp_of[info["to_junction"]]
        if comp_from == comp_to:
            raise ValueError(
                f"press_control {pc_id} does not separate two pressure "
                f"zones: both its junctions are connected by a bypass and "
                f"remain in the same zone.")
        info["comp_from"] = comp_from
        info["comp_to"] = comp_to
        info["entry"] = (info["controlled_junction"]
                         if comp_of[info["controlled_junction"]] == comp_to
                         else info["to_junction"])
        zone_graph.add_edge(comp_from, comp_to, key=pc_id)

    if not nx.is_directed_acyclic_graph(zone_graph):
        cycle = sorted({edge[2] for edge in nx.find_cycle(zone_graph)})
        raise ValueError(
            f"press_control elements {cycle} contradict each other: they "
            f"form a cycle of pressure zones.")

    # Level = longest controller cascade from a top zone (0 = highest).
    zone_order = list(nx.topological_sort(zone_graph))
    level_of = {}
    for zone in zone_order:
        upstream = [level_of[z] for z in zone_graph.predecessors(zone)]
        level_of[zone] = max(upstream) + 1 if upstream else 0

    ext_grid = _table(resolved, "ext_grid")
    ext_grid_junctions = (set(ext_grid["junction"]) if ext_grid is not None
                          else set())
    for zone, level in level_of.items():
        if level == 0 and not (components[zone] & ext_grid_junctions):
            pcs = sorted(k for _, _, k in
                         zone_graph.out_edges(zone, keys=True))
            raise ValueError(
                f"The zone upstream of press_control {pcs} has neither an "
                f"upstream press_control nor an ext_grid; it cannot supply "
                f"the zones below.")

    # ── Zones without any active controller ──────────────────────────
    sink = _table(resolved, "sink")
    source = _table(resolved, "source")
    for comp_id, comp in enumerate(components):
        if comp_id in level_of:
            continue
        has_load = False
        for table in (sink, source):
            if table is not None:
                mdots = table.loc[table["junction"].isin(comp),
                                  "mdot_kg_per_s"].fillna(0.0)
                has_load |= bool((mdots != 0.0).any())
        if has_load:
            raise ValueError(
                "A zone without any active press_control carries sinks or "
                "sources; it cannot be supplied. Check your press_control "
                "elements (some may be out of service).")
        warnings.warn(
            "A zone without any active press_control is dropped from all "
            "sub-nets.")

    # ── Cascade demands bottom-up (lowest level first) ───────────────
    mirrored = {}  # pc_id -> (mdot, scaling vector or None)
    assigned_sinks = {pc_id: [] for pc_id in regulators}
    cascaded = {pc_id: [] for pc_id in regulators}
    for zone in reversed(zone_order):
        entries = {k: regulators[k]["entry"]
                   for _, _, k in zone_graph.in_edges(zone, keys=True)}
        if not entries:
            continue  # top zone: nothing is passed further upstream

        # Loads = real sinks + virtual sinks of the controllers feeding
        # the zones below (already aggregated, processed earlier).
        loads = []  # (is_real_sink, id, junction, mdot, scaling vector)
        if sink is not None:
            in_zone = sink["junction"].isin(components[zone])
            for sink_id, junction in sink.loc[in_zone, "junction"].items():
                loads.append((True, sink_id, junction)
                             + _sink_load(sink, sink_id))
        for _, _, down_pc in zone_graph.out_edges(zone, keys=True):
            loads.append((False, down_pc,
                          regulators[down_pc]["from_junction"])
                         + mirrored[down_pc])

        sub_graph = graph.subgraph(components[zone])
        distances = {
            pc_id: nx.single_source_dijkstra_path_length(
                sub_graph, entry, weight="weight")
            for pc_id, entry in entries.items()}
        pc_ids = sorted(entries)
        grouped = {pc_id: [] for pc_id in pc_ids}
        for is_sink, load_id, junction, mdot, vector in loads:
            best = min(pc_ids, key=lambda p: (
                distances[p].get(junction, np.inf), p))
            grouped[best].append((mdot, vector))
            if is_sink:
                assigned_sinks[best].append(load_id)
            else:
                cascaded[best].append(load_id)
        for pc_id in pc_ids:
            mirrored[pc_id] = _aggregate_loads(grouped[pc_id])

    # ── Bundle zones into sub-nets ────────────────────────────────────
    p_nom = _zone_nominal_pressures(resolved, components, zone_graph,
                                    regulators, pressure_source)
    if group_by == "nominal_pressure":
        unknown = sorted(int(min(components[zone]))
                         for zone, p in p_nom.items() if np.isnan(p))
        if unknown:
            raise ValueError(
                f"No nominal pressure (set point, ext_grid p_bar or junction "
                f"pn_bar) for the zones containing junctions {unknown}; "
                f"fill pn_bar or use group_by='level'.")
    group_of, groups = _group_zones(level_of, p_nom, group_by, tiers,
                                    decimals)

    group_junctions = {group: set() for group in groups}
    for zone, group in group_of.items():
        group_junctions[group].update(components[zone])

    sub_nets = {}
    for group, junctions in group_junctions.items():
        sub_net = copy.deepcopy(resolved)
        _filter_sub_net(sub_net, junctions)
        sub_nets[group] = sub_net

    # ── Virtual sinks / ext_grids and report ──────────────────────────
    rows = []
    for pc_id in sorted(regulators):
        info = regulators[pc_id]
        zone_from, zone_to = info["comp_from"], info["comp_to"]
        if p_nom[zone_to] > p_nom[zone_from]:
            warnings.warn(
                f"press_control {pc_id}: downstream nominal pressure "
                f"{p_nom[zone_to]:g} bar exceeds upstream "
                f"{p_nom[zone_from]:g} bar; check set points / pn_bar.")
        mdot, scaling_vector = mirrored[pc_id]

        sink_kwargs = {}
        if scaling_vector is not None:
            sink_kwargs["scaling_loadcases"] = scaling_vector
        ppi.create_sink(
            sub_nets[group_of[zone_from]],
            junction=info["from_junction"],
            mdot_kg_per_s=mdot,
            name=f"virtual_regulator_sink_pc_{pc_id}",
            **sink_kwargs,
        )

        lower_net = sub_nets[group_of[zone_to]]
        eg_idx = ppi.create_ext_grid(
            lower_net,
            junction=info["entry"],
            p_bar=info["controlled_p_bar"],
            name=f"virtual_regulator_ext_grid_pc_{pc_id}",
        )
        if "virtual_slack" not in lower_net.ext_grid.columns:
            lower_net.ext_grid["virtual_slack"] = False
        lower_net.ext_grid.at[eg_idx, "virtual_slack"] = True

        rows.append({
            "press_control_id": pc_id,
            "from_group": group_of[zone_from],
            "to_group": group_of[zone_to],
            "from_level": level_of[zone_from],
            "to_level": level_of[zone_to],
            "from_p_nom_bar": p_nom[zone_from],
            "to_p_nom_bar": p_nom[zone_to],
            "from_junction": info["from_junction"],
            "to_junction": info["to_junction"],
            "controlled_junction": info["controlled_junction"],
            "controlled_p_bar": info["controlled_p_bar"],
            "n_assigned_sinks": len(assigned_sinks[pc_id]),
            "mirrored_mdot_kg_per_s": mdot,
            "assigned_sinks": sorted(assigned_sinks[pc_id]),
            "cascaded_press_controls": sorted(cascaded[pc_id]),
        })

    report_df = pd.DataFrame(rows, columns=_REPORT_COLUMNS)
    return sub_nets, report_df