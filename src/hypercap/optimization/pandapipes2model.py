"""
pipe_grid.py — Pipe grid optimization model.
All constants come from GridConfig.
"""

import math
from collections import defaultdict

import networkx as nx
import numpy as np
import pyomo.environ as pyo


# --- Hydraulic resistance coefficients ---


def _friction_colebrook(D_m: float, roughness_mm: float) -> float:
    """Approximate Darcy friction factor using the fully-rough Colebrook limit.

    Uses the simplified form ``f = [ -2 log10( eps / (3.7 D) ) ]^-2`` which
    neglects the Reynolds-number term, i.e. assumes fully turbulent flow.

    Parameters
    ----------
    D_m : float
        Internal pipe diameter in metres.
    roughness_mm : float
        Absolute roughness in millimetres.

    Returns
    -------
    float
        Darcy friction factor (dimensionless); ``0.025`` for degenerate inputs.
    """
    eps = roughness_mm * 1e-3
    if D_m < 1e-9 or eps < 1e-12:
        return 0.025
    return (1.0 / (-2.0 * math.log10(eps / (3.7 * D_m)))) ** 2


def r_coeff_liquid(L_m, D_m, roughness_mm, g):
    """Hydraulic resistance coefficient for a liquid-filled pipe (SI units).

    ``r = 8 f L / (pi^2 g D^5)`` so that ``head_loss = r * q_vol^2``.

    Parameters
    ----------
    L_m : float
        Pipe length in metres.
    D_m : float
        Internal diameter in metres.
    roughness_mm : float
        Roughness in millimetres.
    g : float
        Gravitational acceleration in m/s^2.

    Returns
    -------
    float
        Resistance coefficient with units s^2/m^5.
    """
    f = _friction_colebrook(D_m, roughness_mm)
    return 8.0 * f * L_m / (math.pi**2 * g * max(D_m, 1e-9) ** 5)


def r_coeff_gas(L_m, D_m, roughness_mm, Z, R_gas, T_K, pa2_to_bar2):
    """Hydraulic resistance coefficient for a gas pipe in bar^2/(kg/s)^2 units.

    ``r = 16 f L Z R T / (pi^2 D^5)`` converted from Pa^2 to bar^2.

    Parameters
    ----------
    L_m : float
        Pipe length in metres.
    D_m : float
        Internal diameter in metres.
    roughness_mm : float
        Roughness in millimetres.
    Z : float
        Compressibility factor (dimensionless).
    R_gas : float
        Specific gas constant in J/(kg K).
    T_K : float
        Gas temperature in kelvin.
    pa2_to_bar2 : float
        Conversion factor from Pa^2 to bar^2.

    Returns
    -------
    float
        Resistance coefficient in bar^2/(kg/s)^2.
    """
    f = _friction_colebrook(D_m, roughness_mm)
    r_pa2 = 16.0 * f * L_m * Z * R_gas * T_K / (math.pi**2 * max(D_m, 1e-9) ** 5)
    return r_pa2 * pa2_to_bar2


# --- Top-level model builders ---


def add_pipe_grid_elements_to_model(job, model) -> pyo.Model:
    """Create all pipe-grid sets, parameters, and flow variables on ``model``.

    Collects liquid/gas pipe edges from ``job.graph``, then delegates to the
    helpers that add junctions, pipes, pipe parameters, and edge-flow
    variables. If no pipe edges exist, an empty pipe set is created and the
    function returns early.

    Parameters
    ----------
    job : hypercap.optimization.multinet.OptimizationJob
        Job carrying the graph and configuration.
    model : pyomo.environ.Model
        Concrete model to extend.

    Returns
    -------
    pyomo.environ.Model
        The extended ``model``.
    """
    graph = job.graph
    cfg = job.config

    pipe_edges = [
        (u, v, k)
        for u, v, k, d in graph.edges(keys=True, data=True)
        if d.get("type") in ("liquid_pipe", "gas_pipe")
    ]
    if not pipe_edges:
        model.pipes = pyo.Set(initialize=[])
        return model

    _add_junctions(model, graph)
    _add_pipes(model, graph, cfg)
    _add_pipe_parameters(model, graph)
    _add_edge_flows(model, graph)
    return model


def add_pipe_grid_constraints_to_model(job, model) -> pyo.Model:
    """Add the pipe-grid mass-balance, perspective-diameter, and over-capacity constraints.

    A no-op when the model has no pipes.

    Parameters
    ----------
    job : hypercap.optimization.multinet.OptimizationJob
        Job carrying the graph and configuration.
    model : pyomo.environ.Model
        Concrete model to extend.

    Returns
    -------
    pyomo.environ.Model
        The extended ``model``.
    """
    if not model.pipes:
        return model

    graph = job.graph
    cfg = job.config

    _add_junction_balance_constraints(model, graph)
    _add_slack_junction_capacity_constraints(model, job)
    _add_perspective_diameter_constraints(model, graph, cfg)

    return model


# --- Grid elements: junctions, pipes, flows ---


def _add_junctions(model, graph):
    """Declare junction sets, carrier/temperature/injection parameters and the slack-injection variable.

    Fixes ``slack_injection_kg_per_s`` to zero on every non-slack junction
    so that only slack junctions can balance the network.
    """
    model.io_junctions = pyo.Set(
        initialize=[
            n
            for n, d in graph.nodes(data=True)
            if d["carrier"] in ("liquid", "gas") and d["type"] == "io"
        ],
        dimen=2,
    )
    model.slack_junctions = pyo.Set(
        initialize=[
            n
            for n, d in graph.nodes(data=True)
            if d["carrier"] in ("liquid", "gas") and d["type"] == "slack"
        ],
        dimen=2,
    )
    model.junctions = pyo.Set(
        initialize=[
            n
            for n, d in graph.nodes(data=True)
            if d["carrier"] in ("liquid", "gas")
        ],
        dimen=2,
    )
    model.junction_carrier = pyo.Param(
        model.junctions,
        initialize=lambda m, i, j: graph.nodes[(i, j)]["carrier"],
        within=pyo.Any,
    )
    model.junction_fluid_temperature_k = pyo.Param(
        model.junctions,
        initialize=lambda m, i, j: graph.nodes[(i, j)]["tfluid_k"],
    )
    model.junction_injection_kg_per_s = pyo.Param(
        model.loadcases,
        model.junctions,
        initialize=lambda m, lc, i, j: graph.nodes[(i, j)]["mdot_kg_per_s"][lc],
        within=pyo.Reals,
        mutable=False,
    )
    model.slack_injection_kg_per_s = pyo.Var(
        model.loadcases, model.junctions, domain=pyo.Reals, initialize=0.0
    )

    for (i, j) in model.junctions:
        for lc in model.loadcases:
            if (i, j) not in model.slack_junctions:
                model.slack_injection_kg_per_s[lc, i, j].fix(0.0)


def _add_pipes(model, graph, cfg):
    """Declare the pipe set, carrier subsets, and static pipe parameters.

    Creates ``pipes`` (all), ``liquid_pipes`` and ``gas_pipes`` sets, plus
    gas-constant, compressibility, temperature, carrier, length, diameter,
    friction, and fluid parameters pulled from the graph edges.

    Also declares the optional per-pipe diameter limit (graph attribute
    ``max_diameter_m``, ``inf`` when unset), the ``capacity_limited_pipes``
    subset of pipes with a finite limit, and the non-negative excess
    variable ``pipe_over_capacity_m`` measuring the built-diameter share
    above the permissible headroom.
    """
    pipes, liquid_pipes, gas_pipes = [], [], []
    for u, v, key, data in graph.edges(data=True, keys=True):
        carrier = str(data.get("carrier", "")).lower()
        if carrier not in {"liquid", "gas"}:
            continue
        assert isinstance(u, tuple) and len(u) == 2
        assert isinstance(v, tuple) and len(v) == 2
        p = (*u, *v, key)
        pipes.append(p)
        (liquid_pipes if carrier == "liquid" else gas_pipes).append(p)

    model.pipes = pyo.Set(initialize=pipes, dimen=5)
    model.liquid_pipes = pyo.Set(within=model.pipes, initialize=liquid_pipes, dimen=5)
    model.gas_pipes = pyo.Set(within=model.pipes, initialize=gas_pipes, dimen=5)

    model.compressibility_Z = pyo.Param(initialize=cfg.Z, within=pyo.PositiveReals)
    model.spec_gas_constant_R = pyo.Param(
        initialize=cfg.R_GAS, within=pyo.PositiveReals
    )

    model.pipe_temperature_k = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: 0.5
        * (graph.nodes[(i, j)]["tfluid_k"] + graph.nodes[(k, l)]["tfluid_k"]),
        within=pyo.PositiveReals,
    )
    model.pipe_carrier = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ]["carrier"],
        within=pyo.Any,
    )
    model.pipe_length_km = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ]["length_km"],
    )
    model.pipe_diameter_m = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ]["diameter_m"],
        mutable=True,
    )
    model.pipe_friction_mm = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ]["friction_mm"],
    )
    model.pipe_fluids = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ]["fluid"],
        within=pyo.Any,
    )

    # --- Optional per-pipe diameter limit (weiches Kapazitätslimit) ---
    model.pipe_max_diameter_m = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ].get("max_diameter_m", math.inf),
    )
    capacity_limited_pipes = [
        p for p in model.pipes
        if math.isfinite(float(pyo.value(model.pipe_max_diameter_m[p])))
    ]
    model.capacity_limited_pipes = pyo.Set(
        within=model.pipes,
        initialize=capacity_limited_pipes,
        dimen=5,
    )

    # Loose valid upper bound for the excess: the built diameter never
    # exceeds the largest configured candidate diameter. Tightened later
    # in _add_tight_variable_bounds_perspective.
    _d_ceiling = max(
        [float(cfg.D_MAX)]
        + [float(d) for d in cfg.D_BREAKPOINTS_GAS]
        + [float(d) for d in cfg.D_BREAKPOINTS_LIQUID]
    )

    # Ausbauanteil über dem zulässigen Spielraum (>= 0); nur für limitierte
    # Rohre. Mit Faktor > 1 setzt der Minimierer ihn auf
    # max(0, pipe_diameter_expansion - max(0, limit - pipe_diameter_m)).
    model.pipe_over_capacity_m = pyo.Var(
        model.capacity_limited_pipes,
        within=pyo.NonNegativeReals,
        bounds=lambda m, *p: (
            0.0,
            float(pyo.value(m.pipe_diameter_m[p])) + _d_ceiling,
        ),
        initialize=0.0,
    )


def _add_pipe_parameters(model, graph):
    """Add dynamic viscosity (mu) and density (rho) parameters per pipe."""
    model.pipe_mu_Pa_s = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ]["mu"],
        within=pyo.Reals,
    )
    model.pipe_rho_kg_per_m3 = pyo.Param(
        model.pipes,
        initialize=lambda m, i, j, k, l, key: graph.edges[
            ((i, j), (k, l), key)
        ]["rho"],
        within=pyo.PositiveReals,
    )


def _add_edge_flows(model, graph):
    """Create mass-flow and volume-flow variables plus the mass↔volume coupling constraint."""
    def init_flow(m, lc, i, j, k, l, key):
        """Initialise the mass-flow variable to half the edge capacity."""
        cap = graph.edges[((i, j), (k, l), key)].get("capacity_kg_per_s", 1.0)
        return 0.5 * cap + 1e-6

    model.pipe_mass_flow_kg_per_s = pyo.Var(
        model.loadcases, model.pipes, initialize=init_flow
    )
    model.pipe_vol_flow_m3_per_s = pyo.Var(
        model.loadcases, model.pipes, within=pyo.Reals
    )

    def _mass_to_vol(m, lc, *p):
        """Couple volume flow to mass flow via density: ``Q = m / rho``."""
        return (
            m.pipe_vol_flow_m3_per_s[lc, p]
            == m.pipe_mass_flow_kg_per_s[lc, p] / m.pipe_rho_kg_per_m3[p]
        )

    model.mass_to_volume = pyo.Constraint(
        model.loadcases, model.pipes, rule=_mass_to_vol
    )


# --- Grid constraints: junction balance ---


def _add_junction_balance_constraints(model, graph):
    """Enforce mass conservation at every junction and loadcase.

    ``pipe_out + ic_out - pipe_in - ic_in == junction_injection + slack_injection``.

    For CHP heat edges (gas→water, no power side) the *to*-side
    (water) mass flow uses ``ic_mdot_to_kg_per_s`` instead of
    ``ic_mdot_kg_per_s``, because the gas-in and water-out mass flows
    differ by the energy conversion.
    """
    net_in = defaultdict(list)
    net_out = defaultdict(list)
    inter_in = defaultdict(list)
    inter_out = defaultdict(list)

    for u, v, key, data in graph.edges(keys=True, data=True):
        if data.get("type") == "interconnection":
            ic_tuple = (*u, *v, key)
            inter_out[u].append(ic_tuple)
            is_chp_heat = (
                data.get("ic_type") == "chp"
                and data.get("power_net_idx") is None
            )
            inter_in[v].append((ic_tuple, is_chp_heat))

    for p in model.pipes:
        i, j, k, l, key = p
        net_out[(i, j)].append(p)
        net_in[(k, l)].append(p)

    def _balance(m, lc, i, j):
        """Mass-balance rule: pipe_out + ic_out - pipe_in - ic_in == injection + slack."""
        pipe_in = pyo.quicksum(m.pipe_mass_flow_kg_per_s[lc, e] for e in net_in[(i, j)])
        pipe_out = pyo.quicksum(m.pipe_mass_flow_kg_per_s[lc, e] for e in net_out[(i, j)])
        ic_in = pyo.quicksum(
            (m.ic_mdot_to_kg_per_s[lc, e] if is_chp_heat
             else m.ic_mdot_kg_per_s[lc, e])
            for e, is_chp_heat in inter_in[(i, j)]
        )
        ic_out = pyo.quicksum(m.ic_mdot_kg_per_s[lc, e] for e in inter_out[(i, j)])
        return (pipe_out + ic_out) - (pipe_in + ic_in) == (
            m.junction_injection_kg_per_s[lc, i, j]
            + m.slack_injection_kg_per_s[lc, i, j]
        )

    model.junction_mass_balance = pyo.Constraint(
        model.loadcases, model.junctions, rule=_balance
    )


def _add_slack_junction_capacity_constraints(model, job):

    graph = job.graph
    cfg = job.config

    # Strict KeyError here would break graphs whose nodes lack the slack
    # metadata (e.g. synthetic test graphs); absent attributes mean
    # "no existing slack capacity" / "no conversion" respectively.
    model.slack_junction_capacity_mw = pyo.Param(
        model.slack_junctions,
        initialize=lambda m, *sj: graph.nodes[sj].get("slack_capacity_mw", 0.0),
    )
    model.slack_junction_mw_per_kg_per_s = pyo.Param(
        model.slack_junctions,
        initialize=lambda m, *sj: graph.nodes[sj].get("slack_mw_per_kg_per_s", 0.0),
    )
    model.slack_junction_expansion_mw = pyo.Var(
        model.slack_junctions,
        bounds=(0, 100),
        initialize=0.0,
    )

    # --- Slack capacity constraint ---
    def slack_junction_max_capacity_constraint(m, lc, *sj):
        """Eingespeiste Leistung <= (Bestand + Ausbau) * zulässige Auslastung."""
        p_mw = m.slack_junction_mw_per_kg_per_s[sj] * m.slack_injection_kg_per_s[lc, sj]
        return (p_mw <= (m.slack_junction_capacity_mw[sj] + m.slack_junction_expansion_mw[sj])
                * cfg.hydraulic.slack_junction_loading_max_percent / 100)
    model.slack_junction_max_capacity_constraint = pyo.Constraint(
        model.loadcases, model.slack_junctions,
        rule=slack_junction_max_capacity_constraint,
    )

    model.slack_junction_built = pyo.Var(
        model.slack_junctions, domain=pyo.Binary, initialize=0,
    )

    def slack_junction_building_rule(
            m: pyo.Model,
            *sj: tuple,
    ):
        return m.slack_junction_expansion_mw[sj] <= 100 * m.slack_junction_built[sj]
    model.slack_junction_building_constraint = pyo.Constraint(
        model.slack_junctions,
        rule=slack_junction_building_rule,
    )


# --- Diameter-reduction config helpers ---


def _allow_diameter_reduction(cfg) -> bool:
    """Return whether existing pipes may be reduced below their installed diameter."""
    hydraulic = getattr(cfg, "hydraulic", None)
    if hydraulic is not None and hasattr(hydraulic, "allow_diameter_reduction"):
        return bool(hydraulic.allow_diameter_reduction)
    if hasattr(cfg, "ALLOW_DIAMETER_REDUCTION"):
        return bool(cfg.ALLOW_DIAMETER_REDUCTION)
    return True


def _n_diameter_breakpoints(cfg, default=6) -> int:
    """Return the configured number of diameter breakpoints (>= 1)."""
    optimization = getattr(cfg, "optimization", None)
    if optimization is not None and hasattr(optimization, "n_diameter_breakpoints"):
        return max(1, int(optimization.n_diameter_breakpoints))
    return max(1, int(default))


def _unique_sorted_floats(values, eps=1e-9) -> list[float]:
    """Return a sorted list of unique floats, merging values within ``eps``."""
    out = []
    for val in sorted(float(v) for v in values):
        if not out or abs(val - out[-1]) > eps:
            out.append(val)
    return out


# --- Resistance table precomputation ---


def _precompute_r_table(graph, pipes, model, cfg, d_bp=None):
    """Precompute the hydraulic resistance ``r`` for every pipe × diameter breakpoint.

    For each pipe, iterates over its breakpoint diameters (or the global
    liquid/gas defaults) and stores the resistance computed by
    :func:`r_coeff_gas` or :func:`r_coeff_liquid`.

    Parameters
    ----------
    graph : networkx.MultiDiGraph
        Multinet graph with pipe edge data.
    pipes : set
        Set of pipe tuples to include.
    model : pyomo.environ.Model
        Model (unused; kept for API symmetry).
    cfg : object
        Configuration providing fluid constants.
    d_bp : dict, optional
        Per-pipe breakpoint lists. If omitted, the global defaults from
        ``cfg`` are used.

    Returns
    -------
    dict
        Mapping ``(pipe, breakpoint_index) -> resistance``.
    """
    Z = cfg.Z
    R_gas = cfg.R_GAS
    g = cfg.G
    pa2_to_bar2 = cfg.PA2_TO_BAR2
    r_table = {}

    for u, v, key, data in graph.edges(data=True, keys=True):
        carrier = str(data.get("carrier", "")).lower()
        if carrier not in {"liquid", "gas"}:
            continue

        i, j = u
        kn, l = v
        p = (i, j, kn, l, key)
        if p not in pipes:
            continue

        L_m = data["length_km"] * 1e3
        rough_mm = data["friction_mm"]
        T_K = 0.5 * (graph.nodes[u]["tfluid_k"] + graph.nodes[v]["tfluid_k"])

        if d_bp is not None and p in d_bp:
            breakpoints = d_bp[p]
        else:
            breakpoints = (
                cfg.D_BREAKPOINTS_GAS
                if carrier == "gas"
                else cfg.D_BREAKPOINTS_LIQUID
            )

        for k, D in enumerate(breakpoints):
            if carrier == "gas":
                r_table[(p, k)] = r_coeff_gas(
                    L_m, D, rough_mm, Z, R_gas, T_K, pa2_to_bar2
                )
            else:
                r_table[(p, k)] = r_coeff_liquid(L_m, D, rough_mm, g)

    return r_table




# --- Pipe flow-capacity helpers ---


def _pipe_mdot_cap_from_headloss_kg_s(model, graph, cfg, p, D_hi=None):
    """Upper bound on mass flow (kg/s) for a pipe from the max headloss and largest diameter.

    For gas pipes, ``q = sqrt(MAX_DP2_PER_M * L / r)``; for liquid pipes,
    ``q_vol = sqrt((MAX_DP_PER_M / (rho g)) * L / r)`` then converted to
    mass flow. Both are capped by ``cfg.MDOT_MAX``.
    """
    i, j, k, l, key = p
    u = (i, j)
    v = (k, l)

    carrier = str(pyo.value(model.pipe_carrier[p])).lower()
    rho = float(pyo.value(model.pipe_rho_kg_per_m3[p]))
    L_m = float(pyo.value(model.pipe_length_km[p])) * 1e3
    rough_mm = float(pyo.value(model.pipe_friction_mm[p]))
    T_K = 0.5 * (graph.nodes[u]["tfluid_k"] + graph.nodes[v]["tfluid_k"])

    if D_hi is None:
        D_hi = max(
            cfg.D_BREAKPOINTS_GAS if carrier == "gas" else cfg.D_BREAKPOINTS_LIQUID
        )
    D_hi = max(float(D_hi), 1e-9)

    if carrier == "gas":
        r_min = r_coeff_gas(
            L_m, D_hi, rough_mm, cfg.Z, cfg.R_GAS, T_K, cfg.PA2_TO_BAR2
        )
        q_cap_kg_s = math.sqrt((cfg.MAX_DP2_PER_M_BAR2 * L_m) / max(r_min, 1e-18))
        return min(cfg.MDOT_MAX, q_cap_kg_s)

    r_min = r_coeff_liquid(L_m, D_hi, rough_mm, cfg.G)
    q_cap_m3_s = math.sqrt(
        ((cfg.MAX_DP_PER_M / (rho * cfg.G)) * L_m) / max(r_min, 1e-18)
    )
    return min(cfg.MDOT_MAX, rho * q_cap_m3_s)


def _bridge_cut_cap_from_stats(
    injection_a_kg_s,
    total_injection_kg_s,
    slack_count_a,
    total_slack_count,
    bridge_margin,
    eps,
):
    """
    Compute the flow cap for a bridge pipe using precomputed side statistics.

    Side A is the component found by virtually removing the bridge and
    traversing from one endpoint. Side B is derived from total values.

    If one side has no slack node, its fixed net injection must pass through
    the bridge. If both sides have slack, no finite cut-based cap follows from
    fixed injections alone.
    """
    injection_b_kg_s = total_injection_kg_s - injection_a_kg_s
    slack_count_b = total_slack_count - slack_count_a

    if slack_count_a == 0:
        return max(bridge_margin * abs(injection_a_kg_s), eps)

    if slack_count_b == 0:
        return max(bridge_margin * abs(injection_b_kg_s), eps)

    return math.inf


def _component_stats_without_edge(
    adjacency,
    start,
    edge_u,
    edge_v,
    loadcases,
    injections,
    slack_nodes,
):
    """
    Traverse one side of a virtually removed undirected edge.

    No graph copy is created. Only aggregate statistics are returned.

    Parameters
    ----------
    adjacency:
        Dict[node, tuple[node, ...]] for the carrier's simple graph.
    start:
        Traversal starting node, normally one endpoint of the bridge.
    edge_u, edge_v:
        The virtually removed undirected bridge edge.
    loadcases:
        List of loadcase IDs.
    injections:
        Dict[(loadcase, node), injection_kg_per_s].
    slack_nodes:
        Set of slack junction nodes.

    Returns
    -------
    injection_sum:
        Dict[loadcase, total injection on the traversed side].
    slack_count:
        Number of slack nodes on the traversed side.
    """
    visited = {start}
    stack = [start]

    injection_sum = {lc: 0.0 for lc in loadcases}
    slack_count = 0

    while stack:
        node = stack.pop()

        if node in slack_nodes:
            slack_count += 1

        for lc in loadcases:
            injection_sum[lc] += injections[(lc, node)]

        for neighbour in adjacency[node]:
            # Virtually remove edge_u -- edge_v.
            if (
                (node == edge_u and neighbour == edge_v)
                or (node == edge_v and neighbour == edge_u)
            ):
                continue

            if neighbour not in visited:
                visited.add(neighbour)
                stack.append(neighbour)

    return injection_sum, slack_count


# --- Per-pipe q_max precomputation ---


def _precompute_q_max_per_pipe_per_loadcase(model, graph, cfg, d_bp=None):
    """
    Compute q_max[(lc, p)] without copying a MultiGraph per pipe.

    Units
    -----
    gas:
        kg/s
    liquid:
        m³/s

    Notes
    -----
    - Non-bridge pipes can carry circulation; they use the hydraulic fallback.
    - For bridge pipes, the cap is derived from net injections on the side
      without a slack node.
    - NetworkX bridge detection is performed once per carrier.
    """

    def _cfg_float(name, default):
        """Read ``name`` from ``cfg`` (dict or attribute) with a float fallback."""
        if cfg is None:
            return float(default)
        if isinstance(cfg, dict):
            return float(cfg.get(name, default))
        return float(getattr(cfg, name, default))

    def _edge_key(u, v):
        """Order-independent identifier for one undirected simple edge."""
        return frozenset((u, v))

    bridge_margin = _cfg_float("qmax_bridge_margin", 1.10)
    eps = _cfg_float("qmax_eps", 1e-6)

    loadcases = list(model.loadcases)
    q_max = {}

    # Cache static pipe data. This avoids repeated pyo.value() calls later.
    pipe_carrier = {}
    pipe_rho = {}
    pipe_fallback_kg_s = {}
    pipes_by_carrier = defaultdict(list)

    for p in model.pipes:
        carrier = str(pyo.value(model.pipe_carrier[p])).lower()
        rho = float(pyo.value(model.pipe_rho_kg_per_m3[p]))

        pipe_carrier[p] = carrier
        pipe_rho[p] = rho
        pipes_by_carrier[carrier].append(p)

        d_hi = None
        if d_bp is not None and p in d_bp and d_bp[p]:
            d_hi = max(float(diameter) for diameter in d_bp[p])

        pipe_fallback_kg_s[p] = _pipe_mdot_cap_from_headloss_kg_s(
            model=model,
            graph=graph,
            cfg=cfg,
            p=p,
            D_hi=d_hi,
        )

    injections = {
        (lc, node): float(
            pyo.value(model.junction_injection_kg_per_s[lc, node])
        )
        for lc in loadcases
        for node in model.junctions
    }

    slack_nodes = set(model.slack_junctions)

    for carrier, carrier_pipes in pipes_by_carrier.items():
        simple_graph = nx.Graph()
        edge_multiplicity = defaultdict(int)

        # Mapping used to convert a simple bridge edge back into the unique
        # physical pipe. It is valid only if multiplicity is exactly one.
        unique_pipe_by_edge = {}

        for p in carrier_pipes:
            i, j, k, l, edge_id = p
            u = (i, j)
            v = (k, l)

            edge_key = _edge_key(u, v)

            edge_multiplicity[edge_key] += 1
            simple_graph.add_edge(u, v)

            if edge_multiplicity[edge_key] == 1:
                unique_pipe_by_edge[edge_key] = p
            else:
                # Parallel pipes: neither physical pipe is a bridge.
                unique_pipe_by_edge.pop(edge_key, None)

        # A simple edge is a real bridge only if one physical pipe connects
        # its two endpoints.
        bridge_edges = {
            _edge_key(u, v)
            for u, v in nx.bridges(simple_graph)
            if edge_multiplicity[_edge_key(u, v)] == 1
        }

        bridge_pipes = {
            unique_pipe_by_edge[edge_key]
            for edge_key in bridge_edges
        }

        # No NetworkX views are created repeatedly during DFS.
        adjacency = {
            node: tuple(simple_graph.neighbors(node))
            for node in simple_graph.nodes
        }

        # Totals per original connected component.
        # The two sides of a bridge remain in the same original connected
        # component, so side B can be calculated as total - side A.
        node_component = {}
        component_total_injection = {}
        component_total_slack_count = {}

        for component_id, component_nodes in enumerate(
            nx.connected_components(simple_graph)
        ):
            total_slack_count = 0

            for node in component_nodes:
                node_component[node] = component_id

                if node in slack_nodes:
                    total_slack_count += 1

            component_total_slack_count[component_id] = total_slack_count

            for lc in loadcases:
                component_total_injection[(component_id, lc)] = sum(
                    injections[(lc, node)]
                    for node in component_nodes
                )

        # First assign fallback bounds to all non-bridge pipes.
        for p in carrier_pipes:
            if p in bridge_pipes:
                continue

            fallback_kg_s = pipe_fallback_kg_s[p]

            for lc in loadcases:
                q_max[(lc, p)] = (
                    fallback_kg_s
                    if carrier == "gas"
                    else fallback_kg_s / pipe_rho[p]
                )

        # For every true bridge, traverse one side only and derive the other
        # side from connected-component totals.
        for p in bridge_pipes:
            i, j, k, l, edge_id = p
            u = (i, j)
            v = (k, l)

            injection_a, slack_count_a = _component_stats_without_edge(
                adjacency=adjacency,
                start=u,
                edge_u=u,
                edge_v=v,
                loadcases=loadcases,
                injections=injections,
                slack_nodes=slack_nodes,
            )

            component_id = node_component[u]
            total_slack_count = component_total_slack_count[component_id]
            fallback_kg_s = pipe_fallback_kg_s[p]

            for lc in loadcases:
                total_injection_kg_s = component_total_injection[
                    (component_id, lc)
                ]

                cut_cap_kg_s = _bridge_cut_cap_from_stats(
                    injection_a_kg_s=injection_a[lc],
                    total_injection_kg_s=total_injection_kg_s,
                    slack_count_a=slack_count_a,
                    total_slack_count=total_slack_count,
                    bridge_margin=bridge_margin,
                    eps=eps,
                )

                flow_kg_s = min(cut_cap_kg_s, fallback_kg_s)

                q_max[(lc, p)] = (
                    flow_kg_s
                    if carrier == "gas"
                    else flow_kg_s / pipe_rho[p]
                )

    return q_max


# --- Diameter breakpoints ---


def _compute_pipe_breakpoints(D_min: float, D_max: float, n_points: int = 6) -> list[float]:
    """Generate ``n_points`` log-spaced diameter breakpoints between ``D_min`` and ``D_max``.

    Parameters
    ----------
    D_min : float
        Smallest breakpoint diameter (m), must be > 0.
    D_max : float
        Largest breakpoint diameter (m), must be > 0.
    n_points : int, optional
        Number of breakpoints to generate (default 6).

    Returns
    -------
    list[float]
        Log-spaced diameters in metres.

    Raises
    ------
    ValueError
        If either bound is non-positive.
    """
    n_points = max(1, int(n_points))
    if D_min <= 0.0 or D_max <= 0.0:
        raise ValueError("Diameter breakpoints must be strictly positive.")
    if D_min > D_max:
        D_min, D_max = D_max, D_min
    return list(np.logspace(np.log10(D_min), np.log10(D_max), n_points))


def _diameter_breakpoints_for_pipe(model, cfg, p, eps=1e-9):
    """Return the list of candidate diameters for one pipe.

    Selects the carrier-specific global range, resamples it to the
    configured number of breakpoints, and—if diameter reduction is
    disabled—prunes any breakpoint below the installed diameter, inserting
    the exact installed diameter when necessary.

    Parameters
    ----------
    model : pyomo.environ.Model
        Model holding the pipe parameters.
    cfg : object
        Configuration with breakpoint ranges and reduction flag.
    p : tuple
        Pipe identifier.
    eps : float, optional
        Tolerance for comparisons (default 1e-9).

    Returns
    -------
    list[float]
        Sorted unique candidate diameters in metres.

    Raises
    ------
    ValueError
        If no base range is configured or no breakpoints remain after pruning.
    """
    carrier = str(pyo.value(model.pipe_carrier[p])).lower()

    base_bps = list(
        cfg.D_BREAKPOINTS_GAS if carrier == "gas" else cfg.D_BREAKPOINTS_LIQUID
    )
    if not base_bps:
        raise ValueError(f"No base diameter breakpoint range configured for pipe {p}")

    n_bp = _n_diameter_breakpoints(cfg, len(base_bps))
    if len(base_bps) == 1:
        bps = [float(base_bps[0])]
    else:
        bps = _compute_pipe_breakpoints(
            D_min=min(base_bps),
            D_max=max(base_bps),
            n_points=n_bp,
        )

    d_existing = float(pyo.value(model.pipe_diameter_m[p]))

    # If diameter reduction is disallowed, prune all breakpoints below the
    # installed diameter and insert the exact installed diameter if needed.
    if (not _allow_diameter_reduction(cfg)) and d_existing > eps:
        bps = [float(d) for d in bps if float(d) + eps >= d_existing]
        if not any(abs(float(d) - d_existing) <= eps for d in bps):
            bps.append(d_existing)

    bps = _unique_sorted_floats(bps, eps=eps)

    if not bps:
        raise ValueError(f"No diameter breakpoints left for pipe {p}")

    return bps


# --- Headloss / flow-cap bounds ---


def _breakpoint_flow_cap(q_max, r_k, gamma_max, eps=1e-18):
    """
    Return a valid flow limit for one diameter breakpoint.

    q_max:
        Network/topology-based pipe capacity.

    sqrt(gamma_max / r_k):
        Maximum flow permitted by the hydraulic headloss limit at this
        particular diameter breakpoint.
    """
    q_max = max(float(q_max), 0.0)
    r_k = max(float(r_k), eps)
    gamma_max = max(float(gamma_max), 0.0)

    hydraulic_cap = math.sqrt(gamma_max / r_k)

    return min(q_max, hydraulic_cap)


def _breakpoint_headloss_cap(q_cap_k, r_k, gamma_max):
    """Return a valid headloss upper bound for one breakpoint."""
    physical_cap = float(r_k) * float(q_cap_k) ** 2

    return min(physical_cap, float(gamma_max))


def _safe_h_disag_upper_bound(
    physical_ub: float,
    gamma_max: float,
    floor: float = 1e-6,
) -> float:
    """
    Return a numerically safe upper bound for h_disag.

    The floor prevents numerically meaningless bounds such as 1e-11.
    gamma_max ensures that the bound never exceeds the valid maximum
    headloss for the pipe.
    """
    physical_ub = max(float(physical_ub), 0.0)
    gamma_max = max(float(gamma_max), 0.0)


    return min(
        gamma_max,
        max(physical_ub, floor),
    )

# --- Perspective diameter model ---


def _add_perspective_diameter_constraints(model, graph, cfg):
    """
    MISOCP-style diameter selection model.

    Changes included here:
    1. Per-loadcase built-switch bounds use q_max_pipe[(lc, p)]
    2. Disaggregated h-variables are switched off with lambda_k
    3. Breakpoints are pruned below existing diameter when reduction is disabled
    """
    MAX_DP_PER_M = cfg.MAX_DP_PER_M
    MAX_DP2_PER_M_BAR2 = cfg.MAX_DP2_PER_M_BAR2
    g = cfg.G
    floor = getattr(cfg.optimization, "h_disag_ub_floor", 1e-8)

    # Per-pipe breakpoint grid, pruned against existing diameter if needed.
    d_bp = {p: _diameter_breakpoints_for_pipe(model, cfg, p) for p in model.pipes}

    # q_max now uses the actual admissible max diameter for each pipe.
    q_max_pipe = _precompute_q_max_per_pipe_per_loadcase(
        model, graph, cfg, d_bp=d_bp
    )
    r_table = _precompute_r_table(graph, set(model.pipes), model, cfg, d_bp)

    model._d_breakpoints_per_pipe = d_bp
    model._r_table = r_table
    model._q_max_pipe = q_max_pipe

    gamma_max_pipe = {}
    for p in model.pipes:
        carrier = str(pyo.value(model.pipe_carrier[p])).lower()
        L_m = float(pyo.value(model.pipe_length_km[p])) * 1e3
        rho = float(pyo.value(model.pipe_rho_kg_per_m3[p]))

        if carrier == "gas":
            gamma_max_pipe[p] = MAX_DP2_PER_M_BAR2 * L_m
        else:
            gamma_max_pipe[p] = (MAX_DP_PER_M / (rho * g)) * L_m

    bp_idx = [(*p, k) for p in model.pipes for k in range(len(d_bp[p]))]
    seg_idx = [
        (*p, s) for p in model.pipes for s in range(max(0, len(d_bp[p]) - 1))
    ]

    # --- Breakpoint sets & build-switch variables ---
    model.pipe_bp_index = pyo.Set(initialize=bp_idx, dimen=6)
    model.pipe_seg_index = pyo.Set(initialize=seg_idx, dimen=6)

    model.pipe_built = pyo.Var(model.pipes, within=pyo.Binary)
    model.is_pipe_expanded = pyo.Var(model.pipes, within=pyo.Binary)
    model.pipe_seg_select = pyo.Var(
        model.pipe_seg_index, within=pyo.Binary, initialize=0
    )

    def _one_segment_rule(m, *p):
        """Force exactly one segment selected when the pipe is built."""
        n_seg = len(d_bp[p]) - 1
        if n_seg <= 0:
            return pyo.Constraint.Skip
        return sum(m.pipe_seg_select[p, s] for s in range(n_seg)) == m.pipe_built[p]

    model.one_segment = pyo.Constraint(model.pipes, rule=_one_segment_rule)

    model.pipe_lambda = pyo.Var(
        model.pipe_bp_index,
        within=pyo.NonNegativeReals,
        bounds=(0.0, 1.0),
        initialize=0.0,
    )

    model.lambda_convexity = pyo.Constraint(
        model.pipes,
        rule=lambda m, *p: sum(m.pipe_lambda[p, k] for k in range(len(d_bp[p])))
        == m.pipe_built[p],
    )

    model.lambda_adjacency = pyo.ConstraintList()
    for p in model.pipes:
        K = len(d_bp[p])
        if K <= 1:
            continue

        model.lambda_adjacency.add(
            model.pipe_lambda[p, 0] <= model.pipe_seg_select[p, 0]
        )
        for k in range(1, K - 1):
            model.lambda_adjacency.add(
                model.pipe_lambda[p, k]
                <= model.pipe_seg_select[p, k - 1] + model.pipe_seg_select[p, k]
            )
        model.lambda_adjacency.add(
            model.pipe_lambda[p, K - 1] <= model.pipe_seg_select[p, K - 2]
        )

    # --- Continuous diameter (PWL relaxation) ---
    # Continuous diameter D = sum(lambda_k * D_k)
    def _diameter_bounds(m, i, j, k, l, key):
        """Return (0, D_max) bounds for the continuous diameter variable."""
        p = (i, j, k, l, key)
        d_existing = float(pyo.value(m.pipe_diameter_m[p]))
        d_max_pipe = max(float(max(d_bp[p])), d_existing, float(cfg.D_MAX))
        return (0.0, d_max_pipe)

    model.pipe_diameter_cont_m = pyo.Var(
        model.pipes,
        within=pyo.NonNegativeReals,
        bounds=_diameter_bounds,
        initialize=0.0,
    )
    model.diameter_pwl = pyo.Constraint(
        model.pipes,
        rule=lambda m, *p: m.pipe_diameter_cont_m[p]
        == sum(d_bp[p][k] * m.pipe_lambda[p, k] for k in range(len(d_bp[p]))),
    )
    model.pipe_diameter_expanded_m = pyo.Expression(
        model.pipes, rule=lambda m, *p: m.pipe_diameter_cont_m[p]
    )
    model.pipe_diameter_expansion_m = pyo.Expression(
        model.pipes,
        rule=lambda m, *p: m.pipe_diameter_cont_m[p] - m.pipe_diameter_m[p],
    )

    # Existing pipes: fix built=1 and enforce D >= D_existing if reduction is disabled.
    _add_no_diameter_reduction(model, cfg)

    # Link pipe_expanded to positive diameter expansion
    _add_pipe_expanded_constraints(model, cfg)

    # Binary-activated bookkeeping of diameter reductions below the
    # installed diameter. Only built when the (deprecated) reduction
    # feature is explicitly enabled; the structure is absent otherwise.
    if _allow_diameter_reduction(cfg):
        _add_pipe_reduction_constraints(model, cfg)

    # --- Flow bounds (built-switch) ---
    # Cache immutable pipe attributes to avoid repeated pyo.value() calls.
    _pipe_carrier_cache = {p: str(pyo.value(model.pipe_carrier[p])).lower() for p in model.pipes}
    _pipe_rho_cache = {p: float(pyo.value(model.pipe_rho_kg_per_m3[p])) for p in model.pipes}

    def _mdot_cap_for(lc, p):
        """Mass-flow cap (kg/s) for pipe ``p`` in loadcase ``lc``."""
        carrier = _pipe_carrier_cache[p]
        rho = _pipe_rho_cache[p]
        Q_max = float(q_max_pipe[(lc, p)])
        return Q_max if carrier == "gas" else rho * Q_max

    def _vol_cap_for(lc, p):
        """Volume-flow cap (m³/s) for pipe ``p`` in loadcase ``lc``."""
        rho = _pipe_rho_cache[p]
        return _mdot_cap_for(lc, p) / rho

    model.flow_lower_bound = pyo.Constraint(
        model.loadcases,
        model.pipes,
        rule=lambda m, lc, *p: m.pipe_mass_flow_kg_per_s[lc, p]
        >= -_mdot_cap_for(lc, p) * m.pipe_built[p],
    )
    model.flow_upper_bound = pyo.Constraint(
        model.loadcases,
        model.pipes,
        rule=lambda m, lc, *p: m.pipe_mass_flow_kg_per_s[lc, p]
        <= _mdot_cap_for(lc, p) * m.pipe_built[p],
    )
    model.vol_flow_lower_bound = pyo.Constraint(
        model.loadcases,
        model.pipes,
        rule=lambda m, lc, *p: m.pipe_vol_flow_m3_per_s[lc, p]
        >= -_vol_cap_for(lc, p) * m.pipe_built[p],
    )
    model.vol_flow_upper_bound = pyo.Constraint(
        model.loadcases,
        model.pipes,
        rule=lambda m, lc, *p: m.pipe_vol_flow_m3_per_s[lc, p]
        <= _vol_cap_for(lc, p) * m.pipe_built[p],
    )

    # --- Disaggregated flow & headloss variables ---
    # Per-breakpoint normalized variables:
    #     q_k = q_cap_k * q_hat_k,   h_k = h_cap_k * h_hat_k
    # with q_hat_k in [-1, 1] and h_hat_k in [0, 1] dimensionless.
    # Because h_cap_k = r_k * q_cap_k^2 by construction (up to the 1e-6
    # safety floor on degenerate pipes), this turns every disaggregation
    # row into a unit-coefficient row:
    #     |q_hat_k| <= lambda_k,   h_hat_k <= lambda_k,
    #     q_hat_k^2 <= h_hat_k * lambda_k
    # and cancels the r_k spanning up to ~1e8 out of the matrix. The
    # physical quantities are recovered in flow_decomposition
    # (sum_k q_cap_k * q_hat_k = Q) and gamma_from_disag
    # (sum_k h_cap_k * h_hat_k = gamma).
    model.pipe_q_disag = pyo.Var(
        model.loadcases,
        model.pipe_bp_index,
        within=pyo.Reals,
        bounds=(-1.0, 1.0),
        initialize=0.0,
    )
    model.pipe_h_disag = pyo.Var(
        model.loadcases,
        model.pipe_bp_index,
        within=pyo.Reals,
        bounds=(0.0, 1.0),
        initialize=0.0,
    )

    # Per-breakpoint normalization caps (floored for numerical safety).
    model._q_cap_disag = {}
    model._h_cap_disag = {}
    for lc in model.loadcases:
        for p in model.pipes:
            Q_max = float(q_max_pipe[(lc, p)])
            K = len(d_bp[p])
            for k in range(K):
                r_k = float(r_table[(p, k)])

                q_cap_k = _breakpoint_flow_cap(
                    q_max=Q_max,
                    r_k=r_k,
                    gamma_max=gamma_max_pipe[p],
                )

                physical_h_cap_k = _breakpoint_headloss_cap(
                    q_cap_k=q_cap_k,
                    r_k=r_k,
                    gamma_max=gamma_max_pipe[p],
                )

                h_cap_k = _safe_h_disag_upper_bound(
                    physical_ub=physical_h_cap_k,
                    gamma_max=gamma_max_pipe[p],
                    floor=floor,
                )

                model._q_cap_disag[(lc, p, k)] = q_cap_k
                model._h_cap_disag[(lc, p, k)] = h_cap_k

    # Flow decomposition: sum_k q_cap_k * q_hat_k = Q
    def _flow_decomp(m, lc, *p):
        """Flow decomposition rule: cap-weighted sum of disaggregated flows equals total flow."""
        carrier = _pipe_carrier_cache[p]
        K = len(d_bp[p])
        q_sum = pyo.quicksum(
            m._q_cap_disag[(lc, p, k)] * m.pipe_q_disag[lc, p, k]
            for k in range(K)
        )
        if carrier == "gas":
            return q_sum == m.pipe_mass_flow_kg_per_s[lc, p]
        return q_sum == m.pipe_vol_flow_m3_per_s[lc, p]

    model.flow_decomposition = pyo.Constraint(
        model.loadcases, model.pipes, rule=_flow_decomp
    )

    # --- Disaggregation bounds (normalized) ---
    #   |q_hat_k| <= lambda_k
    #   h_hat_k  <= lambda_k
    model.q_disag_upper = pyo.ConstraintList()
    model.q_disag_lower = pyo.ConstraintList()
    model.h_disag_upper = pyo.ConstraintList()

    for lc in model.loadcases:
        for p in model.pipes:
            K = len(d_bp[p])

            for k in range(K):
                lam = model.pipe_lambda[p, k]

                model.h_disag_upper.add(
                    model.pipe_h_disag[lc, p, k] <= lam
                )

                model.q_disag_upper.add(
                    model.pipe_q_disag[lc, p, k] <= lam
                )
                model.q_disag_lower.add(
                    model.pipe_q_disag[lc, p, k] >= -lam
                )

    # --- Gamma (total headloss) & activation ---
    model.gamma = pyo.Var(
        model.loadcases,
        model.pipes,
        within=pyo.NonNegativeReals,
        initialize=0.0,
    )
    model.gamma_activation = pyo.Constraint(
        model.loadcases,
        model.pipes,
        rule=lambda m, lc, *p: m.gamma[lc, p] <= gamma_max_pipe[p] * m.pipe_built[p],
    )

    # --- Perspective headloss constraint (normalized) ---
    # Perspective constraint: q_hat_k^2 <= h_hat_k * lambda_k
    model.perspective_headloss = pyo.ConstraintList()
    for lc in model.loadcases:
        for p in model.pipes:
            K = len(d_bp[p])
            for k in range(K):
                model.perspective_headloss.add(
                    model.pipe_q_disag[lc, p, k] ** 2
                    <= model.pipe_h_disag[lc, p, k] * model.pipe_lambda[p, k]
                )

    # --- Max headloss constraint (carrier-specific) ---
    # gamma[lc,p] = sum_k h_cap_k * h_hat_k[lc,p,k]
    model.gamma_from_disag = pyo.Constraint(
        model.loadcases,
        model.pipes,
        rule=lambda m, lc, *p: m.gamma[lc, p]
        == pyo.quicksum(
            m._h_cap_disag[(lc, p, k)] * m.pipe_h_disag[lc, p, k]
            for k in range(len(d_bp[p]))
        ),
    )

    # Maximum pressure drop (kept for compatibility; same logic as gamma_activation)
    _pipe_length_m_cache = {p: float(pyo.value(model.pipe_length_km[p])) * 1e3 for p in model.pipes}

    def _max_headloss(m, lc, *p):
        """Limit total headloss to the max pressure drop per metre times pipe length."""
        carrier = _pipe_carrier_cache[p]
        L_m = _pipe_length_m_cache[p]
        rho = _pipe_rho_cache[p]
        if carrier == "gas":
            return m.gamma[lc, p] <= MAX_DP2_PER_M_BAR2 * L_m * m.pipe_built[p]
        return m.gamma[lc, p] <= (MAX_DP_PER_M / (rho * g)) * L_m * m.pipe_built[p]

    model.max_headloss_constraint = pyo.Constraint(
        model.loadcases, model.pipes, rule=_max_headloss
    )

    # --- Over-capacity excess ---
    def pipe_over_capacity_constraint(m, *p):
        """Bound the excess built diameter above the configured per-pipe limit.

        Permissible expansion headroom is ``max(0, D_limit - D_existing)``;
        the excess above it feeds the objective surcharge, so only the
        exceeding share is priced higher.
        """
        headroom = max(
            0.0,
            float(pyo.value(m.pipe_max_diameter_m[p]))
            - float(pyo.value(m.pipe_diameter_m[p])),
        )
        return m.pipe_over_capacity_m[p] >= m.pipe_diameter_expansion_m[p] - headroom

    model.pipe_over_capacity_constraint = pyo.Constraint(
        model.capacity_limited_pipes,
        rule=pipe_over_capacity_constraint,
    )

    _add_tight_variable_bounds_perspective(model, graph, q_max_pipe, cfg)


def _add_no_diameter_reduction(model, cfg):
    """
    Existing pipes: built=1 fixed + D >= D_existing.
    """
    if _allow_diameter_reduction(cfg):
        return

    for p in model.pipes:
        D_existing = pyo.value(model.pipe_diameter_m[p])
        if D_existing > 1e-9:
            model.pipe_built[p].fix(1)

    model.no_diameter_reduction = pyo.Constraint(
        model.pipes,
        rule=lambda m, *p: m.pipe_diameter_cont_m[p] >= pyo.value(m.pipe_diameter_m[p])
        if pyo.value(m.pipe_diameter_m[p]) > 1e-9
        else pyo.Constraint.Skip,
    )

def _add_pipe_expanded_constraints(model, cfg):
    """
    Link ``pipe_expanded`` to a positive diameter expansion without Big-M.

    The binary variable is set to 1 whenever lambda weight is assigned to a
    breakpoint above the existing diameter. If ``is_pipe_expanded`` is 1, the
    diameter expansion must be at least ``diameter_expansion_eps_m``.

    Since strict inequalities cannot be represented in a MIP/MISOCP model,
    expansions between zero and epsilon are intentionally excluded.

    This function requires the following model components to exist:
    ``pipe_lambda``, ``pipe_diameter_expansion_m``, ``pipe_built``,
    ``is_pipe_expanded``, and ``_d_breakpoints_per_pipe``.
    """
    eps = float(cfg.optimization.diameter_expansion_eps_m)
    bp_tol = 1e-12

    d_bp = model._d_breakpoints_per_pipe

    model.expansion_lambda_activation = pyo.ConstraintList()
    model.minimum_diameter_expansion = pyo.ConstraintList()
    model.expansion_requires_built = pyo.ConstraintList()

    for p in model.pipes:
        d_existing = float(pyo.value(model.pipe_diameter_m[p]))

        # Breakpoints strictly above the existing diameter
        upper_bp = [
            k
            for k, diameter in enumerate(d_bp[p])
            if float(diameter) > d_existing + bp_tol
        ]

        # Any lambda weight on a larger diameter activates pipe_expanded
        model.expansion_lambda_activation.add(
            pyo.quicksum(model.pipe_lambda[p, k] for k in upper_bp)
            <= model.is_pipe_expanded[p]
        )

        # An activated expansion must have a minimum positive size
        model.minimum_diameter_expansion.add(
            model.pipe_diameter_expansion_m[p]
            >= eps * model.is_pipe_expanded[p]
        )

        # An unbuilt pipe cannot be expanded
        model.expansion_requires_built.add(
            model.is_pipe_expanded[p] <= model.pipe_built[p]
        )

def _add_pipe_reduction_constraints(model, cfg):
    """Track diameter reductions of existing pipes with a binary switch.

    Adds ``is_pipe_reduced`` (binary) and ``pipe_diameter_reduction_m``
    (non-negative) per pipe, linked to the continuous diameter by a
    big-M scheme so that ``pipe_diameter_reduction_m[p]`` evaluates to
    ``max(0, D_existing - D_cont)`` (up to the activation epsilon) at any
    feasible point:

    - reduction >= D_existing - D_cont            (always)
    - reduction <= D_existing - D_cont + M*(1-y)  (exact when y = 1)
    - reduction <= M*y                            (zero when y = 0)
    - reduction >= eps*y                          (minimum activation)
    - y <= pipe_built                             (reduced pipe stays built)

    ``y = is_pipe_reduced`` is 0 whenever the continuous diameter is at or
    above the installed one; activating it requires the diameter to fall
    below the installed diameter by at least ``eps``. New pipes
    (D_existing = 0) can never activate the reduction switch.

    ``M`` is chosen safely above any feasible ``D_existing - D_cont``,
    i.e. ``D_existing + max(breakpoints)``, because
    ``D_cont <= max(breakpoints, D_existing)`` by construction.

    Requires ``pipe_diameter_cont_m``, ``pipe_diameter_m``, ``pipe_built``,
    and ``_d_breakpoints_per_pipe`` to exist on the model.
    """
    eps = float(cfg.optimization.diameter_expansion_eps_m)

    model.is_pipe_reduced = pyo.Var(model.pipes, within=pyo.Binary)
    model.pipe_diameter_reduction_m = pyo.Var(
        model.pipes, within=pyo.NonNegativeReals, initialize=0.0
    )

    model.reduction_requires_built = pyo.ConstraintList()
    model.reduction_activation = pyo.ConstraintList()
    model.reduction_upper_bound = pyo.ConstraintList()
    model.reduction_switch_off = pyo.ConstraintList()
    model.minimum_diameter_reduction = pyo.ConstraintList()

    for p in model.pipes:
        d_existing = float(pyo.value(model.pipe_diameter_m[p]))
        d_max_bp = max(float(d) for d in model._d_breakpoints_per_pipe[p])
        big_m = d_existing + max(d_max_bp, d_existing)

        # A reduced pipe must remain built
        model.reduction_requires_built.add(
            model.is_pipe_reduced[p] <= model.pipe_built[p]
        )

        # reduction >= D_existing - D_cont (always)
        model.reduction_activation.add(
            model.pipe_diameter_reduction_m[p]
            >= d_existing - model.pipe_diameter_cont_m[p]
        )

        # reduction <= D_existing - D_cont + M*(1-y)
        model.reduction_upper_bound.add(
            model.pipe_diameter_reduction_m[p]
            <= d_existing - model.pipe_diameter_cont_m[p]
            + big_m * (1 - model.is_pipe_reduced[p])
        )

        # reduction <= M*y  (forces reduction = 0 when y = 0)
        model.reduction_switch_off.add(
            model.pipe_diameter_reduction_m[p]
            <= big_m * model.is_pipe_reduced[p]
        )

        # minimum positive reduction when activated
        model.minimum_diameter_reduction.add(
            model.pipe_diameter_reduction_m[p]
            >= eps * model.is_pipe_reduced[p]
        )


def _add_tight_variable_bounds_perspective(model, graph, q_max_pipe, cfg):
    """Set tight per-variable upper/lower bounds for the perspective formulation.

    Computes, for every pipe and loadcase, the mass-flow, volume-flow,
    disaggregated-flow, disaggregated-headloss, and gamma bounds derived
    from the per-breakpoint hydraulic caps and the global headloss limit.
    Capacity-limited pipes additionally get a tight upper bound on the
    over-capacity excess variable (never above the largest admissible
    built diameter).
    """
    MAX_DP_PER_M = cfg.MAX_DP_PER_M
    MAX_DP2_PER_M_BAR2 = cfg.MAX_DP2_PER_M_BAR2
    g = cfg.G
    MDOT_MAX = cfg.MDOT_MAX

    for p in model.pipes:
        carrier = str(pyo.value(model.pipe_carrier[p])).lower()
        rho = float(pyo.value(model.pipe_rho_kg_per_m3[p]))
        K = len(model._d_breakpoints_per_pipe[p])

        # Must be calculated before the loadcase loop.
        L_m = float(pyo.value(model.pipe_length_km[p])) * 1e3

        if carrier == "gas":
            g_ub = MAX_DP2_PER_M_BAR2 * L_m
        else:
            g_ub = (MAX_DP_PER_M / (rho * g)) * L_m

        for lc in model.loadcases:
            Q_max = float(q_max_pipe[(lc, p)])

            if carrier == "gas":
                mdot_ub = min(Q_max, MDOT_MAX)
                vol_ub = mdot_ub / rho
            else:
                vol_ub = min(Q_max, MDOT_MAX / rho)
                mdot_ub = rho * vol_ub

            model.pipe_mass_flow_kg_per_s[lc, p].setlb(-mdot_ub)
            model.pipe_mass_flow_kg_per_s[lc, p].setub(mdot_ub)

            model.pipe_vol_flow_m3_per_s[lc, p].setlb(-vol_ub)
            model.pipe_vol_flow_m3_per_s[lc, p].setub(vol_ub)

            for k in range(K):
                # vars are per-breakpoint normalized fractions in [-1, 1]
                model.pipe_q_disag[lc, p, k].setlb(-1.0)
                model.pipe_q_disag[lc, p, k].setub(1.0)

                model.pipe_h_disag[lc, p, k].setlb(0.0)
                model.pipe_h_disag[lc, p, k].setub(1.0)

            model.gamma[lc, p].setlb(0.0)
            model.gamma[lc, p].setub(g_ub)

        # Tight bound for the over-capacity excess: it can never exceed
        # the largest admissible built diameter of the pipe.
        if p in model.capacity_limited_pipes:
            d_existing = float(pyo.value(model.pipe_diameter_m[p]))
            d_ub = max(
                float(max(model._d_breakpoints_per_pipe[p])),
                d_existing,
                float(cfg.D_MAX),
            )
            model.pipe_over_capacity_m[p].setlb(0.0)
            model.pipe_over_capacity_m[p].setub(d_ub)

