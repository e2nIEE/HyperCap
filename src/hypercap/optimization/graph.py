"""Construction of the networkx membership graph from MultiNet inputs.
"""
import logging
import networkx as nx
import numpy as np
import pandapower as ppo
import pandapipes as ppi
from hypercap.optimization.multinet import MultiNet
import warnings
import pandas as pd
from pandapipes.properties import call_lib as _call_lib_uncached
from hypercap.toolbox.equations import max_velocity_from_dp_per_m, max_velocity_from_dp2_per_m_gas
from functools import lru_cache
import math
import json
from typing import List, Dict
from typing import Any
from hypercap.preprocessing.prepare_grids import replace_valves_with_pipes,replace_switches_with_lines

logger = logging.getLogger(__name__)

def _optional_positive(value, default=math.inf):
    """Normalize an optional positive column value.

    Returns ``float(value)`` when positive and finite; otherwise
    (missing, None, NaN, zero or negative) returns ``default``.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(value) or value <= 0.0:
        return default
    return value

@lru_cache(maxsize=None)
def _call_lib_cached(fluid_name: str):
    """Cache pandapipes fluid-library loads by name.

    ``call_lib`` re-reads and interpolates the fluid property tables on
    every call (~5 ms); fluids are static within a process, so cache them.
    """
    return _call_lib_uncached(fluid_name)


def call_lib(fluid_name):
    """Alias kept for importers of ``call_lib`` from this module."""
    return _call_lib_cached(fluid_name)


def build_power_graph(
        graph: Any,
        net: "ppo.pandapowerNet",
        net_idx: int,
        n_loadcases: int,
) -> None:
    """
    Build nodes/edges for a pandapowerNet into `graph` at namespace `net_idx`.

    Node attributes per bus:
      - p_mw:   list[float] for all loadcases
      - q_mvar: list[float] for all loadcases
      - vn_kv, type, carrier='power', lat, lon

    Edge attributes per line:
      - max_i_ka, length_km, carrier='power', type='power_line'

    Parameters
    ----------
    graph : networkx graph
        Global graph the net is added to.
    net : pandapower.pandapowerNet
        The pandapower network to fold into the graph.
    net_idx : int
        Namespace index of ``net`` within the multinet.
    n_loadcases : int
        Number of load cases for which P/Q series are stored per bus.
    """

    trafo_capacities_mva = pd.Series(np.nan, index=net.bus.index)
    for trafo_index, trafo in net.trafo.iterrows():
        net.ext_grid.loc[net.ext_grid["bus"] == trafo["hv_bus"], "bus"] = trafo["lv_bus"]
        trafo_capacities_mva.at[trafo["lv_bus"]] = trafo["sn_mva"]
        trafo_capacities_mva.drop(trafo["hv_bus"], inplace=True)
        net.bus.drop(trafo["hv_bus"], inplace=True)
        net.trafo.drop(trafo_index, inplace=True)

    bus = net.bus

    # Precompute P/Q once
    p_all = _get_bus_active_power_all(net, n_loadcases)  # DataFrame, index=bus.index
    q_all = _get_bus_reactive_power_all(net, n_loadcases)  # DataFrame, index=bus.index

    # Keep these as Series so we can index by label safely
    vn_kv = bus["vn_kv"]  # Series (label-indexed)
    lat = _get_coordinate_all(net, "lat")  # Series
    lon = _get_coordinate_all(net, "lon")  # Series
    bus_type = _get_bus_type_all(net)  # Series

    # Nodes (label-safe with .at[])
    graph.add_nodes_from(
        ((net_idx, i), {
            "p_mw": p_all.loc[i].to_numpy(dtype=float).tolist(),
            "q_mvar": q_all.loc[i].to_numpy(dtype=float).tolist(),
            "vn_kv": float(vn_kv.at[i]),
            "type": bus_type.at[i],
            "trafo_capacity": trafo_capacities_mva.at[i],
            "carrier": "power",
            "lat": float(lat.at[i]),
            "lon": float(lon.at[i]),
        })
        for i in bus.index
    )

    # Edges (fast .itertuples())
    graph.add_edges_from(
        (
            (net_idx, row.from_bus),
            (net_idx, row.to_bus),
            row.Index,
            {
                "max_i_ka": row.max_i_ka,
                "length_km": row.length_km,
                "max_capacity_mva": _optional_positive(
                    getattr(row, "max_capacity_mva", math.inf)
                ),
                "carrier": "power",
                "type": "power_line",
            }
        )
        for row in net.line.itertuples()
    )

def build_pipes_graph(
        graph: Any,
        net: "ppi.pandapipesNet",
        net_idx: int,
        n_loadcases: int,
        delta_p_max: float,
        v_max: float,
        delta_p2_max_gas: float,
        R_gas: float,
        Z: float,
        delta_t_k: float,
) -> None:
    """
    Build nodes/edges for a pandapipesNet into `graph` at namespace `net_idx`.

    Node (junction) attributes:
      - mdot_kg_per_s: list[float] for all loadcases (cached)
      - pn_bar, tfluid_k, height_m, type, carrier, fluid, lat, lon

    Edge (pipe) attributes:
      - diameter_m, capacity_kg_per_s, length_km, friction_mm (k_mm),
        relative_roughness, carrier, fluid, type, rho, mu, cp, avg_temp

    Parameters
    ----------
    graph : networkx graph
        Global graph the net is added to.
    net : pandapipes.pandapipesNet
        The pandapipes network to fold into the graph.
    net_idx : int
        Namespace index of ``net`` within the multinet.
    n_loadcases : int
        Number of load cases for which mass-flow series are stored per
        junction.
    delta_p_max : float
        Maximum permissible pressure gradient used to bound pipe
        capacities.
    v_max : float
        Maximum permissible flow velocity in m/s.
    delta_p2_max_gas : float
        Maximum gas-side pressure-square gradient used to bound gas
        pipe capacities.
    R_gas : float
        Specific gas constant of the transported gas.
    Z : float
        Compressibility factor of the transported gas.
    """

    def _mw_per_kg_per_s(net, ext_grid, delta_t_k: float) -> float:
        """Thermische bzw. chemische Leistung je kg/s Massenstrom in MW."""
        if net.fluid.name == "water":
            c_p = net.fluid.get_heat_capacity(ext_grid["t_k"])  # J/(kg K)
            return float(c_p) * delta_t_k * 1e-6  # MW/(kg/s)
        lhv_j_per_kg = float(net.fluid.get_property("lhv")[0]) * 3.6e6  # kWh/kg -> J/kg
        return lhv_j_per_kg * 1e-6

    slack_capacity_mw = pd.Series(0.0, index=net.junction.index)
    mw_per_kg_per_s = pd.Series(np.nan, index=net.junction.index)

    for _, eg in net.ext_grid.iterrows():
        j = eg["junction"]
        mw_per_kg_per_s.at[j] = _mw_per_kg_per_s(net, eg, delta_t_k)
        if "capacity_mw" in net.ext_grid.columns and pd.notna(eg["capacity_mw"]):
            slack_capacity_mw.at[j] = float(eg["capacity_mw"])

    # Prime caches for junction attributes
    _prime_junction_type_cache(net)
    _prime_junction_mass_flow_cache(net, n_loadcases)

    fluid = call_lib(net.fluid.name)

    junc = net.junction
    j_idx = junc.index

    pn_bar = junc["pn_bar"]  # Series
    tfluid_k = junc["tfluid_k"]  # Series
    height_m = junc["height_m"]  # Series
    lat = _get_coordinate_all(net, "lat")
    lon = _get_coordinate_all(net, "lon")

    graph.add_nodes_from(
        ((net_idx, j), {
            "mdot_kg_per_s": _get_junction_mass_flow(net, j, n_loadcases),  # O(1) cached
            "pn_bar": float(pn_bar.at[j]),
            "tfluid_k": float(tfluid_k.at[j]),
            "height_m": float(height_m.at[j]),
            "type": _get_junction_type(net, j),  # O(1) cached
            "slack_capacity_mw": float(slack_capacity_mw.at[j]),
            "slack_mw_per_kg_per_s": float(mw_per_kg_per_s.at[j]),
            "carrier": net.fluid.fluid_type,
            "fluid": net.fluid.name,
            "lat": float(lat.at[j]),
            "lon": float(lon.at[j]),
        })
        for j in j_idx
    )

    # Vectorized precomputations (all are label-aligned Series/DataFrame)
    cap_all = _get_pipe_capacity_all(net, delta_p_max, v_max, delta_p2_max_gas, Z, R_gas)  # Series, index=pipe.index
    eps_all = _get_pipe_rel_roughness_all(net)  # Series, index=pipe.index
    props = _get_pipe_rho_all(net, fluid)  # DataFrame, index=pipe.index

    # IMPORTANT: use label-based indexing .at[row.Index], not positional [pos]
    graph.add_edges_from(
        (
            (net_idx, row.from_junction),
            (net_idx, row.to_junction),
            row.Index,
            {
                "diameter_m": row.diameter_m,
                "capacity_kg_per_s": float(cap_all.at[row.Index]),
                "length_km": row.length_km,
                "max_diameter_m": _optional_positive(
                    getattr(row, "max_diameter_m", math.inf)
                ),
                "friction_mm": row.k_mm,
                "relative_roughness": float(eps_all.at[row.Index]),
                "carrier": net.fluid.fluid_type,
                "fluid": net.fluid.name,
                "type": f"{net.fluid.fluid_type}_pipe",
                "rho": float(props.at[row.Index, "rho"]),
                "mu": float(props.at[row.Index, "mu"]),
                "cp": float(props.at[row.Index, "cp"]),
                "avg_temp": float(props.at[row.Index, "avg_temp"]),
                "lhv": float(props.at[row.Index, "lhv"]),
            }
        )
        for row in net.pipe.itertuples()
    )



def create_graph_from_multinet(multinet: MultiNet, job) \
        -> nx.MultiDiGraph:
    """Build a NetworkX MultiDiGraph from a MultiNet.

    Each pandapower/pandapipes net contributes power/pipe nodes and edges,
    and the multinet's interconnections become cross-net edges. Hydraulic
    limits are read from ``job.config``.

    Parameters
    ----------
    multinet : hypercap.optimization.multinet.MultiNet
        Multinet holding the nets and interconnections to translate.
    job : hypercap.job.Job
        Job providing configuration (loadcases, switches, hydraulic limits)
        and receiving ``job.n_load_cases``.

    Returns
    -------
    networkx.MultiDiGraph
        Graph whose nodes are ``(net_idx, bus_idx)`` tuples and whose edges
        carry the component attributes.

    Raises
    ------
    TypeError
        If a net is neither a pandapower nor a pandapipes net.
    """

    graph = nx.MultiDiGraph()

    use_default_loadcases = job.config.general.use_default_loadcases
    n_loadcases = _loadcase_handling(multinet, use_default_loadcases)
    job.n_load_cases = n_loadcases
    handle_switches = job.config.general.handle_switches
    delta_p_max = job.config.MAX_DP_PER_M
    v_max = job.config.hydraulic.max_flow_velocity_m_per_s
    max_dp2_per_m_bar2 = job.config.hydraulic.gas.max_dp2_per_m_bar2
    Z = job.config.hydraulic.gas.compressibility_factor
    R_gas = job.config.hydraulic.gas.specific_gas_constant_J_per_kgK
    delta_t_k = job.config.thermal.delta_T_K



    for net_idx, net in multinet.nets.items():
        if isinstance(net, ppo.pandapowerNet):
            if handle_switches:
                replace_switches_with_lines(net)
            build_power_graph(graph, net, net_idx, n_loadcases)
        elif isinstance(net, ppi.pandapipesNet):
            if handle_switches:
                replace_valves_with_pipes(net)
            build_pipes_graph(graph, net, net_idx, n_loadcases, delta_p_max, v_max,
                              max_dp2_per_m_bar2, R_gas, Z, delta_t_k)
        else:
            raise TypeError("Unknown net type")

    for ic_idx, ic in multinet.interconnections.iterrows():
        fluid_name = None
        power_idx = None
        liquid_idx = None
        from_net = multinet.nets[ic["from_net"]]
        from_is_power = isinstance(from_net, ppo.pandapowerNet)
        if from_is_power:
            from_carrier = "power"
            power_idx = ic["from_net"]
        else:
            from_carrier = from_net.fluid.fluid_type
            fluid_name = from_net.fluid.name
            liquid_idx = ic["from_net"]
        to_net = multinet.nets[ic["to_net"]]
        to_is_power = isinstance(to_net, ppo.pandapowerNet)
        if to_is_power:
            to_carrier = "power"
            power_idx = ic["to_net"]
        else:
            to_carrier = to_net.fluid.fluid_type
            fluid_name = to_net.fluid.name
            liquid_idx = ic["to_net"]
        # When both sides are pipe nets (e.g. CHP heat edge: gas→water),
        # cp must come from the heat-sink side (to_net) and lhv from the
        # fuel side (from_net).
        if not from_is_power and not to_is_power:
            cp = _get_cp_ic(ic, ic["to_net"], multinet)
            lhv = _get_lhv_ic(ic, ic["from_net"], multinet, job.config)
        else:
            cp = _get_cp_ic(ic, liquid_idx, multinet)
            lhv = _get_lhv_ic(ic, liquid_idx, multinet, job.config)
        power_sign = _get_power_sign(
            ic["ic_type"], job.config.general.custom_ic_types
        )
        eta = _resolve_eta(ic, job.config)
        eta_th = _resolve_eta_th(ic, job.config)
        graph.add_edge(
            (ic["from_net"], ic["from_bus"]), (ic["to_net"], ic["to_bus"]), ic_idx,
            current_capacity_mw=ic["current_capacity_mw"],
            current_capacity_kg_per_s=ic["current_capacity_kg_per_s"],
            eta=eta,
            eta_th=eta_th,
            max_capacity_mw=ic["max_capacity_mw"],
            max_capacity_kg_per_s=ic["max_capacity_kg_per_s"],
            carrier=f"{from_carrier} to {to_carrier}",
            fluid=fluid_name,
            type="interconnection",
            power_net_idx=power_idx,
            fluid_net_idx=liquid_idx,
            cp=cp,
            lhv=lhv,
            ic_type=ic["ic_type"],
            chp_group=ic["chp_group"] if "chp_group" in ic.index else None,
            power_sign=power_sign,
        )

    return graph




def _loadcase_handling(multinet: MultiNet, use_default_loadcases: bool) -> int:
    """Determine the number of loadcases and prepare scaling factors.

    Depending on ``use_default_loadcases`` and the presence of
    ``scaling_loadcases`` columns, either creates the default loadcases,
    harmonizes user-provided ones, or falls back to a single 100% case.

    Parameters
    ----------
    multinet : hypercap.optimization.multinet.MultiNet
        Multinet whose nets are inspected and mutated in place.
    use_default_loadcases : bool
        If True, overwrite any existing loadcases with the defaults.

    Returns
    -------
    int
        Number of loadcases agreed upon across all nets.
    """
    has_any_loadcases = any(
        "scaling_loadcases" in df.columns
        for net in multinet.nets.values()
        for df in [
            getattr(net, "load", None),
            getattr(net, "sgen", None),
            getattr(net, "sink", None),
            getattr(net, "source", None)
        ]
        if df is not None and not df.empty
    )

    if use_default_loadcases:  # Default: Feed-In and Heavy Load Case
        logger.warning("Default LoadCases selected. Any existing 'scaling_loadcases' are "
                       "overwritten.")
        n_loadcases = _create_default_loadcases(multinet)
    elif has_any_loadcases:
        n_loadcases = harmonize_loadcases(multinet)
    else:  # If User Input is incomplete
        logger.warning("User Input is incomplete. All Scaling Factors will be set to 100 % "
                      "and only one LoadCase is considered.")
        n_loadcases = _create_single_loadcases(multinet)
    return n_loadcases


def _create_default_loadcases(multinet: MultiNet) -> int:
    """Create the two default loadcases (feed-in and heavy load).

    Writes ``scaling_loadcases`` columns of length 2 onto every
    load/sgen/sink/source table of every net.

    Parameters
    ----------
    multinet : hypercap.optimization.multinet.MultiNet
        Multinet whose nets are mutated in place.

    Returns
    -------
    int
        ``2``, the number of default loadcases.
    """
    for net in multinet.nets.values():

        if isinstance(net, ppo.pandapowerNet):
            if hasattr(net, "load") and hasattr(net.load, "columns"):
                net.load["scaling_loadcases"] = [[1.0, 0.1]] * len(net.load)
            if hasattr(net, "sgen") and hasattr(net.sgen, "columns"):
                net.sgen["scaling_loadcases"] = [[0.0, 0.8]] * len(net.sgen)

        if isinstance(net, ppi.pandapipesNet):
            if hasattr(net, "sink") and hasattr(net.sink, "columns"):
                net.sink["scaling_loadcases"] = [[1.0, 0.1]] * len(net.sink)
            if hasattr(net, "source") and hasattr(net.source, "columns"):
                net.source["scaling_loadcases"] = [[0.0, 0.8]] * len(net.source)
    return 2  # Two default load cases


def _create_single_loadcases(multinet: MultiNet) -> int:
    """Create a single loadcase with 100% scaling for every net.

    Parameters
    ----------
    multinet : hypercap.optimization.multinet.MultiNet
        Multinet whose nets are mutated in place.

    Returns
    -------
    int
        ``1``, the single loadcase.
    """
    for net in multinet.nets.values():
        if isinstance(net, ppo.pandapowerNet):
            if "load" in net and not net.load.empty:
                net.load["scaling_loadcases"] = [[1.0]] * len(net.load)
            if "sgen" in net and not net.sgen.empty:
                net.sgen["scaling_loadcases"] = [[1.0]] * len(net.sgen)

        elif isinstance(net, ppi.pandapipesNet):
            if "sink" in net and not net.sink.empty:
                net.sink["scaling_loadcases"] = [[1.0]] * len(net.sink)
            if "source" in net and not net.source.empty:
                net.source["scaling_loadcases"] = [[1.0]] * len(net.source)

    return 1  # One standard load case with 100% scaling

def harmonize_loadcases(multinet: MultiNet) -> int:
    """Harmonize user-provided loadcases across all nets to one length.

    Verifies that all loadcase lists inside each table share the same
    length, that all tables with more than one loadcase agree on that
    length, then pads shorter lists up to the maximum length.

    Parameters
    ----------
    multinet : hypercap.optimization.multinet.MultiNet
        Multinet whose nets are mutated in place.

    Returns
    -------
    int
        The common (maximum) loadcase length.

    Raises
    ------
    ValueError
        If loadcase lengths are inconsistent within or across tables.
    """

    lengths_gt_1 = []
    max_len = 1

    for net in multinet.nets.values():

        if isinstance(net, ppo.pandapowerNet):
            dfs = ["load", "sgen"]
        elif isinstance(net, ppi.pandapipesNet):
            dfs = ["sink", "source"]
        else:
            continue

        for df_name in dfs:
            if df_name not in net or net[df_name].empty:
                continue
            df = net[df_name]
            if "scaling_loadcases" not in df.columns:
                continue
            valid = df["scaling_loadcases"].dropna()
            if valid.empty:
                continue
            lengths = valid.apply(len)
            if lengths.nunique() != 1:
                raise ValueError(
                    f"Different loadcase lengths inside '{df_name}'."
                )
            n = lengths.iloc[0]
            max_len = max(max_len, n)
            if n > 1:
                lengths_gt_1.append(n)

    if len(set(lengths_gt_1)) > 1:
        raise ValueError(
            f"Inconsistent loadcases found: {sorted(set(lengths_gt_1))}"
        )
    for net in multinet.nets.values():

        if isinstance(net, ppo.pandapowerNet):
            dfs = ["load", "sgen"]
        elif isinstance(net, ppi.pandapipesNet):
            dfs = ["sink", "source"]
        else:
            continue

        for df_name in dfs:
            if df_name not in net or net[df_name].empty:
                continue
            df = net[df_name]
            if "scaling_loadcases" not in df.columns:
                df["scaling_loadcases"] = [
                    [1.0] * max_len
                    for _ in range(len(df))]
                continue

            def _normalize_scaling_loadcases(value, max_len):
                if isinstance(value, list):
                    return value * max_len if len(value) == 1 else value
                if pd.isna(value):
                    return [1.0] * max_len
                return value * max_len

            df["scaling_loadcases"] = df["scaling_loadcases"].apply(
                lambda x: _normalize_scaling_loadcases(x, max_len)
            )
    return max_len



def _get_cp_ic(ic, net_idx, multinet):
    """Compute the specific heat capacity (J/kg/K) for an interconnection.

    Looks up the fluid of the pipe-side net at the interconnection's
    junction temperature.

    Parameters
    ----------
    ic : pandas.Series
        One interconnection row.
    net_idx : int
        Index of the pipe-side net in ``multinet.nets``.
    multinet : hypercap.optimization.multinet.MultiNet
        Multinet holding the nets.

    Returns
    -------
    float
        Specific heat capacity in J/kg/K.
    """
    net = multinet.nets[net_idx]
    fluid = call_lib(net.fluid.name)
    if ic["from_net"] == net_idx:
        bus = ic["from_bus"]
    elif ic["to_net"] == net_idx:
        bus = ic["to_bus"]
    else:
        bus = None
    t_k = net.junction.tfluid_k[bus]
    cp = float(fluid.get_heat_capacity(t_k))
    return cp


def _resolve_eta(ic, config):
    """Resolve the efficiency for an interconnection row.

    If ``ic["eta"]`` is explicitly set (not NaN), use it.  Otherwise
    fall back to the config default based on ``ic_type``:
    heat_pump → heat_pump_cop, electrolyzer → electrolyzer_eta,
    chp → chp_eta_el, grid_connection/custom → 1.0.

    Parameters
    ----------
    ic : pandas.Series
        One interconnection row.
    config : GridConfig
        Configuration with thermal defaults.

    Returns
    -------
    float
        Resolved efficiency value.
    """
    val = ic.get("eta")
    if val is not None and not (isinstance(val, float) and math.isnan(val)):
        return val
    ic_type = ic.get("ic_type")
    if ic_type in ("heat_pump", "decentralized_heat_pump"):
        return config.thermal.heat_pump_cop
    if ic_type == "electrolyzer":
        return config.thermal.electrolyzer_eta
    if ic_type == "chp":
        return config.thermal.chp_eta_el
    for ct in config.general.custom_ic_types:
        if ct.name == ic_type:
            return ct.eta
    return 1.0


def _resolve_eta_th(ic, config):
    """Resolve the thermal efficiency for a CHP interconnection row.

    If ``ic["eta_th"]`` is explicitly set (not NaN), use it.  Otherwise
    fall back to ``config.thermal.chp_eta_th``.

    Parameters
    ----------
    ic : pandas.Series
        One interconnection row.
    config : GridConfig
        Configuration with thermal defaults.

    Returns
    -------
    float
        Resolved thermal efficiency value.
    """
    val = ic.get("eta_th")
    if val is not None and not (isinstance(val, float) and math.isnan(val)):
        return val
    return config.thermal.chp_eta_th


def _get_lhv_ic(ic, net_idx, multinet, config=None):
    """Compute the lower heating value (J/kg) for an interconnection.

    Looks up the LHV of the fluid of the pipe-side net.  For non-gas
    fluids (e.g. water) the LHV is zero.

    Pandapipes returns the LHV in kWh/kg; this function converts it to
    J/kg (×3.6e6).  If pandapipes does not provide an LHV for the fluid,
    the value is taken from ``config.thermal.lhv_h2_J_per_kg`` or
    ``config.thermal.lhv_ng_J_per_kg`` depending on the fluid name.

    Parameters
    ----------
    ic : pandas.Series
        One interconnection row.
    net_idx : int
        Index of the pipe-side net in ``multinet.nets``.
    multinet : hypercap.optimization.multinet.MultiNet
        Multinet holding the nets.
    config : GridConfig, optional
        Configuration used as fallback for LHV by fluid name.

    Returns
    -------
    float
        Lower heating value in J/kg (0 for liquids).
    """
    net = multinet.nets[net_idx]
    fluid = call_lib(net.fluid.name)
    if not fluid.is_gas:
        return 0.0
    try:
        raw = fluid.get_property("lhv")
        val = float(np.asarray(raw).item())
        return val * 3.6e6
    except Exception:
        pass
    if config is not None:
        fluid_name = net.fluid.name
        h2_names = {"hydrogen", "h2"}
        ng_names = {"hgas", "natural_gas", "ch4", "methane"}
        if fluid_name in h2_names:
            return config.thermal.lhv_h2_J_per_kg
        if fluid_name in ng_names:
            return config.thermal.lhv_ng_J_per_kg
    raise ValueError(
        f"Could not determine LHV for fluid '{net.fluid.name}'. "
        f"Pandapipes did not provide it and no config fallback matched. "
        f"Set config.thermal.lhv_h2_J_per_kg or lhv_ng_J_per_kg accordingly."
    )


# --- Interconnection power-sign lookup ---

_POWER_PRODUCING_TYPES = {"chp"}


def _get_power_sign(ic_type, custom_types):
    """Return ``+1`` (power producer) or ``-1`` (power consumer).

    Parameters
    ----------
    ic_type : str
        The interconnection type string.
    custom_types : list
        List of ``CustomInterconnectionType`` from config.

    Returns
    -------
    int
        ``+1`` if the technology *produces* power, ``-1`` if it
        *consumes* power.
    """
    if ic_type in _POWER_PRODUCING_TYPES:
        return 1
    for ct in custom_types:
        if ct.name == ic_type:
            return ct.power_sign
    return -1


def get_lat_lon_from_geo(geo, default=(0.0, 0.0)):
    """
    Extract (lat, lon) from a 'geo' entry of a geodata table.

    The field may be one of:

    - None or NaN
    - a dict like ``{"coordinates": [lat, lon], "type": "Point"}``
    - a JSON string of that dict
    - a Python-literal string of that dict

    Falls back to `default` if parsing fails or coordinates are missing.
    """
    # Handle None/NaN
    if geo is None or (isinstance(geo, float) and math.isnan(geo)):
        warnings.warn("No geodata. Using default coordinates (0,0).")
        return default

    # If it's a pandas NA type
    try:
        if pd.isna(geo):
            warnings.warn("No geodata. Using default coordinates (0,0).")
            return default
    except Exception:
        pass  # geo may not be a type pandas can check

    # If it's a string, try to parse as JSON, then as Python literal
    if isinstance(geo, str):
        s = geo.strip()
        if not s:
            warnings.warn("Empty geodata string. Using default coordinates (0,0).")
            return default
        try:
            geo = json.loads(s)
        except json.JSONDecodeError:
            # Sometimes data is stored with single quotes or as a Python dict string
            import ast
            try:
                geo = ast.literal_eval(s)
            except Exception:
                warnings.warn("Geodata string is not valid JSON/dict. Using default coordinates (0,0).")
                return default

    # Now expect a dict
    if isinstance(geo, dict):
        coords = geo.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            # Your original code uses [0] = lat, [1] = lon. Keep the same order:
            lat, lon = float(coords[0]), float(coords[1])
            return lat, lon

    warnings.warn("Geodata missing 'coordinates'. Using default coordinates (0,0).")
    return default


def _get_coordinates_all(net):
    """
    Returns (lat_series, lon_series) as pandas Series aligned with the index of
    net.bus or net.junction, depending on the net type.
    Missing or invalid geos are set to 0.0 and reported via one aggregated warning.
    """
    if isinstance(net, ppo.pandapowerNet):
        df = net.bus
        kind = "bus"
    else:
        df = net.junction
        kind = "junction"

    # Ensure the 'geo' column exists; if not, create an all-NaN column for uniform handling
    if "geo" not in df.columns:
        geo = pd.Series([pd.NA] * len(df), index=df.index)
    else:
        geo = df["geo"]

    # Initialize output with defaults (0.0, 0.0)
    lat = pd.Series(0.0, index=df.index, dtype="float64")
    lon = pd.Series(0.0, index=df.index, dtype="float64")

    # Process only non-null entries
    non_null = geo.notna()
    missing_indices = []

    # Iterate over valid 'geo' entries only.
    # This is still O(N), but done ONCE for all nodes instead of per-node in tight loops.
    for idx, g in geo[non_null].items():
        try:
            # Expecting something like a mapping with "coordinates" or compatible shape
            if isinstance(g, dict) and "coordinates" in g:
                lat_val, lon_val = get_lat_lon_from_geo(g)
                lat.at[idx] = lat_val
                lon.at[idx] = lon_val
            else:
                # Could be GeoJSON-like object or something else. Try the helper first.
                # If your helper supports other types, this will work; otherwise fallback.
                lat_val, lon_val = get_lat_lon_from_geo(g)
                lat.at[idx] = lat_val
                lon.at[idx] = lon_val
        except Exception:
            missing_indices.append(idx)

    if missing_indices:
        # Aggregate into one warning to avoid flooding the logs
        preview = missing_indices[:5]
        msg = (f"No geodata for {kind}(s) {preview}" +
               ("..." if len(missing_indices) > 5 else "") +
               ". Using default coordinates (0,0).")
        warnings.warn(msg)

    return lat, lon


def _get_coordinate_all(net, coordinate: str) -> pd.Series:
    """
    Convenience selector that returns *either* the lat series or lon series.
    coordinate: 'lat' or 'lon'
    """
    lat, lon = _get_coordinates_all(net)
    if coordinate == "lat":
        return lat
    elif coordinate == "lon":
        return lon
    else:
        raise ValueError("coordinate must be 'lat' or 'lon'")


def _ensure_scaling_matrix(df: pd.DataFrame, n_loadcases: int) -> np.ndarray:
    """
    Returns a (len(df), n_loadcases) float array of scalings.
    If 'scaling_loadcases' is missing, assumes all ones.
    """
    if df is None or df.empty:
        return np.zeros((0, n_loadcases), dtype=float)

    if "scaling_loadcases" not in df.columns:
        return np.ones((len(df), n_loadcases), dtype=float)

    scalings_obj = df["scaling_loadcases"].to_numpy()
    out = np.empty((len(df), n_loadcases), dtype=float)
    for i, s in enumerate(scalings_obj):
        a = np.asarray(s, dtype=float)
        if a.shape[0] != n_loadcases:
            raise ValueError(
                f"Row {i}: scaling_loadcases length {a.shape[0]} != n_loadcases {n_loadcases}"
            )
        out[i] = a
    return out



def _accumulate_by_index(
    target_index: pd.Index, elem_target_ids: np.ndarray, contrib: np.ndarray
) -> np.ndarray:
    """
    Accumulate per-element contributions (n_elems, n_loadcases) into
    a (len(target_index), n_loadcases) matrix by label (e.g., junction id).
    """
    n_targets = len(target_index)
    if contrib.size == 0 or n_targets == 0:
        return np.zeros((n_targets, contrib.shape[1] if contrib.ndim == 2 else 0), dtype=float)

    pos_map = {lab: i for i, lab in enumerate(target_index)}
    pos = np.fromiter((pos_map.get(lab, -1) for lab in elem_target_ids), count=len(elem_target_ids), dtype=int)
    valid = pos >= 0

    out = np.zeros((n_targets, contrib.shape[1]), dtype=float)
    if np.any(valid):
        np.add.at(out, pos[valid], contrib[valid])
    return out



def _get_bus_active_power_all(net, n_loadcases: int) -> pd.DataFrame:
    """
    Compute active power injection per bus for all loadcases in one vectorized pass.
    p_bus = sum(sgen p_mw * scaling) - sum(load p_mw * scaling)
    Returns a DataFrame of shape (n_buses, n_loadcases), indexed by bus.
    """
    bus_index = net.bus.index
    n_buses = len(bus_index)
    cols = [f"lc_{i}" for i in range(n_loadcases)]

    sgen_df = getattr(net, "sgen", None)
    if sgen_df is None or sgen_df.empty:
        sgen_acc = np.zeros((n_buses, n_loadcases), dtype=float)
    else:
        # OPTIONAL: respect in_service (uncomment to enable)
        # if "in_service" in sgen_df.columns:
        #     sgen_df = sgen_df[sgen_df["in_service"]]

        sgen_scal = _ensure_scaling_matrix(sgen_df, n_loadcases)                  # (n_sgen, L)
        sgen_p = sgen_df["p_mw"].to_numpy(dtype=float)[:, None] * sgen_scal       # (n_sgen, L)
        sgen_acc = _accumulate_by_index(bus_index, sgen_df["bus"].to_numpy(), sgen_p)  # (B, L)

    load_df = getattr(net, "load", None)
    if load_df is None or load_df.empty:
        load_acc = np.zeros((n_buses, n_loadcases), dtype=float)
    else:
        # OPTIONAL: respect in_service (uncomment to enable)
        # if "in_service" in load_df.columns:
        #     load_df = load_df[load_df["in_service"]]

        load_scal = _ensure_scaling_matrix(load_df, n_loadcases)                  # (n_load, L)
        load_p = load_df["p_mw"].to_numpy(dtype=float)[:, None] * load_scal       # (n_load, L)
        load_acc = _accumulate_by_index(bus_index, load_df["bus"].to_numpy(), load_p)  # (B, L)

    p_bus = sgen_acc - load_acc                                                   # (B, L)
    return pd.DataFrame(p_bus, index=bus_index, columns=cols)


_Q_REACTIVE_CACHE: Dict[int, pd.DataFrame] = {}

def _get_bus_reactive_power_all(net, n_loadcases: int) -> pd.DataFrame:
    """
    Compute reactive power injection per bus for all loadcases in one vectorized pass.
    q_bus = sum(sgen q_mvar * scaling) - sum(load q_mvar * scaling)

    Returns a DataFrame of shape (n_buses, n_loadcases), indexed by bus.
    """
    bus_index = net.bus.index
    n_buses = len(bus_index)
    cols = [f"lc_{i}" for i in range(n_loadcases)]

    sgen_df = getattr(net, "sgen", None)
    if sgen_df is None or sgen_df.empty:
        sgen_acc = np.zeros((n_buses, n_loadcases), dtype=float)
    else:
        # OPTIONAL: respect in_service (uncomment to enable)
        # if "in_service" in sgen_df.columns:
        #     sgen_df = sgen_df[sgen_df["in_service"]]

        sgen_scal = _ensure_scaling_matrix(sgen_df, n_loadcases)                      # (n_sgen, L)
        # If q_mvar is missing, treat as zeros
        sgen_qbase = sgen_df["q_mvar"].to_numpy(dtype=float) if "q_mvar" in sgen_df.columns else np.zeros(len(sgen_df), dtype=float)
        sgen_q = sgen_qbase[:, None] * sgen_scal                                      # (n_sgen, L)
        sgen_acc = _accumulate_by_index(bus_index, sgen_df["bus"].to_numpy(), sgen_q)   # (B, L)

    load_df = getattr(net, "load", None)
    if load_df is None or load_df.empty:
        load_acc = np.zeros((n_buses, n_loadcases), dtype=float)
    else:
        # OPTIONAL: respect in_service (uncomment to enable)
        # if "in_service" in load_df.columns:
        #     load_df = load_df[load_df["in_service"]]

        load_scal = _ensure_scaling_matrix(load_df, n_loadcases)                      # (n_load, L)
        load_qbase = load_df["q_mvar"].to_numpy(dtype=float) if "q_mvar" in load_df.columns else np.zeros(len(load_df), dtype=float)
        load_q = load_qbase[:, None] * load_scal                                      # (n_load, L)
        load_acc = _accumulate_by_index(bus_index, load_df["bus"].to_numpy(), load_q)   # (B, L)

    q_bus = sgen_acc - load_acc                                                       # (B, L)
    return pd.DataFrame(q_bus, index=bus_index, columns=cols)


def _get_bus_type_all(net) -> pd.Series:
    """
    Returns a pandas Series indexed by bus, with values 'slack' or 'pq'.
    Vectorized and very fast.
    """
    ext = set(net.ext_grid["bus"].values) if "ext_grid" in net and not net.ext_grid.empty else set()
    bus_idx = net.bus.index
    # Boolean mask: bus is slack if in ext_grid
    is_slack = bus_idx.isin(ext)
    # Build Series
    return pd.Series(np.where(is_slack, "slack", "pq"), index=bus_idx)


_MDOT_CACHE: Dict[int, pd.DataFrame] = {}

def _get_junction_mass_flow_all(net, n_loadcases: int) -> pd.DataFrame:
    """
    Computes mass flow per junction for all loadcases.
    Convention here: source contributes +mdot, sink contributes -mdot.
    Returns DataFrame (junctions × loadcases) indexed by net.junction.index.
    """
    j_idx = net.junction.index
    cols = [f"lc_{i}" for i in range(n_loadcases)]

    total = np.zeros((len(j_idx), n_loadcases), dtype=float)

    # Helper to add one table with sign (+1 for source, -1 for sink)
    def add_table(tbl_name: str, sign: float, value_col: str = "mdot_kg_per_s"):
        nonlocal total
        df = getattr(net, tbl_name, None)
        if df is None or df.empty:
            return
        # Optional: consider in_service
        if "in_service" in df.columns:
            df = df[df["in_service"]]

        scal = _ensure_scaling_matrix(df, n_loadcases)                          # (n_elems, L)
        base = df[value_col].to_numpy(dtype=float)[:, None] if value_col in df.columns else np.zeros((len(df), 1), dtype=float)
        contrib = sign * base * scal                                            # (n_elems, L)
        acc = _accumulate_by_index(j_idx, df["junction"].to_numpy(), contrib)   # (J, L)
        total += acc

    # Common pandapipes elements with mass flow:
    # - 'source': injects → + sign
    # - 'sink'  : extracts → - sign
    # Add/adjust components here if you use more:
    add_table("source", +1.0)
    add_table("sink",  -1.0)

    return pd.DataFrame(total, index=j_idx, columns=cols)


def _prime_junction_mass_flow_cache(net, n_loadcases: int):
    """Compute and cache the junction mass-flow matrix for ``net``."""
    _MDOT_CACHE[id(net)] = _get_junction_mass_flow_all(net, n_loadcases)


def _get_junction_mass_flow(net, junction_idx: int, n_loadcases: int) -> List[float]:
    """
    Drop-in wrapper: O(1) read after the first call.
    """
    df = _MDOT_CACHE.get(id(net))
    if df is None or df.shape[1] != n_loadcases:
        _prime_junction_mass_flow_cache(net, n_loadcases)
        df = _MDOT_CACHE[id(net)]

    if junction_idx not in df.index:
        warnings.warn(f"Invalid junction index {junction_idx}. Returning zeros.")
        return [0.0] * n_loadcases

    return df.loc[junction_idx].to_numpy(dtype=float).tolist()


_BUSJ_TYPE_CACHE: Dict[int, pd.Series] = {}

def _get_junction_type_all(net) -> pd.Series:
    """Return a Series of junction types ('slack' or 'pq') indexed by junction.

    A junction is 'slack' if it is referenced by an ext_grid entry.

    Parameters
    ----------
    net : pandapipes.pandapipesNet
        Pipe net to classify.

    Returns
    -------
    pandas.Series
        Junction type per junction index.
    """
    ext = set(net.ext_grid["junction"].values) if hasattr(net, "ext_grid") and not net.ext_grid.empty else set()
    j_idx = net.junction.index
    is_slack = j_idx.isin(ext)
    return pd.Series(np.where(is_slack, "slack", "pq"), index=j_idx)


def _prime_junction_type_cache(net):
    """Compute and cache the junction-type Series for ``net``."""
    _BUSJ_TYPE_CACHE[id(net)] = _get_junction_type_all(net)


def _get_junction_type(net, junction_idx: int) -> str:
    """Return the cached type ('slack' or 'pq') of a single junction.

    Parameters
    ----------
    net : pandapipes.pandapipesNet
        Pipe net whose type cache is used.
    junction_idx : int
        Junction label to look up.

    Returns
    -------
    str
        'slack' or 'pq'; 'pq' if the index is invalid (with a warning).
    """
    s = _BUSJ_TYPE_CACHE.get(id(net))
    if s is None:
        _prime_junction_type_cache(net)
        s = _BUSJ_TYPE_CACHE[id(net)]

    if junction_idx not in s.index:
        warnings.warn(f"Invalid junction index {junction_idx}. Returning 'pq'.")
        return "pq"

    return s.at[junction_idx]


def _get_pipe_capacity_all(
    net,
    delta_p_max_pa_per_m: float,
    v_max: float,
    max_dp2_per_m_bar2: float = 0.001,
    Z: float = 0.97,
    R_gas: float = 4124.0,
    default_temp_k: float = 293.15,
    dtype=np.float64,
) -> pd.Series:
    """
    Vectorized equivalent of _get_pipe_capacity for all pipes.

    Returns:
        pandas.Series of shape (n_pipes,), indexed by net.pipe.index,
        containing mdot_max_kg_per_s for each pipe.

    Logic:
        If fluid is not gas:
            - For each pipe: t_k = tfluid_k at from_junction
            - rho = fluid.get_density(t_k)
            - eta = fluid.get_viscosity(t_k)
            - v_max_m_per_s = max_velocity_from_dp_per_m(delta_p_max_pa_per_m, d_m, rho, eta, k_mm)
            - mdot = rho * A * v_max
        If fluid is gas:
            - mdot = rho(t_k) * A * v_max    (user-provided v_max)
        If diameter is 0: capacity = 0
    """
    pipe = net.pipe
    if pipe is None or pipe.empty:
        return pd.Series([], index=pd.Index([], name="pipe_idx"), dtype=dtype)

    idx = pipe.index
    d_m = pipe["diameter_m"].to_numpy(dtype=dtype)
    k_mm = pipe["k_mm"].to_numpy(dtype=dtype) if "k_mm" in pipe.columns else np.zeros(len(pipe), dtype=dtype)
    from_junction = pipe["from_junction"].to_numpy()

    if "tfluid_k" not in net.junction.columns:
        warnings.warn("junction.tfluid_k is missing; using default temperature for all pipes.")
        t_k = np.full(len(pipe), float(default_temp_k), dtype=dtype)
    else:
        t_series = net.junction["tfluid_k"]
        # reindex to from_junction labels; missing -> NaN
        t_aligned = t_series.reindex(from_junction)
        # Fill missing temperatures with default (warn once)
        if t_aligned.isna().any():
            n_missing = int(t_aligned.isna().sum())
            preview = list(t_aligned.index[t_aligned.isna()][:5])
            warnings.warn(
                f"{n_missing} from_junction temperature(s) missing; indices {preview}"
                + ("..." if n_missing > 5 else "")
                + f". Using default T={default_temp_k} K."
            )
        t_k = t_aligned.fillna(default_temp_k).to_numpy(dtype=dtype)

    def _apply_on_unique(x: np.ndarray, func) -> np.ndarray:
        # Handles arbitrary scalar callable; computes once per unique value.
        uniq, inv = np.unique(x, return_inverse=True)
        vals = np.array([func(float(t)) for t in uniq], dtype=dtype)
        return vals[inv]

    # Note: get_density/get_viscosity are scalar in pandapipes fluids; we cache by unique T
    rho = _apply_on_unique(t_k, net.fluid.get_density)

    fluid_is_gas = (getattr(net.fluid, "fluid_type", "").lower() == "gas")

    if fluid_is_gas:
        v_from_dp2 = max_velocity_from_dp2_per_m_gas(
            max_dp2_per_m_bar2, d_m, rho, k_mm, Z, R_gas, t_k
        )

        # Minimum of dp²-limit and absolute v_max (config value as upper bound)
        v = np.minimum(v_from_dp2, float(v_max))

        area = 0.25 * np.pi * np.square(d_m, dtype=dtype)
        mdot = np.zeros_like(d_m, dtype=dtype)
        valid = (d_m > 0) & (rho > 0) & (v > 0)
        mdot[valid] = rho[valid] * area[valid] * v[valid]

    else:
        # Liquids (or non-gas): need viscosity and a per-pipe vmax from Δp/L
        eta = _apply_on_unique(t_k, net.fluid.get_viscosity)

        v_vec = max_velocity_from_dp_per_m(delta_p_max_pa_per_m, d_m, rho, eta, k_mm)
        v_vec = np.nan_to_num(np.asarray(v_vec, dtype=dtype), nan=0.0)

        area = 0.25 * np.pi * np.square(d_m, dtype=dtype)
        mdot = rho * area * v_vec

    # --- Enforce diameter==0 => capacity 0 (exactly matching your scalar logic) ---
    zero_mask = (d_m == 0.0)
    if np.any(zero_mask):
        mdot = mdot.copy()
        mdot[zero_mask] = 0.0

    # Return as Series aligned to pipe index for convenient .at[row.Index] access
    return pd.Series(mdot, index=idx, dtype=dtype, name="capacity_kg_per_s")


def _get_pipe_rel_roughness_all(net) -> pd.Series:
    """
    Vectorized equivalent of _get_pipe_rel_roughness for all pipes.

    rel_roughness = k_m / d_m, with:
      - k_m = k_mm / 1000
      - if d_m <= 0.0: return a large number (1e6), matching the scalar logic.

    Returns:
        pandas.Series indexed by net.pipe.index, dtype float.
    """
    pipe = net.pipe
    if pipe is None or pipe.empty:
        return pd.Series([], index=pd.Index([], name="pipe_idx"), dtype=float, name="relative_roughness")

    idx = pipe.index
    d_m = pipe["diameter_m"].to_numpy(dtype=float)
    k_mm = pipe["k_mm"].to_numpy(dtype=float)

    k_m = k_mm / 1000.0

    # Start with zeros and fill with ratios where valid
    rel = np.empty_like(d_m, dtype=float)

    # Mask where diameter is invalid (<= 0) => return 1e6
    invalid = d_m <= 0.0
    valid = ~invalid

    # Avoid division warnings for invalid entries
    rel[valid] = k_m[valid] / d_m[valid]
    rel[invalid] = 1e6  # "infinite" roughness → effectively no flow

    return pd.Series(rel, index=idx, name="relative_roughness")


def _get_pipe_rho_all(
    net,
    fluid,
    *,
    default_temp_k: float = 293.15,
    dtype=np.float64,
) -> pd.DataFrame:
    """
    Vectorized equivalent of your per-pipe function:
    - avg_temp = 0.5 * (T[from_junction] + T[to_junction])
    - rho = fluid.get_density(avg_temp)
    - mu  = fluid.get_viscosity(avg_temp)
    - cp  = fluid.get_heat_capacity(avg_temp)

    Returns:
        DataFrame with columns ['rho', 'mu', 'cp', 'avg_temp'],
        indexed by net.pipe.index (one row per pipe).
    """
    pipe = net.pipe
    if pipe is None or pipe.empty:
        return pd.DataFrame(
            {"rho": [], "mu": [], "cp": [], "avg_temp": []},
            index=pd.Index([], name="pipe_idx"),
            dtype=dtype,
        )

    idx = pipe.index
    from_j = pipe["from_junction"].to_numpy()
    to_j = pipe["to_junction"].to_numpy()

    if "tfluid_k" not in net.junction.columns:
        warnings.warn("junction.tfluid_k is missing; using default temperature for all pipes.")
        t_from = np.full(len(pipe), float(default_temp_k), dtype=dtype)
        t_to   = np.full(len(pipe), float(default_temp_k), dtype=dtype)
    else:
        t_series = net.junction["tfluid_k"]

        t_from_s = t_series.reindex(from_j)  # align by label; missing -> NaN
        t_to_s   = t_series.reindex(to_j)

        # Fill missing with default; warn once with a short preview
        n_missing = int(t_from_s.isna().sum() + t_to_s.isna().sum())
        if n_missing:
            prev_from = list(t_from_s.index[t_from_s.isna()][:3])
            prev_to   = list(t_to_s.index[t_to_s.isna()][:3])
            msg = ("Missing junction temperatures for some pipes. "
                   f"from_junction missing: {prev_from} | to_junction missing: {prev_to}. "
                   f"Using default T={default_temp_k} K.")
            warnings.warn(msg)

        t_from = t_from_s.fillna(default_temp_k).to_numpy(dtype=dtype)
        t_to   = t_to_s.fillna(default_temp_k).to_numpy(dtype=dtype)

    avg_temp = (t_from + t_to) * 0.5

    # Compute fluid props once per unique temperature to avoid repeated calls
    uniq, inv = np.unique(avg_temp, return_inverse=True)

    rho_u = np.array([float(fluid.get_density(float(T)))       for T in uniq], dtype=dtype)
    mu_u  = np.array([float(fluid.get_viscosity(float(T)))     for T in uniq], dtype=dtype)
    cp_u  = np.array([float(fluid.get_heat_capacity(float(T))) for T in uniq], dtype=dtype)

    rho = rho_u[inv]
    mu  = mu_u[inv]
    cp  = cp_u[inv]

    if fluid.is_gas:
        lhv = float(np.asarray(fluid.get_property("lhv")).item()) * 3.6e6
    else:
        lhv = 0


    out = pd.DataFrame(
        {"rho": rho, "mu": mu, "cp": cp, "avg_temp": avg_temp, "lhv": lhv},
        index=idx,
    )
    return out


