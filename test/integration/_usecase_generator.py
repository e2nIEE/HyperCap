"""Deterministic coupled power/heat use-case factory shared by the
large and xlarge integration tests.

Builds a radial 20 kV distribution feeder and a mirrored water heating
network (hub + chains of junctions) with explicit heat-pump
interconnections.  The heat net has **no** ext_grid, so serving the
sinks forces the optimizer to build heat pumps; per loadcase the
total heat-pump mass flow must equal the total sink demand exactly.

Scale knobs
-----------
large  : 8 chains x 25 junctions, 5 HPs  -> ~200 heat junctions
xlarge : 42 chains x 25 junctions, 24 HPs -> ~1050 heat junctions

Usage
-----
    nets, df_ic = build_coupled_usecase(n_chains=8, chain_len=25, n_hps=5)

Returns a list ``[power_net, heat_net]`` (index 0 = power, 1 = heat)
so bus/junction indices in ``df_ic`` refer to the MultiNet positions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandapipes as ppi
import pandapower as ppo

# Power grid
VN_KV = 20.0
LINE_STD_TYPE = "NA2XS2Y 1x185 RM/25 12/20 kV"
FEEDER_LOAD_MW = 1.4  # per feeder subnet
BASE_LOAD_MW = 0.050  # per non-feeder bus

# Heat grid
PN_BAR = 5.0
T_FLUID_K = 353.15  # 80 °C heating water
PIPE_LENGTH_KM = 0.4
PIPE_K_MM = 0.05
SINK_MDOT_MIN, SINK_MDOT_MAX = 0.6, 1.0  # kg/s per sink junction

# Heat pumps
COP = 3.0
HP_MAX_MW = 2.3                      # per HP, power side
DELTA_T_K = 30.0                     # must match config.thermal.delta_T_K
CP_WATER_J = 4180.0
HP_MAX_KG_PER_S = HP_MAX_MW * COP * 1e6 / (CP_WATER_J * DELTA_T_K)  # ≈ 55 kg/s

# Loadcases (scale every load/sink row on both nets identically)
LOADCASE_SCALINGS = [0.7, 1.0, 1.3]
N_LOADCASES = len(LOADCASE_SCALINGS)


def _scaling_column(n_rows: int) -> list:
    return [list(LOADCASE_SCALINGS)] * n_rows


def build_power_net(n_feeders: int, buses_per_feeder: int) -> "ppo.pandapowerNet":
    """Radial 20 kV feeder tree: slack bus -> `n_feeders` chains of `buses_per_feeder` buses.

    Buses are laid out as chained lists starting at 0; bus 0 is the slack.
    Feeder f (0-based) occupies buses [1 + f * buses_per_feeder, 1 + (f + 1) * buses_per_feeder).
    A load of `BASE_LOAD_MW` sits on each non-feeder bus plus `FEEDER_LOAD_MW`
    on each chain's first bus.
    """
    net = ppo.create_empty_network(sn_mva=100.0)
    n = n_feeders * buses_per_feeder + 1
    ppo.create_buses(net, nr_buses=n, vn_kv=VN_KV)
    ppo.create_ext_grid(net, bus=0, vm_pu=1.0)

    from_buses, to_buses, lengths = [], [], []
    for f in range(n_feeders):
        chain_start = 1 + f * buses_per_feeder
        # slack -> first bus of chain
        from_buses.append(0)
        to_buses.append(chain_start)
        lengths.append(0.5)
        for b in chain_start + np.arange(buses_per_feeder - 1):
            from_buses.append(b)
            to_buses.append(b + 1)
            lengths.append(0.4)
    ppo.create_lines(
        net,
        from_buses=from_buses,
        to_buses=to_buses,
        length_km=lengths,
        std_type=LINE_STD_TYPE,
    )

    loads = []
    for f in range(n_feeders):
        chain_start = 1 + f * buses_per_feeder
        # heavy load on the feeder bus, base load on the rest
        ppo.create_load(net, bus=chain_start, p_mw=FEEDER_LOAD_MW, q_mvar=0.4 * FEEDER_LOAD_MW)
        loads.append(chain_start)
        for b in chain_start + np.arange(1, buses_per_feeder):
            ppo.create_load(net, bus=int(b), p_mw=BASE_LOAD_MW, q_mvar=0.4 * BASE_LOAD_MW)
            loads.append(int(b))

    net.load["scaling_loadcases"] = _scaling_column(len(net.load))
    return net


def build_heat_net(n_chains: int, chain_len: int) -> "ppi.pandapipesNet":
    """Mirrored water heating tree: hub junction -> `n_chains` chains of `chain_len` junctions.

    Junction 0 is the hub.  Chain c (0-based) occupies junctions
    [1 + c * chain_len, 1 + (c + 1) * chain_len).  Each junction of a
    chain except its first carries a sink.

    **No ext_grid**: heat must be supplied through the HP interconnections.
    """
    net = ppi.create_empty_network(fluid="water")
    n = n_chains * chain_len + 1
    ppi.create_junctions(net, nr_junctions=n, pn_bar=PN_BAR, tfluid_k=T_FLUID_K)

    from_junctions, to_junctions, lengths = [], [], []
    for c in range(n_chains):
        chain_start = 1 + c * chain_len
        from_junctions.append(0)
        to_junctions.append(chain_start)
        lengths.append(PIPE_LENGTH_KM)
        for j in chain_start + np.arange(chain_len - 1):
            from_junctions.append(int(j))
            to_junctions.append(int(j + 1))
            lengths.append(PIPE_LENGTH_KM)
    ppi.create_pipes_from_parameters(
        net,
        from_junctions=from_junctions,
        to_junctions=to_junctions,
        length_km=lengths,
        diameter_m=0.15,
        k_mm=PIPE_K_MM,
    )
    if 'diameter_m' not in net.pipe.columns:
        net.pipe['diameter_m'] = net.pipe['inner_diameter_mm'] / 1000

    sink_junctions = [1 + c * chain_len + i
                      for c in range(n_chains)
                      for i in range(1, chain_len)]
    rng = np.random.default_rng(seed=42)
    mdots = rng.uniform(SINK_MDOT_MIN, SINK_MDOT_MAX, size=len(sink_junctions))
    ppi.create_sinks(net, junctions=sink_junctions, mdot_kg_per_s=mdots)

    net.sink["scaling_loadcases"] = _scaling_column(len(net.sink))
    return net


def heat_pump_interconnections(n_hps: int, buses_per_feeder: int) -> pd.DataFrame:
    """Heat-pump candidates as fixed explicit pairs.

    Each HP draws power from the first bus of power feeder f
    (``from_bus = 1 + f * buses_per_feeder``) and injects heat at the
    heat hub **junction 0** (``to_bus = 0``).  Hub placement keeps the
    mass balance solvable with a *subset* of the candidates: one HP at
    the hub serves sinks in every chain, whereas per-chain terminals
    would force one HP per chain in a tree topology.
    """
    power_net_index = 0  # power net is the first element of the nets list
    heat_net_index = 1

    rows = []
    for f in range(n_hps):
        feeder_bus = 1 + f * buses_per_feeder       # first bus of power chain f
        rows.append({
            "from_net": power_net_index,
            "from_bus": feeder_bus,
            "to_net": heat_net_index,
            "to_bus": 0,                             # heat hub junction
            "ic_type": "heat_pump",
            "max_capacity_mw": HP_MAX_MW,
            "max_capacity_kg_per_s": HP_MAX_KG_PER_S,
            "current_capacity_mw": 0.0,
            "current_capacity_kg_per_s": 0.0,
            "eta": float(COP),
        })
    return pd.DataFrame(rows)


def build_coupled_usecase(n_chains: int, chain_len: int, n_hps: int):
    """Build the full coupled use case.

    Parameters
    ----------
    n_chains : int
        Number of radial chains (equal for the power and heat nets).
    chain_len : int
        Number of buses/junctions per chain.
    n_hps : int
        Number of heat-pump candidates, all injecting at the heat hub
        junction 0 from the first bus of power feeders 0..n_hps-1.
        Requires ``n_hps <= n_chains``.

    Returns
    -------
    tuple
        ``(nets, df_ic)`` where ``nets = [power_net, heat_net]``.
    """
    assert n_hps <= n_chains, f"n_hps={n_hps} exceeds n_chains={n_chains}"
    power_net = build_power_net(n_chains, chain_len)
    heat_net = build_heat_net(n_chains, chain_len)
    df_ic = heat_pump_interconnections(n_hps, chain_len)
    return [power_net, heat_net], df_ic


def expected_total_sink_mdot(heat_net: "ppi.pandapipesNet", lc: int) -> float:
    """Expected total sink demand [kg/s] for loadcase ``lc`` (0-based)."""
    mdots = heat_net.sink["mdot_kg_per_s"].to_numpy(dtype=float)
    scalings = np.array(
        [float(s[lc]) for s in heat_net.sink["scaling_loadcases"]]
    )
    return float((mdots * scalings).sum())


def scaling_for_lc(heat_net: "ppi.pandapipesNet", lc: int) -> float:
    """The (uniform) loadcase scaling factor (all rows share the same list)."""
    scalings = np.array(
        [float(s[lc]) for s in heat_net.sink["scaling_loadcases"]]
    )
    return float(scalings[0])
