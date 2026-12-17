"""Fast, solver-free tests for hypercap.optimization.graph.

Covers:
- build_power_graph                 (nodes/edges, loadcase vectors, bus types)
- build_pipes_graph                 (water + gas, capacity/roughness/fluid props)
- create_graph_from_multinet         (real GridConfig, IC wiring, chp_group)
- _loadcase_handling                 (default / user / incomplete branches)
- harmonize_loadcases               (padding + ValueError branches)
- IC helpers                         (_get_cp_ic, _resolve_eta*, _get_lhv_ic,
                                     _get_power_sign)
- _get_* caches                      (keyed by id(net) — cleared autouse)

Real pandapower/pandapipes nets + real GridConfig keep these tests
close to production behavior while remaining fast (no solver).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import networkx as nx

from hypercap.optimization.graph import (
    build_power_graph,
    build_pipes_graph,
    create_graph_from_multinet,
    harmonize_loadcases,
    _loadcase_handling,
    _create_default_loadcases,
    _create_single_loadcases,
    _get_cp_ic,
    _get_lhv_ic,
    _resolve_eta,
    _resolve_eta_th,
    _get_power_sign,
    get_lat_lon_from_geo,
    _get_pipe_capacity_all,
    _get_pipe_rel_roughness_all,
    _MDOT_CACHE,
    _BUSJ_TYPE_CACHE,
)
from hypercap.optimization.multinet import MultiNet
from hypercap.config.config import GridConfig, CustomInterconnectionType


@pytest.fixture(autouse=True)
def _clear_graph_caches():
    """graph.py caches by id(net); keep tests isolated from each other."""
    for cache in (_MDOT_CACHE, _BUSJ_TYPE_CACHE):
        cache.clear()
    yield
    for cache in (_MDOT_CACHE, _BUSJ_TYPE_CACHE):
        cache.clear()


def _mk_ic_df(rows):
    """Build a fully-specified interconnections DataFrame."""
    base = {
        "from_net": 0, "from_bus": 0,
        "to_net": 1, "to_bus": 0,
        "ic_type": "grid_connection",
        "current_capacity_mw": 0.0,
        "current_capacity_kg_per_s": 0.0,
        "max_capacity_mw": 1.0,
        "max_capacity_kg_per_s": 1.0,
        "eta": np.nan,
        "eta_th": np.nan,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


# ══════════════════════════════════════════════════════════════
# build_power_graph
# ══════════════════════════════════════════════════════════════

class TestBuildPowerGraph:

    def test_nodes_and_edges(self, tiny_power_net):
        g = nx.MultiDiGraph()
        build_power_graph(g, tiny_power_net, net_idx=0, n_loadcases=2)

        assert set(g.nodes) == {(0, 0), (0, 1), (0, 2)}
        # load p_mw with 2 loadcases of len-1 lists → ones scaling
        d = g.nodes[(0, 1)]
        assert d["p_mw"] == [-0.05, -0.05]
        assert d["carrier"] == "power"
        assert d["type"] == "pq"
        assert g.nodes[(0, 0)]["type"] == "slack"

        assert g.number_of_edges() == 2
        _, _, e = list(g.edges(data=True))[0]
        assert e["carrier"] == "power"
        assert e["type"] == "power_line"
        assert e["max_i_ka"] == pytest.approx(tiny_power_net.line.max_i_ka.iloc[0])

    def test_sgen_load_scaling_applied(self, tiny_power_net):
        import pandapower as ppo

        ppo.create_sgen(tiny_power_net, bus=1, p_mw=0.02)
        # scaling_loadcases reuse the values set elsewhere; here 100% case
        tiny_power_net.load["scaling_loadcases"] = [[1.0, 0.1]] * len(tiny_power_net.load)
        tiny_power_net.sgen["scaling_loadcases"] = [[0.0, 0.8]] * len(tiny_power_net.sgen)

        g = nx.MultiDiGraph()
        build_power_graph(g, tiny_power_net, net_idx=0, n_loadcases=2)

        d = g.nodes[(0, 1)]
        # lc0: -load (sgen scaled to 0) ; lc1: 0.8*sgen - 0.1*load
        assert d["p_mw"][0] == pytest.approx(-0.05)
        assert d["p_mw"][1] == pytest.approx(0.02 * 0.8 - 0.05 * 0.1)

    def test_geo_coordinates_read(self, tiny_power_net):
        tiny_power_net.bus["geo"] = [
            '{"coordinates": [52.0, 9.0], "type": "Point"}',
            '{"coordinates": [52.1, 9.1], "type": "Point"}',
            '{"coordinates": [52.2, 9.2], "type": "Point"}',
        ]
        g = nx.MultiDiGraph()
        build_power_graph(g, tiny_power_net, net_idx=0, n_loadcases=1)
        assert g.nodes[(0, 0)]["lat"] == 52.0
        assert g.nodes[(0, 2)]["lon"] == 9.2

    def test_line_index_used_as_edge_key(self, tiny_power_net):
        g = nx.MultiDiGraph()
        build_power_graph(g, tiny_power_net, net_idx=0, n_loadcases=1)
        assert set(g.get_edge_data((0, 0), (0, 1)).keys()) == {0}


# ══════════════════════════════════════════════════════════════
# build_pipes_graph — water and gas
# ══════════════════════════════════════════════════════════════

class TestBuildPipesGraph:

    def test_water_nodes_and_edges(self, tiny_heat_net):
        cfg = GridConfig()
        g = nx.MultiDiGraph()
        build_pipes_graph(
            g, tiny_heat_net, net_idx=1, n_loadcases=2,
            delta_p_max=cfg.MAX_DP_PER_M, v_max=cfg.hydraulic.max_flow_velocity_m_per_s,
            delta_p2_max_gas=cfg.hydraulic.gas.max_dp2_per_m_bar2,
            R_gas=cfg.hydraulic.gas.specific_gas_constant_J_per_kgK,
            Z=cfg.hydraulic.gas.compressibility_factor,
            delta_t_k=cfg.thermal.delta_T_K,
        )
        assert set(g.nodes) == {(1, 0), (1, 1), (1, 2)}

        n1 = g.nodes[(1, 1)]
        assert n1["carrier"] == "liquid"
        assert n1["mdot_kg_per_s"] == [-0.5, -0.5]
        assert n1["type"] == "pq"
        assert g.nodes[(1, 0)]["type"] == "slack"
        assert n1["pn_bar"] == pytest.approx(1.0)
        assert n1["tfluid_k"] == pytest.approx(323.15)

        assert g.number_of_edges() == 2
        e = g.get_edge_data((1, 0), (1, 1))[0]
        assert e["type"] == "liquid_pipe"
        assert e["diameter_m"] == pytest.approx(0.08)
        assert e["capacity_kg_per_s"] > 0
        assert e["relative_roughness"] == pytest.approx(0.0001 / 0.08)
        assert e["rho"] == pytest.approx(1000.0, rel=0.05)
        assert e["cp"] > 0
        assert e["lhv"] == 0  # liquids have zero LHV

    def test_gas_nodes_and_edges(self, tiny_gas_net):
        cfg = GridConfig()
        g = nx.MultiDiGraph()
        build_pipes_graph(
            g, tiny_gas_net, net_idx=2, n_loadcases=2,
            delta_p_max=cfg.MAX_DP_PER_M, v_max=cfg.hydraulic.max_flow_velocity_m_per_s,
            delta_p2_max_gas=cfg.hydraulic.gas.max_dp2_per_m_bar2,
            R_gas=cfg.hydraulic.gas.specific_gas_constant_J_per_kgK,
            Z=cfg.hydraulic.gas.compressibility_factor,
            delta_t_k=cfg.thermal.delta_T_K,
        )
        assert set(g.nodes) == {(2, 0), (2, 1), (2, 2)}

        n1 = g.nodes[(2, 1)]
        assert n1["carrier"] == "gas"
        assert n1["mdot_kg_per_s"] == [-0.05, -0.05]

        e = g.get_edge_data((2, 0), (2, 1))[0]
        assert e["type"] == "gas_pipe"
        assert e["lhv"] > 0  # gas LHV must be positive (converted to J/kg)
        assert e["capacity_kg_per_s"] > 0
        assert 0 < e["rho"] < 100  # gas density at ~ambient

    def test_source_and_sink_signs(self, tiny_heat_net):
        import pandapipes as ppi

        ppi.create_source(tiny_heat_net, junction=0, mdot_kg_per_s=3.0)
        g = nx.MultiDiGraph()
        cfg = GridConfig()
        build_pipes_graph(
            g, tiny_heat_net, net_idx=1, n_loadcases=1,
            delta_p_max=cfg.MAX_DP_PER_M, v_max=20.0,
            delta_p2_max_gas=0.001, R_gas=518.0, Z=0.95,
            delta_t_k=cfg.thermal.delta_T_K,
        )
        # junction 0: +source 3.0; junction 1: -sink 0.5
        assert g.nodes[(1, 0)]["mdot_kg_per_s"] == [pytest.approx(3.0)]
        assert g.nodes[(1, 1)]["mdot_kg_per_s"] == [pytest.approx(-0.5)]

    def test_zero_diameter_pipe_has_zero_capacity(self, tiny_heat_net):
        import pandapipes as ppi

        ppi.create_pipes_from_parameters(
            tiny_heat_net, from_junctions=[0], to_junctions=[2],
            length_km=[0.1], diameter_m=[0.0], k_mm=[0.1],
        )
        cap = _get_pipe_capacity_all(tiny_heat_net, delta_p_max_pa_per_m=100.0, v_max=2.0)
        assert cap.iloc[-1] == 0.0
        # roughness of the zero-diameter pipe is the "infinite" fallback
        eps = _get_pipe_rel_roughness_all(tiny_heat_net)
        assert eps.iloc[-1] == 1e6


# ══════════════════════════════════════════════════════════════
# create_graph_from_multinet
# ══════════════════════════════════════════════════════════════

class TestCreateGraphFromMultinet:

    def test_coupled_nets_with_ic(self, tiny_multinet, tiny_job):
        graph = create_graph_from_multinet(tiny_multinet, tiny_job)

        assert tiny_job.n_load_cases == 1  # no scaling columns → single LC
        # 6 elemental nodes + IC edges between nets
        power_nodes = [n for n in graph.nodes if n[0] == 0]
        water_nodes = [n for n in graph.nodes if n[0] == 1]
        assert len(power_nodes) == 3 and len(water_nodes) == 3

        ic_edges = [(u, v, d) for u, v, d in graph.edges(data=True)
                    if d.get("type") == "interconnection"]
        assert len(ic_edges) == 1
        u, v, d = ic_edges[0]
        assert (u, v) == ((0, 2), (1, 2))
        assert d["carrier"] == "power to liquid"
        assert d["power_net_idx"] == 0
        assert d["fluid_net_idx"] == 1
        assert d["eta"] == 1.0  # grid_connection default
        assert d["power_sign"] == -1  # grid_connection consumes power
        # water-side cp
        assert d["cp"] == pytest.approx(4180.0, rel=0.05)
        assert d["lhv"] == 0.0  # water → zero LHV

    def test_gas_to_water_chp_edge_uses_split_fluids(self, tiny_gas_net, tiny_heat_net, tiny_job):
        """Two pipe nets: cp from heat sink, lhv from fuel, chp produces power."""
        mn = MultiNet()
        mn.add_net(tiny_gas_net, index=0)
        mn.add_net(tiny_heat_net, index=1)
        from hypercap.optimization.interconnections import _setup_interconnections

        cfg = tiny_job.config
        cfg.general.interconnection = True
        df = _mk_ic_df([{
            "from_net": 0, "from_bus": 2,
            "to_net": 1, "to_bus": 2,
            "ic_type": "chp",
            "eta": np.nan, "eta_th": np.nan,
        }])
        _setup_interconnections(mn, [tiny_gas_net, tiny_heat_net], df, cfg)

        graph = create_graph_from_multinet(mn, tiny_job)
        ic = [(u, v, d) for u, v, d in graph.edges(data=True)
              if d.get("type") == "interconnection"]
        assert len(ic) == 1
        u, v, d = ic[0]
        assert u[0] == 0 and v[0] == 1
        assert d["carrier"] == "gas to liquid"
        assert d["power_net_idx"] is None
        # both sides are pipe nets: to_net (heat sink) wins fluid_net_idx
        assert d["fluid_net_idx"] == 1
        assert d["eta"] == pytest.approx(cfg.thermal.chp_eta_el)
        assert d["eta_th"] == pytest.approx(cfg.thermal.chp_eta_th)
        assert d["power_sign"] == 1  # chp is power-producing
        # cp from to_net (water), lhv from from_net (gas)
        assert d["cp"] == pytest.approx(4180.0, rel=0.05)
        assert d["lhv"] > 1e6

    def test_chp_group_column_propagated(self, tiny_gas_net, tiny_heat_net, tiny_job):
        from hypercap.optimization.interconnections import _setup_interconnections

        mn = MultiNet()
        mn.add_net(tiny_gas_net, index=0)
        mn.add_net(tiny_heat_net, index=1)
        cfg = tiny_job.config
        cfg.general.interconnection = True
        df = _mk_ic_df([{
            "from_net": 0, "from_bus": 2,
            "to_net": 1, "to_bus": 2,
            "ic_type": "chp", "chp_group": 3,
        }])
        _setup_interconnections(mn, [tiny_gas_net, tiny_heat_net], df, cfg)

        graph = create_graph_from_multinet(mn, tiny_job)
        ic = [d for _, _, d in graph.edges(data=True)
              if d.get("type") == "interconnection"][0]
        assert ic["chp_group"] == 3

    def test_power_to_gas_electrolyzer(self, tiny_power_net, tiny_gas_net, tiny_job):
        from hypercap.optimization.interconnections import _setup_interconnections

        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_gas_net, index=1)
        cfg = tiny_job.config
        cfg.general.interconnection = True
        df = _mk_ic_df([{
            "from_net": 0, "from_bus": 2,
            "to_net": 1, "to_bus": 2,
            "ic_type": "electrolyzer",
        }])
        _setup_interconnections(mn, [tiny_power_net, tiny_gas_net], df, cfg)

        graph = create_graph_from_multinet(mn, tiny_job)
        d = [d for _, _, d in graph.edges(data=True)
             if d.get("type") == "interconnection"][0]
        assert d["carrier"] == "power to gas"
        assert d["eta"] == pytest.approx(cfg.thermal.electrolyzer_eta)
        assert d["lhv"] > 1e6  # hgas LHV via pandapipes
        assert d["power_net_idx"] == 0
        assert d["fluid_net_idx"] == 1

    def test_unknown_net_type_raises(self, tiny_job):
        mn = MultiNet()
        mn.add_net(object(), index=0)
        with pytest.raises(TypeError, match="Unknown net type"):
            create_graph_from_multinet(mn, tiny_job)

    def test_default_loadcases_branch(self, tiny_job, tiny_power_net, tiny_heat_net):
        tiny_job.config.general.use_default_loadcases = True
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        graph = create_graph_from_multinet(mn, tiny_job)
        assert tiny_job.n_load_cases == 2
        # lc0 = 100% loads; lc1 = 10%
        n = graph.nodes[(0, 1)]
        assert n["p_mw"][0] == pytest.approx(-0.05)
        assert n["p_mw"][1] == pytest.approx(-0.005)

    def test_user_loadcases_harmonized(self, tiny_job, tiny_power_net, tiny_heat_net):
        tiny_job.config.general.use_default_loadcases = False
        tiny_power_net.load["scaling_loadcases"] = [[0.5, 0.25]] * len(tiny_power_net.load)
        tiny_heat_net.sink["scaling_loadcases"] = [[1.0]] * len(tiny_heat_net.sink)

        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        graph = create_graph_from_multinet(mn, tiny_job)
        assert tiny_job.n_load_cases == 2
        # sink list [1.0] padded to [1.0, 1.0]
        assert graph.nodes[(1, 1)]["mdot_kg_per_s"] == pytest.approx([-0.5, -0.5])


# ══════════════════════════════════════════════════════════════
# loadcase handling / harmonize_loadcases
# ══════════════════════════════════════════════════════════════

class TestLoadcases:

    def test_no_loadcases_single_100pct(self, tiny_power_net, tiny_heat_net):
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        n = _loadcase_handling(mn, use_default_loadcases=False)
        assert n == 1
        assert "scaling_loadcases" in tiny_power_net.load.columns
        assert tiny_power_net.load["scaling_loadcases"].iloc[0] == [1.0]

    def test_default_two_loadcases(self, tiny_power_net, tiny_heat_net):
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        n = create_default_helper(mn)
        assert n == 2
        assert tiny_heat_net.sink["scaling_loadcases"].iloc[0] == [1.0, 0.1]

    def test_harmonize_pads_short_lists(self, tiny_power_net, tiny_heat_net):
        tiny_power_net.load["scaling_loadcases"] = [[0.5, 0.25, 0.1]] * len(tiny_power_net.load)
        tiny_heat_net.sink["scaling_loadcases"] = [[1.0]] * len(tiny_heat_net.sink)

        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        n = harmonize_loadcases(mn)
        assert n == 3
        assert tiny_heat_net.sink["scaling_loadcases"].iloc[0] == [1.0, 1.0, 1.0]
        # NaN rows normalized to all-ones too
        assert tiny_power_net.load["scaling_loadcases"].iloc[0] == [0.5, 0.25, 0.1]

    def test_harmonize_inconsistent_within_table_raises(self, tiny_power_net):
        power_load = tiny_power_net.load
        power_load["scaling_loadcases"] = [
            [1.0, 1.0], [1.0], [1.0, 1.0]
        ][:len(power_load)]
        # ensure at least two rows with differing lengths exist
        if len(power_load) < 2:
            power_load["scaling_loadcases"] = [[1.0, 1.0], [1.0]]
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        with pytest.raises(ValueError, match="inside"):
            harmonize_loadcases(mn)

    def test_harmonize_inconsistent_across_tables_raises(self, tiny_power_net, tiny_heat_net):
        tiny_power_net.load["scaling_loadcases"] = [[1.0, 2.0]] * len(tiny_power_net.load)
        tiny_heat_net.sink["scaling_loadcases"] = [[1.0, 2.0, 3.0]] * len(tiny_heat_net.sink)
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)
        with pytest.raises(ValueError, match="Inconsistent"):
            harmonize_loadcases(mn)


def create_default_helper(mn):
    return _create_default_loadcases(mn)


# ══════════════════════════════════════════════════════════════
# IC helpers
# ══════════════════════════════════════════════════════════════

class TestIcHelpers:

    def test_cp_ic_from_to_net(self, tiny_multinet):
        ic = {"from_net": 0, "from_bus": 2, "to_net": 1, "to_bus": 2}
        cp = _get_cp_ic(ic, 1, tiny_multinet)
        assert cp == pytest.approx(4180.0, rel=0.05)

    def test_lhv_liquid_is_zero(self, tiny_multinet):
        ic = {"from_net": 0, "from_bus": 2, "to_net": 1, "to_bus": 2}
        assert _get_lhv_ic(ic, 1, tiny_multinet) == 0.0

    def test_lhv_gas_positive(self, tiny_gas_net, tiny_heat_net):
        mn = MultiNet()
        mn.add_net(tiny_gas_net, index=0)
        mn.add_net(tiny_heat_net, index=1)
        ic = {"from_net": 0, "from_bus": 2, "to_net": 1, "to_bus": 2}
        lhv = _get_lhv_ic(ic, 0, mn)
        assert lhv > 1e6  # J/kg

    def test_eta_explicit_value_wins(self):
        cfg = GridConfig()
        ic = _mk_ic_df([{"eta": 0.73, "ic_type": "electrolyzer"}]).iloc[0]
        assert _resolve_eta(ic, cfg) == 0.73

    @pytest.mark.parametrize("ic_type,expected_attr", [
        ("heat_pump", "heat_pump_cop"),
        ("decentralized_heat_pump", "heat_pump_cop"),
        ("electrolyzer", "electrolyzer_eta"),
        ("chp", "chp_eta_el"),
    ])
    def test_eta_defaults_per_type(self, ic_type, expected_attr):
        cfg = GridConfig()
        ic = _mk_ic_df([{"ic_type": ic_type}]).iloc[0]
        assert _resolve_eta(ic, cfg) == pytest.approx(getattr(cfg.thermal, expected_attr))

    def test_eta_unknown_type_is_one(self):
        cfg = GridConfig()
        ic = _mk_ic_df([{"ic_type": "grid_connection"}]).iloc[0]
        assert _resolve_eta(ic, cfg) == 1.0

    def test_eta_custom_ic_type(self):
        cfg = GridConfig()
        custom = CustomInterconnectionType(name="mytech", eta=0.66, power_sign=1)
        cfg.general.custom_ic_types = [custom]
        ic = _mk_ic_df([{"ic_type": "mytech"}]).iloc[0]
        assert _resolve_eta(ic, cfg) == 0.66

    def test_eta_th_default_and_explicit(self):
        cfg = GridConfig()
        ic = _mk_ic_df([{}]).iloc[0]
        assert _resolve_eta_th(ic, cfg) == pytest.approx(cfg.thermal.chp_eta_th)
        ic2 = _mk_ic_df([{"eta_th": 0.9}]).iloc[0]
        assert _resolve_eta_th(ic2, cfg) == 0.9

    def test_power_sign_chp_and_custom(self):
        cfg = GridConfig()
        assert _get_power_sign("chp", cfg.general.custom_ic_types) == 1
        assert _get_power_sign("grid_connection", []) == -1
        custom = CustomInterconnectionType(name="prodder", eta=1.0, power_sign=1)
        cfg.general.custom_ic_types = [custom]
        assert _get_power_sign("prodder", cfg.general.custom_ic_types) == 1
        assert _get_power_sign("other", cfg.general.custom_ic_types) == -1


# ══════════════════════════════════════════════════════════════
# get_lat_lon_from_geo — geo parsing helper
# ══════════════════════════════════════════════════════════════

class TestGetLatLonFromGeo:

    def test_none_and_nan(self):
        with pytest.warns(UserWarning):
            assert get_lat_lon_from_geo(None) == (0.0, 0.0)
        with pytest.warns(UserWarning):
            assert get_lat_lon_from_geo(float("nan")) == (0.0, 0.0)

    def test_dict_and_json_string(self):
        geo = {"coordinates": [1.5, 2.5], "type": "Point"}
        assert get_lat_lon_from_geo(geo) == (1.5, 2.5)
        import json
        assert get_lat_lon_from_geo(json.dumps(geo)) == (1.5, 2.5)
        # single-quoted literal string
        assert get_lat_lon_from_geo("{'coordinates': [1.5, 2.5]}") == (1.5, 2.5)

    def test_invalid_string_falls_back(self):
        with pytest.warns(UserWarning):
            assert get_lat_lon_from_geo("not-a-dict") == (0.0, 0.0)
        with pytest.warns(UserWarning):
            assert get_lat_lon_from_geo("") == (0.0, 0.0)
        with pytest.warns(UserWarning):
            assert get_lat_lon_from_geo({"no_coords": 1}) == (0.0, 0.0)
