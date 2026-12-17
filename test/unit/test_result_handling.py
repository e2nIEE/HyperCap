"""Tests for hypercap.postprocessing.result_handling.

├── TestCompareMassFlow     → pandapipes vs. hypercap Vergleich
├── TestCompareHeadloss     → Druckverlust-Berechnung
├── TestPlotComparison      → Plot crasht nicht
├── TestGetResults          → Hauptfunktion (Kapazität, Spalten, overwrite, Fehler)
├── TestGetResultsEdgeCases → Leerer Graph, unbekannter Typ, non-water
├── TestGetCostBreakdown    → Kosten-Aufschlüsselung aus dem Pyomo-Modell
├── TestMaxVelocityGas      → Guards und Formel in _max_velocity_from_dp2_gas
└── TestIcCostEdge          → 0.0-Fallback in _ic_cost_eur

"""
from __future__ import annotations
import math
from types import SimpleNamespace

import pytest
import pandas as pd
import networkx as nx
from unittest.mock import MagicMock, PropertyMock
from dataclasses import dataclass, field

from hypercap.postprocessing.result_handling import (
    compare_mass_flow,
    compare_headloss,
    plot_comparison,
    get_results,
    get_cost_breakdown,
    _max_velocity_from_dp2_gas,
    _ic_cost_eur,
)


# ══════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════

@pytest.fixture
def pandapipes_net():
    """Mock pandapipes network with 3 pipes."""
    net = MagicMock()
    net.pipe.index = [0, 1, 2]
    net.res_pipe = pd.DataFrame(
        {
            "mdot_from_kg_per_s": [-1.5, -2.3, -0.8],
            "pressure_loss_pa_per_m": [-120.0, -200.0, -80.0],
        },
        index=[0, 1, 2],
    )
    return net


@pytest.fixture
def pyomo_model():
    """Mock pyomo model with matching edge variables."""
    model = MagicMock()

    # edge_mass_flow_kg_per_s: keys are tuples like (net, u, v, edge_idx)
    mass_flow_data = {
        (0, "A", "B", 0): MagicMock(value=1.4),
        (0, "B", "C", 1): MagicMock(value=2.2),
        (0, "C", "D", 2): MagicMock(value=0.9),
    }
    model.edge_mass_flow_kg_per_s = mass_flow_data

    # edge_head_loss: pyomo-style values
    head_loss_data = {
        (0, "A", "B", 0): 60.0,   # Pa total
        (0, "B", "C", 1): 100.0,
        (0, "C", "D", 2): 40.0,
    }
    model.edge_head_loss = head_loss_data

    # edge_length_km
    length_data = {
        (0, "A", "B", 0): 0.5,   # 500m
        (0, "B", "C", 1): 0.5,
        (0, "C", "D", 2): 0.5,
    }
    model.edge_length_km = length_data

    return model


@pytest.fixture
def result_graph():
    """
    MultiGraph with edges carrying all attributes needed by get_results.
    Two liquid pipes + one power line.
    """
    G = nx.MultiGraph()

    G.add_node("A", lat=51.3, lon=9.4)
    G.add_node("B", lat=51.3, lon=9.5)
    G.add_node("C", lat=51.4, lon=9.5)

    G.add_edge("A", "B", key=0, **{
        "type": "liquid_pipe",
        "fluid": "water",
        "pipe_diameter_expanded_m": 0.1,
        "pipe_diameter_expansion_m": 0.1,
        "line_s_expansion_mva": 0.0,
        "ic_p_mw": 0.0,
        "ic_mdot_kg_per_s": 0.0,
        "pipe_mass_flow_kg_per_s": 1.5,
        "pipe_friction_mm": 0.1,
        "pipe_mu_Pa_s": 0.001,
        "pipe_rho_kp_per_m3": 980.0,
        "rho": 980.0,
        "cp": 4180.0,
    })

    G.add_edge("B", "C", key=0, **{
        "type": "liquid_pipe",
        "fluid": "water",
        "pipe_diameter_expanded_m": 0.15,
        "pipe_diameter_expansion_m": 0.15,
        "line_s_expansion_mva": 0.0,
        "ic_p_mw": 0.0,
        "ic_mdot_kg_per_s": 0.0,
        "pipe_mass_flow_kg_per_s": 2.3,
        "pipe_friction_mm": 0.1,
        "pipe_mu_Pa_s": 0.001,
        "pipe_rho_kp_per_m3": 980.0,
        "rho": 980.0,
        "cp": 4180.0,
    })

    G.add_edge("A", "C", key=0, **{
        "type": "power_line",
        "fluid": None,
        "pipe_diameter_expanded_m": 0.0,
        "pipe_diameter_expansion_m": 0.0,
        "line_s_expansion_mva": 5.0,
        "ic_p_mw": 0.0,
        "ic_mdot_kg_per_s": 0.0,
        "pipe_mass_flow_kg_per_s": 0.0,
        "pipe_friction_mm": 0.0,
        "pipe_mu_Pa_s": 0.0,
        "pipe_rho_kp_per_m3": 0.0,
        "rho": 0.0,
        "cp": 0.0,
    })

    return G


@pytest.fixture
def gas_graph():
    """Graph with a gas pipe edge."""
    G = nx.MultiGraph()

    G.add_node("X", lat=51.3, lon=9.4)
    G.add_node("Y", lat=51.3, lon=9.5)

    G.add_edge("X", "Y", key=0, **{
        "type": "gas_pipe",
        "fluid": "methane",
        "pipe_diameter_expanded_m": 0.1,
        "pipe_diameter_expansion_m": 0.1,
        "line_s_expansion_mva": 0.0,
        "ic_p_mw": 0.0,
        "ic_mdot_kg_per_s": 0.0,
        "pipe_mass_flow_kg_per_s": 0.5,
        "pipe_friction_mm": 0.1,
        "pipe_mu_Pa_s": 0.000011,
        "pipe_rho_kp_per_m3": 0.72,
        "rho": 0.72,
        "cp": 2200.0,
        "lhv": 50.0e6,  # MJ/kg
    })

    return G


@pytest.fixture
def mock_model_for_graph():
    """Mock pyomo model with attributes matching result_graph edges."""
    model = MagicMock()

    # Simulate: model has these attributes as Pyomo Vars
    attrs_present = [
        "line_s_expansion_mva",
        "pipe_diameter_expanded_m",
        "pipe_diameter_expansion_m",
        "ic_p_mw",
        "ic_mdot_kg_per_s",
        "pipe_mass_flow_kg_per_s",
        "pipe_friction_mm",
        "pipe_mu_Pa_s",
        "pipe_rho_kp_per_m3",
    ]
    for attr in attrs_present:
        setattr(model, attr, MagicMock())

    return model


@pytest.fixture
def mock_config():
    @dataclass
    class MockLiquid:
        rel_press_limit_Pa_per_m: float = 250.0

    @dataclass
    class MockGas:
        max_dp2_per_m_bar2: float = 0.005
        compressibility_factor: float = 0.95
        specific_gas_constant_J_per_kgK: float = 518.0

    @dataclass
    class MockHydraulic:
        max_flow_velocity_m_per_s: float = 20.0
        liquid: MockLiquid = field(default_factory=MockLiquid)
        gas: MockGas = field(default_factory=MockGas)

    @dataclass
    class MockThermal:
        delta_T_K: float = 30.0
        heat_pump_cop: float = 2.5

    @dataclass
    class MockElectrical:
        voltage_level_kv: float = 20.0

    @dataclass
    class MockCfg:
        hydraulic: MockHydraulic = field(default_factory=MockHydraulic)
        thermal: MockThermal = field(default_factory=MockThermal)
        electrical: MockElectrical = field(default_factory=MockElectrical)

        @property
        def MAX_DP_PER_M(self):
            return self.hydraulic.liquid.rel_press_limit_Pa_per_m

        @property
        def MAX_DP2_PER_M_BAR2(self):
            return self.hydraulic.gas.max_dp2_per_m_bar2

        @property
        def Z(self):
            return self.hydraulic.gas.compressibility_factor

        @property
        def R_GAS(self):
            return self.hydraulic.gas.specific_gas_constant_J_per_kgK

    return MockCfg()


@pytest.fixture
def mock_job(result_graph, mock_model_for_graph, mock_config, monkeypatch):
    """Full mock job for get_results tests."""
    job = MagicMock()
    job.graph = result_graph
    job.model = mock_model_for_graph
    job.config = mock_config
    job.results = {}
    job.log = MagicMock()

    def store_result(name, value):
        job.results[name] = value

    job.store_result = store_result

    # Patch assign_data_to_graph to be a no-op (data already on graph)
    monkeypatch.setattr(
        "hypercap.postprocessing.result_handling.assign_data_to_graph",
        lambda job, var_name: None,
    )

    return job


@pytest.fixture
def mock_job_gas(gas_graph, mock_model_for_graph, mock_config, monkeypatch):
    """Mock job with gas pipe graph."""
    job = MagicMock()
    job.graph = gas_graph
    job.model = mock_model_for_graph
    job.config = mock_config
    job.results = {}
    job.log = MagicMock()

    def store_result(name, value):
        job.results[name] = value

    job.store_result = store_result

    monkeypatch.setattr(
        "hypercap.postprocessing.result_handling.assign_data_to_graph",
        lambda job, var_name: None,
    )

    return job


# ══════════════════════════════════════════════════════════════
# Tests: compare_mass_flow
# ══════════════════════════════════════════════════════════════

class TestCompareMassFlow:

    def test_returns_dataframe(self, pandapipes_net, pyomo_model):
        df = compare_mass_flow(pandapipes_net, pyomo_model)
        assert isinstance(df, pd.DataFrame)

    def test_columns_present(self, pandapipes_net, pyomo_model):
        df = compare_mass_flow(pandapipes_net, pyomo_model)
        assert "flow_kg_per_s" in df.columns
        assert "tool" in df.columns
        assert "edge" in df.columns

    def test_row_count(self, pandapipes_net, pyomo_model):
        """Should have rows from both tools (3 pandapipes + 3 hypercap)."""
        df = compare_mass_flow(pandapipes_net, pyomo_model)
        assert len(df) == 6

    def test_pandapipes_sign_convention(self, pandapipes_net, pyomo_model):
        """pandapipes values are negated mdot_from_kg_per_s."""
        df = compare_mass_flow(pandapipes_net, pyomo_model)
        pp_rows = df[df["tool"] == "pandapipes"]
        # Original: -1.5 → negated → 1.5
        assert pp_rows.iloc[0]["flow_kg_per_s"] == pytest.approx(1.5)

    def test_hypercap_values(self, pandapipes_net, pyomo_model):
        """hypercap values should come from model.edge_mass_flow_kg_per_s."""
        df = compare_mass_flow(pandapipes_net, pyomo_model)
        mh_rows = df[df["tool"] == "hypercap"]
        values = sorted(mh_rows["flow_kg_per_s"].tolist())
        assert values == pytest.approx(sorted([1.4, 2.2, 0.9]))

    def test_sorted_by_edge_then_tool(self, pandapipes_net, pyomo_model):
        df = compare_mass_flow(pandapipes_net, pyomo_model)
        edges = df["edge"].tolist()
        # Should be sorted ascending by edge
        edge_groups = []
        for e in edges:
            if not edge_groups or edge_groups[-1] != e:
                edge_groups.append(e)
        assert edge_groups == sorted(set(edges))


# ══════════════════════════════════════════════════════════════
# Tests: compare_headloss
# ══════════════════════════════════════════════════════════════

class TestCompareHeadloss:

    def test_returns_dataframe(self, pandapipes_net, pyomo_model):
        df = compare_headloss(pandapipes_net, pyomo_model)
        assert isinstance(df, pd.DataFrame)

    def test_columns_present(self, pandapipes_net, pyomo_model):
        df = compare_headloss(pandapipes_net, pyomo_model)
        assert "delta_p_per_m" in df.columns
        assert "tool" in df.columns
        assert "edge" in df.columns

    def test_hypercap_headloss_calculation(self, pandapipes_net, pyomo_model):
        """delta_p_per_m = head_loss / (length_km * 1000)."""
        df = compare_headloss(pandapipes_net, pyomo_model)
        mh_rows = df[df["tool"] == "hypercap"].sort_values("edge")

        # Edge 0: head_loss=60, length=0.5km → 60 / 500 = 0.12
        row_0 = mh_rows[mh_rows["edge"] == 0]
        assert row_0.iloc[0]["delta_p_per_m"] == pytest.approx(0.12)

    def test_pandapipes_headloss_sign(self, pandapipes_net, pyomo_model):
        """pandapipes values are negated pressure_loss_pa_per_m."""
        df = compare_headloss(pandapipes_net, pyomo_model)
        pp_rows = df[df["tool"] == "pandapipes"]
        # Original: -120 → negated → 120
        first_val = pp_rows[pp_rows["edge"] == 0].iloc[0]["delta_p_per_m"]
        assert first_val == pytest.approx(120.0)


# ══════════════════════════════════════════════════════════════
# Tests: plot_comparison
# ══════════════════════════════════════════════════════════════

class TestPlotComparison:

    def test_does_not_crash(self, pandapipes_net, pyomo_model, monkeypatch):
        """plot_comparison should execute without error (non-blocking)."""
        import matplotlib.pyplot as plt
        monkeypatch.setattr(plt, "show", lambda **kwargs: None)

        df = compare_mass_flow(pandapipes_net, pyomo_model)
        plot_comparison(df, y="flow_kg_per_s")  # should not raise
        plt.close("all")

    def test_custom_y_column(self, pandapipes_net, pyomo_model, monkeypatch):
        """Should work with different y column."""
        import matplotlib.pyplot as plt
        monkeypatch.setattr(plt, "show", lambda **kwargs: None)

        df = compare_headloss(pandapipes_net, pyomo_model)
        plot_comparison(df, y="delta_p_per_m")
        plt.close("all")


# ══════════════════════════════════════════════════════════════
# Tests: get_results
# ══════════════════════════════════════════════════════════════

class TestGetResults:

    def test_returns_dataframe(self, mock_job):
        df = get_results(mock_job)
        assert isinstance(df, pd.DataFrame)

    def test_index_structure(self, mock_job):
        """DataFrame should be indexed by (u, v, key)."""
        df = get_results(mock_job)
        assert df.index.names == ["u", "v", "key"]

    def test_capacity_column_present(self, mock_job):
        df = get_results(mock_job)
        assert "capacity_expansion_mw" in df.columns

    def test_baseline_params_present(self, mock_job):
        """All baseline parameters should appear as columns."""
        df = get_results(mock_job)
        expected_cols = [
            "line_s_expansion_mva",
            "pipe_diameter_expanded_m",
            "pipe_diameter_expansion_m",
            "ic_p_mw",
            "ic_mdot_kg_per_s",
            "pipe_mass_flow_kg_per_s",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_row_count_matches_edges(self, mock_job):
        """One row per edge."""
        df = get_results(mock_job)
        n_edges = mock_job.graph.number_of_edges()
        assert len(df) == n_edges

    def test_liquid_pipe_capacity_positive(self, mock_job):
        """Liquid pipe should have capacity > 0."""
        df = get_results(mock_job)
        liquid_edges = [
            idx for idx in df.index
            if mock_job.graph[idx[0]][idx[1]][idx[2]].get("type") == "liquid_pipe"
        ]
        for idx in liquid_edges:
            assert df.loc[idx, "capacity_expansion_mw"] > 0

    def test_power_line_capacity_equals_mva(self, mock_job):
        """Power line capacity should equal line_s_expansion_mva."""
        df = get_results(mock_job)
        power_edges = [
            idx for idx in df.index
            if mock_job.graph[idx[0]][idx[1]][idx[2]].get("type") == "power_line"
        ]
        for idx in power_edges:
            assert df.loc[idx, "capacity_expansion_mw"] == pytest.approx(5.0)

    def test_gas_pipe_capacity_positive(self, mock_job_gas):
        """Gas pipe should have capacity > 0."""
        df = get_results(mock_job_gas)
        assert len(df) == 1
        assert df.iloc[0]["capacity_expansion_mw"] > 0

    def test_unknown_type_capacity_zero(self, mock_job, monkeypatch):
        """Unknown edge type should get capacity 0."""
        # Add an edge with unknown type
        mock_job.graph.add_edge("A", "B", key=99, **{
            "type": "unknown_thing",
            "fluid": None,
            "pipe_diameter_expanded_m": 0.0,
            "pipe_diameter_expansion_m": 0.0,
            "line_s_expansion_mva": 0.0,
            "ic_p_mw": 0.0,
            "ic_mdot_kg_per_s": 0.0,
            "pipe_mass_flow_kg_per_s": 0.0,
        })

        df = get_results(mock_job)
        unknown_row = df.loc[("A", "B", 99)]
        assert unknown_row["capacity_expansion_mw"] == 0.0

    def test_stores_result_in_job(self, mock_job):
        """Result should be stored in job.results."""
        get_results(mock_job)
        assert "main_results_df" in mock_job.results
        assert isinstance(mock_job.results["main_results_df"], pd.DataFrame)

    def test_overwrite_false_appends_columns(self, mock_job):
        """With overwrite=False, existing results should be updated, not replaced."""
        # First call
        df1 = get_results(mock_job)

        # Add a fake column to existing results
        mock_job.results["main_results_df"]["extra_col"] = 999

        # Second call with overwrite=False
        df2 = get_results(mock_job, overwrite=False)
        assert "extra_col" in df2.columns
        assert (df2["extra_col"] == 999).all()

    def test_overwrite_true_replaces(self, mock_job):
        """With overwrite=True, old results should be replaced entirely."""
        df1 = get_results(mock_job)
        mock_job.results["main_results_df"]["extra_col"] = 999

        df2 = get_results(mock_job, overwrite=True)
        assert "extra_col" not in df2.columns

    def test_no_graph_raises(self, mock_job):
        """Should raise ValueError if graph is None."""
        mock_job.graph = None
        with pytest.raises(ValueError, match="no graph or model"):
            get_results(mock_job)

    def test_no_model_raises(self, mock_job):
        """Should raise ValueError if model is None."""
        mock_job.model = None
        with pytest.raises(ValueError, match="no graph or model"):
            get_results(mock_job)

    def test_missing_model_var_logged(self, mock_job):
        """Variables not on model should be logged, not crash."""
        # Remove one attribute from model
        delattr(mock_job.model, "pipe_friction_mm")

        df = get_results(mock_job)  # should not raise
        mock_job.log.assert_called()
        # Check that at least one log call mentions the missing var
        log_messages = [str(call) for call in mock_job.log.call_args_list]
        assert any("pipe_friction_mm" in msg for msg in log_messages)

    def test_capacity_written_to_graph(self, mock_job):
        """capacity_expansion_mw should be written back to graph edges."""
        get_results(mock_job)

        for u, v, key, data in mock_job.graph.edges(keys=True, data=True):
            assert "capacity_expansion_mw" in data

    def test_graph_values_match_dataframe(self, mock_job):
        """Graph edge attrs and DataFrame values should be consistent."""
        df = get_results(mock_job)

        for u, v, key, data in mock_job.graph.edges(keys=True, data=True):
            df_val = df.loc[(u, v, key), "capacity_expansion_mw"]
            graph_val = data["capacity_expansion_mw"]
            assert df_val == pytest.approx(graph_val)


# ══════════════════════════════════════════════════════════════
# Edge case tests
# ══════════════════════════════════════════════════════════════

class TestGetResultsEdgeCases:

    def test_empty_graph(self, mock_config, monkeypatch):
        """Empty graph should return empty DataFrame."""
        monkeypatch.setattr(
            "hypercap.postprocessing.result_handling.assign_data_to_graph",
            lambda job, var_name: None,
        )

        job = MagicMock()
        job.graph = nx.MultiGraph()
        job.model = MagicMock()
        job.config = mock_config
        job.results = {}
        job.store_result = lambda name, value: job.results.update({name: value})
        job.log = MagicMock()

        # Model has all attrs
        for attr in [
            "line_s_expansion_mva", "pipe_diameter_expanded_m",
            "pipe_diameter_expansion_m", "ic_p_mw", "ic_mdot_kg_per_s",
            "pipe_mass_flow_kg_per_s", "pipe_friction_mm",
            "pipe_mu_Pa_s", "pipe_rho_kp_per_m3",
        ]:
            setattr(job.model, attr, MagicMock())

        df = get_results(job)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_liquid_pipe_non_water_gets_zero(self, mock_config, monkeypatch):
        """Liquid pipe with fluid != 'water' should get capacity 0."""
        monkeypatch.setattr(
            "hypercap.postprocessing.result_handling.assign_data_to_graph",
            lambda job, var_name: None,
        )

        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, **{
            "type": "liquid_pipe",
            "fluid": "glycol",  # not water!
            "pipe_diameter_expansion_m": 0.1,
            "line_s_expansion_mva": 0.0,
            "ic_p_mw": 0.0,
            "ic_mdot_kg_per_s": 0.0,
            "pipe_mass_flow_kg_per_s": 1.0,
        })

        job = MagicMock()
        job.graph = G
        job.model = MagicMock()
        job.config = mock_config
        job.results = {}
        job.store_result = lambda name, value: job.results.update({name: value})
        job.log = MagicMock()

        for attr in [
            "line_s_expansion_mva", "pipe_diameter_expanded_m",
            "pipe_diameter_expansion_m", "ic_p_mw", "ic_mdot_kg_per_s",
            "pipe_mass_flow_kg_per_s", "pipe_friction_mm",
            "pipe_mu_Pa_s", "pipe_rho_kp_per_m3",
        ]:
            setattr(job.model, attr, MagicMock())

        df = get_results(job)
        assert df.iloc[0]["capacity_expansion_mw"] == 0.0


# ══════════════════════════════════════════════════════════════
# Tests: get_cost_breakdown
# ══════════════════════════════════════════════════════════════

class TestGetCostBreakdown:

    def _make_model(self):
        return SimpleNamespace(
            total_pipe_investment_costs_eur=100000.0,
            total_power_line_investment_costs_eur=50000.0,
            total_ic_investment_costs_eur=25000.0,
            total_hp_investment_costs_eur=10000.0,
            total_investment_costs_eur=185000.0,
            total_investment_costs_meur=0.185,
        )

    def _make_job(self, model):
        job = MagicMock()
        job.model = model
        job.results = {}
        job.store_result = lambda name, value: job.results.update({name: value})
        return job

    def test_breakdown_keys_and_values(self):
        job = self._make_job(self._make_model())
        breakdown = get_cost_breakdown(job)
        assert breakdown["pipes_eur"] == pytest.approx(100000.0)
        assert breakdown["power_lines_eur"] == pytest.approx(50000.0)
        assert breakdown["interconnections_eur"] == pytest.approx(25000.0)
        assert breakdown["heat_pumps_eur"] == pytest.approx(10000.0)
        assert breakdown["total_eur"] == pytest.approx(185000.0)
        assert breakdown["total_meur"] == pytest.approx(0.185)

    def test_missing_savings_attribute_defaults_to_zero(self):
        job = self._make_job(self._make_model())
        breakdown = get_cost_breakdown(job)
        assert breakdown["pipe_reduction_savings_eur"] == 0.0

    def test_no_model_raises_value_error(self):
        job = MagicMock()
        job.model = None
        with pytest.raises(ValueError, match="has no model"):
            get_cost_breakdown(job)

    def test_stored_in_job_results(self):
        job = self._make_job(self._make_model())
        get_cost_breakdown(job)
        assert "cost_breakdown" in job.results


# ══════════════════════════════════════════════════════════════
# Tests: _max_velocity_from_dp2_gas
# ══════════════════════════════════════════════════════════════

class TestMaxVelocityGas:

    def test_invalid_inputs_return_zero(self):
        assert _max_velocity_from_dp2_gas(-0.001, 0.1, 1.0, 0.1, 0.95, 500.0, 300.0) == 0.0
        assert _max_velocity_from_dp2_gas(0.001, 0.0, 1.0, 0.1, 0.95, 500.0, 300.0) == 0.0
        assert _max_velocity_from_dp2_gas(0.001, 0.1, 0.0, 0.1, 0.95, 500.0, 300.0) == 0.0

    def test_nonpositive_denominator_returns_zero(self):
        assert _max_velocity_from_dp2_gas(0.001, 0.1, 1.0, 0.1, -0.95, 500.0, 300.0) == 0.0

    def test_matches_manual_computation(self):
        d_m, rho, k_mm, Z, R_gas, T_K = 0.1, 0.72, 0.1, 0.95, 518.3, 288.15
        max_dp2 = 0.005
        result = _max_velocity_from_dp2_gas(max_dp2, d_m, rho, k_mm, Z, R_gas, T_K)
        f = (1.0 / (-2.0 * math.log10(k_mm * 1e-3 / (3.7 * d_m)))) ** 2
        dp2_pa = max_dp2 * 1e10
        mdot = math.sqrt(dp2_pa * math.pi ** 2 * d_m ** 5 / (16.0 * f * Z * R_gas * T_K))
        expected = mdot / (rho * 0.25 * math.pi * d_m ** 2)
        assert result == pytest.approx(expected)
        assert result > 0.0


# ══════════════════════════════════════════════════════════════
# Tests: _ic_cost_eur
# ══════════════════════════════════════════════════════════════

class TestIcCostEdge:

    def test_plain_object_falls_back_to_zero(self):
        assert _ic_cost_eur(object(), ("net", 0, 1, 0)) == 0.0

    def test_namespace_without_sets_falls_back_to_zero(self):
        assert _ic_cost_eur(SimpleNamespace(name="opt"), ("net", 0, 1, 0)) == 0.0
