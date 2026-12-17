"""Unit tests for objective — cost expressions and objective (solver-free).

Builds the full model on the synthetic coupled graph (power + liquid +
one grid_connection IC) via create_model_from_graph, then verifies the
component cost formulas and the minimizing objective at hand-set
variable values. Both pipes in the fixture are existing pipes
(pipe_built fixed to 1 with no expansion), so their contribution is
tested via explicit set_value on is_pipe_expanded.
"""
from __future__ import annotations

import pyomo.environ as pyo
import pytest

from hypercap.config.config import GridConfig
from hypercap.optimization.model import create_model_from_graph

L1 = (0, 0, 0, 1, 0)
L2 = (0, 1, 0, 2, 0)
P1 = (1, 0, 1, 1, 0)
P2 = (1, 1, 1, 2, 0)
IC = (0, 2, 1, 2, 0)

# GridConfig cost defaults
LINE_FIXED = 10_000
LINE_VAR = 3_000
IC_FIXED = 500
IC_VAR = 20_000
PIPE_FIXED = 10_000
PIPE_VAR = 300_000
TRAFO_FIXED = 10_000
TRAFO_VAR = 3_000
SJ_FIXED = 10_000
SJ_VAR = 3_000


def _init_built_binaries(m, value=0.0):
    """Initialize the (uninitialized) build-decision binaries so the cost
    expressions evaluate solver-free. The line binaries may be set to 1
    afterwards per line as each test requires."""
    for name in ("line_built", "trafo_built", "slack_junction_built"):
        comp = getattr(m, name, None)
        if comp is not None and len(comp):
            for idx in comp:
                comp[idx].set_value(value)


@pytest.fixture
def full_model(synthetic_coupled_graph, model_job):
    job = model_job(synthetic_coupled_graph, n_load_cases=2)
    return create_model_from_graph(job), job


class TestObjectiveComponents:

    def test_cost_component_names(self, full_model):
        m, _ = full_model
        for name in (
            "pipe_variable_cost_eur", "pipe_fixed_cost_eur",
            "pipe_over_capacity_cost_eur",
            "pipe_total_cost_eur", "total_pipe_investment_costs_eur",
            "line_over_capacity_cost_eur",
            "power_line_total_cost_eur",
            "total_power_line_investment_costs_eur",
            "ic_total_cost_eur", "total_ic_investment_costs_eur",
            "hp_total_cost_eur", "total_hp_investment_costs_eur",
            "ely_total_cost_eur", "total_ely_investment_costs_eur",
            "chp_total_cost_eur", "total_chp_investment_costs_eur",
            "custom_ic_total_cost_eur",
            "total_custom_ic_investment_costs_eur",
            "total_investment_costs_eur", "total_investment_costs_meur",
            "objective",
        ):
            assert hasattr(m, name)

    def test_objective_minimizes_meur(self, full_model):
        m, _ = full_model
        assert m.objective.sense == pyo.minimize
        # objective expression == total_investment_costs_meur
        _init_built_binaries(m)
        m.ic_built[IC].set_value(1)
        m.ic_expansion_mw[IC].set_value(0.5)
        m.line_s_expansion_mva[L1].set_value(10.0)
        m.line_s_expansion_mva[L2].set_value(0.0)
        for p in (P1, P2):
            m.is_pipe_expanded[p].set_value(0)
        assert pyo.value(m.objective) == pytest.approx(
            pyo.value(m.total_investment_costs_meur))

    def test_power_line_cost(self, full_model):
        m, _ = full_model
        _init_built_binaries(m)
        m.line_built[L1].set_value(1)
        m.line_s_expansion_mva[L1].set_value(10.0)
        # length 1 km * (fixed * built + var * expansion)
        expected = 1.0 * (LINE_FIXED * 1 + LINE_VAR * 10.0)
        assert pyo.value(m.power_line_total_cost_eur[L1]) == pytest.approx(
            expected)  # 40_000

    def test_ic_cost(self, full_model):
        m, _ = full_model
        m.ic_built[IC].set_value(1)
        m.ic_expansion_mw[IC].set_value(0.5)
        expected = IC_FIXED * 1 + IC_VAR * 0.5
        assert pyo.value(m.ic_total_cost_eur[IC]) == pytest.approx(
            expected)  # 10_500

    def test_pipe_cost(self, full_model):
        """pipe cost = (fixed + var * diameter_expanded) * length * expanded."""
        m, _ = full_model
        m.is_pipe_expanded[P1].set_value(1)
        m.pipe_diameter_cont_m[P1].set_value(0.20)
        expected = (PIPE_FIXED + PIPE_VAR * 0.20) * 0.1
        assert pyo.value(m.pipe_total_cost_eur[P1]) == pytest.approx(
            expected)

    def test_total_at_explicit_point(self, full_model):
        m, _ = full_model
        _init_built_binaries(m)
        m.line_built[L1].set_value(1)
        m.line_s_expansion_mva[L1].set_value(10.0)
        m.line_s_expansion_mva[L2].set_value(0.0)
        m.ic_built[IC].set_value(1)
        m.ic_expansion_mw[IC].set_value(0.5)
        for p in (P1, P2):
            m.is_pipe_expanded[p].set_value(0)

        expected_eur = 40_000.0 + 10_500.0
        assert pyo.value(m.total_investment_costs_eur) == pytest.approx(
            expected_eur)
        assert pyo.value(m.total_investment_costs_meur) == pytest.approx(
            expected_eur / 1e6)  # 0.0505

    def test_empty_sets_are_safe(self, full_model):
        """total = line + ic + pipe contributions even with empty sets."""
        m, _ = full_model
        assert len(m.ic_heat_pumps) == 0
        assert len(m.ic_electrolyzers) == 0
        assert len(m.ic_custom) == 0
        # totals over empty sets evaluate to zero
        assert pyo.value(m.total_hp_investment_costs_eur) == pytest.approx(0.0)
        assert pyo.value(m.total_ely_investment_costs_eur) == pytest.approx(0.0)
        assert pyo.value(m.total_custom_ic_investment_costs_eur) == pytest.approx(0.0)

    def test_all_zero_costs(self, synthetic_coupled_graph, model_job):
        """Zeroed line/IC cost coefficients yield a zero total regardless
        of the variable values (coefficients are captured at build time,
        so the config must be zeroed before model creation)."""
        cfg = GridConfig()
        cfg.cost.power_line_fixed_eur_per_km = 0.0
        cfg.cost.power_line_variable_eur_per_mva_km = 0.0
        cfg.cost.ic_fixed_eur = 0.0
        cfg.cost.ic_variable_eur_per_mw = 0.0
        job = model_job(synthetic_coupled_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        _init_built_binaries(m)
        m.line_s_expansion_mva[L1].set_value(10.0)
        m.ic_built[IC].set_value(1)
        m.ic_expansion_mw[IC].set_value(0.5)
        for p in (P1, P2):
            m.is_pipe_expanded[p].set_value(0)

        assert pyo.value(m.power_line_total_cost_eur[L1]) == pytest.approx(0.0)
        assert pyo.value(m.ic_total_cost_eur[IC]) == pytest.approx(0.0)
        assert pyo.value(m.total_investment_costs_eur) == pytest.approx(0.0)
        assert pyo.value(m.objective) == pytest.approx(0.0)


class TestObjectiveSingleCarrierGraphs:

    def test_power_only_graph(self, synthetic_power_graph, model_job):
        """Objective on a graph with no pipes: pipe quicksum is 0."""
        job = model_job(synthetic_power_graph, n_load_cases=2)
        m = create_model_from_graph(job)
        L1_only = (0, 0, 0, 1, 0)
        _init_built_binaries(m)
        m.line_built[L1_only].set_value(1)
        m.line_s_expansion_mva[L1_only].set_value(5.0)
        assert pyo.value(m.total_pipe_investment_costs_eur) == pytest.approx(0.0)
        assert pyo.value(m.total_power_line_investment_costs_eur
                         ) == pytest.approx(
            1.0 * (LINE_FIXED * 1 + LINE_VAR * 5.0))

    def test_pipe_only_graph(self, synthetic_pipe_graph, model_job):
        """Objective on a graph with no power lines: line quicksum is 0,
        IC contribution sets are empty."""
        job = model_job(synthetic_pipe_graph, n_load_cases=2)
        m = create_model_from_graph(job)
        assert pyo.value(m.total_power_line_investment_costs_eur) == pytest.approx(0.0)
        assert pyo.value(m.total_ic_investment_costs_eur) == pytest.approx(0.0)


@pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
class TestObjectiveReductionSavings:
    """Diameter-reduction savings expressions (solver-free)."""

    PIPE_1 = (1, 0, 1, 1, 0)  # existing 0.08 m pipe, 0.1 km long

    @pytest.fixture
    def pipe_model(self, synthetic_pipe_graph, model_job):
        job = model_job(synthetic_pipe_graph, n_load_cases=2)
        m = create_model_from_graph(job)
        for p in m.pipes:
            m.is_pipe_expanded[p].set_value(0)
            m.pipe_diameter_cont_m[p].set_value(0.05)
        return m

    def test_reduction_components_absent_by_default(self, pipe_model):
        """Disabled reduction: no vars, no constraints, constant zero total."""
        m = pipe_model
        for name in (
            "is_pipe_reduced", "pipe_diameter_reduction_m",
            "pipe_reduction_savings_eur",
            "reduction_requires_built", "reduction_activation",
            "reduction_upper_bound", "reduction_switch_off",
            "minimum_diameter_reduction",
        ):
            assert not hasattr(m, name)
        assert hasattr(m, "total_pipe_reduction_savings_eur")
        assert pyo.value(m.total_pipe_reduction_savings_eur) == \
            pytest.approx(0.0)
        assert pyo.value(m.total_investment_costs_eur) == pytest.approx(
            pyo.value(m.total_pipe_investment_costs_eur))

    def test_reduction_components_exist_when_enabled(
            self, synthetic_pipe_graph, model_job):
        cfg = GridConfig()
        cfg.hydraulic.allow_diameter_reduction = True
        job = model_job(synthetic_pipe_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)
        assert len(m.pipes) == 2
        for name in (
            "is_pipe_reduced", "pipe_diameter_reduction_m",
            "pipe_reduction_savings_eur",
            "total_pipe_reduction_savings_eur",
            "reduction_requires_built", "reduction_activation",
            "reduction_upper_bound", "reduction_switch_off",
            "minimum_diameter_reduction",
        ):
            assert hasattr(m, name)
        for p in m.pipes:
            assert m.is_pipe_reduced[p].is_binary()
            assert m.pipe_diameter_reduction_m[p].lb == 0
        # one entry of each reduction constraint per pipe
        for con in ("reduction_requires_built", "reduction_activation",
                    "reduction_upper_bound", "reduction_switch_off",
                    "minimum_diameter_reduction"):
            assert len(getattr(m, con)) == len(m.pipes)

    def test_savings_zero_by_default(self, synthetic_pipe_graph, model_job):
        """Enabled reduction with default 0 savings changes nothing."""
        cfg = GridConfig()
        cfg.hydraulic.allow_diameter_reduction = True
        job = model_job(synthetic_pipe_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)
        for p in m.pipes:
            m.is_pipe_expanded[p].set_value(0)
            m.pipe_diameter_cont_m[p].set_value(0.05)
        m.pipe_diameter_reduction_m[self.PIPE_1].set_value(0.03)
        assert pyo.value(m.total_pipe_reduction_savings_eur) == \
            pytest.approx(0.0)
        assert pyo.value(m.total_investment_costs_eur) == pytest.approx(
            pyo.value(m.total_pipe_investment_costs_eur))

    def test_savings_proportional_to_reduction(self, synthetic_pipe_graph,
                                               model_job):
        cfg = GridConfig()
        cfg.hydraulic.allow_diameter_reduction = True
        cfg.cost.pipe_reduction_savings_eur_per_m_km = 100_000.0
        job = model_job(synthetic_pipe_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)
        for p in m.pipes:
            m.is_pipe_expanded[p].set_value(0)
            m.pipe_diameter_cont_m[p].set_value(0.05)
        m.pipe_diameter_reduction_m[self.PIPE_1].set_value(0.03)

        expected = 100_000.0 * 0.03 * pyo.value(m.pipe_length_km[self.PIPE_1])
        assert pyo.value(m.pipe_reduction_savings_eur[self.PIPE_1]) == \
            pytest.approx(expected)
        assert pyo.value(m.total_pipe_reduction_savings_eur) == \
            pytest.approx(expected)

    def test_savings_subtracted_from_total(self, synthetic_pipe_graph,
                                           model_job):
        """total_investment_costs_eur = totals minus reduction savings."""
        cfg = GridConfig()
        cfg.hydraulic.allow_diameter_reduction = True
        cfg.cost.pipe_reduction_savings_eur_per_m_km = 100_000.0
        job = model_job(synthetic_pipe_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)
        for p in m.pipes:
            m.is_pipe_expanded[p].set_value(0)
            m.pipe_diameter_cont_m[p].set_value(0.05)
        m.pipe_diameter_reduction_m[self.PIPE_1].set_value(0.03)

        expected_eur = (
            pyo.value(m.total_pipe_investment_costs_eur)
            - pyo.value(m.total_pipe_reduction_savings_eur)
        )
        assert pyo.value(m.total_investment_costs_eur) == \
            pytest.approx(expected_eur)
        assert pyo.value(m.total_investment_costs_meur) == \
            pytest.approx(expected_eur / 1e6)

    def test_power_only_graph_is_safe(self, synthetic_power_graph,
                                      model_job):
        """A graph without pipes gets a scalar 0 savings total."""
        cfg = GridConfig()
        cfg.hydraulic.allow_diameter_reduction = True
        job = model_job(synthetic_power_graph, n_load_cases=2,
                        config=cfg)
        m = create_model_from_graph(job)
        assert pyo.value(m.total_pipe_reduction_savings_eur) == \
            pytest.approx(0.0)


class TestObjectiveOverCapacitySurcharge:

    def test_pipe_surcharge(self, synthetic_pipe_graph, model_job):
        """Only the diameter share above net.pipe.max_diameter_m is
        surcharged with (factor - 1) * pipe_var * excess * length."""
        G = synthetic_pipe_graph
        G.edges[(1, 0), (1, 1), 0]["max_diameter_m"] = 0.30

        cfg = GridConfig()
        cfg.cost.capacity_exceeded_cost_factor = 2.0
        job = model_job(G, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        m.is_pipe_expanded[P1].set_value(1)
        m.pipe_diameter_cont_m[P1].set_value(0.5)  # built vs. limit 0.30
        m.pipe_over_capacity_m[P1].set_value(0.20)

        base = (PIPE_FIXED + PIPE_VAR * 0.5) * 0.1
        surcharge = (2.0 - 1.0) * PIPE_VAR * 0.20 * 0.1

        assert pyo.value(m.pipe_over_capacity_cost_eur[P1]) == pytest.approx(
            surcharge)
        assert pyo.value(m.pipe_over_capacity_cost_eur[P2]) == pytest.approx(
            0.0)  # P2 has no limit
        assert pyo.value(m.pipe_total_cost_eur[P1]) == pytest.approx(
            base + surcharge)

    def test_pipe_default_factor_disables_surcharge(
            self, synthetic_pipe_graph, model_job):
        """With capacity_exceeded_cost_factor = 1.0 the surcharge is 0."""
        G = synthetic_pipe_graph
        G.edges[(1, 0), (1, 1), 0]["max_diameter_m"] = 0.30

        job = model_job(G, n_load_cases=2)  # default factor 1.0
        m = create_model_from_graph(job)

        m.pipe_over_capacity_m[P1].set_value(0.20)
        assert pyo.value(m.pipe_over_capacity_cost_eur[P1]) == pytest.approx(
            0.0)

    def test_line_surcharge(self, synthetic_coupled_graph, model_job):
        """Only the MVA share above net.line.max_capacity_mva is surcharged
        with (factor - 1) * (line_fixed/100 + line_var) * excess * length."""
        G = synthetic_coupled_graph
        G.edges[(0, 0), (0, 1), 0]["max_capacity_mva"] = 15.0

        cfg = GridConfig()
        cfg.cost.capacity_exceeded_cost_factor = 2.0
        job = model_job(G, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        s_max = pyo.value(m.line_s_max_mva[L1])  # 0.35 * sqrt(3) * 20
        _init_built_binaries(m)
        m.line_built[L1].set_value(1)
        m.line_s_expansion_mva[L1].set_value(10.0)
        excess = 10.0 - max(0.0, 15.0 - s_max)  # built above the limit
        m.line_over_capacity_mva[L1].set_value(excess)

        base = 1.0 * (LINE_FIXED * 1 + LINE_VAR * 10.0)
        surcharge = (2.0 - 1.0) * (LINE_FIXED / 100.0 + LINE_VAR) * excess

        assert pyo.value(m.line_over_capacity_cost_eur[L1]) == pytest.approx(
            surcharge)
        assert pyo.value(m.power_line_total_cost_eur[L1]) == pytest.approx(
            base + surcharge)
        assert pyo.value(m.line_over_capacity_cost_eur[L2]) == pytest.approx(
            0.0)  # L2 has no limit


class TestExpansionAssetCosts:
    """Cost semantics of the slack-side expansion assets.

    Slack transformer (power) and slack junction (heating/gas) are each
    priced with a fixed build term plus a variable term per unit of
    expanded capacity — mirroring the line/IC cost structure.
    """

    SLACK_BUS = (0, 0)
    SLACK_JCT = (1, 0)

    def test_trafo_cost(self, synthetic_coupled_graph, model_job):
        """trafo cost = trafo_fixed * built + trafo_var * expansion."""
        G = synthetic_coupled_graph
        G.nodes[self.SLACK_BUS]["trafo_capacity"] = 2.0
        job = model_job(G, n_load_cases=2)
        m = create_model_from_graph(job)

        assert set(m.trafo_buses) == {self.SLACK_BUS}

        _init_built_binaries(m)
        m.trafo_built[self.SLACK_BUS].set_value(1)
        m.trafo_s_expansion_mva[self.SLACK_BUS].set_value(5.0)

        expected = TRAFO_FIXED * 1 + TRAFO_VAR * 5.0
        assert pyo.value(m.slack_bus_total_cost_eur[self.SLACK_BUS]) == \
            pytest.approx(expected)
        assert pyo.value(m.total_slack_bus_investment_costs_eur) == \
            pytest.approx(expected)

    def test_trafo_cost_zero_when_not_built(self, synthetic_coupled_graph,
                                            model_job):
        G = synthetic_coupled_graph
        G.nodes[self.SLACK_BUS]["trafo_capacity"] = 2.0
        job = model_job(G, n_load_cases=2)
        m = create_model_from_graph(job)

        _init_built_binaries(m)
        assert pyo.value(m.slack_bus_total_cost_eur[self.SLACK_BUS]) == \
            pytest.approx(0.0)
        assert pyo.value(m.total_slack_bus_investment_costs_eur) == \
            pytest.approx(0.0)

    def test_slack_junction_cost(self, synthetic_coupled_graph, model_job):
        """slack-junction cost = fixed * built + var * expansion."""
        G = synthetic_coupled_graph
        G.nodes[self.SLACK_JCT]["slack_capacity_mw"] = 5.0
        G.nodes[self.SLACK_JCT]["slack_mw_per_kg_per_s"] = 2.0
        job = model_job(G, n_load_cases=2)
        m = create_model_from_graph(job)

        assert set(m.slack_junctions) == {self.SLACK_JCT}

        _init_built_binaries(m)
        m.slack_junction_built[self.SLACK_JCT].set_value(1)
        m.slack_junction_expansion_mw[self.SLACK_JCT].set_value(2.0)

        expected = SJ_FIXED * 1 + SJ_VAR * 2.0
        assert pyo.value(m.slack_junction_total_cost_eur[self.SLACK_JCT]) == \
            pytest.approx(expected)
        assert pyo.value(m.total_slack_junction_investment_costs_eur) == \
            pytest.approx(expected)

    def test_slack_junction_cost_zero_when_not_built(
            self, synthetic_coupled_graph, model_job):
        job = model_job(synthetic_coupled_graph, n_load_cases=2)
        m = create_model_from_graph(job)

        _init_built_binaries(m)
        assert pyo.value(m.slack_junction_total_cost_eur[self.SLACK_JCT]) == \
            pytest.approx(0.0)
        assert pyo.value(m.total_slack_junction_investment_costs_eur) == \
            pytest.approx(0.0)

    def test_power_only_graph_has_slack_junction_placeholder(
            self, synthetic_power_graph, model_job):
        """Without pipes there is no slack_junctions set; the total cost is
        a constant zero placeholder."""
        job = model_job(synthetic_power_graph, n_load_cases=2)
        m = create_model_from_graph(job)

        assert not hasattr(m, "slack_junctions")
        assert pyo.value(m.total_slack_junction_investment_costs_eur) == \
            pytest.approx(0.0)

    def test_pipe_only_graph_has_trafo_placeholder(
            self, synthetic_pipe_graph, model_job):
        """Without power lines there is no trafo_buses set; the total cost
        is a constant zero placeholder."""
        job = model_job(synthetic_pipe_graph, n_load_cases=2)
        m = create_model_from_graph(job)

        assert not hasattr(m, "trafo_buses")
        assert pyo.value(m.total_slack_bus_investment_costs_eur) == \
            pytest.approx(0.0)

    def test_expansion_costs_feed_into_total(self, synthetic_coupled_graph,
                                             model_job):
        """Both slack-side assets contribute to the grand total."""
        G = synthetic_coupled_graph
        G.nodes[self.SLACK_BUS]["trafo_capacity"] = 2.0
        G.nodes[self.SLACK_JCT]["slack_capacity_mw"] = 5.0
        G.nodes[self.SLACK_JCT]["slack_mw_per_kg_per_s"] = 2.0
        job = model_job(G, n_load_cases=2)
        m = create_model_from_graph(job)

        _init_built_binaries(m)
        m.trafo_built[self.SLACK_BUS].set_value(1)
        m.trafo_s_expansion_mva[self.SLACK_BUS].set_value(5.0)
        m.slack_junction_built[self.SLACK_JCT].set_value(1)
        m.slack_junction_expansion_mw[self.SLACK_JCT].set_value(2.0)
        for p in (P1, P2):
            m.is_pipe_expanded[p].set_value(0)
        m.ic_built[IC].set_value(0)
        m.ic_expansion_mw[IC].set_value(0.0)

        expected = (TRAFO_FIXED + TRAFO_VAR * 5.0) + (SJ_FIXED + SJ_VAR * 2.0)
        assert pyo.value(m.total_investment_costs_eur) >= expected - 1e-6
