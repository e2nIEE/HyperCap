"""Unit tests for pandapower2model — power grid model building (solver-free).

Covers:
- add_power_grid_elements_to_model: sets, params, vars, fixed slack values,
  octagonal S-approximation constraints, impedance expressions
- add_power_grid_constraints_to_model: injection / KCL / flow / capacity
  constraint structure, interconnection injection term
- early-exit branch on graphs without power_line edges
"""
from __future__ import annotations

import math

import pyomo.environ as pyo
import pytest

from hypercap.optimization.pandapower2model import (
    SN_MVA,
    add_power_grid_elements_to_model,
    add_power_grid_constraints_to_model,
)

# Flattened line keys as they appear in the model (dimen: net, bus, net, bus, key)
L1 = (0, 0, 0, 1, 0)
L2 = (0, 1, 0, 2, 0)


def _fresh_model(n_load_cases=2):
    m = pyo.ConcreteModel()
    m.loadcases = pyo.Set(initialize=range(n_load_cases))
    return m


def _power_job(graph, n_load_cases=2):
    """Wrap a bare graph into a Job for the (job, model) model-building API."""
    from hypercap.job import Job
    from hypercap.config.config import GridConfig

    job = Job()
    job.graph = graph
    job.config = GridConfig()
    job.n_load_cases = n_load_cases
    return job


def _built_power_model(synthetic_power_graph, n_load_cases=2):
    """Elements + constraints added, ready for structural assertions."""
    m = _fresh_model(n_load_cases)
    job = _power_job(synthetic_power_graph, n_load_cases)
    add_power_grid_elements_to_model(job, m)
    add_power_grid_constraints_to_model(job, m)
    return m


def _is_feasible(con, tol=1e-8):
    """Check a populated constraint against its bounds."""
    body = pyo.value(con.body, exception=False)
    if body is None:
        raise AssertionError("constraint has unset variable values")
    if con.lb is not None and body < con.lb - tol:
        return False
    if con.ub is not None and body > con.ub + tol:
        return False
    return True


class TestPowerGridElements:

    def test_sets_created(self, synthetic_power_graph):
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        assert len(m.buses) == 3
        assert len(m.slack_buses) == 1
        assert len(m.pq_buses) == 2
        assert len(m.lines) == 2

    def test_base_params(self, synthetic_power_graph):
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        assert pyo.value(m.s_base_mva) == pytest.approx(SN_MVA)
        assert pyo.value(m.f_hz) == pytest.approx(50.0)
        assert pyo.value(m.v_base_kv[(0, 0)]) == pytest.approx(20.0)
        assert pyo.value(m.i_base_ka[(0, 0)]) == pytest.approx(1.0 / (20.0 * math.sqrt(3)))
        assert pyo.value(m.z_base_ohm[(0, 0)]) == pytest.approx(20.0 ** 2)
        assert pyo.value(m.y_base_s[(0, 0)]) == pytest.approx(1.0 / 20.0 ** 2)

    def test_line_params_flattened_keys(self, synthetic_power_graph):
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        assert pyo.value(m.line_length_km[L1]) == pytest.approx(1.0)
        assert pyo.value(m.line_length_km[L2]) == pytest.approx(0.5)
        assert m.line_from_bus[L1] == (0, 0)  # Param with within=pyo.Any
        assert m.line_to_bus[L1] == (0, 1)
        assert pyo.value(m.line_s_max_mva[L1]) == pytest.approx(0.35 * math.sqrt(3) * 20.0)

    def test_bus_vars_fixed_at_slack(self, synthetic_power_graph):
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        assert len(m.bus_p_mw) == 2 * 3
        assert len(m.bus_q_mvar) == 2 * 3
        assert len(m.bus_vm_pu) == 2 * 3
        assert len(m.bus_va_rad) == 2 * 3

        for lc in range(2):
            assert m.bus_vm_pu[lc, (0, 0)].fixed
            assert pyo.value(m.bus_vm_pu[lc, (0, 0)]) == pytest.approx(1.0)
            assert m.bus_va_rad[lc, (0, 0)].fixed
            assert pyo.value(m.bus_va_rad[lc, (0, 0)]) == pytest.approx(0.0)
            assert not m.bus_vm_pu[lc, (0, 1)].fixed

    def test_line_flow_vars_and_expansion(self, synthetic_power_graph):
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        assert len(m.line_p_mw) == 2 * 2
        assert len(m.line_q_mvar) == 2 * 2
        assert len(m.line_s_mva) == 2 * 2
        assert len(m.line_s_expansion_mva) == 2
        assert m.line_s_expansion_mva[L1].lb == 0
        assert pyo.value(m.line_s_expansion_mva[L1]) == pytest.approx(0.0)

    @pytest.mark.parametrize("i", range(1, 9))
    def test_s_approx_constraints_created(self, synthetic_power_graph, i):
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        con = getattr(m, f"s_approx_{i}_constraint")
        assert len(con) == 2 * 2  # loadcases x lines

    def test_s_approx_semantics_axis_1(self, synthetic_power_graph):
        """s_approx_1: P <= S (with the octagonal relaxation)."""
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        m.line_p_mw[0, L1].set_value(3.0)
        m.line_q_mvar[0, L1].set_value(0.0)
        m.line_s_mva[0, L1].set_value(4.0)
        assert _is_feasible(m.s_approx_1_constraint[0, L1])

        m.line_s_mva[0, L1].set_value(2.0)
        assert not _is_feasible(m.s_approx_1_constraint[0, L1])

    def test_s_approx_semantics_diagonal(self, synthetic_power_graph):
        """s_approx_2: (P+Q)/sqrt(2) <= S."""
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        m.line_p_mw[0, L1].set_value(1.0)
        m.line_q_mvar[0, L1].set_value(1.0)
        m.line_s_mva[0, L1].set_value(0.7071 * 2.0)
        assert _is_feasible(m.s_approx_2_constraint[0, L1])

    def test_line_admittance_expressions(self, synthetic_power_graph):
        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)

        # Expressions are affine in the expansion var; at expansion=0 they
        # must evaluate to a finite number and match the fitted rule.
        g_expect = (0.335304117758811 * pyo.value(m.line_s_max_mva[L1])
                    - 0.224830090720229) / (1.0 * pyo.value(m.y_base_s[(0, 0)]))
        b_expect = (-0.495641747258863 * pyo.value(m.line_s_max_mva[L1])
                    + 3.24786144310485) / (1.0 * pyo.value(m.y_base_s[(0, 0)]))
        assert pyo.value(m.line_g_pu[L1]) == pytest.approx(g_expect)
        assert pyo.value(m.line_b_pu[L1]) == pytest.approx(b_expect)

    def test_loadcase_set_respected(self, synthetic_power_graph):
        m = _fresh_model(n_load_cases=2)
        add_power_grid_elements_to_model(_power_job(synthetic_power_graph), m)
        assert len(m.loadcases) == 2
        assert len(m.bus_p_mw) == 2 * 3

    @pytest.mark.parametrize("elements_or_constraints", ["elements", "constraints"])
    def test_graph_without_power_lines_early_exit(
            self, synthetic_power_graph, elements_or_constraints):
        """Graph with power nodes but no type='power_line' edges → early exit.

        Elements: empty lines set and NO buses attribute at all.
        Constraints: also early-exits without touching missing attributes.
        """
        import networkx as nx

        G = nx.MultiDiGraph()
        for node, attrs in synthetic_power_graph.nodes(data=True):
            G.add_node(node, **attrs)
            break  # keep only the slack node — no edges at all

        m = _fresh_model()
        add_power_grid_elements_to_model(_power_job(G), m)
        assert len(m.lines) == 0
        assert not hasattr(m, "buses")

        if elements_or_constraints == "constraints":
            add_power_grid_constraints_to_model(_power_job(G), m)  # must not raise
            assert len(m.lines) == 0


class TestPowerGridConstraints:

    def test_constraint_counts(self, synthetic_power_graph):
        m = _built_power_model(synthetic_power_graph)

        # injection constraints only on pq buses
        assert len(m.bus_active_power_injection_constraint) == 2 * 2
        assert len(m.bus_reactive_power_injection_constraint) == 2 * 2
        # KCL balance on all buses
        assert len(m.bus_active_power_line_balance_constraint) == 2 * 3
        assert len(m.bus_reactive_power_line_balance_constraint) == 2 * 3
        # linearised line flow
        assert len(m.line_active_power_flow_constraint) == 2 * 2
        assert len(m.line_reactive_power_flow_constraint) == 2 * 2
        # capacity
        assert len(m.line_max_capacity_constraint) == 2 * 2

    def test_constraint_counts_single_loadcase(self, synthetic_power_graph):
        m = _built_power_model(synthetic_power_graph, n_load_cases=1)
        assert len(m.bus_active_power_injection_constraint) == 2
        assert len(m.bus_active_power_line_balance_constraint) == 3
        assert len(m.line_max_capacity_constraint) == 2

    def test_injection_constraint_semantics(self, synthetic_power_graph):
        """bus_p == p_mw demand; bus_q == q_mvar demand (no ICs in fixture).

        Without IC terms the rule reduces to a constant, which pyomo
        represents as bounds on bus_p itself — check via feasibility."""
        m = _built_power_model(synthetic_power_graph)

        c_p = m.bus_active_power_injection_constraint[0, (0, 1)]
        c_q = m.bus_reactive_power_injection_constraint[0, (0, 1)]

        m.bus_p_mw[0, (0, 1)].set_value(0.04)
        assert not _is_feasible(c_p)
        m.bus_p_mw[0, (0, 1)].set_value(0.05)
        assert _is_feasible(c_p)

        m.bus_q_mvar[0, (0, 1)].set_value(0.009)
        assert not _is_feasible(c_q)
        m.bus_q_mvar[0, (0, 1)].set_value(0.01)
        assert _is_feasible(c_q)

    def test_kcl_balance_semantics(self, synthetic_power_graph):
        """At bus (0,0) (slack, no lines in): bus_p == outflow on L1."""
        m = _built_power_model(synthetic_power_graph)

        m.bus_p_mw[0, (0, 0)].set_value(2.0)
        m.line_p_mw[0, L1].set_value(2.0)
        c = m.bus_active_power_line_balance_constraint[0, (0, 0)]
        assert pyo.value(c.body) == pytest.approx(0.0, abs=1e-12)

    def test_capacity_constraint_semantics(self, synthetic_power_graph):
        m = _built_power_model(synthetic_power_graph)

        s_max = pyo.value(m.line_s_max_mva[L1])
        m.line_s_mva[0, L1].set_value(s_max + 1.0)
        m.line_s_expansion_mva[L1].set_value(0.0)
        assert not _is_feasible(m.line_max_capacity_constraint[0, L1])

        m.line_s_expansion_mva[L1].set_value(2.0)
        assert _is_feasible(m.line_max_capacity_constraint[0, L1])

    def test_flow_constraint_semantics(self, synthetic_power_graph):
        """Linearised flow: P == S_base * (g*dV - b*dtheta)."""
        m = _built_power_model(synthetic_power_graph)

        m.bus_vm_pu[0, (0, 0)].set_value(1.0)
        m.bus_vm_pu[0, (0, 1)].set_value(1.05)
        m.bus_va_rad[0, (0, 0)].set_value(0.0)
        m.bus_va_rad[0, (0, 1)].set_value(0.02)
        g = pyo.value(m.line_g_pu[L1])
        b = pyo.value(m.line_b_pu[L1])
        expected_p = SN_MVA * (g * (1.0 - 1.05) - b * (0.0 - 0.02))
        m.line_p_mw[0, L1].set_value(expected_p)
        c = m.line_active_power_flow_constraint[0, L1]
        assert pyo.value(c.body) == pytest.approx(0.0, abs=1e-10)

        expected_q = SN_MVA * (-g * (0.0 - 0.02) - b * (1.0 - 1.05))
        m.line_q_mvar[0, L1].set_value(expected_q)
        c_q = m.line_reactive_power_flow_constraint[0, L1]
        assert pyo.value(c_q.body) == pytest.approx(0.0, abs=1e-10)


# ══════════════════════════════════════════════════════════════
# Slack-transformer expansion
# ══════════════════════════════════════════════════════════════

SLACK_BUS = (0, 0)


def _trafo_graph(synthetic_power_graph, capacity=2.0):
    """Power graph whose slack bus carries a transformer rated `capacity` MVA.

    Mirrors graph.py: the slack-bus attribute ``trafo_capacity`` marks the
    low-voltage bus fed through a trafo, with its ``sn_mva`` as rating.
    """
    G = synthetic_power_graph.copy()
    G.nodes[SLACK_BUS]["trafo_capacity"] = capacity
    return G


def _built_trafo_model(graph, n_load_cases=2, config=None):
    """Elements + constraints added, with an optional overridden config."""
    m = _fresh_model(n_load_cases)
    job = _power_job(graph, n_load_cases)
    if config is not None:
        job.config = config
    add_power_grid_elements_to_model(job, m)
    add_power_grid_constraints_to_model(job, m)
    return m


class TestTrafoExpansion:

    def test_trafo_bus_created_from_capacity_metadata(
            self, synthetic_power_graph):
        m = _built_trafo_model(_trafo_graph(synthetic_power_graph, capacity=2.5))

        assert set(m.trafo_buses) == {SLACK_BUS}
        assert pyo.value(m.trafo_s_max_mva[SLACK_BUS]) == pytest.approx(2.5)

    def test_no_trafo_capacity_means_no_trafo_bus(self, synthetic_power_graph):
        """Absent/None trafo_capacity metadata excludes the slack bus from
        trafo_buses entirely (no existing transformer to expand)."""
        m = _built_power_model(synthetic_power_graph)

        assert len(m.slack_buses) == 1
        assert len(m.trafo_buses) == 0

        G = synthetic_power_graph.copy()
        G.nodes[SLACK_BUS]["trafo_capacity"] = None
        m = _built_trafo_model(G)
        assert len(m.trafo_buses) == 0

    def test_trafo_expansion_vars(self, synthetic_power_graph):
        m = _built_trafo_model(_trafo_graph(synthetic_power_graph))

        v = m.trafo_s_expansion_mva[SLACK_BUS]
        assert v.lb == 0
        assert v.ub == pytest.approx(100.0)
        assert pyo.value(v) == pytest.approx(0.0)

        b = m.trafo_built[SLACK_BUS]
        assert b.is_binary()
        assert pyo.value(b) == 0

    def test_building_constraint_semantics(self, synthetic_power_graph):
        """expansion <= 100 * built: zero when not built, 100 MVA when built."""
        m = _built_trafo_model(_trafo_graph(synthetic_power_graph))
        con = m.trafo_building_constraint[SLACK_BUS]

        m.trafo_s_expansion_mva[SLACK_BUS].set_value(5.0)
        m.trafo_built[SLACK_BUS].set_value(0)
        assert not _is_feasible(con)

        m.trafo_built[SLACK_BUS].set_value(1)
        assert _is_feasible(con)

    def test_capacity_constraint_with_and_without_expansion(
            self, synthetic_power_graph):
        m = _built_trafo_model(_trafo_graph(synthetic_power_graph, capacity=2.0))
        con = m.slack_bus_max_capacity_constraint[0, SLACK_BUS]

        m.trafo_s_mva[0, SLACK_BUS].set_value(3.0)
        m.trafo_s_expansion_mva[SLACK_BUS].set_value(0.0)
        m.trafo_built[SLACK_BUS].set_value(0)
        assert not _is_feasible(con)  # 3.0 > 2.0 installed

        m.trafo_s_expansion_mva[SLACK_BUS].set_value(1.5)
        m.trafo_built[SLACK_BUS].set_value(1)
        assert _is_feasible(con)  # 3.0 <= 2.0 + 1.5

    def test_capacity_constraint_scales_with_loading_percent(
            self, synthetic_power_graph):
        """trafo_loading_max_percent scales installed + expansion capacity."""
        from hypercap.config.config import GridConfig

        cfg = GridConfig()
        cfg.electrical.trafo_loading_max_percent = 50.0
        m = _built_trafo_model(
            _trafo_graph(synthetic_power_graph, capacity=2.0), config=cfg)
        con = m.slack_bus_max_capacity_constraint[0, SLACK_BUS]

        m.trafo_s_mva[0, SLACK_BUS].set_value(1.5)
        m.trafo_s_expansion_mva[SLACK_BUS].set_value(0.0)
        m.trafo_built[SLACK_BUS].set_value(0)
        assert not _is_feasible(con)  # 1.5 > 2.0 * 0.5 usable

        m.trafo_s_expansion_mva[SLACK_BUS].set_value(2.0)
        m.trafo_built[SLACK_BUS].set_value(1)
        assert _is_feasible(con)  # 1.5 <= (2.0 + 2.0) * 0.5
