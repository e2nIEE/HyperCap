"""Unit tests for pandapipes2model — pipe grid model building (solver-free).

Covers:
- pure-math helpers (friction, resistance coefficients, breakpoints, caps)
- add_pipe_grid_elements_to_model: junctions, pipes, params, flow variables
- add_pipe_grid_constraints_to_model: perspective machinery, flow bounds
- over-capacity elements & constraint for pipes with max_diameter_m
- early-exit branch on graphs without pipe edges
- gas-carrier variant and allow_diameter_reduction toggle
"""
from __future__ import annotations

import math

import pyomo.environ as pyo
import pytest

from hypercap.config.config import GridConfig
from hypercap.optimization.pandapipes2model import (
    _breakpoint_flow_cap,
    _breakpoint_headloss_cap,
    _bridge_cut_cap_from_stats,
    _compute_pipe_breakpoints,
    _friction_colebrook,
    _safe_h_disag_upper_bound,
    _unique_sorted_floats,
    add_pipe_grid_elements_to_model,
    add_pipe_grid_constraints_to_model,
    r_coeff_gas,
    r_coeff_liquid,
)

# Flattened pipe keys (net, jct, net, jct, key)
P1 = (1, 0, 1, 1, 0)
P2 = (1, 1, 1, 2, 0)


def _fresh_model(n_load_cases=2):
    m = pyo.ConcreteModel()
    m.loadcases = pyo.Set(initialize=range(n_load_cases))
    return m


def _built_pipe_model(graph, model_job, n_load_cases=2, config=None):
    job = model_job(graph, n_load_cases=n_load_cases, config=config)
    m = _fresh_model(n_load_cases)
    add_pipe_grid_elements_to_model(job, m)
    add_pipe_grid_constraints_to_model(job, m)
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


# ══════════════════════════════════════════════════════════════
# Pure-math helpers
# ══════════════════════════════════════════════════════════════


class TestFrictionAndResistance:

    def test_colebrook_matches_formula(self):
        D, rough = 0.1, 0.1
        expected = (1.0 / (-2.0 * math.log10(1e-4 / (3.7 * D)))) ** 2
        assert _friction_colebrook(D, rough) == pytest.approx(expected)

    def test_colebrook_degenerate_inputs(self):
        assert _friction_colebrook(0.0, 0.1) == 0.025
        assert _friction_colebrook(0.1, 0.0) == 0.025
        assert _friction_colebrook(-1.0, 0.1) == 0.025

    def test_colebrook_monotone_in_diameter(self):
        # Larger diameter → smaller relative roughness → smaller f.
        f_small = _friction_colebrook(0.05, 0.1)
        f_large = _friction_colebrook(0.5, 0.1)
        assert f_small > f_large > 0

    def test_r_coeff_liquid_formula(self):
        L, D, rough, g = 100.0, 0.1, 0.1, 9.81
        f = _friction_colebrook(D, rough)
        expected = 8.0 * f * L / (math.pi ** 2 * g * D ** 5)
        assert r_coeff_liquid(L, D, rough, g) == pytest.approx(expected)

    def test_r_coeff_liquid_degenerate_diameter_positive(self):
        assert r_coeff_liquid(100.0, 0.0, 0.1, 9.81) > 0.0

    def test_r_coeff_gas_formula(self):
        L, D, rough = 100.0, 0.1, 0.1
        Z, R_gas, T, pa2_to_bar2 = 0.95, 518.0, 293.15, 1e-10
        f = _friction_colebrook(D, rough)
        expected = (
            16.0 * f * L * Z * R_gas * T / (math.pi ** 2 * D ** 5)
        ) * pa2_to_bar2
        assert r_coeff_gas(L, D, rough, Z, R_gas, T, pa2_to_bar2) == (
            pytest.approx(expected)
        )

    def test_resistance_decreases_with_diameter(self):
        assert r_coeff_liquid(100.0, 0.05, 0.1, 9.81) > r_coeff_liquid(
            100.0, 0.10, 0.1, 9.81
        )


class TestBreakpoints:

    def test_compute_pipe_breakpoints_shape(self):
        bps = _compute_pipe_breakpoints(0.02, 0.5, 6)
        assert len(bps) == 6
        assert bps[0] == pytest.approx(0.02)
        assert bps[-1] == pytest.approx(0.5)
        assert bps == sorted(bps)

    def test_compute_pipe_breakpoints_n_clamped(self):
        assert len(_compute_pipe_breakpoints(0.02, 0.5, 0)) == 1

    def test_compute_pipe_breakpoints_swaps_bounds(self):
        bps = _compute_pipe_breakpoints(0.5, 0.02, 4)
        assert bps[0] == pytest.approx(0.02)
        assert bps[-1] == pytest.approx(0.5)

    @pytest.mark.parametrize("d_min,d_max", [(0.0, 0.5), (0.02, 0.0), (-1.0, 0.5)])
    def test_compute_pipe_breakpoints_non_positive_raises(self, d_min, d_max):
        with pytest.raises(ValueError):
            _compute_pipe_breakpoints(d_min, d_max, 6)

    def test_unique_sorted_floats_merges_within_eps(self):
        out = _unique_sorted_floats([2.0, 1.0, 1.0 + 1e-12, 3.0])
        assert out == pytest.approx([1.0, 2.0, 3.0])

    def test_unique_sorted_floats_keeps_distinct(self):
        out = _unique_sorted_floats([0.08, 0.5, 0.26])
        assert out == pytest.approx([0.08, 0.26, 0.5])


class TestFlowCaps:

    def test_breakpoint_flow_cap_hydraulic_binds(self):
        cap = _breakpoint_flow_cap(q_max=2.0, r_k=0.5, gamma_max=1.0)
        assert cap == pytest.approx(math.sqrt(1.0 / 0.5))

    def test_breakpoint_flow_cap_topology_binds(self):
        cap = _breakpoint_flow_cap(q_max=0.5, r_k=1e-12, gamma_max=1e6)
        assert cap == pytest.approx(0.5)

    def test_breakpoint_flow_cap_zero_q_max(self):
        assert _breakpoint_flow_cap(q_max=0.0, r_k=0.5, gamma_max=1.0) == 0.0

    def test_breakpoint_headloss_cap_min(self):
        assert _breakpoint_headloss_cap(2.0, 0.5, 10.0) == pytest.approx(2.0)
        assert _breakpoint_headloss_cap(2.0, 0.5, 0.5) == pytest.approx(0.5)

    def test_safe_h_disag_upper_bound(self):
        # physical below floor -> floor; floor above gamma -> gamma
        assert _safe_h_disag_upper_bound(1e-11, 5.0) == pytest.approx(1e-6)
        assert _safe_h_disag_upper_bound(1e-11, 1e-9) == pytest.approx(1e-9)
        assert _safe_h_disag_upper_bound(3.0, 5.0) == pytest.approx(3.0)

    def test_bridge_cut_cap_side_a_without_slack(self):
        cap = _bridge_cut_cap_from_stats(
            injection_a_kg_s=0.5, total_injection_kg_s=0.9,
            slack_count_a=0, total_slack_count=1,
            bridge_margin=1.10, eps=1e-6,
        )
        assert cap == pytest.approx(1.10 * 0.5)

    def test_bridge_cut_cap_side_b_without_slack(self):
        cap = _bridge_cut_cap_from_stats(
            injection_a_kg_s=0.5, total_injection_kg_s=0.9,
            slack_count_a=1, total_slack_count=1,
            bridge_margin=1.10, eps=1e-6,
        )
        assert cap == pytest.approx(1.10 * 0.4)

    def test_bridge_cut_cap_both_sides_slack_infinite(self):
        cap = _bridge_cut_cap_from_stats(
            injection_a_kg_s=0.5, total_injection_kg_s=0.9,
            slack_count_a=1, total_slack_count=2,
            bridge_margin=1.10, eps=1e-6,
        )
        assert cap == math.inf

    def test_bridge_cut_cap_eps_floor(self):
        cap = _bridge_cut_cap_from_stats(
            injection_a_kg_s=0.0, total_injection_kg_s=0.0,
            slack_count_a=0, total_slack_count=1,
            bridge_margin=1.10, eps=1e-6,
        )
        assert cap == pytest.approx(1e-6)


# ══════════════════════════════════════════════════════════════
# Model elements
# ══════════════════════════════════════════════════════════════


class TestPipeGridElements:

    def test_junction_sets_and_params(self, synthetic_pipe_graph, model_job):
        job = model_job(synthetic_pipe_graph)
        m = _fresh_model()
        add_pipe_grid_elements_to_model(job, m)

        assert len(m.junctions) == 3
        assert len(m.slack_junctions) == 1
        assert len(m.io_junctions) == 0

        assert m.junction_carrier[(1, 0)] == "liquid"
        assert pyo.value(m.junction_fluid_temperature_k[(1, 0)]) == pytest.approx(
            363.15
        )
        assert pyo.value(m.junction_injection_kg_per_s[0, (1, 1)]) == pytest.approx(
            -0.5
        )
        assert pyo.value(m.junction_injection_kg_per_s[1, (1, 2)]) == pytest.approx(
            -0.6
        )

    def test_slack_injection_fixed_off_slack(self, synthetic_pipe_graph, model_job):
        job = model_job(synthetic_pipe_graph)
        m = _fresh_model()
        add_pipe_grid_elements_to_model(job, m)

        for lc in range(2):
            assert m.slack_injection_kg_per_s[lc, (1, 1)].fixed
            assert m.slack_injection_kg_per_s[lc, (1, 2)].fixed
            assert pyo.value(m.slack_injection_kg_per_s[lc, (1, 1)]) == 0.0
            assert not m.slack_injection_kg_per_s[lc, (1, 0)].fixed

    def test_pipe_sets_and_params(self, synthetic_pipe_graph, model_job):
        job = model_job(synthetic_pipe_graph)
        m = _fresh_model()
        add_pipe_grid_elements_to_model(job, m)

        assert len(m.pipes) == 2
        assert len(m.liquid_pipes) == 2
        assert len(m.gas_pipes) == 0

        assert m.pipe_carrier[P1] == "liquid"
        assert m.pipe_fluids[P1] == "water"
        assert pyo.value(m.pipe_length_km[P1]) == pytest.approx(0.1)
        assert pyo.value(m.pipe_diameter_m[P2]) == pytest.approx(0.10)
        assert pyo.value(m.pipe_friction_mm[P1]) == pytest.approx(0.1)
        assert pyo.value(m.pipe_rho_kg_per_m3[P1]) == pytest.approx(980.0)
        assert pyo.value(m.pipe_mu_Pa_s[P1]) == pytest.approx(0.001)
        assert pyo.value(m.pipe_temperature_k[P1]) == pytest.approx(363.15)
        assert pyo.value(m.compressibility_Z) == pytest.approx(0.95)
        assert pyo.value(m.spec_gas_constant_R) == pytest.approx(518.0)
        assert m.pipe_diameter_m.mutable  # mutable for expansion bookkeeping

    def test_flow_vars_initialized_to_half_capacity(
            self, synthetic_pipe_graph, model_job):
        job = model_job(synthetic_pipe_graph)
        m = _fresh_model()
        add_pipe_grid_elements_to_model(job, m)

        assert len(m.pipe_mass_flow_kg_per_s) == 2 * 2
        assert len(m.pipe_vol_flow_m3_per_s) == 2 * 2
        assert pyo.value(m.pipe_mass_flow_kg_per_s[0, P1]) == pytest.approx(
            0.5 * 1.5 + 1e-6
        )
        assert pyo.value(m.pipe_mass_flow_kg_per_s[1, P2]) == pytest.approx(
            0.5 * 2.5 + 1e-6
        )
        # mass <-> volume coupling
        assert len(m.mass_to_volume) == 2 * 2
        m.pipe_mass_flow_kg_per_s[0, P1].set_value(980.0)
        m.pipe_vol_flow_m3_per_s[0, P1].set_value(1.0)
        c = m.mass_to_volume[0, P1]
        assert pyo.value(c.body) == pytest.approx(0.0, abs=1e-10)

    def test_gas_carrier_variant(self, synthetic_pipe_graph, model_job):
        for _, d in synthetic_pipe_graph.nodes(data=True):
            d["carrier"] = "gas"
        for _, _, d in synthetic_pipe_graph.edges(data=True):
            d["carrier"] = "gas"
            d["type"] = "gas_pipe"
            d["rho"] = 1.0

        m = _built_pipe_model(synthetic_pipe_graph, model_job)
        assert len(m.gas_pipes) == 2
        assert len(m.liquid_pipes) == 0
        assert m.pipe_carrier[P1] == "gas"

        # gas gamma bound: MAX_DP2_PER_M_BAR2 * L_m
        L_m = 0.1 * 1e3
        assert m.gamma[0, P1].ub == pytest.approx(0.001 * L_m)

    def test_empty_pipe_graph_early_exit(self, model_job):
        import networkx as nx

        G = nx.MultiDiGraph()
        job = model_job(G)

        m = _fresh_model()
        add_pipe_grid_elements_to_model(job, m)
        assert len(m.pipes) == 0
        assert not hasattr(m, "junctions")

        # constraints early-exit as well
        add_pipe_grid_constraints_to_model(job, m)
        assert not hasattr(m, "junction_mass_balance")


# ══════════════════════════════════════════════════════════════
# Model constraints (perspective diameter machinery)
# ══════════════════════════════════════════════════════════════


class TestPipeGridConstraints:

    def test_component_counts_default(
            self, synthetic_pipe_graph, model_job):
        m = _built_pipe_model(synthetic_pipe_graph, model_job)
        n_pipes, n_lc, K = 2, 2, 4  # 4 breakpoints per pipe after pruning

        assert len(m.junction_mass_balance) == n_lc * 3
        assert len(m.mass_to_volume) == n_lc * n_pipes
        # breakpoint / segment sets
        assert len(m.pipe_bp_index) == n_pipes * K
        assert len(m.pipe_seg_index) == n_pipes * (K - 1)
        assert len(m.pipe_seg_select) == n_pipes * (K - 1)
        assert len(m.pipe_lambda) == n_pipes * K
        # SOS / activation structure
        assert len(m.one_segment) == n_pipes
        assert len(m.lambda_convexity) == n_pipes
        assert len(m.lambda_adjacency) == n_pipes * K
        assert len(m.diameter_pwl) == n_pipes
        assert len(m.no_diameter_reduction) == n_pipes
        assert len(m.expansion_lambda_activation) == n_pipes
        assert len(m.minimum_diameter_expansion) == n_pipes
        assert len(m.expansion_requires_built) == n_pipes
        # flow bounds and disaggregation
        assert len(m.flow_lower_bound) == n_lc * n_pipes
        assert len(m.flow_upper_bound) == n_lc * n_pipes
        assert len(m.vol_flow_lower_bound) == n_lc * n_pipes
        assert len(m.vol_flow_upper_bound) == n_lc * n_pipes
        assert len(m.flow_decomposition) == n_lc * n_pipes
        assert len(m.q_disag_upper) == n_lc * n_pipes * K
        assert len(m.q_disag_lower) == n_lc * n_pipes * K
        assert len(m.h_disag_upper) == n_lc * n_pipes * K
        assert len(m.perspective_headloss) == n_lc * n_pipes * K
        assert len(m.gamma) == n_lc * n_pipes
        assert len(m.gamma_activation) == n_lc * n_pipes
        assert len(m.gamma_from_disag) == n_lc * n_pipes
        assert len(m.max_headloss_constraint) == n_lc * n_pipes

    def test_component_counts_single_loadcase(
            self, synthetic_pipe_graph, model_job):
        m = _built_pipe_model(synthetic_pipe_graph, model_job, n_load_cases=1)
        assert len(m.junction_mass_balance) == 3
        assert len(m.perspective_headloss) == 1 * 2 * 4

    def test_hidden_precomputation_attrs(
            self, synthetic_pipe_graph, model_job):
        m = _built_pipe_model(synthetic_pipe_graph, model_job)

        # 6 log-spaced breakpoints pruned to >= existing diameter (0.08),
        # then the exact existing diameter appended -> K = 4.
        bps1 = m._d_breakpoints_per_pipe[P1]
        bps2 = m._d_breakpoints_per_pipe[P2]
        assert len(bps1) == 4
        assert len(bps2) == 4
        assert bps1[0] == pytest.approx(0.08)
        assert bps2[0] == pytest.approx(0.10)
        assert bps1[-1] == pytest.approx(0.5)
        assert all(d >= 0.08 - 1e-9 for d in bps1)
        assert all(d >= 0.10 - 1e-9 for d in bps2)

        # resistance/r-table and per-loadcase flow caps
        assert len(m._r_table) == 2 * 4
        assert all(v > 0 for v in m._r_table.values())
        assert set(m._q_max_pipe) == {(lc, p) for lc in range(2)
                                       for p in (P1, P2)}

        # Both pipes are bridges in the path-shaped fixture; the side not
        # containing the slack must route its net injection through them.
        # P1: side B injections are -0.9 (lc0) and -1.4 (lc1) kg/s.
        margin = model_job(synthetic_pipe_graph).config.qmax_bridge_margin
        assert m._q_max_pipe[(0, P1)] == pytest.approx(
            margin * 0.9 / 980.0, rel=1e-9
        )
        assert m._q_max_pipe[(1, P1)] == pytest.approx(
            margin * 1.4 / 980.0, rel=1e-9
        )

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_existing_pipes_built_fixed_when_reduction_disabled(
            self, synthetic_pipe_graph, model_job):
        m = _built_pipe_model(synthetic_pipe_graph, model_job)

        for p in (P1, P2):
            assert m.pipe_built[p].fixed
            assert pyo.value(m.pipe_built[p]) == pytest.approx(1)
            assert not m.is_pipe_expanded[p].fixed

        # deprecated reduction machinery is not built at all
        assert hasattr(m, "no_diameter_reduction")
        assert not hasattr(m, "is_pipe_reduced")
        assert not hasattr(m, "pipe_diameter_reduction_m")

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_allow_diameter_reduction_changes_struct(
            self, synthetic_pipe_graph, model_job):
        cfg = GridConfig()
        cfg.hydraulic.allow_diameter_reduction = True

        m = _built_pipe_model(synthetic_pipe_graph, model_job, config=cfg)

        # no pruning and no built=1 fixing
        assert not hasattr(m, "no_diameter_reduction")
        for p in (P1, P2):
            bps = m._d_breakpoints_per_pipe[p]
            assert len(bps) == 6  # n_diameter_breakpoints default
            assert bps[0] == pytest.approx(0.02)
            assert bps[-1] == pytest.approx(0.5)
            assert not m.pipe_built[p].fixed

    def test_gamma_bound_liquid(self, synthetic_pipe_graph, model_job):
        cfg = model_job(synthetic_pipe_graph).config
        m = _built_pipe_model(synthetic_pipe_graph, model_job)

        g_ub = (cfg.MAX_DP_PER_M / (980.0 * cfg.G)) * 0.1 * 1e3
        assert m.gamma[0, P1].ub == pytest.approx(g_ub)
        assert m.gamma[0, P1].lb == 0.0

    def test_variable_flow_bounds_from_bridge_caps(
            self, synthetic_pipe_graph, model_job):
        cfg = model_job(synthetic_pipe_graph).config
        m = _built_pipe_model(synthetic_pipe_graph, model_job)

        # mdot bound = rho * q_max (liquid)
        expected_mdot_ub = 980.0 * m._q_max_pipe[(0, P1)]
        assert m.pipe_mass_flow_kg_per_s[0, P1].ub == pytest.approx(
            expected_mdot_ub
        )
        assert m.pipe_mass_flow_kg_per_s[0, P1].lb == pytest.approx(
            -expected_mdot_ub
        )
        # disaggregated variables are per-breakpoint normalized fractions
        Q_max = m._q_max_pipe[(0, P1)]
        for k in range(len(m._d_breakpoints_per_pipe[P1])):
            assert m.pipe_q_disag[0, P1, k].ub == pytest.approx(
                1.0
            )
            assert m.pipe_q_disag[0, P1, k].lb == pytest.approx(-1.0)
            assert m.pipe_h_disag[0, P1, k].ub == pytest.approx(1.0)
            assert m.pipe_h_disag[0, P1, k].lb == 0.0

            # normalization caps: flow caps never exceed the pipe cap,
            # headloss caps satisfy h_cap = r * q_cap^2 (up to the
            # 1e-6 degenerate floor / gamma_max clip)
            q_cap = m._q_cap_disag[(0, P1, k)]
            h_cap = m._h_cap_disag[(0, P1, k)]
            assert q_cap <= Q_max + 1e-12
            r = m._r_table[(P1, k)]
            expected_h = min(
                max(r * q_cap ** 2, 1e-6),
                (cfg.MAX_DP_PER_M / (980.0 * cfg.G)) * 0.1 * 1e3
            )
            assert h_cap == pytest.approx(expected_h)


class TestPipeOverCapacity:

    def test_capacity_limit_elements(self, synthetic_pipe_graph, model_job):
        """Pipes with a finite max_diameter_m are capacity-limited; the
        over-capacity variable only exists for them."""
        G = synthetic_pipe_graph
        G.edges[(1, 0), (1, 1), 0]["max_diameter_m"] = 0.30

        job = model_job(G)
        m = _fresh_model()
        add_pipe_grid_elements_to_model(job, m)

        assert P1 in m.capacity_limited_pipes
        assert P2 not in m.capacity_limited_pipes
        assert pyo.value(m.pipe_max_diameter_m[P1]) == pytest.approx(0.30)
        assert math.isinf(pyo.value(m.pipe_max_diameter_m[P2]))
        assert len(m.pipe_over_capacity_m) == 1
        assert m.pipe_over_capacity_m[P1].lb == 0.0
        # loose bound: existing diameter + global candidate ceiling (0.5)
        assert m.pipe_over_capacity_m[P1].ub == pytest.approx(0.08 + 0.5)

    def test_unlimited_pipes_yield_empty_components(
            self, synthetic_pipe_graph, model_job):
        """Without max_diameter_m the over-capacity machinery stays empty."""
        m = _built_pipe_model(synthetic_pipe_graph, model_job)

        assert len(m.capacity_limited_pipes) == 0
        assert len(m.pipe_over_capacity_m) == 0
        assert len(m.pipe_over_capacity_constraint) == 0

    def test_over_capacity_constraint_bounds_excess(
            self, synthetic_pipe_graph, model_job):
        """over >= built - max(limit, existing); built 0.5 vs limit 0.30 of
        an existing 0.08 pipe → excess 0.20 (== built - limit)."""
        G = synthetic_pipe_graph
        G.edges[(1, 0), (1, 1), 0]["max_diameter_m"] = 0.30

        m = _built_pipe_model(G, model_job)
        assert len(m.pipe_over_capacity_constraint) == 1
        assert P1 in m.pipe_over_capacity_constraint

        # tight ub: largest admissible built diameter = 0.5
        assert m.pipe_over_capacity_m[P1].ub == pytest.approx(0.5)

        m.pipe_diameter_cont_m[P1].set_value(0.5)
        c = m.pipe_over_capacity_constraint[P1]

        m.pipe_over_capacity_m[P1].set_value(0.20 - 1e-6)
        assert not _is_feasible(c)  # below the excess: infeasible

        m.pipe_over_capacity_m[P1].set_value(0.20)
        assert _is_feasible(c)  # exactly at the excess: binding & feasible

    def test_over_capacity_limit_below_existing(
            self, synthetic_pipe_graph, model_job):
        """A limit below the existing diameter leaves zero headroom, so the
        whole expansion counts as excess."""
        G = synthetic_pipe_graph
        G.edges[(1, 1), (1, 2), 0]["max_diameter_m"] = 0.05  # < existing 0.10

        m = _built_pipe_model(G, model_job)
        assert P2 in m.pipe_over_capacity_constraint

        m.pipe_diameter_cont_m[P2].set_value(0.12)
        c = m.pipe_over_capacity_constraint[P2]

        m.pipe_over_capacity_m[P2].set_value(0.02 - 1e-6)
        assert not _is_feasible(c)

        m.pipe_over_capacity_m[P2].set_value(0.02)
        assert _is_feasible(c)


# ══════════════════════════════════════════════════════════════
# Slack-junction expansion
# ══════════════════════════════════════════════════════════════

SLACK_JCT = (1, 0)


def _slack_capable_graph(synthetic_pipe_graph, capacity_mw=5.0,
                         mw_per_kg_per_s=2.0):
    """Pipe graph whose slack junction carries injection metadata.

    Mirrors graph.py: ``slack_capacity_mw`` is the ext-grid's existing
    feed-in capacity, ``slack_mw_per_kg_per_s`` converts mass flow into
    thermal/chemical power. Absent attributes mean zero capacity and
    zero conversion respectively.
    """
    G = synthetic_pipe_graph.copy()
    G.nodes[SLACK_JCT]["slack_capacity_mw"] = capacity_mw
    G.nodes[SLACK_JCT]["slack_mw_per_kg_per_s"] = mw_per_kg_per_s
    return G


class TestSlackJunctionExpansion:

    def test_capacity_params_default_to_zero(
            self, synthetic_pipe_graph, model_job):
        """Synthetic nodes without slack metadata get the documented
        defaults: no existing capacity, no conversion."""
        m = _built_pipe_model(synthetic_pipe_graph, model_job)

        assert set(m.slack_junctions) == {SLACK_JCT}
        assert pyo.value(m.slack_junction_capacity_mw[SLACK_JCT]) == \
            pytest.approx(0.0)
        assert pyo.value(m.slack_junction_mw_per_kg_per_s[SLACK_JCT]) == \
            pytest.approx(0.0)

    def test_capacity_params_from_graph_metadata(
            self, synthetic_pipe_graph, model_job):
        m = _built_pipe_model(_slack_capable_graph(synthetic_pipe_graph),
                              model_job)

        assert pyo.value(m.slack_junction_capacity_mw[SLACK_JCT]) == \
            pytest.approx(5.0)
        assert pyo.value(m.slack_junction_mw_per_kg_per_s[SLACK_JCT]) == \
            pytest.approx(2.0)

    def test_expansion_vars(self, synthetic_pipe_graph, model_job):
        m = _built_pipe_model(_slack_capable_graph(synthetic_pipe_graph),
                              model_job)

        v = m.slack_junction_expansion_mw[SLACK_JCT]
        assert v.lb == 0
        assert v.ub == pytest.approx(100.0)
        assert pyo.value(v) == pytest.approx(0.0)

        b = m.slack_junction_built[SLACK_JCT]
        assert b.is_binary()
        assert pyo.value(b) == 0

    def test_building_constraint_semantics(
            self, synthetic_pipe_graph, model_job):
        """expansion <= 100 * built: zero when not built, 100 MW when built."""
        m = _built_pipe_model(_slack_capable_graph(synthetic_pipe_graph),
                              model_job)
        con = m.slack_junction_building_constraint[SLACK_JCT]

        m.slack_junction_expansion_mw[SLACK_JCT].set_value(5.0)
        m.slack_junction_built[SLACK_JCT].set_value(0)
        assert not _is_feasible(con)

        m.slack_junction_built[SLACK_JCT].set_value(1)
        assert _is_feasible(con)

    def test_capacity_constraint_with_and_without_expansion(
            self, synthetic_pipe_graph, model_job):
        """Feeds-in power P = mw_per_kg_per_s * mdot must fit below
        (installed + expansion) capacity."""
        m = _built_pipe_model(_slack_capable_graph(synthetic_pipe_graph,
                                                   capacity_mw=5.0,
                                                   mw_per_kg_per_s=2.0),
                              model_job)
        con = m.slack_junction_max_capacity_constraint[0, SLACK_JCT]

        m.slack_injection_kg_per_s[0, SLACK_JCT].set_value(3.0)
        m.slack_junction_expansion_mw[SLACK_JCT].set_value(0.0)
        m.slack_junction_built[SLACK_JCT].set_value(0)
        assert not _is_feasible(con)  # P = 6.0 MW > 5.0 MW installed

        m.slack_junction_expansion_mw[SLACK_JCT].set_value(2.0)
        m.slack_junction_built[SLACK_JCT].set_value(1)
        assert _is_feasible(con)  # 6.0 <= 5.0 + 2.0

    def test_capacity_constraint_scales_with_loading_percent(
            self, synthetic_pipe_graph, model_job):
        """slack_junction_loading_max_percent scales the usable capacity."""
        cfg = GridConfig()
        cfg.hydraulic.slack_junction_loading_max_percent = 50.0
        m = _built_pipe_model(_slack_capable_graph(synthetic_pipe_graph,
                                                   capacity_mw=5.0,
                                                   mw_per_kg_per_s=2.0),
                              model_job, config=cfg)
        con = m.slack_junction_max_capacity_constraint[0, SLACK_JCT]

        m.slack_injection_kg_per_s[0, SLACK_JCT].set_value(2.0)
        m.slack_junction_expansion_mw[SLACK_JCT].set_value(0.0)
        m.slack_junction_built[SLACK_JCT].set_value(0)
        assert not _is_feasible(con)  # P = 4.0 > 5.0 * 0.5 usable

        m.slack_junction_expansion_mw[SLACK_JCT].set_value(5.0)
        m.slack_junction_built[SLACK_JCT].set_value(1)
        assert _is_feasible(con)  # 4.0 <= (5.0 + 5.0) * 0.5

    def test_zero_conversion_never_binds(
            self, synthetic_pipe_graph, model_job):
        """Without slack_mw_per_kg_per_s the feed-in power is always 0,
        so even a zero-capacity slack junction stays feasible."""
        G = synthetic_pipe_graph.copy()
        G.nodes[SLACK_JCT]["slack_capacity_mw"] = 0.0
        # no slack_mw_per_kg_per_s -> default 0.0 conversion
        m = _built_pipe_model(G, model_job)
        con = m.slack_junction_max_capacity_constraint[0, SLACK_JCT]

        m.slack_injection_kg_per_s[0, SLACK_JCT].set_value(7.0)
        m.slack_junction_expansion_mw[SLACK_JCT].set_value(0.0)
        m.slack_junction_built[SLACK_JCT].set_value(0)
        assert _is_feasible(con)
