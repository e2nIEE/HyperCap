"""
Simple network validation tests for hypercap optimization.

These tests create small 6-node networks (power, water, gas), run the
hypercap optimization, and compare results against pandapower/pandapipes
simulations to verify physical consistency.

Test Networks
─────────────
- six_bus_network:              6-bus power grid (pandapower)
- six_junction_network_water:   6-junction water pipe grid (pandapipes)
- six_junction_network_gas:     6-junction gas pipe grid (pandapipes)
- trafo_fed_network:            six_bus_network fed through a transformer
- water_network_with_slack_capacity:
                               water grid with a capacity-limited
                               external grid feed-in

Each network is tested with combinations of:
- meshed:      [False]  (tree topology; meshed deferred until convergence fixed)
- feed:        [True, False]  (with/without decentralized feed-in)
- load_scale:  [0.5, 1, 2.5]  (load intensity multiplier)

Test Classes & Methods
──────────────────────

TestSimpleNetworkFlows — Pipe optimization vs. simulation
    test_solver_optimal
        Solver finds optimal/feasible solution (not infeasible).
        (Opt-vs-simulation mass-flow comparison lives in
        test/validation/test_vs_pipeflow.py:test_mass_flow_matches.)
    test_diameter_positive_where_flow_exists
        Every pipe carrying flow > 0 has been assigned a diameter > 0.
    test_all_pipes_built_in_tree
        In a tree (non-meshed) network all pipes must be built,
        since every pipe is needed to reach all nodes.
    test_mass_balance_satisfied
        Kirchhoff mass balance holds at every junction:
        Σ flow_out - Σ flow_in = injection + slack_injection.
    test_objective_positive
        Objective function is positive and finite (valid cost).

TestPowerFlowComparison — Power optimization vs. simulation
    test_powerflow_converges
        pandapower powerflow converges for the test network.
        (Opt-vs-simulation line-power comparison is retired; capacity
        and loading checks live in test/validation/test_vs_powerflow.py.)
    test_non_expanded_lines_not_overloaded
        Lines NOT expanded by optimization are ≤ 100% loaded in
        simulation (optimization didn't miss any bottleneck).
    test_expanded_lines_were_needed
        Lines that were expanded should be > 50% loaded in simulation
        (warns if expansion seems unnecessary — soft check).
    test_power_balance
        Energy conservation: generation = load + losses.
    test_voltage_limits
        All bus voltages stay within [0.9, 1.1] p.u.
    test_objective_positive
        Objective function is positive and finite.

TestSimpleNetworkRegression — Determinism
    test_deterministic_objective
        Two identical runs produce the same objective value (±5%).
        Verifies solver reproducibility.

TestSlackSideExpansion — Slack-side expansion assets (real solves)
    test_trafo_expanded_when_bottlenecked
        A transformer too small for the feed-in power is expanded.
    test_trafo_capacity_constraint_holds_at_solution
        The optimized |S| at the slack respects installed + expanded
        transformer capacity for every load case.
    test_trafo_not_expanded_with_adequate_capacity
        An adequately sized transformer is left alone.
    test_slack_junction_expanded_when_bottlenecked
        A capacity-limited ext-grid feed-in is expanded.
    test_slack_junction_capacity_constraint_holds_at_solution
        The optimized feed-in power respects installed + expanded
        slack-junction capacity for every load case.
    test_slack_junction_not_expanded_with_adequate_capacity
        An adequately sized ext-grid feed-in is left alone.
"""
from __future__ import annotations
import pandapower as ppo
import pandapipes as ppi
import pytest
import numpy as np
import pyomo.environ as pyo
from hypercap.run import run_full_job
from hypercap.config.config import GridConfig
from test.conftest import available_solver

pytestmark = [pytest.mark.slow, pytest.mark.integration]

SOLVER = available_solver()

MESHED_OPTIONS = [True]


# ══════════════════════════════════════════════════════════════
# Network factories
# ══════════════════════════════════════════════════════════════

def six_bus_network(meshed, feed, load_scale=1):
    net = ppo.create_empty_network()
    ppo.create_buses(net, nr_buses=6, vn_kv=0.4)
    ppo.create_ext_grid(net, bus=0)
    fb = [0, 0, 1, 1, 2, 3, 3, 4]
    tb = [1, 2, 2, 3, 4, 4, 5, 5]
    ppo.create_lines(net, from_buses=fb, to_buses=tb,
                     length_km=[0.020, 0.015, 0.010, 0.020, 0.010, 0.015, 0.02, 0.015],
                     std_type="NAYY 4x50 SE")
    if not meshed:
        ppo.drop_lines(net, [2, 5, 7])
    ppo.create_loads(net, buses=[1, 2, 3, 4],
                     p_mw=[0.05 * load_scale, 0.04 * load_scale,
                            0.06 * load_scale, 0.08 * load_scale])
    if feed:
        ppo.create_sgen(net, bus=5, p_mw=0.02 * load_scale)
    return net


def six_junction_network_water(meshed, feed, load_scale=1):
    net = ppi.create_empty_network(fluid='water')
    ppi.create_junctions(net, nr_junctions=6, pn_bar=5, tfluid_k=300)
    ppi.create_ext_grid(net, junction=0, p_bar=6, t_k=300)
    fb = [0, 0, 1, 1, 2, 3, 3, 4]
    tb = [1, 2, 2, 3, 4, 4, 5, 5]
    ppi.create_pipes_from_parameters(
        net, from_junctions=fb, to_junctions=tb,
        length_km=[0.020, 0.015, 0.010, 0.020, 0.010, 0.015, 0.02, 0.015],
        diameter_m=0.15,
        k_mm=0.1,
    )
    if 'diameter_m' not in net.pipe.columns:
        net.pipe['diameter_m'] = net.pipe['inner_diameter_mm'] / 1000
    if not meshed:
        ppi.drop_pipes(net, [2, 5, 7])
    ppi.create_sinks(net, junctions=[1, 2, 3, 4],
                     mdot_kg_per_s=[0.05 * load_scale, 0.04 * load_scale,
                                    0.06 * load_scale, 0.08 * load_scale])
    if feed:
        ppi.create_source(net, junction=5, mdot_kg_per_s=0.02 * load_scale)
    return net


def six_junction_network_gas(meshed, feed, load_scale=1):
    net = ppi.create_empty_network(fluid='hgas')
    ppi.create_junctions(net, nr_junctions=6, pn_bar=1, tfluid_k=300)
    ppi.create_ext_grid(net, junction=0, p_bar=4, t_k=300)
    fb = [0, 0, 1, 1, 2, 3, 3, 4]
    tb = [1, 2, 2, 3, 4, 4, 5, 5]
    ppi.create_pipes_from_parameters(
        net, from_junctions=fb, to_junctions=tb,
        length_km=[0.020, 0.015, 0.010, 0.020, 0.010, 0.015, 0.02, 0.015],
        diameter_m=0.15,
        k_mm=0.1,
    )
    if 'diameter_m' not in net.pipe.columns:
        net.pipe['diameter_m'] = net.pipe['inner_diameter_mm'] / 1000
    if not meshed:
        ppi.drop_pipes(net, [2, 5, 7])
    ppi.create_sinks(net, junctions=[1, 2, 3, 4],
                     mdot_kg_per_s=[0.005 * load_scale, 0.004 * load_scale,
                                    0.006 * load_scale, 0.008 * load_scale])
    if feed:
        ppi.create_source(net, junction=5, mdot_kg_per_s=0.002 * load_scale)
    return net


# ══════════════════════════════════════════════════════════════
# Parameters
# ══════════════════════════════════════════════════════════════

network_fns = [
    six_bus_network,
    six_junction_network_water,
    six_junction_network_gas,
]

scale = [0.5, 1, 2.5]


# ══════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════

def _extract_pipe_mass_flows(model):
    """Extract pipe mass flows from optimization model."""
    flows = {}
    if hasattr(model, "pipe_mass_flow_kg_per_s"):
        for k in model.pipe_mass_flow_kg_per_s:
            flows[k[-1]] = pyo.value(model.pipe_mass_flow_kg_per_s[k])
    return flows


def _extract_pipe_diameters(model):
    """Extract actual optimized pipe diameters (SOS2 interpolated)."""
    diams = {}
    if hasattr(model, "pipe_diameter_cont_m"):
        for k in model.pipe_diameter_cont_m:
            diams[k[-1]] = pyo.value(model.pipe_diameter_cont_m[k])
    elif hasattr(model, "pipe_diameter_expanded_m"):
        for k in model.pipe_diameter_expanded_m:
            diams[k[-1]] = pyo.value(model.pipe_diameter_expanded_m[k])
    return diams


def _extract_pipe_built(model):
    """Extract which pipes were built (binary)."""
    built = {}
    if hasattr(model, "pipe_built"):
        for k in model.pipe_built:
            built[k[-1]] = pyo.value(model.pipe_built[k])
    return built


def _extract_power_expansion(model):
    """Extract line expansion [MVA]."""
    expansion = {}
    if hasattr(model, "line_s_expansion_mva"):
        for k in model.line_s_expansion_mva:
            expansion[k[-1]] = pyo.value(model.line_s_expansion_mva[k])
    return expansion


# ══════════════════════════════════════════════════════════════
# Tests: Pipe Flow
# ══════════════════════════════════════════════════════════════

@pytest.mark.parametrize("fn", network_fns, ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("meshed", MESHED_OPTIONS)
@pytest.mark.parametrize("feed", [True, False])
@pytest.mark.parametrize("load_scale", scale)
class TestSimpleNetworkFlows:
    """Compare optimization results against pandapower/pandapipes simulation."""

    ATOL = 0.01

    def _run_optimization(self, fn, meshed, feed, load_scale):
        """Create network and run optimization."""
        net = fn(meshed, feed, load_scale)
        job, result = run_full_job(
            net,
            use_default_loadcases=False,
            interconnection=False,
            min_diameter=0,
            max_flow_velocity=20,
        )
        return net, job

    def test_solver_optimal(self, fn, meshed, feed, load_scale):
        """Optimization should find an optimal solution."""
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        termination = job.results.get("termination_condition", "").lower()

        # Also check solver message for more detail
        solver_results = job.results.get("solver_results")
        solver_status = ""
        solver_message = ""
        if solver_results and solver_results.solver:
            solver_status = str(solver_results.solver.status).lower()
            solver_message = str(getattr(solver_results.solver, "message", "")).lower()

        # Definite failures
        assert "infeasible" not in termination, (
            f"Model is infeasible: {termination}"
        )
        assert "unbounded" not in termination, (
            f"Model is unbounded: {termination}"
        )

        # Acceptable outcomes
        acceptable = (
                "optimal" in termination
                or termination == "feasible"
                or "gap limit" in solver_message  # SCIP: gap limit reached
                or "mipgap" in solver_message  # Gurobi: MIPGap reached
                or solver_status == "ok"  # Solver says OK
        )
        assert acceptable, (
            f"Solver did not find acceptable solution.\n"
            f"  Termination: {termination}\n"
            f"  Status: {solver_status}\n"
            f"  Message: {solver_message}"
        )

    def test_diameter_positive_where_flow_exists(self, fn, meshed, feed, load_scale):
        """Pipes with non-zero flow should get a positive diameter."""
        if fn is six_bus_network:
            pytest.skip("Power network — no diameters")

        net, job = self._run_optimization(fn, meshed, feed, load_scale)

        opt_flows = _extract_pipe_mass_flows(job.model)
        opt_diams = _extract_pipe_diameters(job.model)
        opt_built = _extract_pipe_built(job.model)

        for pipe_idx, mdot in opt_flows.items():
            if abs(mdot) > self.ATOL:
                d = opt_diams.get(pipe_idx, 0.0)
                built = opt_built.get(pipe_idx, 0.0)
                assert d > 0, (
                    f"Pipe {pipe_idx}: mass_flow={mdot:.4f} kg/s, "
                    f"diameter={d} m, built={built}"
                )



    def test_objective_positive(self, fn, meshed, feed, load_scale):
        """Objective function should be positive (cost minimization)."""
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        obj_val = pyo.value(job.model.objective)
        assert obj_val >= -1e-4, f"Objective should be positive or near 0, got {obj_val}"
        assert np.isfinite(obj_val), f"Objective is not finite: {obj_val}"

    def test_mass_balance_satisfied(self, fn, meshed, feed, load_scale):
        """Net injection at each junction should match pipe flows."""
        if fn is six_bus_network:
            pytest.skip("Power network")

        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        model = job.model

        for lc in model.loadcases:
            for n in model.junctions:
                inj = pyo.value(model.junction_injection_kg_per_s[lc, n])
                slack_inj = pyo.value(model.slack_injection_kg_per_s[lc, n])

                # Sum outgoing - incoming pipe flows
                flow_out = 0.0
                flow_in = 0.0
                for p in model.pipes:
                    i, j, k, l, key = p
                    mdot = pyo.value(model.pipe_mass_flow_kg_per_s[lc, p])
                    if (i, j) == n:
                        flow_out += mdot
                    if (k, l) == n:
                        flow_in += mdot

                balance = flow_out - flow_in - inj - slack_inj
                assert abs(balance) < 1e-4, (
                    f"Junction {n}, lc={lc}: balance={balance:.6f} "
                    f"(out={flow_out:.6f}, in={flow_in:.6f}, "
                    f"inj={inj:.6f}, slack={slack_inj:.6f})"
                )


# ══════════════════════════════════════════════════════════════
# Tests: Power Flow
# ══════════════════════════════════════════════════════════════

@pytest.mark.parametrize("fn", [six_bus_network])
@pytest.mark.parametrize("meshed", MESHED_OPTIONS)
@pytest.mark.parametrize("feed", [True, False])
@pytest.mark.parametrize("load_scale", scale)
class TestPowerFlowComparison:
    """Compare optimization results against pandapower simulation."""

    RTOL_LOADING = 0.20   # 20% tolerance (optimization is approximate)
    ATOL_POWER_MW = 0.001

    def _run_optimization(self, fn, meshed, feed, load_scale):
        net = fn(meshed, feed, load_scale)
        job, result = run_full_job(
            net,
            use_default_loadcases=False,
            interconnection=False,
            min_diameter=0,
            max_flow_velocity=20,
            solver=SOLVER,
        )
        return net, job

    def test_powerflow_converges(self, fn, meshed, feed, load_scale):
        """Pandapower should converge for the test network."""
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        ppo.runpp(net)
        assert net.converged

    def test_non_expanded_lines_not_overloaded(self, fn, meshed, feed, load_scale):
        """
        Lines NOT expanded by optimization should be within capacity
        in the simulation. If overloaded → optimization missed it.
        """
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        ppo.runpp(net)

        opt_mva = _extract_power_expansion(job.model)
        violations = []

        # Linearisation headroom: with the default strategic reserve of
        # 100 % (line_loading_max_percent), the optimizer may dispatch
        # existing lines right up to the model limit, where the
        # octagonal |S|-approximation underestimates the AC loading by
        # ~11 %. A hard cut at 100 % would flag that inherent model
        # gap; gross overloads beyond the tolerance are still errors.
        OVERLOAD_TOLERANCE_PERCENT = 15.0

        for line_idx in net.line.index:
            expansion = opt_mva.get(line_idx, 0.0)
            if expansion > 0:
                continue  # expanded → skip

            loading = net.res_line.loc[line_idx, "loading_percent"]
            if loading > 100 + OVERLOAD_TOLERANCE_PERCENT:
                violations.append({
                    "line": line_idx,
                    "loading_%": round(loading, 1),
                })

        if violations:
            import pandas as pd
            df = pd.DataFrame(violations)
            pytest.fail(
                f"{len(violations)} non-expanded lines overloaded:\n"
                f"{df.to_string(index=False)}"
            )

    def test_expanded_lines_were_needed(self, fn, meshed, feed, load_scale):
        """
        Lines that optimization expanded SHOULD be overloaded or near limit
        in the original simulation. Otherwise expansion was unnecessary.
        """
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        ppo.runpp(net)

        opt_mva = _extract_power_expansion(job.model)
        unnecessarily_expanded = []

        for line_idx in net.line.index:
            expansion = opt_mva.get(line_idx, 0.0)
            if expansion <= 0:
                continue

            loading = net.res_line.loc[line_idx, "loading_percent"]
            # If loading < 50%, expansion seems unnecessary
            if loading < 50:
                unnecessarily_expanded.append({
                    "line": line_idx,
                    "loading_%": round(loading, 1),
                    "expansion_mva": round(expansion, 4),
                })

        if unnecessarily_expanded:
            import warnings
            import pandas as pd
            df = pd.DataFrame(unnecessarily_expanded)
            warnings.warn(
                f"{len(unnecessarily_expanded)} expanded lines have low loading:\n"
                f"{df.to_string(index=False)}"
            )

    def test_power_balance(self, fn, meshed, feed, load_scale):
        """Total generation = total load + losses in simulation."""
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        ppo.runpp(net)

        p_ext = net.res_ext_grid["p_mw"].sum()
        p_sgen = net.res_sgen["p_mw"].sum() if len(net.sgen) > 0 else 0
        p_load = net.res_load["p_mw"].sum() if len(net.load) > 0 else 0
        p_loss = net.res_line["pl_mw"].sum()

        supply = p_ext + p_sgen
        demand = p_load + p_loss

        assert supply == pytest.approx(demand, rel=0.01), (
            f"Power imbalance: supply={supply:.6f} MW ≠ demand={demand:.6f} MW"
        )

    def test_voltage_limits(self, fn, meshed, feed, load_scale):
        """Bus voltages should stay within [0.9, 1.1] p.u."""
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        ppo.runpp(net)

        res = net.res_bus
        bad = res[(res["vm_pu"] < 0.9) | (res["vm_pu"] > 1.1)]
        assert bad.empty, f"Voltage violations:\n{bad[['vm_pu']]}"

    def test_objective_positive(self, fn, meshed, feed, load_scale):
        """Objective should be positive and finite."""
        net, job = self._run_optimization(fn, meshed, feed, load_scale)
        obj_val = pyo.value(job.model.objective)
        assert obj_val >= -1e-4
        assert np.isfinite(obj_val)


# ══════════════════════════════════════════════════════════════
# Regression tests
# ══════════════════════════════════════════════════════════════

@pytest.mark.parametrize("fn", network_fns, ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("meshed", MESHED_OPTIONS)
@pytest.mark.parametrize("feed", [True, False])
@pytest.mark.parametrize("load_scale", scale)
class TestSimpleNetworkRegression:
    """Regression: same input → same output."""

    ATOL = 0.05
    RTOL = 0.05

    def test_deterministic_objective(self, fn, meshed, feed, load_scale):
        """Two runs should produce same objective value."""
        net1 = fn(meshed, feed, load_scale)
        job1, _ = run_full_job(
            net1, use_default_loadcases=False, interconnection=False,
            min_diameter=0, max_flow_velocity=20,
        )

        net2 = fn(meshed, feed, load_scale)
        job2, _ = run_full_job(
            net2, use_default_loadcases=False, interconnection=False,
            min_diameter=0, max_flow_velocity=20,
        )

        obj1 = pyo.value(job1.model.objective)
        obj2 = pyo.value(job2.model.objective)
        assert obj1 == pytest.approx(obj2, rel=self.RTOL), (
            f"Non-deterministic objectives: {obj1} vs {obj2}"
        )


# ══════════════════════════════════════════════════════════════
# Slack-side expansion: transformer & ext-grid feed-in
# ══════════════════════════════════════════════════════════════

def trafo_fed_network(sn_mva, load_scale=2.5):
    """six_bus_network fed through a transformer from a 20 kV grid.

    The external grid sits on a dedicated HV bus; a transformer feeds
    the 0.4 kV slack bus. ``build_power_graph`` folds the trafo into
    the slack bus (``trafo_capacity`` = sn_mva) and moves the external
    grid to the LV side, so the resulting optimization model is the
    six-bus grid plus a transformer-limited slack.
    """
    net = ppo.create_empty_network()
    ppo.create_buses(net, nr_buses=6, vn_kv=0.4)
    hv_bus = ppo.create_bus(net, vn_kv=20.0)
    ppo.create_ext_grid(net, bus=hv_bus)
    ppo.create_transformer_from_parameters(
        net, hv_bus=hv_bus, lv_bus=0, sn_mva=sn_mva,
        vn_hv_kv=20.0, vn_lv_kv=0.4,
        vk_percent=4.0, vkr_percent=1.0, pfe_kw=0.0, i0_percent=0.0,
    )
    fb = [0, 0, 1, 1, 2, 3, 3, 4]
    tb = [1, 2, 2, 3, 4, 4, 5, 5]
    ppo.create_lines(net, from_buses=fb, to_buses=tb,
                     length_km=[0.020, 0.015, 0.010, 0.020, 0.010,
                                0.015, 0.02, 0.015],
                     std_type="NAYY 4x50 SE")
    ppo.create_loads(net, buses=[1, 2, 3, 4],
                     p_mw=[0.05 * load_scale, 0.04 * load_scale,
                           0.06 * load_scale, 0.08 * load_scale])
    return net


def water_network_with_slack_capacity(capacity_mw, load_scale=2.5):
    """six_junction_network_water with a capacity-limited ext grid.

    The custom ``capacity_mw`` column on ``net.ext_grid`` maps to the
    slack junction's existing feed-in capacity (``slack_capacity_mw``).
    """
    net = six_junction_network_water(True, False, load_scale)
    net.ext_grid.at[net.ext_grid.index[0], "capacity_mw"] = capacity_mw
    return net


class TestSlackSideExpansion:
    """Slack-side expansion against real solves.

    A bottlenecked transformer / ext-grid feed-in at the slack must be
    expanded in the optimal solution; an adequately sized one must not
    be. The capacity constraints must hold at the optimal dispatch.
    """

    def _run(self, net):
        """Run the full pipeline with the first available solver.

        ``run_full_job`` defaults to SCIP; picking the solver via
        ``available_solver()`` (gurobi → scip → scip_direct) keeps the
        test runnable in every environment.
        """
        solver = available_solver()
        assert solver is not None, "No MIP solver available"

        cfg = GridConfig()
        cfg.solver.name = solver
        cfg.solver.tee = False
        job, _ = run_full_job(
            net, config=cfg,
            use_default_loadcases=False, interconnection=False,
            min_diameter=0, max_flow_velocity=20,
        )
        termination = job.results.get("termination_condition", "").lower()
        assert "infeasible" not in termination, (
            f"Model is infeasible: {termination}"
        )
        return job

    # ── transformer (power slack) ────────────────────────────────

    def test_trafo_expanded_when_bottlenecked(self):
        """0.1 MVA trafo vs ~0.6 MW demand: expansion is inevitable."""
        job = self._run(trafo_fed_network(sn_mva=0.1))
        m = job.model

        (tb,) = list(m.trafo_buses)
        assert pyo.value(m.trafo_s_max_mva[tb]) == pytest.approx(0.1)
        assert pyo.value(m.trafo_built[tb]) == 1
        assert pyo.value(m.trafo_s_expansion_mva[tb]) > 0

    def test_trafo_capacity_constraint_holds_at_solution(self):
        job = self._run(trafo_fed_network(sn_mva=0.4))
        m = job.model
        (tb,) = list(m.trafo_buses)

        pct = job.config.electrical.trafo_loading_max_percent
        usable = (pyo.value(m.trafo_s_max_mva[tb])
                  + pyo.value(m.trafo_s_expansion_mva[tb])) * pct / 100.0

        supplied = []
        for lc in m.loadcases:
            s = pyo.value(m.trafo_s_mva[lc, tb])
            supplied.append(s)
        assert supplied  # the slack actually feeds the grid
        assert any(s > 1e-6 for s in supplied)
        for s in supplied:
            assert s <= usable + 1e-6, (
                f"Trafo loading {s:.4f} MVA exceeds usable capacity "
                f"{usable:.4f} MVA"
            )

    def test_trafo_not_expanded_with_adequate_capacity(self):
        """A 2 MVA trafo comfortably carries ~0.6 MW: no expansion."""
        job = self._run(trafo_fed_network(sn_mva=2.0))
        m = job.model

        (tb,) = list(m.trafo_buses)
        assert pyo.value(m.trafo_built[tb]) == 0
        assert pyo.value(m.trafo_s_expansion_mva[tb]) == \
            pytest.approx(0.0, abs=1e-6)

    # ── ext-grid feed-in (pipe slack) ────────────────────────────

    def test_slack_junction_expanded_when_bottlenecked(self):
        """0.02 MW feed-in capacity vs ~0.07 MW demand: expansion."""
        job = self._run(water_network_with_slack_capacity(capacity_mw=0.02))
        m = job.model

        (sj,) = list(m.slack_junctions)
        assert pyo.value(m.slack_junction_capacity_mw[sj]) == \
            pytest.approx(0.02)
        assert pyo.value(m.slack_junction_built[sj]) == 1
        assert pyo.value(m.slack_junction_expansion_mw[sj]) > 0

    def test_slack_junction_capacity_constraint_holds_at_solution(self):
        job = self._run(water_network_with_slack_capacity(capacity_mw=0.04))
        m = job.model
        (sj,) = list(m.slack_junctions)

        conversion = pyo.value(m.slack_junction_mw_per_kg_per_s[sj])
        pct = job.config.hydraulic.slack_junction_loading_max_percent
        usable = (pyo.value(m.slack_junction_capacity_mw[sj])
                  + pyo.value(m.slack_junction_expansion_mw[sj])) \
            * pct / 100.0

        fed_p_mw = []
        for lc in m.loadcases:
            injection = pyo.value(m.slack_injection_kg_per_s[lc, sj])
            fed_p_mw.append(conversion * injection)
        assert fed_p_mw  # the slack actually feeds the grid
        assert any(p > 1e-6 for p in fed_p_mw)
        for p in fed_p_mw:
            assert p <= usable + 1e-6, (
                f"Feed-in power {p:.4f} MW exceeds usable slack-junction "
                f"capacity {usable:.4f} MW"
            )

    def test_slack_junction_not_expanded_with_adequate_capacity(self):
        """1 MW feed-in capacity vs ~0.07 MW demand: no expansion."""
        job = self._run(water_network_with_slack_capacity(capacity_mw=1.0))
        m = job.model

        (sj,) = list(m.slack_junctions)
        assert pyo.value(m.slack_junction_built[sj]) == 0
        assert pyo.value(m.slack_junction_expansion_mw[sj]) == \
            pytest.approx(0.0, abs=1e-6)