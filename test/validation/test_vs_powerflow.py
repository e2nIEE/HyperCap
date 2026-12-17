"""
Real-network powerflow validation tests for hypercap optimization.

These tests load a saved pandapower network and optimization graph from
test/validation/fixtures/power/, run the full hypercap optimization on
the input graph, and compare results against pandapower powerflow simulation.

Unlike test_simple_networks.py (which creates small synthetic networks),
these tests use a real-world grid to validate at scale.

Prerequisites
─────────────
- Run save_validation_data.save_power_validation(job, pp_net, output_dir=...)
  BEFORE optimization to store input_graph.json and pp_net.json.
- The optimization is re-run from scratch inside the test (via conftest._build_job).
- Edge mapping is built by matching (from_bus, to_bus) topology.

Fixtures (from conftest.py)
───────────────────────────
- power_job:           Job after full optimization (model solved)
- pp_net:              pandapower net after runpp (ground truth)
- power_edge_mapping:  dict {(u, v, key) -> pp_line_idx}

Test Classes & Methods
──────────────────────

TestHyperCapVsPowerflow — Optimization vs. pandapower simulation
    test_optimization_completed
        Job has a graph and solved model (no crash during optimization).
    test_mapping_valid
        At least one graph edge was successfully mapped to a pandapower line.
    test_capacity_sufficient
        For expanded lines: optimized current capacity [kA] ≥ simulation
        current (±15%). Proves the expansion is large enough.
    test_non_expanded_lines_within_capacity
        Non-expanded lines must not be overloaded (loading ≤ 100%) in simulation.
        If violated: optimization missed a necessary expansion.
    test_non_expanded_current_within_max
        Non-expanded lines: actual current [kA] ≤ max_i_ka (±5%).
        Verifies the original line rating is sufficient without expansion.
    test_expanded_edges_were_actually_overloaded
        Sanity check (soft warning, never fails): expanded lines should have
        loading > 50% in simulation.
        If not: expansion might have been unnecessary.
    test_objective_reasonable
        Objective value is positive and < 1e12 (no numerical blow-up).

TestPowerReport — Informational comparison table (always passes)
    test_print_report
        Prints side-by-side table of simulation vs. optimization values
        per line (power MW, current kA, loading %, expansion MVA).
        Run with `pytest -v -s` to see output.
"""

import pandas as pd
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.validation]


class TestHyperCapVsPowerflow:

    RTOL_CURRENT = 0.15
    ATOL_POWER_MW = 0.01

    def test_optimization_completed(self, power_job):
        assert power_job.model is not None
        assert power_job.graph is not None

    def test_mapping_valid(self, power_edge_mapping):
        """Mapping must contain edges to compare."""
        assert len(power_edge_mapping) > 0

    def test_capacity_sufficient(self, power_job, pp_net, power_edge_mapping):
        """Optimized current capacity >= simulation current."""
        violations = []

        for (u, v, key), pp_idx in power_edge_mapping.items():
            data = power_job.graph[u][v][key]

            pp_i_ka = pp_net.res_line.loc[pp_idx, "i_ka"]
            opt_i_ka = data.get("line_i_expansion_ka", 0.0)

            if opt_i_ka <= 0 or pp_i_ka <= 0:
                continue

            if pp_i_ka > opt_i_ka * (1 + self.RTOL_CURRENT):
                violations.append({
                    "edge": f"({u}->{v})[{key}]",
                    "pp_idx": pp_idx,
                    "pp_i_ka": round(pp_i_ka, 4),
                    "opt_i_ka": round(opt_i_ka, 4),
                    "excess_%": round((pp_i_ka / opt_i_ka - 1) * 100, 1),
                })

        if violations:
            df = pd.DataFrame(violations)
            pytest.fail(
                f"{len(violations)} lines exceed optimized capacity:\n"
                f"{df.to_string(index=False)}"
            )

    def test_non_expanded_lines_within_capacity(self, power_job, pp_net, power_edge_mapping):
        """
        Lines NOT expanded by optimization should not be overloaded in simulation.
        If they are: the optimization missed a necessary expansion.
        """
        violations = []

        for (u, v, key), pp_idx in power_edge_mapping.items():
            data = power_job.graph[u][v][key]

            opt_mva = data.get("line_s_expansion_mva", 0.0)
            if opt_mva > 0:
                continue  # expanded -> allowed to be overloaded in original sim

            loading = pp_net.res_line.loc[pp_idx, "loading_percent"]
            if loading > 100:
                violations.append({
                    "edge": f"({u}->{v})[{key}]",
                    "pp_idx": pp_idx,
                    "loading_%": round(loading, 1),
                })

        if violations:
            df = pd.DataFrame(violations)
            pytest.fail(
                f"{len(violations)} non-expanded lines overloaded "
                f"(optimization missed these?):\n{df.to_string(index=False)}"
            )

    def test_non_expanded_current_within_max(self, power_job, pp_net, power_edge_mapping):
        """Non-expanded lines: actual current should be within max_i_ka."""
        violations = []

        for (u, v, key), pp_idx in power_edge_mapping.items():
            data = power_job.graph[u][v][key]

            opt_mva = data.get("line_s_expansion_mva", 0.0)
            if opt_mva > 0:
                continue

            pp_i_ka = pp_net.res_line.loc[pp_idx, "i_ka"]
            max_i_ka = pp_net.line.loc[pp_idx, "max_i_ka"]

            if pp_i_ka > max_i_ka * 1.05:  # 5% tolerance
                violations.append({
                    "edge": f"({u}->{v})[{key}]",
                    "pp_i_ka": round(pp_i_ka, 4),
                    "max_i_ka": round(max_i_ka, 4),
                    "excess_%": round((pp_i_ka / max_i_ka - 1) * 100, 1),
                })

        if violations:
            df = pd.DataFrame(violations)
            pytest.fail(
                f"{len(violations)} non-expanded lines exceed max current:\n"
                f"{df.to_string(index=False)}"
            )

    def test_expanded_edges_were_actually_overloaded(self, power_job, pp_net, power_edge_mapping):
        """
        Sanity check: edges that optimization expanded SHOULD be the ones
        that are overloaded/near limit in simulation. Otherwise expansion was unnecessary.
        """
        expanded_not_needed = []

        for (u, v, key), pp_idx in power_edge_mapping.items():
            data = power_job.graph[u][v][key]

            opt_mva = data.get("line_s_expansion_mva", 0.0)
            if opt_mva <= 0:
                continue  # not expanded

            loading = pp_net.res_line.loc[pp_idx, "loading_percent"]
            # If loading < 50%, expansion seems unnecessary
            if loading < 50:
                expanded_not_needed.append({
                    "edge": f"({u}->{v})[{key}]",
                    "loading_%": round(loading, 1),
                    "opt_MVA": round(opt_mva, 3),
                })

        # This is a soft check (warning, not fail)
        if expanded_not_needed:
            import warnings
            df = pd.DataFrame(expanded_not_needed)
            warnings.warn(
                f"{len(expanded_not_needed)} expanded lines have low loading "
                f"(possibly unnecessary expansion):\n{df.to_string(index=False)}"
            )

    def test_objective_reasonable(self, power_job):
        """Objective should be positive and finite."""
        import pyomo.environ as pyo
        obj_val = pyo.value(power_job.model.objective)
        assert 0 < obj_val < 1e12


class TestPowerReport:
    """Prints comparison table (always passes)."""

    def test_print_report(self, power_job, pp_net, power_edge_mapping, capsys):
        records = []
        for (u, v, key), pp_idx in power_edge_mapping.items():
            data = power_job.graph[u][v][key]
            records.append({
                "edge": f"({u}->{v})",
                "sim_MW": round(abs(pp_net.res_line.loc[pp_idx, "p_from_mw"]), 3),
                "sim_kA": round(pp_net.res_line.loc[pp_idx, "i_ka"], 4),
                "sim_load%": round(pp_net.res_line.loc[pp_idx, "loading_percent"], 1),
                "opt_MVA": round(data.get("line_s_expansion_mva", 0.0), 3),
                "opt_kA": round(data.get("line_i_expansion_ka", 0.0), 4),
            })
        if records:
            df = pd.DataFrame(records)
            with capsys.disabled():
                print("\n" + "=" * 70)
                print("POWER: pandapower vs. hypercap")
                print("=" * 70)
                print(df.to_string(index=False))
                print(f"\nEdges compared: {len(records)}")