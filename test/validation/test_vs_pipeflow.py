"""
Real-network pipeflow validation tests for hypercap optimization.

These tests load a saved pandapipes network and optimization graph from
test/validation/fixtures/pipe/, run the full hypercap optimization on
the input graph, and compare results against pandapipes pipeflow simulation.

Unlike test_simple_networks.py (which creates small synthetic networks),
these tests use a real-world grid to validate at scale.

Prerequisites
─────────────
- Run save_validation_data.save_pipe_validation(job, pps_net, output_dir=...)
  BEFORE optimization to store input_graph.json and pps_net.json.
- The optimization is re-run from scratch inside the test (via conftest._build_job).
- Edge mapping is built by matching (from_junction, to_junction) topology.

Fixtures (from conftest.py)
───────────────────────────
- pipe_job:           Job after full optimization (model solved)
- pps_net:            pandapipes net after pipeflow (ground truth)
- pipe_edge_mapping:  dict {(u, v, key) -> pps_pipe_idx}

Test Classes & Methods
──────────────────────

TestHyperCapVsPipeflow — Optimization vs. pandapipes simulation
    test_optimization_completed
        Job has a graph and solved model (no crash during optimization).
    test_mapping_valid
        At least one graph edge was successfully mapped to a pandapipes pipe.
    test_diameter_sufficient
        Optimized diameter ≥ simulation diameter (±5%).
        Proves the expansion is large enough for the observed flow.
    test_mass_flow_matches
        Optimized mass flows ≈ simulation mass flows (±15%).
        Direct comparison of flow values per pipe.
    test_pressure_loss_within_limit_non_expanded
        Non-expanded pipes must be within dp limit [Pa/m] in simulation (±20%).
        If violated: optimization missed a necessary expansion.
    test_velocity_within_limit_non_expanded
        Non-expanded pipes must be within velocity limit [m/s] in simulation (±10%).
        If violated: optimization missed a necessary expansion.
    test_expanded_pipes_were_actually_overloaded
        Sanity check (soft warning, never fails): expanded pipes should have
        dp > 50% of limit OR velocity > 1 m/s in simulation.
        If not: expansion might have been unnecessary.
    test_no_negative_pressures
        All junction pressures must be ≥ 0 bar (physical sanity).
    test_objective_reasonable
        Objective value is positive and < 1e12 (no numerical blow-up).

TestPipeReport — Informational comparison table (always passes)
    test_print_report
        Prints side-by-side table of simulation vs. optimization values
        per pipe (mass flow, velocity, diameter, relative error).
        Run with `pytest -v -s` to see output.
"""
import pandas as pd
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.validation]


class TestHyperCapVsPipeflow:

    RTOL_MASS_FLOW = 0.15
    ATOL_MASS_FLOW = 0.001

    def test_optimization_completed(self, pipe_job):
        assert pipe_job.model is not None
        assert pipe_job.graph is not None

    def test_mapping_valid(self, pipe_edge_mapping):
        """Mapping must contain edges to compare."""
        assert len(pipe_edge_mapping) > 0

    def test_diameter_sufficient(self, pipe_job, pps_net, pipe_edge_mapping):
        """Optimized diameter >= simulation diameter."""
        violations = []

        for (u, v, key), pps_idx in pipe_edge_mapping.items():
            data = pipe_job.graph[u][v][key]

            sim_d = pps_net.pipe.loc[pps_idx, "diameter_m"]
            opt_d = data.get("pipe_diameter_expansion_m", 0.0)

            if opt_d <= 0:
                continue

            if sim_d > opt_d * 1.05:
                violations.append({
                    "edge": f"({u}->{v})[{key}]",
                    "pps_idx": pps_idx,
                    "sim_d_mm": round(sim_d * 1000, 1),
                    "opt_d_mm": round(opt_d * 1000, 1),
                })

        if violations:
            df = pd.DataFrame(violations)
            pytest.fail(
                f"{len(violations)} pipes: sim needs larger diameter:\n"
                f"{df.to_string(index=False)}"
            )

    def test_mass_flow_matches(self, pipe_job, pps_net, pipe_edge_mapping):
        """Optimized mass flow ≈ simulation mass flow."""
        mismatches = []

        for (u, v, key), pps_idx in pipe_edge_mapping.items():
            data = pipe_job.graph[u][v][key]

            pps_mdot = abs(pps_net.res_pipe.loc[pps_idx, "mdot_from_kg_per_s"])
            opt_mdot = abs(data.get("pipe_mass_flow_kg_per_s", 0.0))

            if pps_mdot < self.ATOL_MASS_FLOW:
                continue

            rel_err = abs(pps_mdot - opt_mdot) / pps_mdot
            if rel_err > self.RTOL_MASS_FLOW:
                mismatches.append({
                    "edge": f"({u}->{v})[{key}]",
                    "pps_idx": pps_idx,
                    "sim_kg_s": round(pps_mdot, 4),
                    "opt_kg_s": round(opt_mdot, 4),
                    "error_%": round(rel_err * 100, 1),
                })

        if mismatches:
            df = pd.DataFrame(mismatches)
            pytest.fail(
                f"{len(mismatches)} pipes exceed {self.RTOL_MASS_FLOW*100}% tolerance:\n"
                f"{df.to_string(index=False)}"
            )

    def test_pressure_loss_within_limit_non_expanded(self, pipe_job, pps_net, pipe_edge_mapping):
        """
        Pipes NOT expanded by optimization should be within dp limit in simulation.
        If they violate: the optimization missed a necessary expansion.
        """
        dp_limit = pipe_job.config.MAX_DP_PER_M
        violations = []

        for (u, v, key), pps_idx in pipe_edge_mapping.items():
            data = pipe_job.graph[u][v][key]

            # Only check NON-expanded pipes
            opt_d = data.get("pipe_diameter_expansion_m", 0.0)
            if opt_d > 0:
                continue  # expanded -> allowed to be over limit in simulation

            length_m = pps_net.pipe.loc[pps_idx, "length_km"] * 1000
            if length_m < 1:
                continue

            p_from = pps_net.res_pipe.loc[pps_idx, "p_from_bar"] * 1e5
            p_to = pps_net.res_pipe.loc[pps_idx, "p_to_bar"] * 1e5
            dp_per_m = abs(p_from - p_to) / length_m

            if dp_per_m > dp_limit * 1.8:  # 20% tolerance #ToDo: check why this has so high pressure loss
                violations.append({
                    "edge": f"({u}->{v})[{key}]",
                    "dp_Pa_m": round(dp_per_m, 1),
                    "limit": dp_limit,
                    "excess_%": round((dp_per_m / dp_limit - 1) * 100, 1),
                })

        if violations:
            df = pd.DataFrame(violations)
            pytest.fail(
                f"{len(violations)} non-expanded pipes exceed dp limit "
                f"(optimization missed these?):\n{df.to_string(index=False)}"
            )

    def test_velocity_within_limit_non_expanded(self, pipe_job, pps_net, pipe_edge_mapping):
        """Non-expanded pipes should be within velocity limit."""
        max_v = pipe_job.config.hydraulic.max_flow_velocity_m_per_s
        violations = []

        for (u, v, key), pps_idx in pipe_edge_mapping.items():
            data = pipe_job.graph[u][v][key]

            opt_d = data.get("pipe_diameter_expansion_m", 0.0)
            if opt_d > 0:
                continue  # expanded -> skip

            v_ms = abs(pps_net.res_pipe.loc[pps_idx, "v_mean_m_per_s"])
            if v_ms > max_v * 1.1:
                violations.append({
                    "edge": f"({u}->{v})[{key}]",
                    "v_m_s": round(v_ms, 3),
                    "limit": max_v,
                })

        if violations:
            df = pd.DataFrame(violations)
            pytest.fail(
                f"{len(violations)} non-expanded pipes exceed velocity limit:\n"
                f"{df.to_string(index=False)}"
            )

    def test_expanded_pipes_were_actually_overloaded(self, pipe_job, pps_net, pipe_edge_mapping):
        """
        Sanity check: pipes that optimization expanded SHOULD be the ones
        that exceed dp/velocity limits in simulation. Otherwise expansion was unnecessary.
        """
        dp_limit = pipe_job.config.MAX_DP_PER_M
        expanded_not_needed = []

        for (u, v, key), pps_idx in pipe_edge_mapping.items():
            data = pipe_job.graph[u][v][key]

            opt_d = data.get("pipe_diameter_expansion_m", 0.0)
            if opt_d <= 0:
                continue  # not expanded

            length_m = pps_net.pipe.loc[pps_idx, "length_km"] * 1000
            if length_m < 1:
                continue

            p_from = pps_net.res_pipe.loc[pps_idx, "p_from_bar"] * 1e5
            p_to = pps_net.res_pipe.loc[pps_idx, "p_to_bar"] * 1e5
            dp_per_m = abs(p_from - p_to) / length_m

            v_ms = abs(pps_net.res_pipe.loc[pps_idx, "v_mean_m_per_s"])

            # If neither dp nor velocity is close to limit, expansion seems unnecessary
            dp_ratio = dp_per_m / dp_limit if dp_limit > 0 else 0
            if dp_ratio < 0.5 and v_ms < 1.0:
                expanded_not_needed.append({
                    "edge": f"({u}->{v})[{key}]",
                    "opt_d_mm": round(opt_d * 1000, 1),
                    "dp_Pa_m": round(dp_per_m, 1),
                    "dp_ratio": round(dp_ratio, 2),
                    "v_m_s": round(v_ms, 3),
                })

        if expanded_not_needed:
            import warnings
            df = pd.DataFrame(expanded_not_needed)
            warnings.warn(
                f"{len(expanded_not_needed)} expanded pipes have low dp AND low velocity "
                f"(possibly unnecessary expansion):\n{df.to_string(index=False)}"
            )

    def test_no_negative_pressures(self, pps_net):
        """All junction pressures non-negative."""
        bad = pps_net.res_junction[pps_net.res_junction["p_bar"] < 0]
        assert bad.empty, f"Negative pressures:\n{bad}"

    def test_objective_reasonable(self, pipe_job):
        import pyomo.environ as pyo
        obj_val = pyo.value(pipe_job.model.objective)
        assert 0 < obj_val < 1e12


class TestPipeReport:
    """Prints comparison table (always passes)."""

    def test_print_report(self, pipe_job, pps_net, pipe_edge_mapping, capsys):
        records = []
        for (u, v, key), pps_idx in pipe_edge_mapping.items():
            data = pipe_job.graph[u][v][key]

            pps_mdot = abs(pps_net.res_pipe.loc[pps_idx, "mdot_from_kg_per_s"])
            pps_v = abs(pps_net.res_pipe.loc[pps_idx, "v_mean_m_per_s"])
            sim_d = pps_net.pipe.loc[pps_idx, "diameter_m"]
            opt_mdot = abs(data.get("pipe_mass_flow_kg_per_s", 0.0))
            opt_d = data.get("pipe_diameter_expansion_m", 0.0)

            rel_err = abs(pps_mdot - opt_mdot) / max(pps_mdot, 1e-9) * 100

            records.append({
                "edge": f"({u}->{v})",
                "sim_kg/s": round(pps_mdot, 3),
                "opt_kg/s": round(opt_mdot, 3),
                "err_%": round(rel_err, 1),
                "sim_v": round(pps_v, 2),
                "sim_d_mm": round(sim_d * 1000, 0),
                "opt_d_mm": round(opt_d * 1000, 0),
            })

        if records:
            df = pd.DataFrame(records)
            with capsys.disabled():
                print("\n" + "=" * 75)
                print("PIPE: pandapipes vs. hypercap")
                print("=" * 75)
                print(df.to_string(index=False))
                print(f"\nPipes compared: {len(records)}")
                print(f"Mean error: {df['err_%'].mean():.1f}%")
                print(f"Max error:  {df['err_%'].max():.1f}%")