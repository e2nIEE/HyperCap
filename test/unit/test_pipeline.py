"""Unit tests for pipeline orchestration: run_full_job, solver dispatch,
and the interconnection wiring.

These tests run the real pipeline on tiny networks but *without* asserting on
optimization quality — they verify that the stages compose correctly:

- run.py::run_full_job       (public API, previously untested)
- workflow.py::run_pyomo_model (solver dispatch/options mapping)
- interconnections.py::_setup_interconnections (explicit df wiring + HP auto-matching)
"""
from __future__ import annotations

import pandas as pd
import numpy as np
import pyomo.environ as pyo
import pytest

import pandapower as ppo
import pandapipes as ppi

from hypercap.run import run_full_job
from hypercap.workflow import run_pyomo_model
from hypercap.optimization.multinet import MultiNet
from hypercap.optimization.interconnections import _setup_interconnections
from hypercap.config.config import GridConfig
from test.conftest import available_solver

# Resolved lazily (at test setup time, not import time) so a broken
# solver installation doesn't break collection of the whole module.
SOLVER = None


def _solver():
    global SOLVER
    if SOLVER is None:
        SOLVER = available_solver()
    return SOLVER


def skip_if_no_solver(func):
    """Mark a test as skipped when no MIP solver can actually solve."""
    return pytest.mark.skipif(
        _solver() is None, reason="No MIP solver (gurobi/scip) available"
    )(func)


# ══════════════════════════════════════════════════════════════
# The tiny power/heat net fixtures live in test/conftest.py
# (shared with test_graph_build.py).
# ══════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════
# run_full_job — public API smoke tests
# ══════════════════════════════════════════════════════════════

@pytest.mark.slow
@skip_if_no_solver
class TestRunFullJobSmoke:
    """run_full_job end-to-end on a single tiny net (each carrier)."""

    RTOL = 0.03

    @pytest.mark.parametrize("fixture_name", ["tiny_power_net", "tiny_heat_net"])
    def test_pipeline_completes_and_returns(self, request, fixture_name):
        net = request.getfixturevalue(fixture_name)
        job, df = run_full_job(
            net,
            use_default_loadcases=False,
            interconnection=False,
            solver=_solver(),
        )
        assert job.model is not None
        assert job.results.get("termination_condition") is not None
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_power_objective_finite(self, tiny_power_net):
        job, _ = run_full_job(
            tiny_power_net,
            use_default_loadcases=False,
            interconnection=False,
            solver=_solver(),
        )
        obj = pyo.value(job.model.objective)
        assert np.isfinite(obj)

    def test_single_net_no_interconnection(self, tiny_power_net):
        """Single net with interconnection=False must yield empty ICs."""
        job, _ = run_full_job(
            tiny_power_net,
            use_default_loadcases=False,
            interconnection=False,
            solver=_solver(),
        )
        mn_ic = getattr(job.model, "ic_eta", None)
        assert mn_ic is None or len(mn_ic) == 0

    def test_kwargs_reach_config(self, tiny_power_net):
        """kwargs like solver/min_diameter are applied to the config."""
        job, _ = run_full_job(
            tiny_power_net,
            use_default_loadcases=False,
            interconnection=False,
            solver=_solver(),
        )
        assert job.config.solver.name == _solver()


# ══════════════════════════════════════════════════════════════
# Solver dispatch — workflow.run_pyomo_model
# ══════════════════════════════════════════════════════════════

class TestSolverDispatch:
    """Option mapping per solver backend (mocked SolverFactory)."""

    def _make_job(self, monkeypatch, solver_name, captured):
        """Build a minimal job whose model solve is intercepted."""
        import pyomo.environ as pyo

        m = pyo.ConcreteModel()
        m.x = pyo.Var(domain=pyo.NonNegativeReals)
        m.objective = pyo.Objective(expr=m.x, sense=pyo.minimize)

        class FakeSolver:
            def __init__(self, *a, **k):
                self.options = {}
                captured.append(self)
            def solve(self, model, tee=False):
                class R:
                    class solver:  # noqa
                        status = "ok"
                        termination_condition = "optimal"
                return R()

        monkeypatch.setattr(pyo, "SolverFactory", lambda *a, **k: FakeSolver())

        from hypercap.job import Job

        job = Job()
        job.model = m
        cfg = GridConfig()
        cfg.solver.name = solver_name
        cfg.solver.tee = False
        job.config = cfg
        return job

    def test_options_differ_per_solver(self, monkeypatch):
        captured = []
        job = self._make_job(monkeypatch, "gurobi", captured)
        run_pyomo_model(job)
        opts_gurobi = dict(captured[0].options)
        assert "MIPGap" in opts_gurobi
        assert "TimeLimit" in opts_gurobi
        assert "FeasibilityTol" in opts_gurobi

        captured.clear()
        job2 = self._make_job(monkeypatch, "scip", captured)
        run_pyomo_model(job2)
        opts_scip = dict(captured[0].options)
        assert "limits/gap" in opts_scip
        assert "numerics/feastol" in opts_scip
        assert "MIPGap" not in opts_scip

    def test_result_metadata_stored(self, monkeypatch):
        captured = []
        job = self._make_job(monkeypatch, "gurobi", captured)
        run_pyomo_model(job)
        assert job.results["termination_condition"] == "optimal"
        assert job.results["solver_status"] == "ok"

    def test_missing_model_raises(self):
        from hypercap.job import Job
        job = Job()
        job.model = None
        with pytest.raises(ValueError, match="no model"):
            run_pyomo_model(job)


# ══════════════════════════════════════════════════════════════
# run_full_job with a mocked solver — full pipeline, no MIP backend
# ══════════════════════════════════════════════════════════════

@pytest.fixture
def mock_solve(monkeypatch):
    """Replace run_pyomo_model with a stub that stamps zero values.

    All model variables are set to 0 so the postprocessing stages
    (get_results_df / cost breakdown / reinforcement measures) run on
    a fully valued model without any MIP solver.
    """
    import hypercap.run as run_mod

    def _fake_run_pyomo_model(job):
        for var in job.model.component_objects(pyo.Var, active=True):
            for idx in var:
                var[idx].set_value(0.0)
        job.results["termination_condition"] = "optimal"
        job.results["solver_status"] = "ok"
        job.log("Pyomo model solved. Status: ok, Termination: optimal")
        return job.model, None

    monkeypatch.setattr(run_mod, "run_pyomo_model", _fake_run_pyomo_model)
    return _fake_run_pyomo_model


class TestRunFullJobMockedSolver:
    """End-to-end run_full_job with the solve step stubbed out."""

    def test_heat_net_pipeline_completes(self, tiny_heat_net, mock_solve):
        job, df = run_full_job(tiny_heat_net, use_default_loadcases=False)

        assert job.model is not None
        assert job.graph is not None
        assert job.results["termination_condition"] == "optimal"
        assert job.n_load_cases == 1  # no scaling columns → single case

        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(tiny_heat_net.pipe)
        assert "capacity_expansion_mw" in df.columns
        assert "cost_eur" in df.columns
        # all-zero solve → zero expansion and zero cost
        assert (df["capacity_expansion_mw"] == 0).all()
        assert (df["cost_eur"] == 0).all()

    def test_power_net_pipeline_completes(self, tiny_power_net, mock_solve):
        job, df = run_full_job(tiny_power_net, use_default_loadcases=False)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(tiny_power_net.line)
        lines_df = job.results["main_results"]["power_lines"]
        assert len(lines_df) == len(tiny_power_net.line)

    def test_coupled_nets_with_interconnection(self, tiny_power_net,
                                               tiny_heat_net, mock_solve):
        ic_df = pd.DataFrame([{
            "from_net": 0, "from_bus": 2,
            "to_net": 1, "to_bus": 2,
            "ic_type": "grid_connection",
            "max_capacity_mw": 0.2,
            "max_capacity_kg_per_s": 2.0,
        }])
        job, df = run_full_job(
            [tiny_power_net, tiny_heat_net],
            interconnections_df=ic_df,
            interconnection=True,
            use_default_loadcases=False,
        )
        # index is (u, v, key); IC edges cross net namespaces
        u_lvl = df.index.get_level_values(0)
        v_lvl = df.index.get_level_values(1)
        ic_edges = df[
            [u[0] != v[0] for u, v in zip(u_lvl, v_lvl)]
        ]
        assert len(ic_edges) == 1

    def test_kwargs_reach_config(self, tiny_heat_net, mock_solve):
        cfg = GridConfig()
        job, _ = run_full_job(
            tiny_heat_net,
            config=cfg,
            use_default_loadcases=True,
            min_diameter=0.05,
            solver="scip",
        )
        assert job.config is cfg
        assert cfg.hydraulic.min_diameter_m == 0.05
        assert cfg.solver.name == "scip"
        assert job.n_load_cases == 2  # default loadcases

    def test_single_net_and_list_equivalent(self, tiny_power_net, mock_solve):
        job1, df1 = run_full_job(tiny_power_net, use_default_loadcases=False)
        job2, df2 = run_full_job([tiny_power_net], use_default_loadcases=False)
        pd.testing.assert_frame_equal(df1, df2)

    def test_job_log_populated(self, tiny_heat_net, mock_solve):
        job, _ = run_full_job(tiny_heat_net, use_default_loadcases=False)
        assert any("Results extracted" in entry for entry in job.logs)
        assert any("Graph created" in entry for entry in job.logs)


# ══════════════════════════════════════════════════════════════
# _setup_interconnections — explicit df + HP auto-matching
# ══════════════════════════════════════════════════════════════

def _cfg(interconnection=True, heatpumps=False):
    cfg = GridConfig()
    cfg.general.interconnection = interconnection
    cfg.general.heatpumps = heatpumps
    return cfg


class TestSetupInterconnections:

    def test_explicit_pairs_registered(self, tiny_power_net, tiny_heat_net):
        """Explicit from_net/from_bus→to_net/to_bus rows must be wired 1:1."""
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        df = pd.DataFrame([{
            "from_net": 0, "from_bus": 1,
            "to_net": 1, "to_bus": 1,
            "ic_type": "heat_pump",
            "max_capacity_mw": 2.0,
        }])
        _setup_interconnections(mn, [tiny_power_net, tiny_heat_net], df, _cfg())

        assert len(mn.interconnections) == 1
        row = mn.interconnections.loc[0]
        assert row["ic_type"] == "heat_pump"
        assert (row["from_net"], row["from_bus"]) == (0, 1)
        assert (row["to_net"], row["to_bus"]) == (1, 1)
        assert row["max_capacity_mw"] == 2.0

    @pytest.mark.slow
    @skip_if_no_solver
    def test_explicit_pair_ic_p_mw_flow_to_graph(self, tiny_power_net, tiny_heat_net):
        """Explicit pair: after graph setup, the IC edge must exist
        between corresponding nodes of the two nets with resolved eta."""
        df = pd.DataFrame([{
            "from_net": 0, "from_bus": 1,
            "to_net": 1, "to_bus": 1,
            "ic_type": "grid_connection",
            "max_capacity_mw": 2.0,
            # finite mass-flow capacity required (inf would propagate
            # into the model as an infinite coefficient)
            "max_capacity_kg_per_s": 10.0,
        }])
        job, _ = run_full_job(
            [tiny_power_net, tiny_heat_net],
            interconnections_df=df,
            interconnection=True,
            use_default_loadcases=False,
            solver=_solver(),
        )
        ic_edges = [
            (u, v, d) for u, v, d in job.graph.edges(data=True)
            if d.get("type") == "interconnection"
        ]
        assert len(ic_edges) == 1
        u, v, d = ic_edges[0]
        # edge crosses nets: power node (0, ...) ↔ heat node (1, ...)
        assert u[0] != v[0]
        assert sorted([u[0], v[0]]) == [0, 1]
        # NaN eta in the df resolves to 1.0 for grid_connection
        assert d["eta"] == 1.0
        assert d["power_net_idx"] == 0
        assert d["fluid_net_idx"] == 1

    def test_flag_off_registers_nothing(self, tiny_power_net, tiny_heat_net):
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        df = pd.DataFrame([{
            "from_net": 0, "from_bus": 1,
            "to_net": 1, "to_bus": 1,
        }])
        _setup_interconnections(mn, [tiny_power_net, tiny_heat_net], df, _cfg(interconnection=False))

        assert len(mn.interconnections) == 0

    def test_ic_types_use_config_defaults(self, tiny_power_net, tiny_heat_net):
        """eta NaN in df → config default per ic_type is applied later
        (initialize_interconnections); here we check the raw wiring keeps NaN."""
        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        df = pd.DataFrame([{
            "from_net": 0, "from_bus": 2,
            "to_net": 1, "to_bus": 2,
            "ic_type": "electrolyzer",
        }])
        _setup_interconnections(mn, [tiny_power_net, tiny_heat_net], df, _cfg())

        assert len(mn.interconnections) == 1
        assert mn.interconnections.loc[0, "ic_type"] == "electrolyzer"
        assert np.isnan(mn.interconnections.loc[0, "eta"])

    def test_heatpump_auto_matching(self, tiny_power_net, tiny_heat_net):
        """HP auto mode: bus.from_house ↔ junction.to_house matching creates
        decentralized_heat_pump interconnections."""
        from unittest.mock import MagicMock

        tiny_power_net.bus["from_house"] = [np.nan, 5.0, 7.0]
        tiny_heat_net.junction["to_house"] = [np.nan, 5.0, 7.0]

        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        _setup_interconnections(
            mn, [tiny_power_net, tiny_heat_net], None,
            _cfg(interconnection=False, heatpumps=True),
        )

        ic = mn.interconnections
        assert len(ic) == 2
        assert (ic["ic_type"] == "decentralized_heat_pump").all()
        # house 5: bus 1 → junction 1 ; house 7: bus 2 → junction 2
        pairs = set(zip(ic["from_bus"], ic["to_bus"]))
        assert pairs == {(1, 1), (2, 2)}

    def test_heatpump_auto_matching_capacity_from_sink(self, tiny_heat_net):
        """The HP max capacity must equal the sink mdot at the target junction."""
        tiny_power_net = ppo.create_empty_network()
        ppo.create_buses(tiny_power_net, nr_buses=2, vn_kv=0.4)
        tiny_power_net.bus["from_house"] = [np.nan, 3.0]
        tiny_heat_net.junction["to_house"] = [np.nan, 3.0, np.nan]

        mn = MultiNet()
        mn.add_net(tiny_power_net, index=0)
        mn.add_net(tiny_heat_net, index=1)

        _setup_interconnections(
            mn, [tiny_power_net, tiny_heat_net], None,
            _cfg(interconnection=False, heatpumps=True),
        )

        ic = mn.interconnections
        assert len(ic) == 1
        # sink at junction 1 has mdot 0.5
        assert ic.loc[0, "max_capacity_kg_per_s"] == pytest.approx(0.5)
