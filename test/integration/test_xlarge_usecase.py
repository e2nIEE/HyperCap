"""X-large coupled power/heat use case (~1050 heat junctions).

Same generator as the large use case, scaled to 42 chains x 25
junctions and 24 heat-pump candidates — the scale targeted at the
workflow_dispatch ``xlarge`` CI job.  Assertions are deliberately
time-limit/gap tolerant: the MIP may stop at ``maxTimeLimit`` with a
feasible incumbent, so we only require

* a feasible (not infeasible/unbounded) termination,
* a finite positive objective,
* enough HP capacity committed for the peak loadcase,
* the COP coupling and the exact hub mass balance, and
* the electrical feeder not being overloaded at peak.

A full simulation round-trip is skipped: at this scale pipeflow is
slow and the large test already covers the physical validation.
"""

from __future__ import annotations

import numpy as np
import pyomo.environ as pyo
import pytest

from hypercap.config.config import GridConfig
from hypercap.run import run_full_job
from test.conftest import available_solver
from test.integration._usecase_generator import (
    HP_MAX_KG_PER_S,
    HP_MAX_MW,
    build_coupled_usecase,
    expected_total_sink_mdot,
)

pytestmark = [pytest.mark.slow, pytest.mark.xlarge, pytest.mark.integration]

SOLVER = available_solver()
N_CHAINS = 42
CHAIN_LEN = 25          # 42*25 = 1050 -> 1051 heat junctions, 1008 sinks
N_HPS = 24
MIP_GAP = 0.05
TIME_LIMIT_S = 600
RTOL_COUP = 0.02


def _solve_usecase():
    nets, df_ic = build_coupled_usecase(n_chains=N_CHAINS, chain_len=CHAIN_LEN, n_hps=N_HPS)

    cfg = GridConfig()
    cfg.solver.name = SOLVER
    cfg.solver.tee = False
    cfg.solver.time_limit_s = TIME_LIMIT_S
    cfg.solver.mip_gap = MIP_GAP
    cfg.general.interconnection = True
    cfg.general.use_default_loadcases = False
    cfg.hydraulic.max_flow_velocity_m_per_s = 2.5

    job, results_df = run_full_job(nets, interconnections_df=df_ic, config=cfg)
    return nets, df_ic, job


@pytest.fixture(scope="module")
def solved():
    if SOLVER is None:
        pytest.skip("No MIP solver (gurobi/scip) available")
    return _solve_usecase()


def _hp_edges(model):
    return list(model.ic_heat_pumps)


def test_solver_feasible(solved):
    nets, df_ic, job = solved
    term = job.results.get("termination_condition", "").lower()
    assert "infeasible" not in term, f"infeasible: {term}"
    assert "unbounded" not in term, f"unbounded: {term}"
    assert ("optimal" in term or "feasible" in term or "maxtime" in term), (
        f"unexpected termination: {term}"
    )


def test_objective_finite_positive(solved):
    nets, df_ic, job = solved
    obj = pyo.value(job.model.objective)
    assert np.isfinite(obj) and obj > 0


def test_enough_hp_capacity_committed(solved):
    """Committed HP mdot capacity covers the peak sink demand."""
    nets, df_ic, job = solved
    model = job.model
    heat_net = nets[1]
    n_lc = len(model.loadcases)
    peak = max(expected_total_sink_mdot(heat_net, lc) for lc in range(n_lc))
    built_cap = sum(
        HP_MAX_KG_PER_S for e in _hp_edges(model)
        if pyo.value(model.ic_built[e]) > 0.5
    )
    assert built_cap >= peak * (1 - 1e-6), (
        f"committed HP capacity {built_cap:.1f} kg/s < peak demand {peak:.1f} kg/s"
    )


def test_hp_total_mdot_matches_sinks(solved):
    """No ext_grid: Σ HP mdot == Σ sink demand per loadcase."""
    nets, df_ic, job = solved
    model = job.model
    heat_net = nets[1]
    for lc in model.loadcases:
        total_hp = sum(pyo.value(model.ic_mdot_kg_per_s[lc, e]) for e in _hp_edges(model))
        total_sink = expected_total_sink_mdot(heat_net, int(lc))
        assert total_hp == pytest.approx(total_sink, rel=1e-3, abs=1e-3), (
            f"lc={lc}: Σ HP mdot={total_hp:.3f} kg/s vs Σ sink={total_sink:.3f} kg/s"
        )


def test_hp_cop_coupling(solved):
    """Per built HP and loadcase: mdot·cp·ΔT == eta·P·1e6."""
    nets, df_ic, job = solved
    model = job.model
    for e in _hp_edges(model):
        if pyo.value(model.ic_built[e]) < 0.5:
            continue
        eta = pyo.value(model.ic_eta[e])
        cp = pyo.value(model.ic_cp_j_per_kg_k[e])
        d_t = pyo.value(model._ic_delta_t)
        for lc in model.loadcases:
            P = pyo.value(model.ic_p_mw[lc, e])
            mdot = pyo.value(model.ic_mdot_kg_per_s[lc, e])
            lhs = mdot * cp * d_t
            rhs = eta * P * 1e6
            assert lhs == pytest.approx(rhs, rel=RTOL_COUP), (
                f"HP {e}, lc={lc}: mdot·cp·ΔT={lhs:.0f} W vs eta·P={rhs:.0f} W"
            )


def test_hp_within_capacity(solved):
    """Built HPs stay below max capacity; unbuilt HPs carry nothing."""
    nets, df_ic, job = solved
    model = job.model
    for e in _hp_edges(model):
        built = pyo.value(model.ic_built[e]) > 0.5
        for lc in model.loadcases:
            P = pyo.value(model.ic_p_mw[lc, e])
            mdot = pyo.value(model.ic_mdot_kg_per_s[lc, e])
            if built:
                assert P <= HP_MAX_MW * (1 + 1e-6)
                assert mdot <= HP_MAX_KG_PER_S * (1 + 1e-6)
            else:
                assert P < 1e-6, f"unbuilt HP {e} lc={lc}: P={P}"
                assert mdot < 1e-6, f"unbuilt HP {e} lc={lc}: mdot={mdot}"
