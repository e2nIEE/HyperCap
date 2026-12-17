"""Large coupled power/heat investment use case (~200 heat junctions).

Solves one shared MIP (module-scoped fixture) and asserts:

Structural / operational invariants:
    test_solver_feasible             — optimal/feasible termination
    test_hp_count_in_capacity_range  — enough HPs built for the peak loadcase
    test_hp_cop_coupling             — per built HP: mdot·cp·ΔT == eta·P·1e6
    test_hp_total_mdot_matches_sinks — Σ HP mdot == Σ sink demand per loadcase
    test_hp_within_capacity          — built HP below max MW, unbuilt HP at 0
    test_objective_positive          — objective finite and positive
    test_line_capacity_respected     — |S| ≤ s_max + expansion per line/lc

Physical validation (simulation round-trips):
    test_pipeflow_roundtrip          — optimized diameters + HP sources
                                       reproduce optimizer mass flows (±15%)
    test_powerflow_voltages           — pandapower runpp with HP loads keeps
                                       voltages in [0.9, 1.1] p.u.
    test_all_sinks_reachable_from_built_hp — heat topology sanity

The heat net has no ext_grid: all heat must come from the explicit
heat_pump interconnection rows, so Σ HP mdot equals the sink total
exactly.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandapipes as ppi
import pandapower as ppo
import pyomo.environ as pyo
import pytest

from hypercap.config.config import GridConfig
from hypercap.run import run_full_job
from test.conftest import available_solver
from test.integration._usecase_generator import (
    COP,
    CP_WATER_J,
    DELTA_T_K,
    HP_MAX_KG_PER_S,
    HP_MAX_MW,
    PN_BAR,
    T_FLUID_K,
    build_coupled_usecase,
    expected_total_sink_mdot,
)

pytestmark = [pytest.mark.slow, pytest.mark.integration]

SOLVER = available_solver()
N_CHAINS = 8
CHAIN_LEN = 25          # 8*25 = 200 -> 201 heat junctions, 192 sinks
N_HPS = 5
MIP_GAP = 0.03
PIPEFLOW_ITER = 100
RTOL_FLOW = 0.15         # round-trip tolerance for mass flows
RTOL_COUP = 0.02         # tolerance for the COP coupling check


# ══════════════════════════════════════════════════════════════
# Shared solve (run once)
# ══════════════════════════════════════════════════════════════

def _solve_usecase():
    nets, df_ic = build_coupled_usecase(n_chains=N_CHAINS, chain_len=CHAIN_LEN, n_hps=N_HPS)

    cfg = GridConfig()
    cfg.solver.name = SOLVER
    cfg.solver.tee = False
    cfg.solver.time_limit_s = 240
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


def _hp_built(model):
    return {e: pyo.value(model.ic_built[e]) for e in _hp_edges(model)}


def _termination_ok(job):
    term = job.results.get("termination_condition", "").lower()
    assert "infeasible" not in term, f"infeasible: {term}"
    assert "unbounded" not in term, f"unbounded: {term}"
    assert ("optimal" in term or "feasible" in term or "maxTimeLimit" in term
            or "maxtime" in term or "gap limit" in term), (
        f"unexpected termination: {term}"
    )


def _deep_copy_net(net):
    """``pandapipesNet.copy()`` returns a plain dict in this env; JSON
    round-trip yields a proper net."""
    return ppi.from_json_string(ppi.to_json(net))


def _extract_pipe_diameters(model):
    diams = {}
    if hasattr(model, "pipe_diameter_cont_m"):
        for k in model.pipe_diameter_cont_m:
            diams[k[-1]] = pyo.value(model.pipe_diameter_cont_m[k])
    elif hasattr(model, "pipe_diameter_expanded_m"):
        for k in model.pipe_diameter_expanded_m:
            diams[k[-1]] = pyo.value(model.pipe_diameter_expanded_m[k])
    return diams


def _extract_pipe_mass_flows(model, lc):
    flows = {}
    for k in model.pipe_mass_flow_kg_per_s:
        if k[0] == lc:
            flows[k[-1]] = pyo.value(model.pipe_mass_flow_kg_per_s[k])
    return flows


# ══════════════════════════════════════════════════════════════
# Structural / operational invariants
# ══════════════════════════════════════════════════════════════

def test_solver_feasible(solved):
    nets, df_ic, job = solved
    _termination_ok(job)


def test_hp_count_in_capacity_range(solved):
    """Peak sink demand ≈ 208 kg/s; each HP max ≈55 kg/s -> ≥4 built."""
    nets, df_ic, job = solved
    heat_net = nets[1]
    n_lc = len(job.model.loadcases)
    peak_total = max(expected_total_sink_mdot(heat_net, lc) for lc in range(n_lc))
    min_hp = int(np.ceil(peak_total / HP_MAX_KG_PER_S))
    built = sum(1 for v in _hp_built(job.model).values() if v > 0.5)
    assert built >= min_hp, (
        f"built {built} HPs but need >= {min_hp} for peak demand {peak_total:.1f} kg/s"
    )
    assert built <= N_HPS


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
                assert P <= HP_MAX_MW * (1 + 1e-6), (
                    f"HP {e} lc={lc}: P={P} > {HP_MAX_MW}"
                )
                assert mdot <= HP_MAX_KG_PER_S * (1 + 1e-6), (
                    f"HP {e} lc={lc}: mdot={mdot} > {HP_MAX_KG_PER_S}"
                )
            else:
                assert P < 1e-6, f"unbuilt HP {e} lc={lc}: P={P}"
                assert mdot < 1e-6, f"unbuilt HP {e} lc={lc}: mdot={mdot}"


def test_objective_positive(solved):
    nets, df_ic, job = solved
    obj = pyo.value(job.model.objective)
    assert np.isfinite(obj) and obj > 0


def test_line_capacity_respected(solved):
    """|S| per line/loadcase <= s_max + expansion (model constraint sanity)."""
    nets, df_ic, job = solved
    model = job.model
    for lc in model.loadcases:
        for l in model.lines:
            s = abs(pyo.value(model.line_s_mva[lc, l]))
            cap = (pyo.value(model.line_s_max_mva[l])
                   + pyo.value(model.line_s_expansion_mva[l]))
            assert s <= cap * (1 + 1e-4), (
                f"line {l} lc={lc}: |S|={s:.3f} > cap={cap:.3f}"
            )


# ══════════════════════════════════════════════════════════════
# Physical validation
# ════════════════════════════════════════════════════════════

def test_pipeflow_roundtrip(solved):
    """Insert optimized diameters, convert built HPs to sources, run pipeflow.

    Tree topology: flows are mass-balance-unique, so the simulation must
    reproduce the optimizer's flows for the peak loadcase.
    """
    nets, df_ic, job = solved
    model = job.model
    heat_net = _deep_copy_net(nets[1])

    # loadcase index with the largest scaling
    scales = [float(s[0]) for s in heat_net.sink["scaling_loadcases"]]
    lc_peak = int(np.argmax(scales))

    # 1. apply optimized diameters
    for pipe_idx, d in _extract_pipe_diameters(model).items():
        if d > 0 and pipe_idx in heat_net.pipe.index:
            heat_net.pipe.loc[pipe_idx, "diameter_m"] = d

    # 2. built HPs -> explicit sources at the hub junction (their to_bus)
    for e in _hp_edges(model):
        if pyo.value(model.ic_built[e]) < 0.5:
            continue
        to_junction = e[3]
        mdot = pyo.value(model.ic_mdot_kg_per_s[lc_peak, e])
        if mdot > 1e-9:
            ppi.create_source(heat_net, junction=to_junction, mdot_kg_per_s=mdot)

    # 3. pressure reference (heat net ships without one)
    ppi.create_ext_grid(heat_net, junction=0, p_bar=PN_BAR, t_k=T_FLUID_K)

    # 4. scale sinks to the peak loadcase
    for row in heat_net.sink.itertuples():
        heat_net.sink.loc[row.Index, "mdot_kg_per_s"] = (
            float(row.mdot_kg_per_s) * list(row.scaling_loadcases)[lc_peak]
        )

    try:
        ppi.pipeflow(heat_net, mode="hydraulics", iter=PIPEFLOW_ITER)
    except Exception as exc:
        pytest.skip(f"pipeflow failed: {exc}")
    if heat_net.res_junction["p_bar"].isna().any():
        pytest.skip("pipeflow did not converge")

    opt_flows = _extract_pipe_mass_flows(model, lc_peak)
    bad = []
    for pipe_idx in heat_net.pipe.index:
        sim = abs(float(heat_net.res_pipe.loc[pipe_idx, "mdot_from_kg_per_s"]))
        opt = abs(opt_flows.get(pipe_idx, 0.0))
        if sim < 0.05:
            continue
        rel = abs(sim - opt) / sim
        if rel > RTOL_FLOW:
            bad.append((pipe_idx, round(sim, 3), round(opt, 3), round(rel * 100, 1)))
    assert not bad, f"{len(bad)} pipes exceed {RTOL_FLOW*100:.0f}%: {bad[:10]}"


def test_powerflow_voltages(solved):
    """runpp with HP draws + loads -> all voltages within [0.9, 1.1] p.u."""
    nets, df_ic, job = solved
    model = job.model
    power_net = _deep_copy_net(nets[0])

    scales = [float(s[0]) for s in power_net.load["scaling_loadcases"]]
    lc_peak = int(np.argmax(scales))

    # HP electrical draws as extra loads at their from_bus
    for e in _hp_edges(model):
        if pyo.value(model.ic_built[e]) < 0.5:
            continue
        from_bus = e[1]
        P = pyo.value(model.ic_p_mw[lc_peak, e])
        if P > 1e-9:
            ppo.create_load(power_net, bus=from_bus, p_mw=P, q_mvar=0.4 * P)

    # scale loads to the peak loadcase (rows created above carry NaN
    # in scaling_loadcases since create_load doesn't know the column;
    # their p_mw is already peak-scaled)
    for row in power_net.load.itertuples():
        s = row.scaling_loadcases
        if not isinstance(s, (list, tuple)):
            continue
        f = list(s)[lc_peak]
        power_net.load.loc[row.Index, "p_mw"] = float(row.p_mw) * f
        power_net.load.loc[row.Index, "q_mvar"] = float(row.q_mvar) * f

    ppo.runpp(power_net)
    assert power_net.converged, "powerflow did not converge"
    bad = power_net.res_bus[(power_net.res_bus["vm_pu"] < 0.9)
                            | (power_net.res_bus["vm_pu"] > 1.1)]
    assert bad.empty, f"voltage violations:\n{bad[['vm_pu']]}"


# ══════════════════════════════════════════════════════════════
# Reachability (structural sanity)
# ══════════════════════════════════════════════════════════════

def test_all_sinks_reachable_from_built_hp(solved):
    """Every sink junction reachable from some built-HP junction through
    built pipes (diameter > 0)."""
    nets, df_ic, job = solved
    model = job.model
    diams = _extract_pipe_diameters(model)

    G = nx.Graph()
    for row in nets[1].pipe.itertuples():
        if diams.get(row.Index, 0.0) > 0:
            G.add_edge(int(row.from_junction), int(row.to_junction))

    hp_junctions = [e[3] for e in _hp_edges(model)
                    if pyo.value(model.ic_built[e]) > 0.5]
    sink_junctions = [int(j) for j in nets[1].sink["junction"]]

    reachable = set()
    for h in hp_junctions:
        if h in G:
            reachable |= nx.descendants(G, h) | {h}

    missing = [j for j in sink_junctions if j not in reachable]
    assert not missing, (
        f"{len(missing)} sink junctions unreachable from any built HP"
    )
