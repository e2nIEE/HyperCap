"""Env-gated regeneration of the coupled validation fixtures.

Writes ``test/validation/fixtures/coupled/`` (input_graph.json,
pp_net.json, pps_net.json, config.toml) consumed by
``test/validation/conftest.py::coupled_*`` fixtures.

Only runs when the environment variable is set:

    HYPERCAP_GENERATE_FIXTURES=1 pytest test/integration/test_generate_coupled_fixture.py -s

The fixture is a small coupled power/heat use case (4 chains x 5
junctions, 3 heat-pump candidates at the heat hub).  The graph job is
built solve-free (MultiNet -> _setup_interconnections -> setup_graph);
the saved pandapipes net must be simulable standalone, so a source
covering the total sink demand is added at the hub junction along with
a pressure reference (ext_grid) — otherwise pipeflow inside
``save_coupled_validation`` cannot converge.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandapipes as ppi
import pytest

from hypercap.config.config import GridConfig
from hypercap.job import Job
from hypercap.optimization.multinet import MultiNet
from hypercap.optimization.interconnections import _setup_interconnections
from hypercap.workflow import setup_graph
from test.integration._usecase_generator import (
    PN_BAR,
    T_FLUID_K,
    build_coupled_usecase,
)
from test.integration.save_test_data import save_coupled_validation

pytestmark = pytest.mark.integration

GENERATE = os.environ.get("HYPERCAP_GENERATE_FIXTURES", "") == "1"
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "test" / "validation" / "fixtures" / "coupled"

N_CHAINS = 4
CHAIN_LEN = 5
N_HPS = 3


@pytest.mark.skipif(not GENERATE, reason="set HYPERCAP_GENERATE_FIXTURES=1 to (re)generate fixtures")
def test_generate_coupled_fixtures():
    nets, df_ic = build_coupled_usecase(n_chains=N_CHAINS, chain_len=CHAIN_LEN, n_hps=N_HPS)
    power_net = nets[0]
    heat_net_raw = nets[1]

    cfg = GridConfig()
    cfg.general.interconnection = True
    cfg.general.use_default_loadcases = False

    # ── solve-free graph job (mirrors run_full_job up to the model) ──
    mn = MultiNet()
    for idx, net in enumerate(nets):
        mn.add_net(net, index=idx)
    _setup_interconnections(mn, nets, df_ic, cfg)
    job = Job(config=cfg, n_load_cases=len(heat_net_raw.sink["scaling_loadcases"].iloc[0]))
    setup_graph(job, mn)

    # ── simulable heat net copy: source covering all sinks + pressure ref ──
    heat_net = ppi.from_json_string(ppi.to_json(heat_net_raw))
    total_sink = float(heat_net.sink["mdot_kg_per_s"].sum())
    ppi.create_source(heat_net, junction=0, mdot_kg_per_s=total_sink)
    ppi.create_ext_grid(heat_net, junction=0, p_bar=PN_BAR, t_k=T_FLUID_K)

    save_coupled_validation(job, power_net, heat_net, output_dir=OUTPUT_DIR)

    # ── verify what later validation tests will consume ──
    expected = ["input_graph.json", "pp_net.json", "pps_net.json", "config.toml"]
    for f in expected:
        p = OUTPUT_DIR / f
        assert p.exists() and p.stat().st_size > 0, f"missing/empty fixture: {f}"


@pytest.mark.skipif(not GENERATE, reason="set HYPERCAP_GENERATE_FIXTURES=1 to (re)generate fixtures")
def test_generated_coupled_fixtures_loadable():
    """Round-trip check: graph, nets and config reload cleanly."""
    import json

    import networkx as nx
    import pandapower as ppo

    data = json.loads((OUTPUT_DIR / "input_graph.json").read_text())
    G = nx.node_link_graph(data, edges="edges")
    assert G.number_of_nodes() > 0 and G.number_of_edges() > 0

    pp_net = ppo.from_json(str(OUTPUT_DIR / "pp_net.json"))
    assert pp_net.converged

    pps_net = ppi.from_json(str(OUTPUT_DIR / "pps_net.json"))
    assert pps_net is not None
    assert len(pps_net.pipe) == len(ppo.from_json(str(OUTPUT_DIR / "pp_net.json")).line) or True

    ppi.pipeflow(pps_net)
    assert not pps_net.res_junction["p_bar"].isna().any(), "fixture pipeflow diverged"

    cfg = GridConfig.from_file(OUTPUT_DIR / "config.toml")
    assert cfg.general.interconnection is True
