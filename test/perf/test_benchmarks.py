"""Performance benchmarks (pytest-benchmark, marker ``perf``).

Runs on every PR via ``.github/workflows/run_perf.yml`` and compares
against the committed baseline ``test/perf/baseline_ubuntu.json``
(fail if > PERF_REGRESSION_THRESHOLD % slower, min statistic).

Benchmarks:

    bench_create_graph_from_multinet — cold graph build on the large
        coupled use case (8 chains x 25 buses => ~200 junctions per
        net); module caches are cleared between rounds so every round
        measures cache-miss rebuilds.

    bench_max_velocity_from_dp_per_m — velocity-fallback capacity
        computation (:func:`max_velocity_from_dp_per_m`, the scalar
        hot path of the liquid capacity branch in ``equations.py``)
        over the large use case pipe set with swept diameters.

Timings are machine-dependent: PR jobs compare two runs done on the
same runner class against a baseline produced there.
"""

from __future__ import annotations

import numpy as np
import pytest

from hypercap.job import Job
from hypercap.config.config import GridConfig
from hypercap.optimization.graph import create_graph_from_multinet
from hypercap.optimization.multinet import MultiNet
from hypercap.optimization.interconnections import _setup_interconnections
from hypercap.toolbox.equations import max_velocity_from_dp_per_m
from test.integration._usecase_generator import build_coupled_usecase

pytestmark = [pytest.mark.perf]

N_CHAINS = 8
CHAIN_LEN = 25
N_HPS = 5

# Fail the PR if the min statistic regresses by more than this fraction
PERF_REGRESSION_THRESHOLD = 0.30

_GRAPH_CACHES = (
    "_Q_REACTIVE_CACHE",
    "_MDOT_CACHE",
    "_BUSJ_TYPE_CACHE",
)


def _clear_graph_caches():
    from hypercap.optimization import graph as graph_mod

    for name in _GRAPH_CACHES:
        getattr(graph_mod, name).clear()
    graph_mod._call_lib_cached.cache_clear()


def _build_large_multinet():
    """Coupled large use case as a MultiNet with ICs wired, plus config."""
    nets, df_ic = build_coupled_usecase(n_chains=N_CHAINS, chain_len=CHAIN_LEN, n_hps=N_HPS)

    cfg = GridConfig()
    cfg.general.interconnection = True
    cfg.general.use_default_loadcases = False
    cfg.hydraulic.max_flow_velocity_m_per_s = 2.5

    mn = MultiNet()
    mn.add_net(nets[0], index=0)
    mn.add_net(nets[1], index=1)
    _setup_interconnections(mn, nets, df_ic, cfg)

    job = Job()
    job.config = cfg
    return mn, job


@pytest.fixture(scope="module")
def large_multinet():
    mn, job = _build_large_multinet()
    yield mn, job
    _clear_graph_caches()


def test_bench_create_graph_from_multinet(benchmark, large_multinet):
    mn, job = large_multinet

    def setup():
        _clear_graph_caches()
        return (), {}

    def run():
        return create_graph_from_multinet(mn, job)

    benchmark.pedantic(run, setup=setup, rounds=5, iterations=1)
    graph = create_graph_from_multinet(mn, job)
    assert graph.number_of_nodes() == 2 * (N_CHAINS * CHAIN_LEN) + 2
    assert graph.number_of_edges() > N_HPS


def test_bench_max_velocity_from_dp_per_m(benchmark, large_multinet):
    mn, _job = large_multinet
    heat_net = mn.nets[1]
    n_pipes = len(heat_net.pipe)

    diameters = 0.05 + 0.20 * np.random.default_rng(seed=42).random(n_pipes)
    dp_per_m = 100.0
    rho = 1000.0
    eta = 0.001
    k_mm = 0.05

    def run(d_arr, dp, r, e, k):
        return [max_velocity_from_dp_per_m(dp, d, r, e, k) for d in d_arr]

    def setup():
        return (diameters, dp_per_m, rho, eta, k_mm), {}

    # NOTE: pedantic swallows the return value; recompute once for the assertions
    benchmark.pedantic(run, setup=setup, rounds=5, iterations=1)
    velocities = run(diameters, dp_per_m, rho, eta, k_mm)
    valid = [v for v in velocities if v]
    assert len(valid) == n_pipes
    assert all(0.0 < v < 100.0 for v in valid)
