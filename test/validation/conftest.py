# test/validation/conftest.py

import sys
import json
from pathlib import Path

import networkx as nx
import pytest

# make `import test.conftest` work in standalone execution
sys.path.insert(0, str(Path(__file__).parents[2]))

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_or_skip(path: Path):
    if not path.exists():
        pytest.skip(f"Fixture not found: {path.name} — run save_validation_data first")
    return path


def _build_job(fixture_dir: Path):
    """Build a Job from saved fixtures, create model, and solve."""
    from hypercap.config.config import GridConfig
    from hypercap.job import Job
    from hypercap.optimization.model import create_model_from_graph
    from hypercap.workflow import run_pyomo_model

    graph_path = _load_or_skip(fixture_dir / "input_graph.json")
    data = json.loads(graph_path.read_text())
    G = nx.node_link_graph(data, edges="edges")

    config_path = fixture_dir / "config.toml"
    cfg = GridConfig.from_file(config_path) if config_path.exists() else GridConfig()

    from test.conftest import available_solver
    available = available_solver()
    if available is None:
        pytest.skip("No MIP solver (gurobi/scip) available")
    cfg.solver.name = available

    meta_path = fixture_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    job = Job(config=cfg, graph=G, n_load_cases=meta.get("n_load_cases", 1))
    create_model_from_graph(job)
    run_pyomo_model(job)

    return job


# ══════════════════════════════════════════════════════════════
# Power fixtures
# ══════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def power_job():
    fixture_dir = FIXTURES_DIR / "power"
    _load_or_skip(fixture_dir / "input_graph.json")
    return _build_job(fixture_dir)


@pytest.fixture(scope="session")
def pp_net():
    import pandapower as pp
    path = _load_or_skip(FIXTURES_DIR / "power" / "pp_net.json")
    net = pp.from_json(str(path))
    pp.runpp(net)
    return net


@pytest.fixture(scope="session")
def power_edge_mapping(power_job, pp_net):
    """
    Map graph power_line edges to pp_net.line indices by (from_bus, to_bus).
    Node format: (net_id, bus_idx) → extract bus_idx.
    """
    # Build lookup: (from_bus, to_bus) → line_idx (both directions)
    pp_lookup = {}
    for idx in pp_net.line.index:
        fb = int(pp_net.line.loc[idx, "from_bus"])
        tb = int(pp_net.line.loc[idx, "to_bus"])
        pp_lookup[(fb, tb)] = idx
        pp_lookup[(tb, fb)] = idx

    mapping = {}
    unmatched = []

    for u, v, key, data in power_job.graph.edges(keys=True, data=True):
        if data.get("type") != "power_line":
            continue

        # Extract bus index from node tuple
        bus_u = u[1] if isinstance(u, tuple) else u
        bus_v = v[1] if isinstance(v, tuple) else v

        pp_idx = pp_lookup.get((int(bus_u), int(bus_v)))
        if pp_idx is not None:
            mapping[(u, v, key)] = pp_idx
        else:
            unmatched.append((u, v, key))

    if unmatched:
        print(f"  ⚠ {len(unmatched)} power edges unmatched (of {len(mapping) + len(unmatched)})")

    assert len(mapping) > 0, (
        f"No power edges could be mapped! "
        f"Graph buses: {[(u[1], v[1]) for u, v, k, d in power_job.graph.edges(keys=True, data=True) if d.get('type') == 'power_line'][:5]}, "
        f"PP lines: {list(pp_lookup.keys())[:5]}"
    )

    return mapping


# ══════════════════════════════════════════════════════════════
# Pipe fixtures
# ══════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def pipe_job():
    fixture_dir = FIXTURES_DIR / "pipe"
    _load_or_skip(fixture_dir / "input_graph.json")
    return _build_job(fixture_dir)


@pytest.fixture(scope="session")
def pps_net():
    import pandapipes as pps
    path = _load_or_skip(FIXTURES_DIR / "pipe" / "pps_net.json")
    net = pps.from_json(str(path))
    pps.pipeflow(net)
    return net


@pytest.fixture(scope="session")
def pipe_edge_mapping(pipe_job, pps_net):
    """
    Map graph pipe edges to pps_net.pipe indices by (from_junction, to_junction).
    Node format: (net_id, junction_idx) → extract junction_idx.
    """
    pps_lookup = {}
    for idx in pps_net.pipe.index:
        fj = int(pps_net.pipe.loc[idx, "from_junction"])
        tj = int(pps_net.pipe.loc[idx, "to_junction"])
        pps_lookup[(fj, tj)] = idx
        pps_lookup[(tj, fj)] = idx

    mapping = {}
    unmatched = []

    for u, v, key, data in pipe_job.graph.edges(keys=True, data=True):
        if data.get("type") not in ("liquid_pipe", "gas_pipe"):
            continue

        junc_u = u[1] if isinstance(u, tuple) else u
        junc_v = v[1] if isinstance(v, tuple) else v

        pps_idx = pps_lookup.get((int(junc_u), int(junc_v)))
        if pps_idx is not None:
            mapping[(u, v, key)] = pps_idx
        else:
            unmatched.append((u, v, key))

    if unmatched:
        print(f"  ⚠ {len(unmatched)} pipe edges unmatched (of {len(mapping) + len(unmatched)})")

    assert len(mapping) > 0, (
        f"No pipe edges could be mapped! "
        f"Graph junctions: {[(u[1], v[1]) for u, v, k, d in pipe_job.graph.edges(keys=True, data=True) if d.get('type') in ('liquid_pipe', 'gas_pipe')][:5]}, "
        f"PPS pipes: {list(pps_lookup.keys())[:5]}"
    )

    return mapping


# ══════════════════════════════════════════════════════════════
# Coupled fixtures
# ══════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def coupled_job():
    fixture_dir = FIXTURES_DIR / "coupled"
    _load_or_skip(fixture_dir / "input_graph.json")
    return _build_job(fixture_dir)


@pytest.fixture(scope="session")
def coupled_pp_net():
    import pandapower as pp
    path = _load_or_skip(FIXTURES_DIR / "coupled" / "pp_net.json")
    net = pp.from_json(str(path))
    pp.runpp(net)
    return net


@pytest.fixture(scope="session")
def coupled_pps_net():
    import pandapipes as pps
    path = _load_or_skip(FIXTURES_DIR / "coupled" / "pps_net.json")
    net = pps.from_json(str(path))
    pps.pipeflow(net)
    return net


@pytest.fixture(scope="session")
def coupled_power_edge_mapping(coupled_job, coupled_pp_net):
    pp_lookup = {}
    for idx in coupled_pp_net.line.index:
        fb = int(coupled_pp_net.line.loc[idx, "from_bus"])
        tb = int(coupled_pp_net.line.loc[idx, "to_bus"])
        pp_lookup[(fb, tb)] = idx
        pp_lookup[(tb, fb)] = idx

    mapping = {}
    for u, v, key, data in coupled_job.graph.edges(keys=True, data=True):
        if data.get("type") != "power_line":
            continue
        bus_u = u[1] if isinstance(u, tuple) else u
        bus_v = v[1] if isinstance(v, tuple) else v
        pp_idx = pp_lookup.get((int(bus_u), int(bus_v)))
        if pp_idx is not None:
            mapping[(u, v, key)] = pp_idx

    assert len(mapping) > 0
    return mapping


@pytest.fixture(scope="session")
def coupled_pipe_edge_mapping(coupled_job, coupled_pps_net):
    pps_lookup = {}
    for idx in coupled_pps_net.pipe.index:
        fj = int(coupled_pps_net.pipe.loc[idx, "from_junction"])
        tj = int(coupled_pps_net.pipe.loc[idx, "to_junction"])
        pps_lookup[(fj, tj)] = idx
        pps_lookup[(tj, fj)] = idx

    mapping = {}
    for u, v, key, data in coupled_job.graph.edges(keys=True, data=True):
        if data.get("type") not in ("liquid_pipe", "gas_pipe"):
            continue
        junc_u = u[1] if isinstance(u, tuple) else u
        junc_v = v[1] if isinstance(v, tuple) else v
        pps_idx = pps_lookup.get((int(junc_u), int(junc_v)))
        if pps_idx is not None:
            mapping[(u, v, key)] = pps_idx

    assert len(mapping) > 0
    return mapping