"""Shared test fixtures for hypercap tests.

Tier layout:
    test/unit/        — fast tests, no real solver runs
    test/integration/ — multi-stage pipeline tests incl. real solves (slow-marked)
    test/validation/  — optimization-vs-simulation comparisons on fixture grids
"""

import pytest
import networkx as nx
from dataclasses import dataclass, field
from unittest.mock import MagicMock


# ══════════════════════════════════════════════════════════════
# Solver selection (tests must run with gurobi, scip or neither)
# ══════════════════════════════════════════════════════════════

def _solver_actually_solves(name):
    """Check that a solver is installed AND can solve a trivial model.

    Guards against Pyomo version differences in ``available()`` semantics
    and against 'Gurobi installed but license invalid', which only
    fails at solve time.
    """
    import pyomo.environ as pyo

    if name == "gurobi":
        factory_kwargs = {"solver_io": "python"}
    else:
        factory_kwargs = {"solver_io": "python"} if name == "scip" else {}

    try:
        solver = pyo.SolverFactory(name, **factory_kwargs)
        if not solver.available(exception_flag=False):
            return False
        m = pyo.ConcreteModel()
        m.x = pyo.Var(domain=pyo.NonNegativeReals)
        m.objective = pyo.Objective(expr=m.x, sense=pyo.minimize)
        result = solver.solve(m)
        return str(result.solver.termination_condition) == "optimal"
    except Exception:
        return False


def available_solver():
    """Return the first available MIP solver name, or None.

    A solver counts as available only if it can actually solve a trivial
    model (catches missing licenses, e.g. size-limited Gurobi).
    """
    for name in ("gurobi", "scip", "scip_direct"):
        if _solver_actually_solves(name):
            return name
    return None


def pytest_collection_modifyitems(config, items):
    """Skip solver-dependent slow tests when no MIP solver is installed."""
    if available_solver() is not None:
        return
    skip = pytest.mark.skip(reason="No MIP solver (gurobi/scip) available")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


# ══════════════════════════════════════════════════════════════
# Config mock (single definition — matches GridConfig structure)
# ══════════════════════════════════════════════════════════════

@dataclass
class MockLiquidConfig:
    rel_press_limit_Pa_per_m: float = 250.0


@dataclass
class MockGasConfig:
    R_GAS: float = 518.0
    Z: float = 0.95


@dataclass
class MockHydraulicConfig:
    max_flow_velocity_m_per_s: float = 20.0
    liquid: MockLiquidConfig = field(default_factory=MockLiquidConfig)
    gas: MockGasConfig = field(default_factory=MockGasConfig)

    @property
    def MAX_DP2_PER_M_BAR2(self):
        return 0.001


@dataclass
class MockThermalConfig:
    delta_T_K: float = 30.0
    heat_pump_cop: float = 2.5


@dataclass
class MockElectricalConfig:
    voltage_level_kv: float = 20.0


@dataclass
class MockConfig:
    """Superset of all mock-config variants previously spread over
    conftest.py and test_result_handling.py."""
    thermal: MockThermalConfig = field(default_factory=MockThermalConfig)
    electrical: MockElectricalConfig = field(default_factory=MockElectricalConfig)
    hydraulic: MockHydraulicConfig = field(default_factory=MockHydraulicConfig)

    @property
    def MAX_DP_PER_M(self):
        return self.hydraulic.liquid.rel_press_limit_Pa_per_m

    @property
    def MAX_DP2_PER_M_BAR2(self):
        return self.hydraulic.MAX_DP2_PER_M_BAR2

    @property
    def Z(self):
        return self.hydraulic.gas.Z

    @property
    def R_GAS(self):
        return self.hydraulic.gas.R_GAS


@pytest.fixture
def mock_config():
    """Mock config matching GridConfig structure."""
    return MockConfig()


# ══════════════════════════════════════════════════════════════
# Test graph fixtures
# ══════════════════════════════════════════════════════════════

@pytest.fixture
def simple_multigraph():
    """
    Small MultiGraph with 4 nodes in EPSG:4647 (UTM-like coords around Kassel).
    Two networks (0 and 1) with one interconnection edge.

    Layout:
        (0, "A") --- (0, "B")
              |   (ic)   |
        (1, "C") --- (1, "D")
    """
    G = nx.MultiGraph()

    # Nodes: (net_id, name) with coordinates in EPSG:4647
    nodes = {
        (0, "A"): {"lat": 5690000.0, "lon": 32550000.0},
        (0, "B"): {"lat": 5690000.0, "lon": 32550500.0},
        (1, "C"): {"lat": 5689500.0, "lon": 32550000.0},
        (1, "D"): {"lat": 5689500.0, "lon": 32550500.0},
    }
    for node_id, attrs in nodes.items():
        G.add_node(node_id, **attrs)

    # Edges with typical attributes
    G.add_edge((0, "A"), (0, "B"), key=0, **{
        "type": "liquid_pipe",
        "fluid": "water",
        "pipe_diameter_expanded_m": 0.1,
        "pipe_diameter_expansion_m": 0.1,
        "discrete_diameter_m": 0.1,
        "line_i_expansion_ka": 0.0,
        "line_s_expansion_mva": 0.0,
        "ic_p_mw": 0.0,
        "capacity_expansion_mw": 2.5,
        "rho": 980.0,
        "cp": 4180.0,
        "pipe_mu_Pa_s": 0.001,
        "pipe_friction_mm": 0.1,
        "lhv": 0.0,
    })

    G.add_edge((1, "C"), (1, "D"), key=0, **{
        "type": "power_line",
        "fluid": None,
        "pipe_diameter_expanded_m": 0.0,
        "pipe_diameter_expansion_m": 0.0,
        "discrete_diameter_m": 0.0,
        "line_i_expansion_ka": 0.35,
        "line_s_expansion_mva": 7.0,
        "ic_p_mw": 0.0,
        "capacity_expansion_mw": 7.0,
        "rho": 0.0,
        "cp": 0.0,
        "pipe_mu_Pa_s": 0.0,
        "pipe_friction_mm": 0.0,
        "lhv": 0.0,
    })

    # Interconnection edge (crosses nets)
    G.add_edge((0, "B"), (1, "D"), key=0, **{
        "type": "interconnection",
        "fluid": None,
        "pipe_diameter_expanded_m": 0.0,
        "pipe_diameter_expansion_m": 0.0,
        "discrete_diameter_m": 0.0,
        "line_i_expansion_ka": 0.0,
        "line_s_expansion_mva": 0.0,
        "ic_p_mw": 1.5,
        "capacity_expansion_mw": 1.5,
        "rho": 0.0,
        "cp": 0.0,
        "pipe_mu_Pa_s": 0.0,
        "pipe_friction_mm": 0.0,
        "lhv": 0.0,
    })

    return G


@pytest.fixture
def simple_graph_wgs84():
    """Simple graph already in EPSG:4326 (WGS84), no transformation needed."""
    G = nx.MultiGraph()

    G.add_node("A", lat=51.31, lon=9.47)
    G.add_node("B", lat=51.32, lon=9.48)
    G.add_node("C", lat=51.31, lon=9.49)

    G.add_edge("A", "B", key=0, **{
        "type": "liquid_pipe", "fluid": "water",
        "discrete_diameter_m": 0.08,
        "capacity_expansion_mw": 1.2,
        "ic_p_mw": 0.0,
        "line_i_expansion_ka": 0.0,
    })
    G.add_edge("B", "C", key=0, **{
        "type": "liquid_pipe", "fluid": "water",
        "discrete_diameter_m": 0.15,
        "capacity_expansion_mw": 3.4,
        "ic_p_mw": 0.0,
        "line_i_expansion_ka": 0.0,
    })

    return G


@pytest.fixture
def mock_job(simple_multigraph):
    """Mock Job object for unit tests."""
    job = MagicMock()
    job.graph = simple_multigraph
    job.config = MockConfig()
    job.results = {}
    job.log = MagicMock()

    def store_result(name, value):
        job.results[name] = value
    job.store_result = store_result

    return job


# ══════════════════════════════════════════════════════════════
# Synthetic optimization graphs (solver-free model-building tests)
#
# Attribute keys follow optimization/graph.py exactly:
#   power nodes: p_mw, q_mvar (lists per loadcase), vn_kv, type ("slack"/"pq"), carrier "power"
#   power edges: max_i_ka, length_km, carrier "power", type "power_line"
#   pipe nodes:  mdot_kg_per_s (list per loadcase), pn_bar, tfluid_k, height_m,
#                type ("slack"/"pq"), carrier "liquid"/"gas", fluid
#   pipe edges:  diameter_m, capacity_kg_per_s, length_km, friction_mm,
#                carrier "liquid"/"gas", type f"{carrier}_pipe", fluid,
#                rho, mu, cp, lhv
#   IC edges:    type "interconnection", ic_type, current/max capacities,
#                eta, eta_th, power_sign, net indices, chp_group
# ══════════════════════════════════════════════════════════════

def _power_node(net_idx, bus_idx, p_mw, q_mvar, vn_kv=20.0, slack=False, lat=51.0, lon=9.0):
    return (net_idx, bus_idx), {
        "p_mw": p_mw, "q_mvar": q_mvar, "vn_kv": vn_kv,
        "type": "slack" if slack else "pq", "carrier": "power",
        "lat": lat, "lon": lon,
    }


def _liquid_node(net_idx, jct_idx, mdot, pn_bar=3.0, tfluid_k=363.15, height_m=0.0,
                 slack=False, fluid="water", lat=51.0, lon=9.0):
    return (net_idx, jct_idx), {
        "mdot_kg_per_s": mdot, "pn_bar": pn_bar, "tfluid_k": tfluid_k,
        "height_m": height_m, "type": "slack" if slack else "pq",
        "carrier": "liquid", "fluid": fluid,
        "lat": lat, "lon": lon,
    }


def _liquid_edge(length_km=0.1, diameter_m=0.08, capacity_kg_per_s=1.5,
                  friction_mm=0.1, fluid="water"):
    return {"type": f"liquid_pipe", "carrier": "liquid", "fluid": fluid,
            "length_km": length_km, "diameter_m": diameter_m,
            "capacity_kg_per_s": capacity_kg_per_s,
            "friction_mm": friction_mm, "relative_roughness": 0.00125,
            "rho": 980.0, "mu": 0.001, "cp": 4180.0, "lhv": 0.0,
            "avg_temp": 363.15}


def _ic_edge_attrs(
    ic_type="grid_connection", current_capacity_mw=0.0,
    max_capacity_mw=1.0, current_capacity_kg_per_s=0.0,
    max_capacity_kg_per_s=1.0, eta=1.0, eta_th=None, lhv=0.0,
    cp=4180.0, power_sign=1.0, power_net_idx=0, fluid_net_idx=1,
    fluid="water", chp_group=None,
):
    return {
        "type": "interconnection", "ic_type": ic_type,
        "current_capacity_mw": current_capacity_mw,
        "max_capacity_mw": max_capacity_mw,
        "current_capacity_kg_per_s": current_capacity_kg_per_s,
        "max_capacity_kg_per_s": max_capacity_kg_per_s,
        "eta": eta, "eta_th": eta_th if eta_th is not None else 0.0,
        "lhv": lhv, "cp": cp,
        "power_sign": power_sign, "power_net_idx": power_net_idx,
        "fluid_net_idx": fluid_net_idx, "carrier": "power to liquid",
        "fluid": fluid, "chp_group": chp_group,
    }


@pytest.fixture
def synthetic_power_graph():
    """3-bus power graph: 1 slack + 2 pq buses, 2 lines, 2 loadcases.

    Layout:  slack(0,0) -- pq(0,1) -- pq(0,2)
    """
    G = nx.MultiDiGraph()
    for node, attrs in (
        _power_node(0, 0, [0.0, 0.0], [0.0, 0.0], slack=True, lat=51.30, lon=9.40),
        _power_node(0, 1, [0.05, 0.08], [0.01, 0.02], lat=51.31, lon=9.41),
        _power_node(0, 2, [0.04, 0.06], [0.01, 0.015], lat=51.32, lon=9.42),
    ):
        G.add_node(node, **attrs)

    G.add_edge((0, 0), (0, 1), key=0, max_i_ka=0.35, length_km=1.0)
    G.add_edge((0, 1), (0, 2), key=0, max_i_ka=0.35, length_km=0.5)
    for _, _, d in G.edges(data=True):
        d.update({"type": "power_line", "carrier": "power"})
    return G


@pytest.fixture
def synthetic_pipe_graph():
    """3-junction liquid graph: 1 slack + 2 pq junctions, 2 pipes, 2 loadcases.

    Layout:  slack(1,0) -- pq(1,1) -- pq(1,2)
    """
    G = nx.MultiDiGraph()
    for node, attrs in (
        _liquid_node(1, 0, [0.0, 0.0], slack=True, lat=51.30, lon=9.40),
        _liquid_node(1, 1, [-0.5, -0.8], lat=51.31, lon=9.41),
        _liquid_node(1, 2, [-0.4, -0.6], lat=51.32, lon=9.42),
    ):
        G.add_node(node, **attrs)

    G.add_edge((1, 0), (1, 1), key=0, **_liquid_edge(0.1, 0.08, 1.5))
    G.add_edge((1, 1), (1, 2), key=0, **_liquid_edge(0.2, 0.10, 2.5))
    return G


@pytest.fixture
def synthetic_coupled_graph():
    """Power + liquid nets joined by one IC edge (grid_connection), 2 loadcases.

    Power (net 0): slack(0,0)-pq(0,1)-pq(0,2)
    Water (net 1): slack(1,0)-(1,1)-(1,2)
    IC: pq(0,2) -> (1,2), grid_connection, finite bounds.
    """
    G = nx.MultiDiGraph()

    for node, attrs in (
        _power_node(0, 0, [0.0, 0.0], [0.0, 0.0], slack=True, lat=51.30, lon=9.40),
        _power_node(0, 1, [0.05, 0.08], [0.01, 0.02], lat=51.31, lon=9.41),
        _power_node(0, 2, [0.04, 0.06], [0.01, 0.015], lat=51.32, lon=9.42),
    ):
        G.add_node(node, **attrs)
    G.add_edge((0, 0), (0, 1), key=0, max_i_ka=0.35, length_km=1.0,
               type="power_line", carrier="power")
    G.add_edge((0, 1), (0, 2), key=0, max_i_ka=0.35, length_km=0.5,
               type="power_line", carrier="power")

    for node, attrs in (
        _liquid_node(1, 0, [0.0, 0.0], slack=True, lat=51.30, lon=9.40),
        _liquid_node(1, 1, [-0.5, -0.8], lat=51.31, lon=9.41),
        _liquid_node(1, 2, [-0.4, -0.6], lat=51.32, lon=9.42),
    ):
        G.add_node(node, **attrs)
    G.add_edge((1, 0), (1, 1), key=0, **_liquid_edge(0.1, 0.08, 1.5))
    G.add_edge((1, 1), (1, 2), key=0, **_liquid_edge(0.2, 0.10, 2.5))

    G.add_edge((0, 2), (1, 2), key=0, **_ic_edge_attrs(
        ic_type="grid_connection",
        current_capacity_mw=0.0, max_capacity_mw=2.0,
        current_capacity_kg_per_s=0.0, max_capacity_kg_per_s=2.0,
        eta=1.0, power_net_idx=0, fluid_net_idx=1,
    ))
    return G


@pytest.fixture
def model_job():
    """Factory fixture: build a real Job for model-building tests.

    Usage: ``job = model_job(synthetic_coupled_graph, n_load_cases=2)``
    """
    from hypercap.job import Job
    from hypercap.config.config import GridConfig

    def _make(graph, n_load_cases=1, config=None):
        job = Job()
        job.graph = graph
        job.config = config or GridConfig()
        job.n_load_cases = n_load_cases
        return job

    return _make


# ══════════════════════════════════════════════════════════════
# Tiny real pandapower/pandapipes nets (shared by pipeline & graph tests)
# ══════════════════════════════════════════════════════════════

@pytest.fixture
def tiny_power_net():
    """3-bus LV power net: slack + 2 loads, 2 lines."""
    import pandapower as ppo

    net = ppo.create_empty_network()
    ppo.create_buses(net, nr_buses=3, vn_kv=0.4)
    ppo.create_ext_grid(net, bus=0)
    ppo.create_lines(net, from_buses=[0, 1], to_buses=[1, 2],
                     length_km=[0.01, 0.01], std_type="NAYY 4x50 SE")
    ppo.create_loads(net, buses=[1, 2], p_mw=[0.05, 0.05])
    return net


@pytest.fixture
def tiny_heat_net():
    """3-junction water net: ext_grid + 2 sinks, 2 pipes."""
    import pandapipes as ppi

    net = ppi.create_empty_network(fluid="water")
    ppi.create_junctions(net, nr_junctions=3, pn_bar=1.0, tfluid_k=323.15)
    ppi.create_ext_grid(net, junction=0, t_k=323.15, p_bar=2.0)
    ppi.create_pipes_from_parameters(
        net, from_junctions=[0, 1], to_junctions=[1, 2],
        length_km=[0.1, 0.1], diameter_m=[0.08, 0.08], k_mm=[0.1, 0.1],
    )
    ppi.create_sinks(net, junctions=[1, 2], mdot_kg_per_s=[0.5, 0.5])
    return net


@pytest.fixture
def tiny_gas_net():
    """3-junction hgas net: ext_grid + 2 sinks, 2 pipes.

    Mirrors :func:`tiny_heat_net` but with a gas fluid so the gas
    branches of the capacity/property helpers are exercised too.
    """
    import pandapipes as ppi

    net = ppi.create_empty_network(fluid="hgas")
    ppi.create_junctions(net, nr_junctions=3, pn_bar=1.0, tfluid_k=293.15)
    ppi.create_ext_grid(net, junction=0, t_k=293.15, p_bar=1.0)
    ppi.create_pipes_from_parameters(
        net, from_junctions=[0, 1], to_junctions=[1, 2],
        length_km=[0.1, 0.1], diameter_m=[0.08, 0.08], k_mm=[0.1, 0.1],
    )
    ppi.create_sinks(net, junctions=[1, 2], mdot_kg_per_s=[0.05, 0.05])
    return net


@pytest.fixture
def tiny_multinet(tiny_power_net, tiny_heat_net):
    """Two-net MultiNet with one explicit grid_connection IC."""
    import pandas as pd
    from hypercap.optimization.multinet import MultiNet
    from hypercap.optimization.interconnections import _setup_interconnections
    from hypercap.config.config import GridConfig

    mn = MultiNet()
    mn.add_net(tiny_power_net, index=0)
    mn.add_net(tiny_heat_net, index=1)

    df = pd.DataFrame([{
        "from_net": 0, "from_bus": 2,
        "to_net": 1, "to_bus": 2,
        "ic_type": "grid_connection",
        "current_capacity_mw": 0.0,
        "current_capacity_kg_per_s": 0.0,
        "max_capacity_mw": 0.2,
        "max_capacity_kg_per_s": 2.0,
    }])
    cfg = GridConfig()
    cfg.general.interconnection = True
    _setup_interconnections(mn, [tiny_power_net, tiny_heat_net], df, cfg)
    return mn


@pytest.fixture
def tiny_job():
    """A real Job with a real GridConfig for graph-building tests."""
    from hypercap.job import Job
    from hypercap.config.config import GridConfig

    job = Job()
    job.config = GridConfig()
    return job
