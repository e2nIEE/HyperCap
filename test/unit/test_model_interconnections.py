"""Unit tests for interconnections — IC model building (solver-free).

Covers:
- initialize_interconnections: technology categorization into sets,
  variables, parameters (capacity passthrough, max-capacity branches,
  coupling coefficients, delta_T param)
- add_edge_interconnection_constraints: component counts, type-dispatched
  coupling algebra (heat pump / electrolyzer / CHP power / CHP heat /
  grid / custom variants), Big-M build gating, one-IC rule, CHP group
  linking and CHP heat-edge constraints
- IC term integration into the power bus active-power injection constraint
"""
from __future__ import annotations

import math

import networkx as nx
import pyomo.environ as pyo
import pytest

from hypercap.config.config import GridConfig
from hypercap.optimization.interconnections import (
    add_edge_interconnection_constraints,
    initialize_interconnections,
)
from hypercap.optimization.pandapower2model import (
    add_power_grid_constraints_to_model,
    add_power_grid_elements_to_model,
)

CP = 4180.0
DT = 30.0
LHV = 120e6
IC = (0, 0, 1, 0, 0)  # single IC edge key: (net, bus, net, bus, key)


def _ic_attrs(**overrides):
    """Default IC edge attributes, GridConfig-consistent."""
    attrs = {
        "type": "interconnection", "ic_type": "grid_connection",
        "current_capacity_mw": 0.0, "max_capacity_mw": 1.0,
        "current_capacity_kg_per_s": 0.0, "max_capacity_kg_per_s": 1.0,
        "eta": 1.0, "eta_th": 0.0, "lhv": 0.0, "cp": CP,
        "power_sign": 1.0, "power_net_idx": 0, "fluid_net_idx": 1,
        "fluid": "water", "chp_group": None,
    }
    attrs.update(overrides)
    return attrs


def _ic_graph(attrs):
    """Graph with one power node, one liquid node, one IC edge."""
    G = nx.MultiDiGraph()
    G.add_node((0, 0), type="slack", carrier="power", vn_kv=20.0,
               p_mw=[0.0, 0.0], q_mvar=[0.0, 0.0], lat=51.0, lon=9.0)
    G.add_node((1, 0), type="slack", carrier="liquid", fluid="water",
               mdot_kg_per_s=[0.0, 0.0], pn_bar=3.0, tfluid_k=363.15,
               height_m=0.0, lat=51.0, lon=9.0)
    G.add_edge((0, 0), (1, 0), key=0, **attrs)
    return G


def _ic_model(attrs, n_loadcases=2, delta_T_K=DT, with_constraints=True, cfg=None):
    m = pyo.ConcreteModel()
    m.loadcases = pyo.Set(initialize=range(n_loadcases))
    G = _ic_graph(attrs)
    initialize_interconnections(m, G, delta_T_K=delta_T_K)
    if with_constraints:
        add_edge_interconnection_constraints(
            m, G, cfg or GridConfig(), delta_T_K=delta_T_K,
        )
    return m, G


def _is_feasible(con, tol=1e-8):
    """Check a populated constraint against its bounds."""
    body = pyo.value(con.body, exception=False)
    if body is None:
        raise AssertionError("constraint has unset variable values")
    if con.lb is not None and body < con.lb - tol:
        return False
    if con.ub is not None and body > con.ub + tol:
        return False
    return True


class TestCategorization:

    CASES = [
        ("grid_connection", "ic_grid_connections"),
        ("heat_pump", "ic_heat_pumps"),
        ("decentralized_heat_pump", "ic_heat_pumps"),
        ("electrolyzer", "ic_electrolyzers"),
    ]

    @pytest.mark.parametrize("ic_type,set_name", CASES)
    def test_single_type_edges(self, ic_type, set_name):
        m, _ = _ic_model(_ic_attrs(ic_type=ic_type), with_constraints=False)
        assert IC in getattr(m, set_name)
        assert IC in m.interconnection_edges
        assert len(m.interconnection_edges) == 1

    def test_chp_power_edge(self):
        m, _ = _ic_model(
            _ic_attrs(ic_type="chp", power_net_idx=0, lhv=LHV), with_constraints=False)
        assert IC in m.ic_chps
        assert IC in m.ic_chp_power
        assert len(m.ic_chp_heat) == 0
        assert IC in m.interconnection_edges

    def test_chp_heat_edge(self):
        m, _ = _ic_model(
            _ic_attrs(ic_type="chp", power_net_idx=None, lhv=LHV), with_constraints=False)
        assert IC in m.ic_chps
        assert IC in m.ic_chp_heat
        assert len(m.ic_chp_power) == 0
        # water-side mass flow variable exists for heat edges
        assert len(m.ic_mdot_to_kg_per_s) == 2  # loadcases x heat edges

    def test_custom_type(self):
        m, _ = _ic_model(_ic_attrs(ic_type="custom_boiler"), with_constraints=False)
        assert IC in m.ic_custom
        assert len(m.ic_grid_connections) == 0

    def test_no_ic_edges(self):
        m = pyo.ConcreteModel()
        m.loadcases = pyo.Set(initialize=range(2))
        initialize_interconnections(m, nx.MultiDiGraph())
        for s in ("ic_grid_connections", "ic_heat_pumps", "ic_electrolyzers",
                  "ic_chps", "ic_chp_power", "ic_chp_heat", "ic_custom",
                  "interconnection_edges"):
            assert len(getattr(m, s)) == 0


class TestParamsAndVars:

    def test_delta_t_param(self):
        m, _ = _ic_model(_ic_attrs(), with_constraints=False)
        assert pyo.value(m._ic_delta_t) == pytest.approx(DT)

        m, _ = _ic_model(_ic_attrs(), delta_T_K=25.0, with_constraints=False)
        assert pyo.value(m._ic_delta_t) == pytest.approx(25.0)

    def test_capacity_passthrough(self):
        m, _ = _ic_model(_ic_attrs(
            current_capacity_mw=0.5, max_capacity_mw=2.5,
            current_capacity_kg_per_s=1.5, max_capacity_kg_per_s=4.5,
        ), with_constraints=False)
        assert pyo.value(m.ic_capacity_mw[IC]) == pytest.approx(0.5)
        assert pyo.value(m.ic_max_capacity_mw[IC]) == pytest.approx(2.5)
        assert pyo.value(m.ic_capacity_kg_per_s[IC]) == pytest.approx(1.5)
        assert pyo.value(m.ic_max_capacity_kg_per_s[IC]) == pytest.approx(4.5)

    def test_max_cap_mw_inf_lhv_branch(self):
        """inf max_capacity_mw with lhv > 0: kg * lhv / (eta * 1e6)."""
        m, _ = _ic_model(_ic_attrs(
            max_capacity_mw=math.inf, lhv=46e6, eta=0.4,
            max_capacity_kg_per_s=3.0,
        ), with_constraints=False)
        assert pyo.value(m.ic_max_capacity_mw[IC]) == pytest.approx(
            3.0 * 46e6 / (0.4 * 1e6))

    def test_max_cap_mw_inf_chp_multiplies_eta(self):
        """CHPs produce power (P = mdot * lhv * eta_el): the mass cap
        multiplies by eta, not divides — dividing would overstate the
        derived limit by 1/eta^2."""
        m, _ = _ic_model(_ic_attrs(
            ic_type="chp",
            max_capacity_mw=math.inf, lhv=46e6, eta=0.4,
            max_capacity_kg_per_s=3.0,
            power_sign=1.0,
        ), with_constraints=False)
        assert pyo.value(m.ic_max_capacity_mw[IC]) == pytest.approx(
            3.0 * 46e6 * 0.4 / 1e6)  # 55.2

    @pytest.mark.parametrize("power_sign, factor", [(-1.0, 1 / 0.4), (1.0, 0.4)])
    def test_max_cap_mw_inf_custom_sign_dispatch(self, power_sign, factor):
        """Custom IC types follow their power_sign (consumer divides,
        producer multiplies), mirroring _coupling_rule."""
        m, _ = _ic_model(_ic_attrs(
            ic_type="p2g",
            max_capacity_mw=math.inf, lhv=46e6, eta=0.4,
            max_capacity_kg_per_s=3.0, power_sign=power_sign,
        ), with_constraints=False)
        assert pyo.value(m.ic_max_capacity_mw[IC]) == pytest.approx(
            3.0 * 46e6 * factor / 1e6)

    def test_max_cap_mw_both_caps_inf(self):
        """inf power AND mass cap stays inf (no meaningless arithmetic)."""
        m, _ = _ic_model(_ic_attrs(
            max_capacity_mw=math.inf, max_capacity_kg_per_s=math.inf,
            lhv=46e6, eta=0.4,
        ), with_constraints=False)
        assert math.isinf(pyo.value(m.ic_max_capacity_mw[IC]))

    def test_max_cap_mw_invalid_eta_raises(self):
        """A non-positive eta cannot yield a power cap; raise clearly."""
        with pytest.raises(ValueError, match="eta"):
            _ic_model(_ic_attrs(
                max_capacity_mw=math.inf, lhv=46e6, eta=0.0,
                max_capacity_kg_per_s=3.0,
            ), with_constraints=False)

    @pytest.mark.parametrize("ic_type", ["grid_connection", "heat_pump"])
    def test_max_cap_mw_inf_thermal_branch(self, ic_type):
        """inf max_capacity_mw with lhv == 0: kg * cp * dT / (eta * 1e6)."""
        m, _ = _ic_model(_ic_attrs(
            ic_type=ic_type,
            max_capacity_mw=math.inf, lhv=0.0, eta=1.0,
            max_capacity_kg_per_s=2.0,
        ), with_constraints=False)
        assert pyo.value(m.ic_max_capacity_mw[IC]) == pytest.approx(
            2.0 * CP * DT / 1e6)  # 0.2508

    def test_coupling_coefficient_params(self):
        m, _ = _ic_model(_ic_attrs(
            eta=0.7, eta_th=0.45, lhv=LHV, power_sign=-1.0,
        ), with_constraints=False)
        assert pyo.value(m.ic_eta[IC]) == pytest.approx(0.7)
        assert pyo.value(m.ic_eta_th[IC]) == pytest.approx(0.45)
        assert pyo.value(m.ic_lhv_j_per_kg[IC]) == pytest.approx(LHV)
        assert pyo.value(m.ic_power_sign[IC]) == pytest.approx(-1.0)
        assert pyo.value(m.ic_cp_j_per_kg_k[IC]) == pytest.approx(CP)

    def test_eta_th_defaults_to_zero(self):
        m, _ = _ic_model(_ic_attrs(ic_type="chp", power_net_idx=None,
                                   lhv=LHV), with_constraints=False)
        assert pyo.value(m.ic_eta_th[IC]) == pytest.approx(0.0)

    def test_variable_structure(self):
        m, _ = _ic_model(_ic_attrs(), n_loadcases=2, with_constraints=False)
        assert len(m.ic_p_mw) == 2
        assert len(m.ic_q_mvar) == 2
        assert len(m.ic_mdot_kg_per_s) == 2
        assert len(m.ic_mdot_to_kg_per_s) == 0  # no CHP heat edges
        assert len(m.ic_expansion_mw) == 1
        assert len(m.ic_expansion_kg_per_s) == 1
        assert len(m.ic_built) == 1
        assert m.ic_built[IC].is_binary()
        assert m.ic_p_mw[0, IC].lb == 0


class TestICConstraintComponents:

    def test_constraint_counts(self):
        m, _ = _ic_model(_ic_attrs())
        assert len(m.edge_interconnection_constraint) == 2  # lc x edges
        assert len(m.interconnection_expansion_limit_mw) == 2
        assert len(m.interconnection_expansion_limit_kg) == 2
        assert len(m.interconnection_operational_power_limit) == 1
        assert len(m.interconnection_operational_mass_limit) == 1
        assert len(m.ic_flow_if_built) == 2
        assert len(m.ic_expansion_if_built) == 1
        assert len(m.ic_expansion_kg_if_built) == 1
        # no CHP heat edges and one_ic_constraint disabled
        assert not hasattr(m, "ic_chp_heat_power_zero")
        assert not hasattr(m, "ic_exactly_one")

    def test_no_one_ic_constraint_by_default(self):
        m, _ = _ic_model(_ic_attrs())
        assert not hasattr(m, "ic_exactly_one")

    def test_one_ic_constraint_when_enabled(self):
        cfg = GridConfig()
        cfg.general.one_ic_constraint = True
        m, _ = _ic_model(_ic_attrs(), cfg=cfg)
        assert hasattr(m, "ic_exactly_one")
        m.ic_built[IC].set_value(1)
        assert _is_feasible(m.ic_exactly_one)
        m.ic_built[IC].set_value(0)
        assert not _is_feasible(m.ic_exactly_one)

    def test_one_ic_constraint_excludes_decentralized_heat_pumps(self):
        cfg = GridConfig()
        cfg.general.one_ic_constraint = True
        m, _ = _ic_model(
            _ic_attrs(ic_type="decentralized_heat_pump"), cfg=cfg)
        assert not hasattr(m, "ic_exactly_one")


class TestCouplingAlgebra:
    """Type-dispatched coupling: set a physically consistent operating
    point and check the equality constraint is satisfied; perturbing the
    mass flow must violate it."""

    @staticmethod
    def _thermal_mdot(power_mw, eta):
        return eta * power_mw * 1e6 / (CP * DT)

    COUPLING_CASES = [
        # (id, attrs overrides, P [MW], expected mdot [kg/s], expected mdot_to)
        pytest.param(
            {}, 2.0, _thermal_mdot(2.0, 1.0), None, id="grid"),
        pytest.param(
            {"ic_type": None}, 2.0, _thermal_mdot(2.0, 1.0), None, id="null"),
        pytest.param(
            {"ic_type": "heat_pump", "eta": 2.5}, 2.0, _thermal_mdot(2.0, 2.5),
            None, id="heat_pump"),
        pytest.param(
            {"ic_type": "decentralized_heat_pump", "eta": 3.0}, 1.0,
            _thermal_mdot(1.0, 3.0), None, id="dhp"),
        pytest.param(
            {"ic_type": "electrolyzer", "eta": 0.7, "lhv": LHV}, 2.0,
            0.7 * 2.0 * 1e6 / LHV, None, id="electrolyzer"),
        pytest.param(
            {"ic_type": "chp", "power_net_idx": 0, "eta": 0.4, "lhv": LHV},
            2.0, 2.0 * 1e6 / (LHV * 0.4), None, id="chp_power"),
        pytest.param(
            {"ic_type": "chp", "power_net_idx": None, "lhv": LHV,
             "eta_th": 0.45}, 0.0,
            1.0, 1.0 * LHV * 0.45 / (CP * DT), id="chp_heat"),
        pytest.param(
            {"ic_type": "custom_a", "lhv": LHV, "power_sign": -1.0,
             "eta": 0.5}, 2.0, 0.5 * 2.0 * 1e6 / LHV, None,
            id="custom_lhv_negative_sign"),
        pytest.param(
            {"ic_type": "custom_a", "lhv": LHV, "power_sign": 1.0,
             "eta": 0.5}, 2.0, 2.0 * 1e6 / (LHV * 0.5), None,
            id="custom_lhv_positive_sign"),
        pytest.param(
            {"ic_type": "custom_a", "lhv": 0.0, "power_sign": -1.0,
             "eta": 2.0}, 2.0, _thermal_mdot(2.0, 2.0), None,
            id="custom_thermal_negative_sign"),
        pytest.param(
            {"ic_type": "custom_a", "lhv": 0.0, "power_sign": 1.0,
             "eta": 2.0}, 2.0, 2.0 * 1e6 / (CP * DT * 2.0), None,
            id="custom_thermal_positive_sign"),
    ]

    @pytest.mark.parametrize(
        "attrs_overrides,p_mw,mdot,mdot_to", COUPLING_CASES)
    def test_coupling_satisfied_and_violated(
            self, attrs_overrides, p_mw, mdot, mdot_to):
        m, _ = _ic_model(_ic_attrs(**attrs_overrides))

        con = m.edge_interconnection_constraint[0, IC]
        m.ic_p_mw[0, IC].set_value(p_mw)
        m.ic_mdot_kg_per_s[0, IC].set_value(mdot)
        if mdot_to is not None:
            m.ic_mdot_to_kg_per_s[0, IC].set_value(mdot_to)

        assert _is_feasible(con)

        m.ic_mdot_kg_per_s[0, IC].set_value(mdot + 1.0)
        if mdot_to is not None:
            m.ic_mdot_to_kg_per_s[0, IC].set_value(mdot_to + 1.0)
        assert not _is_feasible(con)


class TestLimitsAndGates:

    @pytest.fixture
    def limited_model(self):
        m, _ = _ic_model(_ic_attrs(
            current_capacity_mw=0.5, max_capacity_mw=2.0,
            current_capacity_kg_per_s=1.0, max_capacity_kg_per_s=4.0,
        ))
        return m

    def test_expansion_limit_mw(self, limited_model):
        m = limited_model
        con = m.interconnection_expansion_limit_mw[0, IC]
        m.ic_p_mw[0, IC].set_value(2.5)
        m.ic_expansion_mw[IC].set_value(2.0)
        assert _is_feasible(con)
        m.ic_expansion_mw[IC].set_value(1.0)
        assert not _is_feasible(con)

    def test_expansion_limit_kg(self, limited_model):
        m = limited_model
        con = m.interconnection_expansion_limit_kg[0, IC]
        m.ic_mdot_kg_per_s[0, IC].set_value(3.5)
        m.ic_expansion_kg_per_s[IC].set_value(2.5)
        assert _is_feasible(con)
        m.ic_expansion_kg_per_s[IC].set_value(1.5)
        assert not _is_feasible(con)

    def test_operational_power_limit(self, limited_model):
        m = limited_model
        con = m.interconnection_operational_power_limit[IC]
        m.ic_expansion_mw[IC].set_value(1.5)
        assert _is_feasible(con)  # 0.5 + 1.5 == 2.0
        m.ic_expansion_mw[IC].set_value(1.6)
        assert not _is_feasible(con)

    def test_operational_mass_limit(self, limited_model):
        m = limited_model
        con = m.interconnection_operational_mass_limit[IC]
        m.ic_expansion_kg_per_s[IC].set_value(2.5)
        assert _is_feasible(con)  # 1.0 + 2.5 < 4.0
        m.ic_expansion_kg_per_s[IC].set_value(3.1)
        assert not _is_feasible(con)

    def test_flow_gate(self, limited_model):
        m = limited_model
        con = m.ic_flow_if_built[0, IC]
        m.ic_p_mw[0, IC].set_value(2.0)
        m.ic_built[IC].set_value(1)
        assert _is_feasible(con)
        m.ic_built[IC].set_value(0)
        assert not _is_feasible(con)

    def test_expansion_gate_mw(self, limited_model):
        m = limited_model
        con = m.ic_expansion_if_built[IC]
        m.ic_expansion_mw[IC].set_value(1.5)
        m.ic_built[IC].set_value(1)
        assert _is_feasible(con)  # 1.5 <= (2.0 - 0.5) * 1
        m.ic_built[IC].set_value(0)
        assert not _is_feasible(con)

    def test_expansion_gate_kg(self, limited_model):
        m = limited_model
        con = m.ic_expansion_kg_if_built[IC]
        m.ic_expansion_kg_per_s[IC].set_value(3.0)
        m.ic_built[IC].set_value(1)
        assert _is_feasible(con)  # 3.0 <= (4.0 - 1.0) * 1
        m.ic_built[IC].set_value(0)
        assert not _is_feasible(con)


class TestCHPHeatEdge:

    @pytest.fixture
    def chp_heat_model(self):
        m, _ = _ic_model(_ic_attrs(
            ic_type="chp", power_net_idx=None, lhv=LHV, eta_th=0.45,
        ))
        return m

    def test_chp_heat_constraints_exist(self, chp_heat_model):
        m = chp_heat_model
        assert len(m.ic_chp_heat_power_zero) == 2
        assert len(m.ic_chp_heat_expansion_zero) == 1
        assert len(m.ic_chp_heat_mdot_gate) == 2
        assert len(m.ic_chp_heat_mdot_to_gate) == 2

    def test_chp_heat_power_fixed_to_zero(self, chp_heat_model):
        m = chp_heat_model
        m.ic_p_mw[0, IC].set_value(0.0)
        assert _is_feasible(m.ic_chp_heat_power_zero[0, IC])
        m.ic_p_mw[0, IC].set_value(0.1)
        assert not _is_feasible(m.ic_chp_heat_power_zero[0, IC])

    def test_chp_heat_mdot_gate(self, chp_heat_model):
        m = chp_heat_model
        con = m.ic_chp_heat_mdot_gate[0, IC]
        m.ic_mdot_kg_per_s[0, IC].set_value(1.0)
        m.ic_built[IC].set_value(1)
        assert _is_feasible(con)
        m.ic_built[IC].set_value(0)
        assert not _is_feasible(con)

    def test_chp_heat_mdot_to_gate(self, chp_heat_model):
        """Water-side gate scales the gas-side max mass flow by the
        thermal conversion efficiency."""
        m = chp_heat_model
        m.ic_built[IC].set_value(1)
        gate_mdot_to = (
            pyo.value(m.ic_max_capacity_kg_per_s[IC])
            * pyo.value(m.ic_lhv_j_per_kg[IC])
            * pyo.value(m.ic_eta_th[IC])
            / (CP * pyo.value(m._ic_delta_t))
        )
        m.ic_mdot_to_kg_per_s[0, IC].set_value(gate_mdot_to)
        assert _is_feasible(m.ic_chp_heat_mdot_to_gate[0, IC])
        m.ic_mdot_to_kg_per_s[0, IC].set_value(gate_mdot_to + 1.0)
        assert not _is_feasible(m.ic_chp_heat_mdot_to_gate[0, IC])
        m.ic_built[IC].set_value(0)
        m.ic_mdot_to_kg_per_s[0, IC].set_value(0.0)
        assert _is_feasible(m.ic_chp_heat_mdot_to_gate[0, IC])


class TestCHPGroupLink:

    @staticmethod
    def _grouped_graph():
        """One CHP power edge and one CHP heat edge sharing chp_group."""
        G = nx.MultiDiGraph()
        G.add_node((0, 0), type="slack", carrier="power", vn_kv=20.0,
                   p_mw=[0.0, 0.0], q_mvar=[0.0, 0.0])
        G.add_node((1, 0), type="slack", carrier="liquid", fluid="water",
                   mdot_kg_per_s=[0.0, 0.0])
        G.add_node((1, 1), type="pq", carrier="liquid", fluid="water",
                   mdot_kg_per_s=[0.0, 0.0])
        G.add_edge((0, 0), (1, 0), key=0, **_ic_attrs(
            ic_type="chp", power_net_idx=0, lhv=LHV, eta=0.4,
            chp_group="g1",
        ))
        G.add_edge((1, 0), (1, 1), key=0, **_ic_attrs(
            ic_type="chp", power_net_idx=None, lhv=LHV, eta_th=0.45,
            chp_group="g1", fluid_net_idx=1,
        ))
        return G

    POWER_EDGE = (0, 0, 1, 0, 0)
    HEAT_EDGE = (1, 0, 1, 1, 0)

    def test_group_link_build_decisions(self):
        G = self._grouped_graph()
        m = pyo.ConcreteModel()
        m.loadcases = pyo.Set(initialize=range(1))
        initialize_interconnections(m, G)
        add_edge_interconnection_constraints(m, G, GridConfig())

        assert len(m.ic_chps) == 2
        assert len(m.ic_chp_group_links) == 1

        con = m.ic_chp_group_links[0]
        m.ic_built[self.POWER_EDGE].set_value(1)
        m.ic_built[self.HEAT_EDGE].set_value(1)
        assert _is_feasible(con)
        m.ic_built[self.HEAT_EDGE].set_value(0)
        assert not _is_feasible(con)

    def test_group_with_three_edges_not_linked(self):
        G = self._grouped_graph()
        G.add_node((1, 2), type="pq", carrier="liquid", fluid="water",
                   mdot_kg_per_s=[0.0, 0.0])
        G.add_edge((1, 1), (1, 2), key=0, **_ic_attrs(
            ic_type="chp", power_net_idx=None, lhv=LHV, eta_th=0.45,
            chp_group="g1", fluid_net_idx=1,
        ))
        m = pyo.ConcreteModel()
        m.loadcases = pyo.Set(initialize=range(1))
        initialize_interconnections(m, G)
        add_edge_interconnection_constraints(m, G, GridConfig())

        assert len(m.ic_chps) == 3
        assert not hasattr(m, "ic_chp_group_links")


class TestICInPowerInjection:
    """IC flows enter the power buses' active power injection constraint
    with the edge's power_sign (default -1 in the power model)."""

    IC_EDGE = (0, 2, 1, 2, 0)

    def _built(self, graph):
        from hypercap.job import Job

        job = Job()
        job.graph = graph
        job.config = GridConfig()
        job.n_load_cases = 2

        m = pyo.ConcreteModel()
        m.loadcases = pyo.Set(initialize=range(2))
        add_power_grid_elements_to_model(job, m)
        initialize_interconnections(m, graph)
        add_power_grid_constraints_to_model(job, m)
        return m

    def test_injection_includes_ic_term(self, synthetic_coupled_graph):
        m = self._built(synthetic_coupled_graph)

        # (0, 2) is the IC power bus; fixture p_mw[0] = 0.04, sign = +1
        con = m.bus_active_power_injection_constraint[0, (0, 2)]
        m.ic_p_mw[0, self.IC_EDGE].set_value(0.10)
        m.bus_p_mw[0, (0, 2)].set_value(0.04 + 0.10)
        assert pyo.value(con.body) == pytest.approx(0.0, abs=1e-12)

        m.bus_p_mw[0, (0, 2)].set_value(0.04)
        assert pyo.value(con.body) != pytest.approx(0.0, abs=1e-9)

    def test_injection_without_ic_edges_unchanged(self, synthetic_coupled_graph):
        """Bus without IC edge: rule folds to bus_p == p_mw (a bound)."""
        m = self._built(synthetic_coupled_graph)
        con = m.bus_active_power_injection_constraint[0, (0, 1)]

        m.bus_p_mw[0, (0, 1)].set_value(0.05)  # fixture p_mw[0]
        assert _is_feasible(con)
        m.bus_p_mw[0, (0, 1)].set_value(0.04)
        assert not _is_feasible(con)

    def test_power_sign_respected(self, synthetic_coupled_graph):
        graph = synthetic_coupled_graph
        graph.edges[((0, 2), (1, 2), 0)]["power_sign"] = -1.0
        m = self._built(graph)

        con = m.bus_active_power_injection_constraint[0, (0, 2)]
        m.ic_p_mw[0, self.IC_EDGE].set_value(0.10)
        m.bus_p_mw[0, (0, 2)].set_value(0.04 - 0.10)
        assert pyo.value(con.body) == pytest.approx(0.0, abs=1e-12)
