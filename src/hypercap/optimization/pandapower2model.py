"""Translation of a pandapower net into Pyomo model elements and
constraints.
"""
import math

import networkx as nx
import numpy as np
import pyomo.environ as pyo


# Known limitation: the base apparent power is a module constant instead of
# being read from each net's ``sn_mva`` attribute (nets are merged into one model).
SN_MVA = 1.0


def add_power_grid_elements_to_model(
        job,
        model: pyo.Model,
):
    """Create all power-grid sets, parameters, and variables on ``model``.

    Adds bus sets (all/slack/pq), base-value parameters, bus power and
    voltage variables, line sets, the line expansion decision variable,
    line parameters, line power-flow variables, the octagonal apparent-
    power approximation constraints, and linearised line
    impedance/admittance expressions.

    Parameters
    ----------
    job : hypercap.optimization.multinet.OptimizationJob
        Job carrying the graph and configuration.
    model : pyomo.environ.Model
        Concrete model to extend.
    """

    graph = job.graph

    power_edges = [
        (u, v, k) for u, v, k, d in graph.edges(keys=True, data=True)
        if d.get("type") == "power_line"
    ]
    if not power_edges:
        model.lines = pyo.Set(initialize=[])
        return

    # --- Base parameters ---
    model.s_base_mva = pyo.Param(
        initialize=SN_MVA,  # TODO: Use correct values instead of hardcoded values
    )
    model.f_hz = pyo.Param(
        initialize=50.0,  # TODO: Use correct values instead of hardcoded values
    )

    # --- Bus sets ---
    model.buses = pyo.Set(
        initialize=[node for node, data in graph.nodes(data=True)
                    if data["carrier"] == "power"],
    )
    model.slack_buses = pyo.Set(
        initialize=[node for node, data in graph.nodes(data=True)
                    if data["carrier"] == "power" and data["type"] == "slack"],
    )
    model.pq_buses = pyo.Set(
        initialize=[node for node, data in graph.nodes(data=True)
                    if data["carrier"] == "power" and data["type"] == "pq"],
    )

    def _has_trafo(sb):
        cap = graph.nodes[sb].get("trafo_capacity")
        return cap is not None and math.isfinite(float(cap))

    model.trafo_buses = pyo.Set(
        within=model.slack_buses,
        initialize=[sb for sb in model.slack_buses if _has_trafo(sb)],
    )

    model.v_base_kv = pyo.Param(
        model.buses,
        initialize=lambda m, *b: graph.nodes[b]["vn_kv"],
    )

    model.i_base_ka = pyo.Param(
        model.buses,
        initialize=lambda m, *b: m.s_base_mva / (m.v_base_kv[b] * math.sqrt(3))
    )

    model.z_base_ohm = pyo.Param(
        model.buses,
        initialize=lambda m, *b: (m.v_base_kv[b] ** 2) / m.s_base_mva
    )

    model.y_base_s = pyo.Param(
        model.buses,
        initialize=lambda m, *b: m.s_base_mva / (m.v_base_kv[b] ** 2)
    )

    # --- Bus power & voltage variables ---
    model.bus_p_mw = pyo.Var(
        model.loadcases, model.buses,
    )
    model.bus_q_mvar = pyo.Var(
        model.loadcases, model.buses,
    )

    model.bus_vm_pu = pyo.Var(
        model.loadcases, model.buses,
        initialize=1.0,
        bounds=(0.5, 1.5),
    )
    model.bus_va_rad = pyo.Var(
        model.loadcases, model.buses,
        initialize=0.0,
        bounds=(-math.pi, math.pi),
    )
    for slack_bus in model.slack_buses:  # TODO: Use correct values instead of hardcoded values
        model.bus_vm_pu[:, slack_bus].fix(1.0)
        model.bus_va_rad[:, slack_bus].fix(0.0)

    # --- Line sets & expansion variable ---
    model.lines = pyo.Set(
        initialize=[edge for *edge, data in graph.edges(keys=True, data=True)
                    if data["carrier"] == "power"],
    )

    model.line_s_expansion_mva = pyo.Var(
        model.lines,
        bounds=(0, 100.0),
        initialize=0.0,
    )

    model.line_built = pyo.Var(
        model.lines,
        within=pyo.Binary,
        # Initialized so cost expressions evaluate on freshly built models
        # (solver-free); MIP solvers treat it as a mere starting point.
        initialize=0,
    )

    # --- Line parameters ---
    model.line_from_bus = pyo.Param(
        model.lines,
        initialize=lambda m, *l: l[0:2],
        within=pyo.Any,
    )

    model.line_to_bus = pyo.Param(
        model.lines,
        initialize=lambda m, *l: l[2:4],
        within=pyo.Any,
    )

    model.line_length_km = pyo.Param(
        model.lines,
        initialize=lambda m, *l: graph.edges[(l[0:2], l[2:4], l[4])]["length_km"],
    )

    model.line_s_max_mva = pyo.Param(
        model.lines,
        initialize=lambda m, *l: graph.edges[(l[0:2], l[2:4], l[4])]["max_i_ka"] * math.sqrt(3)
                                 * graph.nodes[l[0:2]]["vn_kv"],
    )

    model.line_max_capacity_mva = pyo.Param(
        model.lines,
        initialize=lambda m, *l: graph.edges[(l[0:2], l[2:4], l[4])].get(
            "max_capacity_mva", math.inf
        ),
    )
    capacity_limited_lines = [
        l for l in model.lines
        if math.isfinite(float(pyo.value(model.line_max_capacity_mva[l])))
    ]
    model.capacity_limited_lines = pyo.Set(
        within=model.lines,
        initialize=capacity_limited_lines,
        dimen=5,
    )


    model.line_over_capacity_mva = pyo.Var(
        model.capacity_limited_lines,
        within=pyo.NonNegativeReals,
        bounds=lambda m, *l: (0.0, m.line_s_max_mva[l] + 100),
        initialize=0.0,
    )

    # --- Line power-flow variables & S approximation ---
    model.line_p_mw = pyo.Var(
        model.loadcases, model.lines,
    )

    model.line_q_mvar = pyo.Var(
        model.loadcases, model.lines,
    )

    model.line_s_mva = pyo.Var(
        model.loadcases, model.lines,
    )

    model.s_approx_1_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: 1.0000 * m.line_p_mw[lc, l] + 0.0000 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )
    model.s_approx_2_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: 0.7071 * m.line_p_mw[lc, l] + 0.7071 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )
    model.s_approx_3_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: 0.0000 * m.line_p_mw[lc, l] + 1.0000 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )
    model.s_approx_4_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: -0.7071 * m.line_p_mw[lc, l] + 0.7071 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )
    model.s_approx_5_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: -1.0000 * m.line_p_mw[lc, l] + 0.0000 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )
    model.s_approx_6_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: -0.7071 * m.line_p_mw[lc, l] - 0.7071 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )
    model.s_approx_7_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: 0.0000 * m.line_p_mw[lc, l] - 1.0000 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )
    model.s_approx_8_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        expr=lambda m, lc, *l: 0.7071 * m.line_p_mw[lc, l] - 0.7071 * m.line_q_mvar[lc, l]
                               <= m.line_s_mva[lc, l],
    )

    # --- Trafo power-flow variables & S approximation ---

    model.trafo_s_max_mva = pyo.Param(
        model.trafo_buses,
        # Absent trafo_capacity means "no existing transformer capacity".
        initialize=lambda m, *tb: graph.nodes[tb].get("trafo_capacity", 0.0),
    )

    model.trafo_s_expansion_mva = pyo.Var(
        model.trafo_buses,
        bounds=(0, 100.0),
        initialize=0.0,
    )

    model.trafo_built = pyo.Var(
        model.trafo_buses,
        within=pyo.Binary,
        initialize=0,
    )

    model.trafo_p_mw = pyo.Var(
        model.loadcases, model.trafo_buses,
    )

    model.trafo_q_mvar = pyo.Var(
        model.loadcases, model.trafo_buses,
    )

    model.trafo_s_mva = pyo.Var(
        model.loadcases, model.trafo_buses,
    )

    model.s_approx_1_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: 1.0000 * m.trafo_p_mw[lc, sb] + 0.0000 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )
    model.s_approx_2_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: 0.7071 * m.trafo_p_mw[lc, sb] + 0.7071 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )
    model.s_approx_3_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: 0.0000 * m.trafo_p_mw[lc, sb] + 1.0000 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )
    model.s_approx_4_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: -0.7071 * m.trafo_p_mw[lc, sb] + 0.7071 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )
    model.s_approx_5_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: -1.0000 * m.trafo_p_mw[lc, sb] + 0.0000 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )
    model.s_approx_6_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: -0.7071 * m.trafo_p_mw[lc, sb] - 0.7071 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )
    model.s_approx_7_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: 0.0000 * m.trafo_p_mw[lc, sb] - 1.0000 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )
    model.s_approx_8_constraint_trafo = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        expr=lambda m, lc, *sb: 0.7071 * m.trafo_p_mw[lc, sb] - 0.7071 * m.trafo_q_mvar[lc, sb]
                               <= m.trafo_s_mva[lc, sb],
    )

    # --- Line impedance / admittance expressions ---
    def line_g_pu_rule(
            m: pyo.Model,
            *l: int,
    ):
        """Per-unit shunt conductance of a line from its (expanded) rating."""
        a = 0.335304117758811
        b = -0.224830090720229
        g_s_km = a * (m.line_s_max_mva[l] + m.line_s_expansion_mva[l]) + b
        return g_s_km / (m.line_length_km[l] * m.y_base_s[m.line_from_bus[l]])
    model.line_g_pu = pyo.Expression(
        model.lines,
        rule=line_g_pu_rule,
    )

    def line_b_pu_rule(
            m: pyo.Model,
            *l: int,
    ):
        """Per-unit shunt susceptance of a line from its (expanded) rating."""
        a = -0.495641747258863
        b = 3.24786144310485
        b_s_km = a * (m.line_s_max_mva[l] + m.line_s_expansion_mva[l]) + b
        return b_s_km / (m.line_length_km[l] * m.y_base_s[m.line_from_bus[l]])
    model.line_b_pu = pyo.Expression(
        model.lines,
        rule=line_b_pu_rule,
    )


def add_power_grid_constraints_to_model(job, model: pyo.Model):
    """Add bus-balance, line power-flow, and line capacity constraints.

    Creates active/reactive power injection constraints (subtracting
    interconnection flows), bus line-balance constraints (KCL), linearised
    active/reactive line power-flow constraints, and the apparent-power
    capacity limit.

    Parameters
    ----------
    job : hypercap.optimization.multinet.OptimizationJob
        Job carrying the graph and configuration.
    model : pyomo.environ.Model
        Concrete model with power-grid elements already added.
    """

    graph = job.graph
    cfg = job.config

    power_edges = [
        (u, v, k) for u, v, k, d in graph.edges(keys=True, data=True)
        if d.get("type") == "power_line"
    ]
    if not power_edges:
        model.lines = pyo.Set(initialize=[])
        return

    ic_by_bus = {}
    ic_sign_by_bus = {}
    lines_in_by_bus = {}
    lines_out_by_bus = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        if data.get("type") == "interconnection":
            power_idx = data.get("power_net_idx")
            if power_idx is None:
                continue
            ic_tuple = (u[0], u[1], v[0], v[1], key)
            sign = data.get("power_sign", -1)
            power_bus = u if u[0] == power_idx else v
            ic_by_bus.setdefault(power_bus, []).append(ic_tuple)
            ic_sign_by_bus.setdefault(power_bus, []).append(sign)
    for l in model.lines:
        lines_in_by_bus.setdefault(model.line_to_bus[l], []).append(l)
        lines_out_by_bus.setdefault(model.line_from_bus[l], []).append(l)

    # --- Bus power injection constraints ---
    def bus_active_power_injection_constraint(
            m: pyo.Model,
            lc: str,
            *b: int,
    ):
        """Active power injection equals demand plus signed interconnection flows."""
        interconnections = ic_by_bus.get(b, [])
        signs = ic_sign_by_bus.get(b, [])
        return (m.bus_p_mw[lc, b] == graph.nodes[b]["p_mw"][lc]
                + pyo.quicksum(
                    s * m.ic_p_mw[lc, ic]
                    for ic, s in zip(interconnections, signs)
                ))
    model.bus_active_power_injection_constraint = pyo.Constraint(
        model.loadcases, model.pq_buses,
        rule=bus_active_power_injection_constraint,
    )

    def bus_reactive_power_injection_constraint(
            m: pyo.Model,
            lc: str,
            *b: int,
    ):
        """Reactive power injection equals the bus demand."""
        return m.bus_q_mvar[lc, b] == graph.nodes[b]["q_mvar"][lc]
    model.bus_reactive_power_injection_constraint = pyo.Constraint(
        model.loadcases, model.pq_buses,
        rule=bus_reactive_power_injection_constraint,
    )

    # --- Bus line-balance (KCL) constraints ---
    def bus_active_power_line_balance_constraint(
            m: pyo.Model,
            lc: str,
            *b: int,
    ):
        """KCL: bus active power equals outflows minus inflows."""
        lines_in = lines_in_by_bus.get(b, [])
        lines_out = lines_out_by_bus.get(b, [])
        return (m.bus_p_mw[lc, b] ==
                + pyo.quicksum(m.line_p_mw[lc, l] for l in lines_out)
                - pyo.quicksum(m.line_p_mw[lc, l] for l in lines_in)
                )
    model.bus_active_power_line_balance_constraint = pyo.Constraint(
        model.loadcases, model.buses,
        rule=bus_active_power_line_balance_constraint,
    )

    def bus_reactive_power_line_balance_constraint(
            m: pyo.Model,
            lc: str,
            *b: int,
    ):
        """KCL: bus reactive power equals outflows minus inflows."""
        lines_in = lines_in_by_bus.get(b, [])
        lines_out = lines_out_by_bus.get(b, [])
        return (m.bus_q_mvar[lc, b] ==
                + pyo.quicksum(m.line_q_mvar[lc, l] for l in lines_out)
                - pyo.quicksum(m.line_q_mvar[lc, l] for l in lines_in)
                )
    model.bus_reactive_power_line_balance_constraint = pyo.Constraint(
        model.loadcases, model.buses,
        rule=bus_reactive_power_line_balance_constraint,
    )

    # --- Line power-flow constraints ---
    def line_active_power_flow_constraint(
            m: pyo.Model,
            lc: str,
            *l: int,
    ):
        """Linearised active power flow: P = S_base * (g*ΔV - b*Δθ)."""
        fb = m.line_from_bus[l]
        tb = m.line_to_bus[l]
        return m.line_p_mw[lc, l] == m.s_base_mva * (
                + m.line_g_pu[l] * (m.bus_vm_pu[lc, fb] - m.bus_vm_pu[lc, tb])
                - m.line_b_pu[l] * (m.bus_va_rad[lc, fb] - m.bus_va_rad[lc, tb])
        )
    model.line_active_power_flow_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        rule=line_active_power_flow_constraint,
    )

    def line_reactive_power_flow_constraint(
            m: pyo.Model,
            lc: str,
            *l: int,
    ):
        """Linearised reactive power flow: Q = S_base * (-g*Δθ - b*ΔV)."""
        fb = m.line_from_bus[l]
        tb = m.line_to_bus[l]
        return m.line_q_mvar[lc, l] == m.s_base_mva * (
                - m.line_g_pu[l] * (m.bus_va_rad[lc, fb] - m.bus_va_rad[lc, tb])
                - m.line_b_pu[l] * (m.bus_vm_pu[lc, fb] - m.bus_vm_pu[lc, tb])
        )
    model.line_reactive_power_flow_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        rule=line_reactive_power_flow_constraint,
    )

    # --- Slack/Trafo coupling ---
    def trafo_active_power_coupling_constraint(m, lc, *tb):
        """Trafo active power equals the net injection at the slack bus."""
        return m.trafo_p_mw[lc, tb] == m.bus_p_mw[lc, tb]
    model.trafo_active_power_coupling_constraint = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        rule=trafo_active_power_coupling_constraint,
    )

    def trafo_reactive_power_coupling_constraint(m, lc, *tb):
        """Trafo reactive power equals the net injection at the slack bus."""
        return m.trafo_q_mvar[lc, tb] == m.bus_q_mvar[lc, tb]
    model.trafo_reactive_power_coupling_constraint = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        rule=trafo_reactive_power_coupling_constraint,
    )

    def line_building_rule(
            m: pyo.Model,
            *l: tuple,
    ):
        return m.line_s_expansion_mva[l] <= 100 * m.line_built[l]
    model.line_building_constraint = pyo.Constraint(
        model.lines,
        rule=line_building_rule,
    )

    # --- Line capacity constraint ---
    def line_max_capacity_constraint(
            m: pyo.Model,
            lc: str,
            *l: int,
    ):
        """Apparent power must not exceed installed plus expansion capacity."""
        return (m.line_s_mva[lc, l] <= (m.line_s_max_mva[l] + m.line_s_expansion_mva[l])
                * cfg.electrical.line_loading_max_percent / 100)
    model.line_max_capacity_constraint = pyo.Constraint(
        model.loadcases, model.lines,
        rule=line_max_capacity_constraint,
    )

    # --- Over-capacity excess (weiches Kapazitätslimit, ohne Binärvariable) ---
    def line_over_capacity_constraint(
            m: pyo.Model,
            *l: int,
    ):
        """Bound the excess expansion above the configured capacity limit.

        Permissible expansion headroom is ``max(0, limit - s_max)``; the
        excess above it feeds the objective surcharge, so only the
        exceeding share is priced higher.
        """
        headroom = max(
            0.0,
            float(pyo.value(m.line_max_capacity_mva[l]))
            - float(pyo.value(m.line_s_max_mva[l])),
        )
        return m.line_over_capacity_mva[l] >= m.line_s_expansion_mva[l] - headroom

    model.line_over_capacity_constraint = pyo.Constraint(
        model.capacity_limited_lines,
        rule=line_over_capacity_constraint,
    )

    def trafo_building_rule(
            m: pyo.Model,
            *tb: tuple,
    ):
        return m.trafo_s_expansion_mva[tb] <= 100 * m.trafo_built[tb]
    model.trafo_building_constraint = pyo.Constraint(
        model.trafo_buses,
        rule=trafo_building_rule,
    )

    # --- Slack capacity constraint ---
    def slack_bus_max_capacity_constraint(
            m: pyo.Model,
            lc: str,
            *tb: tuple,
    ):
        """Apparent power must not exceed installed plus expansion capacity."""
        return (m.trafo_s_mva[lc, tb] <= (m.trafo_s_max_mva[tb] + m.trafo_s_expansion_mva[tb])
                * cfg.electrical.trafo_loading_max_percent / 100)
    model.slack_bus_max_capacity_constraint = pyo.Constraint(
        model.loadcases, model.trafo_buses,
        rule=slack_bus_max_capacity_constraint,
    )
