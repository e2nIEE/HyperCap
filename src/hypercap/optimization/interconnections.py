"""Interconnection modeling between carriers (CHP, electrolyzer,
heat pump, grid connection) as graph edges and MILP constraints.
"""
import pyomo.environ as pyo
import math
import pandapower as ppo
import pandapipes as pps
import pandas as pd

sqrt3 = math.sqrt(3)


_BUILTIN_IC_TYPES = {"grid_connection", "heat_pump", "decentralized_heat_pump", "electrolyzer", "chp"}


def initialize_interconnections(
    model: pyo.Model,
    graph,
    delta_T_K: float = 30.0,
):
    """Create interconnection sets, variables, and parameters on ``model``.

    Splits the graph's interconnection edges into technology-specific
    sets (grid connections, heat pumps, electrolyzers, CHP power/heat
    edges, and custom types), then declares the power/mass-flow
    variables, expansion variables, build binaries, and capacity
    parameters.  Technology coupling parameters (eta, COP, LHV,
    power-sign) are read from the per-edge graph attributes (resolved
    during graph creation from df_ic or config defaults) and stored
    for use in the type-dispatched coupling constraints added later by
    :func:`add_edge_interconnection_constraints`.

    Parameters
    ----------
    model : pyomo.environ.Model
        Concrete model to extend with interconnection components.
    graph : networkx.MultiDiGraph
        Multinet graph whose interconnection edges are scanned.
    delta_T_K : float, optional
        Temperature lift across heat pumps / thermal edges in K
        (default 30.0).

    Returns
    -------
    pyomo.environ.Model
        The extended ``model``.
    """

    delta_t = delta_T_K

    model._ic_delta_t = pyo.Param(initialize=delta_t, mutable=False)

    # ------------------------------------------------------------------
    # Categorise interconnection edges into technology-specific sets
    # ------------------------------------------------------------------
    ic_grid, ic_hp, ic_ely, ic_chp_all = [], [], [], []
    ic_chp_pow, ic_chp_heat, ic_custom = [], [], []

    for u, v, key, data in graph.edges(data=True, keys=True):
        if data.get("type") != "interconnection":
            continue
        e = (*u, *v, key)
        ic_type = data.get("ic_type")
        has_power = data.get("power_net_idx") is not None

        if ic_type in ("heat_pump", "decentralized_heat_pump"):
            ic_hp.append(e)
        elif ic_type == "electrolyzer":
            ic_ely.append(e)
        elif ic_type == "chp":
            ic_chp_all.append(e)
            (ic_chp_pow if has_power else ic_chp_heat).append(e)
        elif ic_type in _BUILTIN_IC_TYPES:
            ic_grid.append(e)
        else:
            ic_custom.append(e)

    model.ic_grid_connections = pyo.Set(initialize=ic_grid, dimen=5)
    model.ic_heat_pumps = pyo.Set(initialize=ic_hp, dimen=5)
    model.ic_electrolyzers = pyo.Set(initialize=ic_ely, dimen=5)
    model.ic_chps = pyo.Set(initialize=ic_chp_all, dimen=5)
    model.ic_chp_power = pyo.Set(initialize=ic_chp_pow, dimen=5)
    model.ic_chp_heat = pyo.Set(initialize=ic_chp_heat, dimen=5)
    model.ic_custom = pyo.Set(initialize=ic_custom, dimen=5)

    model.interconnection_edges = pyo.Set(
        initialize=ic_grid + ic_hp + ic_ely + ic_chp_all + ic_custom, dimen=5,
    )

    def _edge(m, i, j, k, l, key):
        return graph.edges[((i, j), (k, l), key)]

    # ------------------------------------------------------------------
    # Variables
    # ------------------------------------------------------------------
    model.ic_p_mw = pyo.Var(
        model.loadcases, model.interconnection_edges,
        within=pyo.NonNegativeReals,
    )

    model.ic_q_mvar = pyo.Var(
        model.loadcases, model.interconnection_edges,
        initialize=0.0,
    )

    model.ic_expansion_mw = pyo.Var(
        model.interconnection_edges,
        within=pyo.NonNegativeReals,
        bounds=(0.0, None),
    )

    model.ic_built = pyo.Var(
        model.interconnection_edges,
        within=pyo.Binary,
    )

    model.ic_mdot_kg_per_s = pyo.Var(
        model.loadcases, model.interconnection_edges,
        within=pyo.NonNegativeReals,
    )

    model.ic_expansion_kg_per_s = pyo.Var(
        model.interconnection_edges,
        within=pyo.NonNegativeReals,
        bounds=(0.0, None),
    )

    # CHP heat edges (gas -> water): separate mass-flow variable for the
    # water (to) side, since gas-in and water-out differ by energy
    # conversion.
    model.ic_mdot_to_kg_per_s = pyo.Var(
        model.loadcases, model.ic_chp_heat,
        within=pyo.NonNegativeReals,
    )

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    model.ic_capacity_mw = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key:
            _edge(m, i, j, k, l, key)["current_capacity_mw"],
    )

    def _max_cap_mw(m, i, j, k, l, key):
        """Derive the electrical power cap from the mass-flow cap.

        The conversion must mirror the type-dispatched coupling
        constraint (``_coupling_rule``) so the derived power limit is
        physically consistent for every technology:

        - power-consuming ICs (heat pumps with COP, electrolyzers,
          grid connections, consumer-side custom ICs) draw
          ``P = ṁ·energy / η`` → the mass cap *divides* by η,
        - power-producing ICs (CHPs, producer-side custom ICs) feed
          ``P = ṁ·energy·η`` → the mass cap *multiplies* by η.

        Dividing for a CHP would overstate the derived limit by 1/η²
        when only ``max_capacity_kg_per_s`` is set.
        """
        d = _edge(m, i, j, k, l, key)
        max_mw = d["max_capacity_mw"]
        if not math.isinf(max_mw):
            return max_mw
        max_kg = d["max_capacity_kg_per_s"]
        if max_kg is None or math.isinf(max_kg):
            return max_mw  # unbounded in both dimensions

        eta = d["eta"]
        if eta is None or eta <= 0:
            raise ValueError(
                f"Invalid efficiency eta={eta!r} for interconnection "
                f"edge {(i, j, k, l, key)}: cannot derive a power "
                f"capacity from max_capacity_kg_per_s={max_kg!r}."
            )

        ic_type = d.get("ic_type")
        if ic_type == "chp" or (
                ic_type not in _BUILTIN_IC_TYPES
                and d.get("power_sign", -1) >= 0):
            # Power producer: electric cap grows with eta (P = ṁ·E·η).
            factor = eta
        else:
            # Power consumer (COP / electrolysis / grid feed): the
            # electric side is larger than the converted energy.
            factor = 1.0 / eta

        lhv = d["lhv"]
        if lhv > 0:
            return max_kg * lhv * factor / 1e6
        # Thermal lift branch (covers all remaining IC types, including
        # heat pumps and decentralized heat pumps).
        return max_kg * d["cp"] * delta_t * factor / 1e6

    model.ic_max_capacity_mw = pyo.Param(
        model.interconnection_edges, initialize=_max_cap_mw,
    )

    model.ic_capacity_kg_per_s = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key:
            _edge(m, i, j, k, l, key)["current_capacity_kg_per_s"],
    )
    model.ic_max_capacity_kg_per_s = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key:
            _edge(m, i, j, k, l, key)["max_capacity_kg_per_s"],
    )
    model.ic_cp_j_per_kg_k = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key: _edge(m, i, j, k, l, key)["cp"],
    )
    model.ic_lhv_j_per_kg = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key: _edge(m, i, j, k, l, key)["lhv"],
    )
    model.ic_power_sign = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key: _edge(m, i, j, k, l, key)["power_sign"],
    )
    model.ic_eta = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key: _edge(m, i, j, k, l, key)["eta"],
    )
    model.ic_eta_th = pyo.Param(
        model.interconnection_edges,
        initialize=lambda m, i, j, k, l, key: _edge(m, i, j, k, l, key).get("eta_th", 0.0),
    )

    return model


def add_edge_interconnection_constraints(
    model: pyo.Model,
    graph,
    cfg,
    delta_T_K: float = 30.0,
) -> None:
    """Add the interconnection coupling and sizing constraints to ``model``.

    Builds type-dispatched electrical↔thermal coupling constraints,
    operational flow limits, design expansion limits, the "exactly one
    grid connection" rule, Big-M flow/expansion gating by the build
    binary, CHP heat-edge power-zero fixing, CHP group build-linking,
    and CHP heat-edge mass-flow gating.

    Per-edge efficiency values (eta, COP, eta_el, eta_th) are read from
    ``model.ic_eta`` and ``model.ic_eta_th``, which were resolved from
    df_ic (source of truth) or config defaults during graph creation.

    Parameters
    ----------
    model : pyomo.environ.Model
        Concrete model to extend with interconnection constraints.
    graph : networkx.MultiDiGraph
        Multinet graph used to look up edge attributes (ic_type,
        power_net_idx, chp_group).
    delta_T_K : float, optional
        Temperature lift in K used in the coupling equation (30.0).

    Returns
    -------
    None
    """

    delta_t = delta_T_K

    def _edge(i, j, k, l, key):
        return graph.edges[((i, j), (k, l), key)]

    # ------------------------------------------------------------------
    # Type-dispatched coupling constraint
    # ------------------------------------------------------------------
    # All coupling rows are expressed in MJ instead of J (the physical
    # identity is P [MW] * 1e6 == mdot * lhv or mdot * cp * delta_t, in
    # watts); dividing the row by 1e6 turns the ~1e6 power-side and
    # ~1e8 lhv-side coefficients into O(1)-O(100) values without
    # changing the feasible set.
    def _coupling_rule(m, lc, i, j, k, l, key):
        d = _edge(i, j, k, l, key)
        ic_type = d.get("ic_type")
        P = m.ic_p_mw[lc, i, j, k, l, key]
        mdot = m.ic_mdot_kg_per_s[lc, i, j, k, l, key]
        cp = m.ic_cp_j_per_kg_k[i, j, k, l, key]
        lhv = m.ic_lhv_j_per_kg[i, j, k, l, key]
        eta = m.ic_eta[i, j, k, l, key]
        power_sign = m.ic_power_sign[i, j, k, l, key]

        if ic_type in ("heat_pump", "decentralized_heat_pump"):
            return eta * P == mdot * cp * delta_t / 1e6

        if ic_type == "electrolyzer":
            return eta * P == mdot * lhv / 1e6

        if ic_type == "chp":
            if d.get("power_net_idx") is not None:
                return P == mdot * lhv * eta / 1e6
            mdot_to = m.ic_mdot_to_kg_per_s[lc, i, j, k, l, key]
            eta_th = m.ic_eta_th[i, j, k, l, key]
            return mdot_to * cp * delta_t / 1e6 == mdot * lhv * eta_th / 1e6

        if ic_type in (None, "grid_connection"):
            return eta * P == mdot * cp * delta_t / 1e6

        # Custom types
        if lhv > 0:
            if power_sign < 0:
                return eta * P == mdot * lhv / 1e6
            else:
                return P == mdot * lhv * eta / 1e6
        if power_sign < 0:
            return eta * P == mdot * cp * delta_t / 1e6
        else:
            return P == mdot * cp * delta_t * eta / 1e6

    model.edge_interconnection_constraint = pyo.Constraint(
        model.loadcases, model.interconnection_edges, rule=_coupling_rule,
    )

    # ------------------------------------------------------------------
    # Operational and design limits (unchanged structure)
    # ------------------------------------------------------------------
    model.interconnection_expansion_limit_mw = pyo.Constraint(
        model.loadcases, model.interconnection_edges,
        rule=lambda m, lc, i, j, k, l, key: (
            m.ic_p_mw[lc, i, j, k, l, key]
            <= m.ic_capacity_mw[i, j, k, l, key] + m.ic_expansion_mw[i, j, k, l, key]
        )
    )
    model.interconnection_expansion_limit_kg = pyo.Constraint(
        model.loadcases, model.interconnection_edges,
        rule=lambda m, lc, i, j, k, l, key: (
            m.ic_mdot_kg_per_s[lc, i, j, k, l, key]
            <= m.ic_capacity_kg_per_s[i, j, k, l, key] + m.ic_expansion_kg_per_s[i, j, k, l, key]
        )
    )

    model.interconnection_operational_power_limit = pyo.Constraint(
        model.interconnection_edges,
        rule=lambda m, i, j, k, l, key: (
            m.ic_capacity_mw[i, j, k, l, key] + m.ic_expansion_mw[i, j, k, l, key]
            <= m.ic_max_capacity_mw[i, j, k, l, key]
        )
    )
    model.interconnection_operational_mass_limit = pyo.Constraint(
        model.interconnection_edges,
        rule=lambda m, i, j, k, l, key: (
            m.ic_capacity_kg_per_s[i, j, k, l, key] + m.ic_expansion_kg_per_s[i, j, k, l, key]
            <= m.ic_max_capacity_kg_per_s[i, j, k, l, key]
        )
    )

    if cfg.general.one_ic_constraint:
        eligible_ics = []

        for ic in model.ic_built.keys():
            i, j, k, l, key = ic
            edge_data = graph.edges[((i, j), (k, l), key)]

            if edge_data.get("ic_type") != "decentralized_heat_pump":
                eligible_ics.append(ic)

        if eligible_ics:
            model.ic_exactly_one = pyo.Constraint(
                expr=pyo.quicksum(
                    model.ic_built[ic] for ic in eligible_ics
                ) == 1
            )

    # No power flow / expansion if not built (Big-M = max_capacity)
    model.ic_flow_if_built = pyo.Constraint(
        model.loadcases, model.interconnection_edges,
        rule=lambda m, lc, i, j, k, l, key:
        m.ic_p_mw[lc, i, j, k, l, key]
        <= m.ic_max_capacity_mw[i, j, k, l, key] * m.ic_built[i, j, k, l, key]
    )
    model.ic_expansion_if_built = pyo.Constraint(
        model.interconnection_edges,
        rule=lambda m, i, j, k, l, key:
        m.ic_expansion_mw[i, j, k, l, key]
        <= (m.ic_max_capacity_mw[i, j, k, l, key]
            - m.ic_capacity_mw[i, j, k, l, key])
        * m.ic_built[i, j, k, l, key]
    )
    model.ic_expansion_kg_if_built = pyo.Constraint(
        model.interconnection_edges,
        rule=lambda m, i, j, k, l, key:
        m.ic_expansion_kg_per_s[i, j, k, l, key]
        <= (m.ic_max_capacity_kg_per_s[i, j, k, l, key]
            - m.ic_capacity_kg_per_s[i, j, k, l, key])
        * m.ic_built[i, j, k, l, key]
    )

    # ------------------------------------------------------------------
    # CHP heat-edge specific constraints
    # ------------------------------------------------------------------
    if len(model.ic_chp_heat) > 0:
        # CHP heat edges have no power side: fix power and power-expansion
        # to zero so they don't float freely.
        model.ic_chp_heat_power_zero = pyo.Constraint(
            model.loadcases, model.ic_chp_heat,
            rule=lambda m, lc, i, j, k, l, key:
            m.ic_p_mw[lc, i, j, k, l, key] == 0
        )
        model.ic_chp_heat_expansion_zero = pyo.Constraint(
            model.ic_chp_heat,
            rule=lambda m, i, j, k, l, key:
            m.ic_expansion_mw[i, j, k, l, key] == 0
        )
        # Gate gas-side and water-side mass flows by the build binary
        # (no power-side coupling to do this implicitly for heat edges).
        model.ic_chp_heat_mdot_gate = pyo.Constraint(
            model.loadcases, model.ic_chp_heat,
            rule=lambda m, lc, i, j, k, l, key:
            m.ic_mdot_kg_per_s[lc, i, j, k, l, key]
            <= m.ic_max_capacity_kg_per_s[i, j, k, l, key]
            * m.ic_built[i, j, k, l, key]
        )
        model.ic_chp_heat_mdot_to_gate = pyo.Constraint(
            model.loadcases, model.ic_chp_heat,
            rule=lambda m, lc, i, j, k, l, key:
            m.ic_mdot_to_kg_per_s[lc, i, j, k, l, key]
            <= (m.ic_max_capacity_kg_per_s[i, j, k, l, key]
                * m.ic_lhv_j_per_kg[i, j, k, l, key]
                * m.ic_eta_th[i, j, k, l, key]
                / (m.ic_cp_j_per_kg_k[i, j, k, l, key] * m._ic_delta_t))
            * m.ic_built[i, j, k, l, key]
        )

    # ------------------------------------------------------------------
    # CHP group build-linking: edges sharing a chp_group must have the
    # same build decision.
    # ------------------------------------------------------------------
    chp_groups = {}
    for e in model.ic_chps:
        i, j, k, l, key = e
        g = _edge(i, j, k, l, key).get("chp_group")
        if g is not None:
            chp_groups.setdefault(g, []).append(e)

    chp_links = [edges for edges in chp_groups.values() if len(edges) == 2]

    if chp_links:
        model.ic_chp_group_links = pyo.Constraint(
            range(len(chp_links)),
            rule=lambda m, idx:
            m.ic_built[chp_links[idx][0]] == m.ic_built[chp_links[idx][1]]
        )

def _setup_interconnections(mn, nets, interconnections_df, config):
    """Wire interconnections and heat-pump couplings into the multinet.

    If ``config.general.interconnection`` is set, every row of
    ``interconnections_df`` is registered as an interconnection. If
    ``config.general.heatpumps`` is set, heat-pump couplings are created
    automatically between every power-bus and pipe-junction that share a
    common house identifier (``from_house``/``to_house`` columns).

    Parameters
    ----------
    mn : hypercap.optimization.multinet.MultiNet
        Multinet to which interconnections are added.
    nets : list
        Ordered list of pandapower/pandapipes nets.
    interconnections_df : pandas.DataFrame or None
        Table describing explicit interconnections; ignored if None.
    config : object
        Configuration object with ``general.interconnection`` and
        ``general.heatpumps`` flags.
    """
    if config.general.interconnection:
        if interconnections_df is not None:
            for row in interconnections_df.to_dict("records"):
                mn.add_interconnection(**row)

    if config.general.heatpumps:
        power_nets = [(i, n) for i, n in enumerate(nets) if isinstance(n, ppo.pandapowerNet)]
        pipe_nets = [(i, n) for i, n in enumerate(nets) if isinstance(n, pps.pandapipesNet)]

        for idx_pp_net, pp_net in power_nets:
            df_bus = pp_net.bus

            for idx_pipe_net, pipe_net in pipe_nets:
                df_junction = pipe_net.junction

                if "from_house" not in df_bus.columns or "to_house" not in df_junction.columns:
                    continue

                for idx_from, from_val in df_bus["from_house"].items():
                    if pd.isna(from_val):
                        continue

                    matching_indices = df_junction.index[df_junction["to_house"] == from_val]

                    for idx_to in matching_indices:
                        max_capacity_kg_per_s = (
                            pipe_net.sink.loc[
                                pipe_net.sink["junction"] == idx_to, "mdot_kg_per_s"
                            ].item()
                        )

                        mn.add_interconnection(
                            from_net=idx_pp_net,
                            from_bus=idx_from,
                            to_net=idx_pipe_net,
                            to_bus=idx_to,
                            max_capacity_kg_per_s=max_capacity_kg_per_s,
                            ic_type="decentralized_heat_pump",
                        )