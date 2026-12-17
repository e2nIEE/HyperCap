"""Investment cost objective of the expansion optimization.
"""
import pyomo.environ as pyo

from hypercap.optimization.pandapipes2model import _allow_diameter_reduction


def add_objective_function(model: pyo.Model, job) -> None:
    """Add all cost expressions and the minimizing objective to ``model``.

    Builds per-component cost expressions for pipes, power lines,
    interconnections, and heat pumps, sums them into a total investment
    cost (EUR) net of diameter-reduction savings, scales to M€, and sets
    it as the minimizing objective.

    Only the share of an expansion above the element's optional capacity
    limit (``net.line.max_capacity_mva`` for lines, ``net.pipe.max_diameter_m``
    for pipes) is priced higher via
    ``cfg.cost.capacity_exceeded_cost_factor``; with the default factor of
    ``1.0`` the surcharge vanishes.

    Parameters
    ----------
    model : pyomo.environ.Model
        Concrete model to extend with cost expressions and objective.
    job : hypercap.job.Job
        Job whose ``config.cost`` fields supply the cost coefficients.

    Returns
    -------
    None
    """
    cfg = job.config
    OBJ_SCALE_EUR = 1e6  # optimize in M€

    pipe_fixed = cfg.cost.pipe_fixed_eur_per_km
    pipe_var = cfg.cost.pipe_variable_eur_per_m_km
    reduction_savings = getattr(
        cfg.cost, "pipe_reduction_savings_eur_per_m_km", 0.0
    )
    line_fixed = cfg.cost.power_line_fixed_eur_per_km
    line_var = cfg.cost.power_line_variable_eur_per_mva_km
    trafo_fixed = cfg.cost.trafo_fixed_eur
    trafo_var = cfg.cost.trafo_variable_eur_per_mva
    ic_fixed = cfg.cost.ic_fixed_eur
    ic_var = cfg.cost.ic_variable_eur_per_mw
    hp_fixed = cfg.cost.hp_fixed_eur
    hp_var = cfg.cost.hp_variable_eur_per_mw
    ely_fixed = cfg.cost.ely_fixed_eur
    ely_var = cfg.cost.ely_variable_eur_per_mw
    chp_fixed = cfg.cost.chp_fixed_eur
    chp_var = cfg.cost.chp_variable_eur_per_mw
    capacity_exceeded_factor = cfg.cost.capacity_exceeded_cost_factor
    slack_junction_fixed = cfg.cost.slack_junction_fixed_eur
    slack_junction_var = cfg.cost.slack_junction_variable_eur_per_mva

    def pipe_over_capacity_cost_rule(m, *p):
        """Surcharge on the diameter share built above the per-pipe limit.

        Zero for pipes without a finite ``net.pipe.max_diameter_m`` limit.
        Otherwise only the exceeding share (``pipe_over_capacity_m``) is
        priced higher: ``(factor - 1) * pipe_var * excess * length``.
        """
        if p not in m.capacity_limited_pipes:
            return 0.0
        return (
            (capacity_exceeded_factor - 1.0)
            * pipe_var
            * m.pipe_over_capacity_m[p]
            * m.pipe_length_km[p]
        )
    model.pipe_variable_cost_eur = pyo.Expression(
        model.pipes,
        rule=lambda m, *p: pipe_var * m.pipe_diameter_expanded_m[p] * m.pipe_length_km[p] * m.is_pipe_expanded[p],
    )

    model.pipe_fixed_cost_eur = pyo.Expression(
        model.pipes,
        rule=lambda m, *p: pipe_fixed * m.pipe_length_km[p] * m.is_pipe_expanded[p],
    )

    model.pipe_over_capacity_cost_eur = pyo.Expression(
        model.pipes,
        rule=pipe_over_capacity_cost_rule,
    )

    model.pipe_total_cost_eur = pyo.Expression(
        model.pipes,
        rule=lambda m, *p: m.pipe_fixed_cost_eur[p]
                            + m.pipe_variable_cost_eur[p]
                            + m.pipe_over_capacity_cost_eur[p],
    )

    model.total_pipe_investment_costs_eur = pyo.Expression(
        expr=pyo.quicksum(model.pipe_total_cost_eur[p] for p in model.pipes)
    )

    if _allow_diameter_reduction(cfg):
        model.pipe_reduction_savings_eur = pyo.Expression(
            model.pipes,
            rule=lambda m, *p: reduction_savings
            * m.pipe_diameter_reduction_m[p]
            * m.pipe_length_km[p],
        )

        model.total_pipe_reduction_savings_eur = pyo.Expression(
            expr=pyo.quicksum(model.pipe_reduction_savings_eur[p] for p in model.pipes)
            if len(model.pipes) > 0 else 0.0
        )
    else:
        # Diameter reduction is disabled: no savings, constant zero
        # placeholder keeps downstream references (result handling) safe.
        model.total_pipe_reduction_savings_eur = pyo.Expression(expr=0.0)

    def line_over_capacity_cost_rule(m, *l):
        """Surcharge on the MVA share built above the per-line limit.

        Zero for lines without a finite ``net.line.max_capacity_mva``
        limit. Otherwise only the exceeding share (``line_over_capacity_mva``)
        is priced higher:
        ``(factor - 1) * (line_fixed/100 + line_var) * excess * length``.
        """
        if l not in m.capacity_limited_lines:
            return 0.0
        return (
            (capacity_exceeded_factor - 1.0)
            * (line_fixed / 100.0 + line_var)
            * m.line_over_capacity_mva[l]
            * m.line_length_km[l]
        )

    model.line_over_capacity_cost_eur = pyo.Expression(
        model.lines,
        rule=line_over_capacity_cost_rule,
    )

    model.power_line_total_cost_eur = pyo.Expression(
        model.lines,
        rule=lambda m, *l: m.line_length_km[l] * (
            line_fixed * m.line_built[l]
            + line_var * m.line_s_expansion_mva[l]
        ) + m.line_over_capacity_cost_eur[l],
    )

    # Power nets only: slack transformer expansion is a power-grid asset.
    # Pipe-oriented (heating/gas) models never define trafo_buses.
    if hasattr(model, "trafo_buses"):
        model.slack_bus_total_cost_eur = pyo.Expression(
            model.trafo_buses,
            rule=lambda m, *sb: trafo_fixed * m.trafo_built[sb]
                                + trafo_var * m.trafo_s_expansion_mva[sb],
        )
        model.total_slack_bus_investment_costs_eur = pyo.Expression(
            expr=pyo.quicksum(
                model.slack_bus_total_cost_eur[sb] for sb in model.trafo_buses
            )
        )
    else:
        # Constant zero placeholder keeps downstream references
        # (result handling, total objective) safe.
        model.total_slack_bus_investment_costs_eur = pyo.Expression(expr=0.0)

    # Pipe grids only: pure power models without pipes never define
    # slack_junctions.
    if hasattr(model, "slack_junctions"):
        model.slack_junction_total_cost_eur = pyo.Expression(
            model.slack_junctions,
            rule=lambda m, *sj: slack_junction_fixed * m.slack_junction_built[sj]
                                + slack_junction_var * m.slack_junction_expansion_mw[sj],
        )
        model.total_slack_junction_investment_costs_eur = pyo.Expression(
            expr=pyo.quicksum(
                model.slack_junction_total_cost_eur[sj] for sj in model.slack_junctions
            )
        )
    else:
        model.total_slack_junction_investment_costs_eur = pyo.Expression(expr=0.0)

    model.total_power_line_investment_costs_eur = pyo.Expression(
        expr=pyo.quicksum(model.power_line_total_cost_eur[l] for l in model.lines)
    )

    model.ic_total_cost_eur = pyo.Expression(
        model.ic_grid_connections,
        rule=lambda m, i, j, k, l, key:
            ic_fixed * m.ic_built[i, j, k, l, key]
            + ic_var * m.ic_expansion_mw[i, j, k, l, key],
    )

    model.total_ic_investment_costs_eur = pyo.Expression(
        expr=pyo.quicksum(model.ic_total_cost_eur[ic] for ic in model.ic_grid_connections)
    )

    model.hp_total_cost_eur = pyo.Expression(
        model.ic_heat_pumps,
        rule=lambda m, i, j, k, l, key:
            hp_fixed * m.ic_built[i, j, k, l, key]
            + hp_var * m.ic_expansion_mw[i, j, k, l, key],
    )

    model.total_hp_investment_costs_eur = pyo.Expression(
        expr=pyo.quicksum(model.hp_total_cost_eur[ic] for ic in model.ic_heat_pumps)
    )

    model.ely_total_cost_eur = pyo.Expression(
        model.ic_electrolyzers,
        rule=lambda m, i, j, k, l, key:
            ely_fixed * m.ic_built[i, j, k, l, key]
            + ely_var * m.ic_expansion_mw[i, j, k, l, key],
    )

    model.total_ely_investment_costs_eur = pyo.Expression(
        expr=pyo.quicksum(model.ely_total_cost_eur[ic] for ic in model.ic_electrolyzers)
        if len(model.ic_electrolyzers) > 0 else 0.0
    )

    model.chp_total_cost_eur = pyo.Expression(
        model.ic_chp_power,
        rule=lambda m, i, j, k, l, key:
            chp_fixed * m.ic_built[i, j, k, l, key]
            + chp_var * m.ic_expansion_mw[i, j, k, l, key],
    )

    model.total_chp_investment_costs_eur = pyo.Expression(
        expr=pyo.quicksum(model.chp_total_cost_eur[ic] for ic in model.ic_chp_power)
        if len(model.ic_chp_power) > 0 else 0.0
    )

    model.custom_ic_total_cost_eur = pyo.Expression(
        model.ic_custom,
        rule=lambda m, i, j, k, l, key:
            ic_fixed * m.ic_built[i, j, k, l, key]
            + ic_var * m.ic_expansion_mw[i, j, k, l, key],
    )

    model.total_custom_ic_investment_costs_eur = pyo.Expression(
        expr=pyo.quicksum(model.custom_ic_total_cost_eur[ic] for ic in model.ic_custom)
        if len(model.ic_custom) > 0 else 0.0
    )

    model.total_investment_costs_eur = pyo.Expression(
        expr=model.total_pipe_investment_costs_eur
        + model.total_power_line_investment_costs_eur
        + model.total_ic_investment_costs_eur
        + model.total_hp_investment_costs_eur
        + model.total_ely_investment_costs_eur
        + model.total_chp_investment_costs_eur
        + model.total_custom_ic_investment_costs_eur
        + model.total_slack_bus_investment_costs_eur
        + model.total_slack_junction_investment_costs_eur
    )

    model.total_investment_costs_meur = pyo.Expression(
        expr=model.total_investment_costs_eur / OBJ_SCALE_EUR
    )

    model.objective = pyo.Objective(
        expr=model.total_investment_costs_meur,
        sense=pyo.minimize,
    )