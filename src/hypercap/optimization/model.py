"""Assembly of the complete Pyomo MILP model from the network graph.
"""
import pyomo.environ as pyo
from hypercap.optimization.pandapower2model import (
    add_power_grid_elements_to_model, add_power_grid_constraints_to_model)
from hypercap.optimization.pandapipes2model import (
    add_pipe_grid_elements_to_model, add_pipe_grid_constraints_to_model)
from hypercap.optimization.objective import add_objective_function
from hypercap.optimization.interconnections import initialize_interconnections, \
    add_edge_interconnection_constraints
def create_model_from_graph(job) -> pyo.Model:
    """Build the concrete Pyomo optimization model for ``job``.

    Assembles power grid elements, pipe grid elements, interconnections,
    their respective constraints, and the objective function onto a
    fresh ``ConcreteModel`` and stores it back on ``job``.

    Parameters
    ----------
    job : hypercap.job.Job
        Job carrying the graph, config, and loadcase count.

    Returns
    -------
    pyomo.environ.Model
        The fully populated concrete model.
    """

    model = pyo.ConcreteModel()
    cfg = job.config
    n_loadcases = job.n_load_cases
    # TODO: give loadcases proper names; for now they are plain indices.
    model.loadcases = pyo.Set(
        initialize=range(n_loadcases),
    )

    add_power_grid_elements_to_model(job, model)
    add_pipe_grid_elements_to_model(job, model)


    initialize_interconnections(
        model, job.graph,
        delta_T_K=cfg.thermal.delta_T_K,
    )

    add_power_grid_constraints_to_model(job, model)
    add_pipe_grid_constraints_to_model(job, model)

    if (cfg.general.heatpumps or cfg.general.interconnection
            or cfg.general.electrolyzer or cfg.general.chp
            or len(cfg.general.custom_ic_types) > 0):
        add_edge_interconnection_constraints(
            model, job.graph, cfg,
            delta_T_K=cfg.thermal.delta_T_K,
        )


    job.model = model

    add_objective_function(model, job)
    return model

