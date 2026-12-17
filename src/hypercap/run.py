"""High-level entry point that executes a complete HyperCap
optimization run from configuration to results.
"""
import math

from hypercap.job import Job
from hypercap.config.config import GridConfig
from hypercap.workflow import setup_graph, run_pyomo_model
from hypercap.optimization.multinet import MultiNet
from hypercap.postprocessing.result_handling import get_results_df, get_cost_breakdown
from hypercap.postprocessing.reinforcement_measures import get_reinforcement_measures
from hypercap.optimization.model import create_model_from_graph
from hypercap.config.config import _apply_kwargs_to_config
from hypercap.optimization.interconnections import _setup_interconnections


# Termination conditions that always come with a usable solution
_SUCCESS_CONDITIONS = {"optimal", "locallyOptimal", "globallyOptimal", "feasible"}

# Termination conditions that may come with a usable incumbent solution
_LIMIT_CONDITIONS = {
    "maxTimeLimit",
    "maxIterations",
    "maxEvaluations",
    "userInterrupt",
    "resourceInterrupt",
    # Specific limit exits recovered from the solver message by
    # run_pyomo_model when a solver/Pyomo version maps them to the
    # generic "other" condition (Pyomo >= 6.10 does this for SCIP):
    "gap limit reached",
    "solution limit reached",
    "memory limit reached",
}


def _to_str(value):
    """Convert Pyomo enums or plain strings to str (None stays None)."""
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _has_incumbent(solver_results):
    """Check whether the solver found a feasible solution (finite primal bound)."""
    try:
        problem = solver_results["Problem"][0]
    except (KeyError, IndexError, TypeError):
        return False

    sense = _to_str(problem.get("Sense", "minimize")).lower()
    bound = problem.get("Upper bound") if "min" in sense else problem.get("Lower bound")
    try:
        return bound is not None and math.isfinite(float(bound))
    except (TypeError, ValueError):
        return False


def _termination_message(solver_results):
    """Extract the solver's termination message, if available."""
    try:
        return solver_results["Solver"][0].get("Termination message")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def _check_solution(job):
    """
    Evaluate job.results.

    Returns
    -------
    tuple
        (ok, termination_condition, solver_status, message)
    """
    results = getattr(job, "results", None) or {}
    solver_results = results.get("solver_results")

    tc = _to_str(results.get("termination_condition"))
    status = _to_str(results.get("solver_status"))
    message = _termination_message(solver_results)

    if tc in _SUCCESS_CONDITIONS:
        return True, tc, status, message
    if tc in _LIMIT_CONDITIONS and _has_incumbent(solver_results):
        return True, tc, status, message
    return False, tc, status, message


def run_full_job(
    nets,
    interconnections_df=None,
    config: GridConfig = None,
    raise_on_failure=False,
    **kwargs,
):
    """Run the full preprocessing → optimization → postprocessing pipeline.

    Builds a :class:`MultiNet` from the supplied ``nets``, sets up the
    interconnections, creates and solves the Pyomo model, and extracts the
    post-processing results. If the optimization does not yield a usable
    solution, postprocessing is skipped.

    Parameters
    ----------
    nets : pandapower.Net or list[pandapower.Net]
        One or more pandapower networks to optimize jointly.
    interconnections_df : pandas.DataFrame, optional
        Dataframe describing the interconnections between the nets.
    config : GridConfig, optional
        Configuration object. Defaults to a new ``GridConfig``.
    raise_on_failure : bool, optional
        If True, raise a ``RuntimeError`` when the optimization fails.
        If False (default), log the failure and return ``(job, None)``.
    **kwargs
        Extra keyword arguments applied to ``config`` via
        ``_apply_kwargs_to_config``.

    Returns
    -------
    tuple
        ``(job, expansion_result_df)`` where ``job`` is the
        :class:`~hypercap.job.Job` and ``expansion_result_df`` is the
        dataframe produced by :func:`get_results_df`, or ``None`` if the
        optimization failed.
    """
    if config is None:
        config = GridConfig()

    _apply_kwargs_to_config(config, kwargs)

    if not isinstance(nets, (list, tuple)):
        nets = [nets]

    job = Job()
    job.log(f"Starting job with {len(nets)} net(s)")
    job.config = config

    mn = MultiNet()
    for idx, net in enumerate(nets):
        mn.add_net(net, index=idx)
    job.log("MultiNet created and nets added.")

    _setup_interconnections(mn, nets, interconnections_df, config)

    setup_graph(job, mn)
    job.log("Graph created.")

    create_model_from_graph(job)
    job.log("Pyomo model created.")

    # --- Optimization with fallback ---------------------------------------
    try:
        run_pyomo_model(job)
    except Exception as exc:
        msg = f"Optimization raised an exception: {exc!r}. Postprocessing skipped."
        job.log(msg)
        if raise_on_failure:
            raise RuntimeError(msg) from exc
        return job, None

    ok, tc, status, message = _check_solution(job)
    if not ok:
        msg = (
            f"Optimization failed (termination: {tc}, status: {status}"
            + (f", message: {message}" if message else "")
            + "). Postprocessing skipped."
        )
        job.log(msg)
        if raise_on_failure:
            raise RuntimeError(msg)
        return job, None

    if tc != "optimal":
        job.log(
            f"Warning: solution not proven optimal (termination: {tc}). "
            "Results are based on the best solution found."
        )
    job.log("Optimization completed.")

    # --- Postprocessing ----------------------------------------------------
    # TODO: per-loadcase postprocessing; results currently use a single
    # representative optimum across all loadcases.
    expansion_result_df = get_results_df(job)
    get_cost_breakdown(job)
    get_reinforcement_measures(job)
    job.log("Results extracted.")

    return job, expansion_result_df