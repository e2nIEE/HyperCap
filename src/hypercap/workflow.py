"""Workflow helpers that build the network graph from a MultiNet and
construct/solve the Pyomo model.
"""
from hypercap.optimization.graph import create_graph_from_multinet
import pyomo.environ as pyo
import logging

logger = logging.getLogger(__name__)


def _coefficient_range(model, max_rows=None):
    """Scan all active linear/quadratic constraint rows for coefficient
    magnitudes.

    For every active constraint the standard (linear and, where present,
    quadratic) representation is inspected; zero coefficients are
    ignored. The constraint right-hand sides (finite lower/upper bounds
    as they appear in the solver LP/MIP file after moving the body
    constants) are collected separately.

    Parameters
    ----------
    model : pyomo.environ.ConcreteModel
        Model to inspect (needs not be solved).
    max_rows : int, optional
        Soft cap on the number of rows scanned (default: no cap).

    Returns
    -------
    dict
        ``min_abs_coefficient``, ``max_abs_coefficient``,
        ``range_ratio`` (max/min), ``n_coefficients``, ``n_rows``,
        ``n_rows_skipped`` and ``min_abs_rhs``/``max_abs_rhs``.
    """
    from pyomo.repn.standard_repn import generate_standard_repn

    min_c = None
    max_c = 0.0
    min_r = None
    max_r = 0.0
    n_coef = 0
    n_rows = 0
    n_skipped = 0

    for con in model.component_objects(pyo.Constraint, active=True):
        for idx in con:
            row = con[idx]
            n_rows += 1
            if max_rows is not None and n_rows > max_rows:
                break
            try:
                repn = generate_standard_repn(row.body, quadratic=True)
            except (TypeError, ValueError):
                n_skipped += 1
                continue

            for coef in repn.linear_coefs:
                a = abs(float(pyo.value(coef)))
                if a > 0.0:
                    n_coef += 1
                    if min_c is None or a < min_c:
                        min_c = a
                    if a > max_c:
                        max_c = a

            for coef in (repn.quadratic_coefs or ()):
                a = abs(float(pyo.value(coef)))
                if a > 0.0:
                    n_coef += 1
                    if min_c is None or a < min_c:
                        min_c = a
                    if a > max_c:
                        max_c = a

            rhs = -float(pyo.value(repn.constant) or 0.0)
            if row.lower is not None:
                bound = float(pyo.value(row.lower)) + rhs
                if bound != 0.0:
                    b = abs(bound)
                    if min_r is None or b < min_r:
                        min_r = b
                    if b > max_r:
                        max_r = b
            if row.upper is not None:
                bound = float(pyo.value(row.upper)) + rhs
                if bound != 0.0:
                    b = abs(bound)
                    if min_r is None or b < min_r:
                        min_r = b
                    if b > max_r:
                        max_r = b
        else:
            continue
        break

    return {
        "min_abs_coefficient": min_c,
        "max_abs_coefficient": max_c if min_c is not None else None,
        "range_ratio": (max_c / min_c) if min_c else None,
        "n_coefficients": n_coef,
        "n_rows": n_rows,
        "n_rows_skipped": n_skipped,
        "min_abs_rhs": min_r,
        "max_abs_rhs": max_r if min_r is not None else None,
    }


def build_quality_report(model, results, constraint_tol=1e-8, max_violations=10):
    """Build a post-solve quality report for a Pyomo model.

    Collects solver status and timing, objective value(s), a sample of
    constraint violations beyond ``constraint_tol``, coefficient-range
    statistics over all constraint rows, and a small sample of
    variable values.

    Parameters
    ----------
    model : pyomo.environ.ConcreteModel
        Solved Pyomo model to inspect.
    results : pyomo.opt.SolverResults
        Solver results returned by ``solver.solve``.
    constraint_tol : float, optional
        Absolute tolerance used when detecting constraint violations
        (default ``1e-8``).
    max_violations : int, optional
        Maximum number of violations kept in the returned sample
        (default ``10``).

    Returns
    -------
    dict
        Mapping with keys ``solver_status``, ``termination_condition``,
        ``solver_message``, ``iterations``, ``solver_time_sec``,
        ``objectives``, ``num_violated_constraints``, ``violations_sample``,
        ``coefficient_range`` and ``variables_sample``.
    """
    report = {}

    report["solver_status"] = str(results.solver.status)
    report["termination_condition"] = str(results.solver.termination_condition)
    report["solver_message"] = str(results.solver.message)
    report["iterations"] = getattr(results.solver, "iterations", None)
    report["solver_time_sec"] = getattr(results.solver, "time", None)

    objs = {}
    for obj in model.component_objects(pyo.Objective, active=True):
        objs[obj.name] = pyo.value(obj)
    report["objectives"] = objs

    violations = []
    for c in model.component_objects(pyo.Constraint, active=True):
        for idx in c:
            body_val = pyo.value(c[idx].body)
            lb = c[idx].lower
            ub = c[idx].upper
            if lb is not None and body_val < lb - constraint_tol:
                violations.append({
                    "constraint": c.name,
                    "index": idx,
                    "value": body_val,
                    "bound": lb,
                    "type": "below_lower"
                })
            if ub is not None and body_val > ub + constraint_tol:
                violations.append({
                    "constraint": c.name,
                    "index": idx,
                    "value": body_val,
                    "bound": ub,
                    "type": "above_upper"
                })
    report["num_violated_constraints"] = len(violations)
    report["violations_sample"] = violations[:max_violations]

    report["coefficient_range"] = _coefficient_range(model)

    vars_sample = {}
    for v in model.component_objects(pyo.Var, active=True):
        for idx in v:
            vars_sample[f"{v.name}{idx}"] = pyo.value(v[idx])
            if len(vars_sample) >= 20:
                break
    report["variables_sample"] = vars_sample

    return report


def setup_graph(job, mn):
    """Create the optimization graph from a multinet and store it on the job.

    Parameters
    ----------
    job : hypercap.job.Job
        Job whose ``graph`` attribute will be populated.
    mn : hypercap.optimization.multinet.MultiNet
        Multinet to translate into an optimization graph.

    Returns
    -------
    networkx.Graph
        The graph created from ``mn``.
    """
    G = create_graph_from_multinet(mn, job)
    job.graph = G
    job.log("Graph created from multinet.")
    return G


def run_pyomo_model(job):
    """Solve ``job.model`` with the configured solver.

    The solver is selected from ``job.config.solver.name`` (``"scip"`` or
    ``"gurobi"``) and configured from the matching fields of
    ``job.config.solver``. The results are stored on the job under
    ``job.results["solver_results"]`` and via ``job.store_result``.

    Parameters
    ----------
    job : hypercap.job.Job
        Job holding the model to solve.

    Returns
    -------
    tuple
        ``(job.model, results)`` where ``results`` is the SolverResults
        returned by the solver.

    Raises
    ------
    ValueError
        If ``job.model`` is ``None`` or the configured solver name is
        not supported.
    """
    if job.model is None:
        raise ValueError("Job has no model. Run setup_pyomo_model first.")

    cfg = job.config.solver

    tee = cfg.tee
    if cfg.name == "gurobi":
        solver = pyo.SolverFactory("gurobi", solver_io=cfg.io)
        solver.options["MIPGap"] = cfg.mip_gap
        solver.options["FeasibilityTol"] = cfg.feasibility_tol
        solver.options["NumericFocus"] = cfg.numeric_focus
        solver.options["TimeLimit"] = cfg.time_limit_s
        if cfg.threads > 0:
            solver.options["Threads"] = cfg.threads
    elif cfg.name == "scip":
        solver = pyo.SolverFactory("scip", solver_io="python")
        solver.options["limits/gap"] = cfg.mip_gap
        solver.options["limits/time"] = cfg.time_limit_s
        solver.options["numerics/feastol"] = cfg.feasibility_tol
        if not tee:
            # Silencing SCIP's own message handler avoids stdout deadlocks
            # when solving from non-terminal frontends (e.g. Jupyter kernels).
            solver.options["display/verblevel"] = 0
    elif cfg.name == "scip_direct":
        # Pyomo's modern pyscipopt-based interface (no SCIP executable needed)
        solver = pyo.SolverFactory("scip_direct")
        solver.options["limits/gap"] = cfg.mip_gap
        solver.options["limits/time"] = cfg.time_limit_s
        solver.options["numerics/feastol"] = cfg.feasibility_tol
        if not tee:
            # Silencing SCIP's own message handler avoids stdout deadlocks
            # when solving from non-terminal frontends (e.g. Jupyter kernels).
            solver.options["display/verblevel"] = 0
    else:
        raise ValueError(
            f"Unsupported solver name: {cfg.name!r}. "
            f"Supported solvers are 'scip', 'scip_direct' and 'gurobi'."
        )

    results = solver.solve(job.model, tee=tee)

    job.results["solver_results"] = results

    termination = str(
        getattr(results.solver.termination_condition, "value",
                results.solver.termination_condition)
    )

    # Pyomo (>= 6.10) maps SCIP's "gap limit reached" (and similar limit
    # exits) to the generic TerminationCondition.other even though a
    # proven-gap incumbent solution exists. Recover the specific reason
    # from the solver message so downstream checks treat these runs as
    # limit exits with a usable solution instead of failures.
    if termination.split(".")[-1] == "other":
        msg = _solver_message(results)
        if msg is not None:
            msg_l = msg.lower()
            for reason in (
                "gap limit reached",
                "solution limit reached",
                "memory limit reached",
            ):
                if reason in msg_l:
                    termination = reason
                    break

    job.log(
        f"Pyomo model solved. "
        f"Status: {results.solver.status}, "
        f"Termination: {termination}"
    )

    job.store_result("termination_condition", termination)
    job.store_result("solver_status",         str(results.solver.status))

    return job.model, results


def _solver_message(results):
    """Return the solver's termination message, if any.

    Parameters
    ----------
    results : pyomo.opt.SolverResults
        Results object returned by ``solver.solve``.

    Returns
    -------
    str or None
        The termination message, or ``None`` if the results object does
        not carry one.
    """
    for getter in (
        lambda: results.solver.message,
        lambda: results["Solver"][0]["Termination message"],
    ):
        try:
            value = getter()
            if value:
                return str(value)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            continue
    return None


def diagnose_nan_inf(model: pyo.Model) -> None:
    """Log any NaN/Inf values among the model's Params and Expressions.

    Iterates over all active ``Param`` and ``Expression`` components of
    ``model`` and emits a warning for each value that is ``None``, NaN or
    Inf. If none are found, an informational message is logged.

    Parameters
    ----------
    model : pyomo.environ.Model
        Pyomo model to inspect.
    """
    import math
    logger.info("=== NaN/Inf Diagnose ===")
    found = False

    for comp in model.component_objects(pyo.Param, active=True):
        for idx in comp:
            try:
                val = pyo.value(comp[idx])
                if val is None or math.isnan(float(val)) or math.isinf(float(val)):
                    logger.warning("  PARAM  %s[%s] = %s", comp.name, idx, val)
                    found = True
            except (TypeError, ValueError):
                pass

    for comp in model.component_objects(pyo.Expression, active=True):
        for idx in comp:
            try:
                val = pyo.value(comp[idx])
                if val is None or math.isnan(float(val)) or math.isinf(float(val)):
                    logger.warning("  EXPR   %s[%s] = %s", comp.name, idx, val)
                    found = True
            except (TypeError, ValueError):
                pass

    if not found:
        logger.info("  No NaN/Inf found.")
