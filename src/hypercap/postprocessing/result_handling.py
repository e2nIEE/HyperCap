"""
Result extraction and comparison utilities for hypercap.

Functions:
    compare_mass_flow  — Compare pipe mass flows between pandapipes and hypercap.
    compare_headloss   — Compare head losses between pandapipes and hypercap.
    plot_comparison    — Bar plot comparing two tools side-by-side.
    get_results        — Extract edge parameters from job and store in job.results.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pyomo.environ as pyo

from hypercap.postprocessing.extract_results import assign_data_to_graph
from hypercap.toolbox.equations import (
    pipe_capacity_mw,
    max_velocity_from_dp_per_m,
    gas_pipe_chemical_power_mw,
)


def compare_mass_flow(net, model) -> pd.DataFrame:
    """Compare pipe mass flow [kg/s] between pandapipes and hypercap model.

    Parameters
    ----------
    net : pandapipes.pandapipesNet
        Solved pandapipes network.
    model : pyomo.environ.ConcreteModel
        Solved hypercap model exposing ``edge_mass_flow_kg_per_s``.

    Returns
    -------
    pandas.DataFrame
        Rows of ``edge``, ``flow_kg_per_s`` and ``tool`` sorted by edge.
    """
    records = []

    for idx in net.pipe.index:
        records.append({
            "edge": idx,
            "flow_kg_per_s": -net.res_pipe.loc[idx, "mdot_from_kg_per_s"],
            "tool": "pandapipes",
        })

    for key in model.edge_mass_flow_kg_per_s:
        records.append({
            "edge": key[-1],
            "flow_kg_per_s": model.edge_mass_flow_kg_per_s[key].value,
            "tool": "hypercap",
        })

    return (
        pd.DataFrame(records)
        .sort_values(by=["edge", "tool"], ascending=[True, False])
        .reset_index(drop=True)
    )


def compare_headloss(net, model) -> pd.DataFrame:
    """Compare specific pressure loss [Pa/m] between pandapipes and hypercap model.

    Parameters
    ----------
    net : pandapipes.pandapipesNet
        Solved pandapipes network.
    model : pyomo.environ.ConcreteModel
        Solved hypercap model exposing ``edge_head_loss`` and
        ``edge_length_km``.

    Returns
    -------
    pandas.DataFrame
        Rows of ``edge``, ``delta_p_per_m`` and ``tool`` sorted by edge.
    """
    records = []

    for idx in net.pipe.index:
        records.append({
            "edge": idx,
            "delta_p_per_m": -net.res_pipe.loc[idx, "pressure_loss_pa_per_m"],
            "tool": "pandapipes",
        })

    for key in model.edge_head_loss:
        length_m = pyo.value(model.edge_length_km[key]) * 1e3
        records.append({
            "edge": key[-1],
            "delta_p_per_m": pyo.value(model.edge_head_loss[key]) / length_m,
            "tool": "hypercap",
        })

    return (
        pd.DataFrame(records)
        .sort_values(by=["edge", "tool"], ascending=[True, False])
        .reset_index(drop=True)
    )


def plot_comparison(data: pd.DataFrame, y: str = "flow_kg_per_s") -> None:
    """Bar plot comparing two tools side-by-side.

    Parameters
    ----------
    data : pandas.DataFrame
        DataFrame with ``edge``, ``tool`` and a value column ``y``.
    y : str, optional
        Name of the value column to plot (default ``"flow_kg_per_s"``).
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=data, x="edge", y=y, hue="tool", ax=ax, width=0.5)
    ax.set_xlabel("Edge")
    ax.set_ylabel(y)
    ax.set_title(f"Comparison: {y}")
    plt.tight_layout()
    plt.show(block=True)


_BASELINE_PARAMS = [
    "line_length_km",
    "pipe_length_km",
    "line_s_mva",
    "line_s_expansion_mva",
    "pipe_diameter_expanded_m",
    "pipe_diameter_expansion_m",
    "pipe_diameter_m",
    "ic_p_mw",
    "ic_mdot_kg_per_s",
    "ic_mdot_to_kg_per_s",
    "ic_expansion_mw",
    "ic_expansion_kg_per_s",
    "ic_built",
    "pipe_mass_flow_kg_per_s",
]

_CALCULATION_PARAMS = [
    "pipe_friction_mm",
    "pipe_mu_Pa_s",
    "pipe_rho_kp_per_m3",
]


import pyomo.environ as pyo


def get_results_df(job, overwrite: bool = False) -> pd.DataFrame:
    """Create the edge-level results DataFrame including capacity and costs.

    Pushes model variables onto ``job.graph`` edge attributes, computes
    per-edge capacity expansion and investment cost, assembles a DataFrame
    indexed by ``(u, v, key)`` and merges it with any existing
    ``main_results_df`` unless ``overwrite`` is set. The full DataFrame and
    pipe/line splits are stored on ``job.results``.

    Parameters
    ----------
    job : hypercap.job.Job
        Job with a solved model and graph.
    overwrite : bool, optional
        If ``True``, replace any existing ``main_results_df`` instead of
        merging (default ``False``).

    Returns
    -------
    pandas.DataFrame
        The final merged results DataFrame.

    Raises
    ------
    ValueError
        If ``job.graph`` or ``job.model`` is ``None``.
    """

    if job.graph is None or job.model is None:
        raise ValueError("Job has no graph or model — run earlier stages first.")

    cfg = job.config
    parameters = list(dict.fromkeys(_BASELINE_PARAMS))

    for var_name in parameters + _CALCULATION_PARAMS:
        if hasattr(job.model, var_name):
            assign_data_to_graph(job, var_name=var_name)
        else:
            job.log(f"Variable '{var_name}' not found in model — skipping.")

    records = []

    for u, v, key, data in job.graph.edges(keys=True, data=True):

        row = {"u": u, "v": v, "key": key}

        edge_type = data.get("type")
        fluid = data.get("fluid")

        if edge_type == "liquid_pipe" and fluid == "water":
            base_d = data.get("pipe_diameter_m", 0.0)
            new_d = data.get("pipe_diameter_expanded_m", 0.0)

            base_capacity_mw = _liquid_pipe_capacity(data, cfg, base_d)
            new_capacity_mw = _liquid_pipe_capacity(data, cfg, new_d)

            capacity_expansion_mw = max(
                0.0, new_capacity_mw - base_capacity_mw
            )

        elif edge_type == "gas_pipe":
            base_d = data.get("pipe_diameter_m", 0.0)
            new_d = data.get("pipe_diameter_expanded_m", 0.0)

            base_capacity_mw = _gas_pipe_capacity(data, cfg, base_d)
            new_capacity_mw = _gas_pipe_capacity(data, cfg, new_d)

            capacity_expansion_mw = max(
                0.0, new_capacity_mw - base_capacity_mw
            )

        elif edge_type == "power_line":
            original_s_mva = data.get("line_s_mva", 0.0)
            expansion_s_mva = data.get("line_s_expansion_mva", 0.0)

            row["line_s_mva"] = original_s_mva
            row["line_s_expansion_mva"] = expansion_s_mva
            row["line_s_mva_expanded"] = original_s_mva + expansion_s_mva
            capacity_expansion_mw = data.get(
                "line_s_expansion_mva", 0.0
            )

        elif edge_type == "interconnection":
            capacity_expansion_mw = data.get("ic_expansion_mw", 0.0)

        else:
            capacity_expansion_mw = 0.0

        cost_eur = 0.0

        if edge_type in {"liquid_pipe", "gas_pipe"}:
            if hasattr(job.model, "pipes") and (u, v, key) in job.model.pipes:
                cost_eur = pyo.value(
                    job.model.pipe_total_cost_eur[u, v, key]
                )

        elif edge_type == "power_line":
            if hasattr(job.model, "lines") and (u, v, key) in job.model.lines:
                cost_eur = pyo.value(
                    job.model.power_line_total_cost_eur[u, v, key]
                )

        elif edge_type == "interconnection":
            cost_eur = _ic_cost_eur(job.model, (u, v, key))

        job.graph[u][v][key]["capacity_expansion_mw"] = (
            capacity_expansion_mw
        )
        job.graph[u][v][key]["cost_eur"] = cost_eur

        row["capacity_expansion_mw"] = capacity_expansion_mw
        row["cost_eur"] = cost_eur

        for param in parameters:
            row[param] = data.get(param)

        records.append(row)

    if not records:
        columns = ["capacity_expansion_mw", "cost_eur"] + parameters

        df_new = pd.DataFrame(
            columns=columns,
            index=pd.MultiIndex.from_tuples(
                [],
                names=["u", "v", "key"],
            ),
        )

    else:
        df_new = pd.DataFrame(records).set_index(
            ["u", "v", "key"]
        )

    if "main_results_df" in job.results and not overwrite:

        df_existing = job.results["main_results_df"].reindex(
            df_new.index
        )

        df_existing.update(df_new)

        for col in df_new.columns.difference(df_existing.columns):
            df_existing[col] = df_new[col]

        df_final = df_existing

    else:
        df_final = df_new

    pipes_df = df_final[
        df_final["pipe_diameter_m"].notna()
    ].copy()

    pipes_df = _drop_all_nan_columns(pipes_df)

    lines_df = df_final[
        df_final["line_s_mva"].notna()
    ].copy()

    lines_df = _drop_all_nan_columns(lines_df)

    job.store_result("main_results_df", df_final)

    job.store_result(
        "main_results",
        {
            "all": df_final,
            "pipes": pipes_df,
            "power_lines": lines_df,
        },
    )

    return df_final

_IC_COST_SETS = [
    ("ic_grid_connections", "ic_total_cost_eur"),
    ("ic_heat_pumps", "hp_total_cost_eur"),
    ("ic_electrolyzers", "ely_total_cost_eur"),
    ("ic_chp_power", "chp_total_cost_eur"),
    ("ic_custom", "custom_ic_total_cost_eur"),
]


def _ic_cost_eur(model, edge) -> float:
    """Investment cost [EUR] of one interconnection edge.

    Looks up the edge in the technology-specific Pyomo sets and reads
    the matching per-edge cost expression. CHP heat edges (no power
    side) carry no cost themselves — their cost is booked on the
    linked CHP power edge — so 0.0 is returned for them.

    Parameters
    ----------
    model : pyomo.environ.Model
        Solved model with interconnection cost expressions.
    edge : tuple
        Interconnection edge tuple ``(u_net, u_node, v_net, v_node, key)``.

    Returns
    -------
    float
        Investment cost in EUR (0.0 if the edge is in no cost set).
    """
    for set_name, expr_name in _IC_COST_SETS:
        ic_set = getattr(model, set_name, None)
        if ic_set is not None and edge in ic_set:
            return pyo.value(getattr(model, expr_name)[edge])
    return 0.0


def _liquid_pipe_capacity(data: dict, cfg, d_m: float) -> float:
    """Thermal capacity [MW] of a liquid pipe for diameter ``d_m``.

    Parameters
    ----------
    data : dict
        Edge attributes including ``rho``, ``pipe_mu_Pa_s``,
        ``pipe_friction_mm`` and ``cp``.
    cfg : object
        Configuration providing ``MAX_DP_PER_M`` and ``thermal.delta_T_K``.
    d_m : float
        Pipe diameter in metres.

    Returns
    -------
    float
        Thermal capacity in MW (0.0 if ``d_m <= 0``).
    """
    if d_m <= 0:
        return 0.0

    rho = data["rho"]
    eta = data["pipe_mu_Pa_s"]
    k_mm = data["pipe_friction_mm"]
    cp_kj = data["cp"] / 1000.0

    vel = max_velocity_from_dp_per_m(cfg.MAX_DP_PER_M, d_m, rho, eta, k_mm)
    if vel is None:
        # No positive root exists for these inputs. This can legitimately
        # happen for near-zero (solver-noise) diameters pulled from the
        # expanded-diameter expression; such a "pipe" transports nothing.
        return 0.0
    return pipe_capacity_mw(d_m, rho, cp_kj, cfg.thermal.delta_T_K, vel)


def _gas_pipe_capacity(data: dict, cfg, d_m: float) -> float:
    """Chemical capacity [MW] of a gas pipe for diameter ``d_m``.

    Uses a dp²-based velocity limit capped by ``cfg.hydraulic.max_flow_velocity_m_per_s``.

    Parameters
    ----------
    data : dict
        Edge attributes including ``rho``, ``lhv`` and optionally
        ``pipe_friction_mm`` and ``tfluid_k``.
    cfg : object
        Configuration providing ``MAX_DP2_PER_M_BAR2``, ``Z``, ``R_GAS`` and
        hydraulic limits.
    d_m : float
        Pipe diameter in metres.

    Returns
    -------
    float
        Chemical capacity in MW (0.0 if ``d_m <= 0``).
    """
    if d_m <= 0:
        return 0.0

    rho = data["rho"]
    lhv = data["lhv"]
    k_mm = data.get("pipe_friction_mm", 0.1)

    v_from_dp2 = _max_velocity_from_dp2_gas(
        max_dp2_per_m_bar2=cfg.MAX_DP2_PER_M_BAR2,
        d_m=d_m,
        rho=rho,
        k_mm=k_mm,
        Z=cfg.Z,
        R_gas=cfg.R_GAS,
        T_K=data.get("tfluid_k", 293.15),
    )

    vel = min(v_from_dp2, cfg.hydraulic.max_flow_velocity_m_per_s)

    return gas_pipe_chemical_power_mw(d_m, rho, vel, lhv)



def _max_velocity_from_dp2_gas(max_dp2_per_m_bar2, d_m, rho, k_mm, Z, R_gas, T_K):
    """Compute the maximum gas velocity [m/s] from a Δ(p²)/L limit.

    Uses the Nikuradse fully-rough friction factor and the relation
    ``dp²/L = 16·f·Z·R·T / (π²·D⁵) · ṁ²``.

    Parameters
    ----------
    max_dp2_per_m_bar2 : float
        Maximum allowed pressure-squared gradient [bar²/m].
    d_m : float
        Pipe diameter in metres.
    rho : float
        Gas density [kg/m³].
    k_mm : float
        Pipe roughness [mm].
    Z : float
        Gas compressibility factor.
    R_gas : float
        Specific gas constant [J/(kg·K)].
    T_K : float
        Gas temperature [K].

    Returns
    -------
    float
        Maximum velocity [m/s], or 0.0 for invalid inputs.
    """
    import math

    if d_m <= 0 or max_dp2_per_m_bar2 <= 0 or rho <= 0:
        return 0.0

    # Friction (Nikuradse fully rough)
    eps = k_mm * 1e-3
    f = (1.0 / (-2.0 * math.log10(eps / (3.7 * d_m)))) ** 2

    # dp²/L [bar²/m] → [Pa²/m]
    dp2_pa2_per_m = max_dp2_per_m_bar2 * 1e10

    # ṁ_max from: dp²/L = 16·f·Z·R·T / (π²·D⁵) · ṁ²
    numerator = dp2_pa2_per_m * math.pi**2 * d_m**5
    denominator = 16.0 * f * Z * R_gas * T_K

    if denominator <= 0:
        return 0.0

    mdot_max = math.sqrt(numerator / denominator)

    # v = ṁ / (ρ·A)
    A = 0.25 * math.pi * d_m**2
    return mdot_max / (rho * A)



def get_cost_breakdown(job) -> dict:
    """Extract the investment cost breakdown from a solved Pyomo model.

    Parameters
    ----------
    job : hypercap.job.Job
        Job with a solved model.

    Returns
    -------
    dict
        Mapping of cost component names to their values in EUR (and
        ``total_meur`` in million EUR).

    Raises
    ------
    ValueError
        If ``job.model`` is ``None``.
    """

    if job.model is None:
        raise ValueError("Job has no model.")

    model = job.model

    breakdown = {
        "pipes_eur": pyo.value(
            model.total_pipe_investment_costs_eur
        ),
        "pipe_reduction_savings_eur": pyo.value(
            model.total_pipe_reduction_savings_eur
        ) if hasattr(model, "total_pipe_reduction_savings_eur") else 0.0,
        "power_lines_eur": pyo.value(
            model.total_power_line_investment_costs_eur
        ),
        "interconnections_eur": pyo.value(
            model.total_ic_investment_costs_eur
        ),
        "heat_pumps_eur": pyo.value(
            model.total_hp_investment_costs_eur
        ),
        "total_eur": pyo.value(
            model.total_investment_costs_eur
        ),
        "total_meur": pyo.value(
            model.total_investment_costs_meur
        ),
    }

    job.store_result("cost_breakdown", breakdown)

    return breakdown

def _drop_all_nan_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns that contain only NaN values."""
    return df.dropna(axis=1, how="all")


# Public alias (docstring references this name)
get_results = get_results_df
