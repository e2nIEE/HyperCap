"""Derivation of concrete reinforcement measures (pipes, lines,
assets) from optimization results.
"""
import numpy as np
import pandas as pd
import pyomo.environ as pyo

from hypercap.config.asset_catalogs import PIPE_CATALOG, LINE_CATALOG
from hypercap.postprocessing.result_handling import _drop_all_nan_columns

def _select_pipe_type(required_diameter_m, catalog):
    """Return ``(name, data)`` of the smallest catalog pipe whose diameter >= ``required_diameter_m``.

    If no entry satisfies the requirement, the largest available entry is
    returned.

    Parameters
    ----------
    required_diameter_m : float
        Minimum required pipe diameter in metres.
    catalog : dict
        Mapping ``name -> {"diameter_m": float, ...}``.

    Returns
    -------
    tuple
        ``(name, data)`` of the selected catalog entry.
    """
    ordered = sorted(
        catalog.items(),
        key=lambda x: x[1]["diameter_m"]
    )

    for name, data in ordered:
        if data["diameter_m"] >= required_diameter_m:
            return name, data

    return ordered[-1]


def _select_line_type(required_i_ka, catalog):
    """Return ``(name, data)`` of the smallest catalog line whose ``max_i_ka`` >= ``required_i_ka``.

    If no entry satisfies the requirement, the largest available entry is
    returned.

    Parameters
    ----------
    required_i_ka : float
        Minimum required current capacity in kA.
    catalog : dict
        Mapping ``name -> {"max_i_ka": float, ...}``.

    Returns
    -------
    tuple
        ``(name, data)`` of the selected catalog entry.
    """
    ordered = sorted(
        catalog.items(),
        key=lambda x: x[1]["max_i_ka"]
    )

    for name, data in ordered:
        if data["max_i_ka"] >= required_i_ka:
            return name, data

    return ordered[-1]


def get_line_voltage_kv(job, u):
    """Get the base voltage [kV] of Pyomo bus ``u`` from ``job.model``.

    Parameters
    ----------
    job : hypercap.job.Job
        Job holding the solved Pyomo model.
    u : tuple
        Bus identifier (network, node).

    Returns
    -------
    float or None
        The bus base voltage in kV, or ``None`` if it cannot be read.
    """

    try:
        return float(pyo.value(job.model.v_base_kv[u]))
    except (KeyError, ValueError):
        return None


def get_reinforcement_measures(
    job,
    pipe_catalog=PIPE_CATALOG,
    line_catalog=LINE_CATALOG,
):
    """Convert optimization results into concrete reinforcement measures.

    Iterates over the edge results in ``job.results['main_results']['all']``
    and, for each pipe or power line with a non-trivial expansion, selects a
    standard asset from the supplied catalogs and estimates its cost. The
    resulting measures are split into pipes and power lines, stored on the
    job under ``"reinforcement_measures"`` and returned.

    Parameters
    ----------
    job : hypercap.job.Job
        Completed job whose ``results`` already contain ``main_results``.
    pipe_catalog : dict, optional
        Catalog of standard pipe types (default ``PIPE_CATALOG``).
    line_catalog : dict, optional
        Catalog of standard line types (default ``LINE_CATALOG``).

    Returns
    -------
    dict
        Mapping with keys ``"all"``, ``"pipes"`` and ``"power_lines"``, each
        a ``pandas.DataFrame`` of reinforcement measures.
    """

    df = job.results['main_results']['all']

    measures = []

    for (u, v, key), row in df.iterrows():

        pipe_expansion = row.get("pipe_diameter_expansion_m")

        if (
            pd.notna(pipe_expansion)
            and pipe_expansion > 1e-6
        ):

            current_d = row.get("pipe_diameter_m")

            required_d = row.get(
                "pipe_diameter_expanded_m",
                current_d,
            )

            pipe_type, pipe_data = _select_pipe_type(
                required_d,
                pipe_catalog,
            )

            length_km = row.get("pipe_length_km", np.nan)

            estimated_cost_eur = (
                pipe_data["cost_eur_per_km"]
                * length_km
            )

            measures.append(
                {
                    "asset_type": "pipe",
                    "u": u,
                    "v": v,
                    "key": key,

                    "length_km": length_km,

                    "current_diameter_m": current_d,
                    "required_diameter_m": required_d,

                    "suggested_type": pipe_type,
                    "suggested_diameter_m":
                        pipe_data["diameter_m"],

                    "catalog_cost_eur_per_km":
                        pipe_data["cost_eur_per_km"],

                    "estimated_cost_eur":
                        estimated_cost_eur,

                    "measure":
                        f"Replace pipe with {pipe_type}",

                    "is_reduction": False,
                }
            )

        elif (
            pd.notna(pipe_expansion)
            and pipe_expansion < -1e-6
        ):
            # Diameter reduction: the pipe is replaced by a smaller one.
            current_d = row.get("pipe_diameter_m")

            required_d = row.get(
                "pipe_diameter_expanded_m",
                current_d,
            )

            pipe_type, pipe_data = _select_pipe_type(
                required_d,
                pipe_catalog,
            )

            length_km = row.get("pipe_length_km", np.nan)

            estimated_cost_eur = (
                pipe_data["cost_eur_per_km"]
                * length_km
            )

            measures.append(
                {
                    "asset_type": "pipe",
                    "u": u,
                    "v": v,
                    "key": key,

                    "length_km": length_km,

                    "current_diameter_m": current_d,
                    "required_diameter_m": required_d,

                    "suggested_type": pipe_type,
                    "suggested_diameter_m":
                        pipe_data["diameter_m"],

                    "catalog_cost_eur_per_km":
                        pipe_data["cost_eur_per_km"],

                    "estimated_cost_eur":
                        estimated_cost_eur,

                    "measure":
                        f"Replace (downsized) pipe with {pipe_type}",

                    "is_reduction": True,
                }
            )

        line_expansion = row.get("line_s_expansion_mva")

        if (
            pd.notna(line_expansion)
            and line_expansion > 1e-6
        ):

            current_s = row.get(
                "line_s_mva",
                0.0,
            )

            required_s = row.get(
                "line_s_mva_expanded",
                current_s,
            )

            voltage_kv = get_line_voltage_kv(
                job,
                u,
            )

            if voltage_kv is None:
                continue

            # S[MVA] = sqrt(3) * U[kV] * I[kA]
            required_i_ka = (
                required_s
                / (np.sqrt(3) * voltage_kv)
            )

            line_type, line_data = _select_line_type(
                required_i_ka,
                line_catalog,
            )

            length_km = row.get("line_length_km", np.nan)

            estimated_cost_eur = (
                line_data["cost_eur_per_km"]
                * length_km
            )

            measures.append(
                {
                    "asset_type": "power_line",
                    "u": u,
                    "v": v,
                    "key": key,

                    "length_km": length_km,

                    "voltage_kv": voltage_kv,

                    "current_capacity_mva":
                        current_s,

                    "required_capacity_mva":
                        required_s,

                    "required_current_ka":
                        required_i_ka,

                    "suggested_type":
                        line_type,

                    "suggested_max_i_ka":
                        line_data["max_i_ka"],

                    "catalog_cost_eur_per_km":
                        line_data["cost_eur_per_km"],

                    "estimated_cost_eur":
                        estimated_cost_eur,

                    "measure":
                        f"Replace line with {line_type}",
                }
            )

    measures_df = pd.DataFrame(measures)

    if not measures_df.empty:

        measures_df = measures_df.sort_values(
            "estimated_cost_eur",
            ascending=False,
        )

        measures_pipes_df = measures_df[
            measures_df["asset_type"] == "pipe"
            ].copy()

        measures_lines_df = measures_df[
            measures_df["asset_type"] == "power_line"
            ].copy()

    else:

        measures_pipes_df = pd.DataFrame()

        measures_lines_df = pd.DataFrame()


    measures_pipes_df = _drop_all_nan_columns(
        measures_pipes_df
    )

    measures_lines_df = _drop_all_nan_columns(
        measures_lines_df
    )

    job.store_result(
        "reinforcement_measures",
        {
            "all": measures_df,
            "pipes": measures_pipes_df,
            "power_lines": measures_lines_df,
        }
    )

    return {
            "all": measures_df,
            "pipes": measures_pipes_df,
            "power_lines": measures_lines_df,}