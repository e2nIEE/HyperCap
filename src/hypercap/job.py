"""Data containers for HyperCap runs.

Defines :class:`Job`, :class:`Loadcase` and :class:`ScenarioJob`, which
carry configuration, inputs, models and results through the pipeline.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import networkx as nx
from pyomo.environ import ConcreteModel
from typing import Any, Dict
import pandas as pd
import time
from hypercap.config.config import GridConfig

@dataclass
class Job:
    """Overarching container for preprocessing → optimization → postprocessing.

    Attributes
    ----------
    config : GridConfig
        Global configuration dataclass tree.
    n_load_cases : int
        Number of load cases considered.
    graph : networkx.Graph or None
        Membership graph built from the input nets.
    model : pyomo ConcreteModel or None
        The Pyomo optimization model.
    results : dict
        Named result values filled during postprocessing.
    logs : list of str
        Timestamped log messages.
    artifacts : dict
        Side artifacts such as plots or exported tables.
    params : dict
        Legacy and extra parameters.
    """
    config: GridConfig = field(default_factory=GridConfig)
    n_load_cases: int = 1
    graph: nx.Graph | None = None
    model: ConcreteModel | None = None
    results: Dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)  # legacy/extra

    def log(self, message: str):
        """Append a timestamped message to the job's log."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self.logs.append(f"[{timestamp}] {message}")

    def update_params(self, **kwargs):
        """Update ``self.params`` with the given keyword arguments and log it."""
        self.params.update(kwargs)
        self.log(f"Updated params: {kwargs}")

    def set_graph(self, graph: nx.Graph):
        """Store ``graph`` on the job as ``self.graph``."""
        self.graph = graph
        self.log("Graph set/updated.")

    def set_model(self, model: ConcreteModel):
        """Store ``model`` on the job as ``self.model``."""
        self.model = model
        self.log("Model set/updated.")

    def store_result(self, name: str, value: Any):
        """Store a named result value in ``self.results`` and log it."""
        self.results[name] = value
        self.log(f"Stored result: {name}")

    def summary(self) -> pd.DataFrame:
        """Return the stored results as a two-column DataFrame."""
        return pd.DataFrame(list(self.results.items()), columns=["Metric", "Value"])

@dataclass
class Loadcase:
    """A single load case with per-load scaling factors and extra parameters.

    Attributes
    ----------
    name : str
        Descriptive load case name.
    scaling_factors : dict
        Per-load scaling factors, e.g. ``{"load_bus_1": 1.2}``.
    extra_params : dict
        Additional parameters for this load case.
    """

    name: str
    scaling_factors: dict[str, float]  # e.g. {"load_bus_1": 1.2, "load_bus_2": 0.8}
    extra_params: dict[str, Any] = field(default_factory=dict)

@dataclass
class ScenarioJob:
    """Container holding one :class:`Job` per load case for scenario
    comparison.

    Attributes
    ----------
    loadcase : dict
        Mapping from load case name to its completed :class:`Job`.
    """

    loadcase: dict[str, Job] = field(default_factory=dict)

    def add_result(self, loadcase_name: str, job: Job):
        """Register a completed ``job`` under ``loadcase_name``."""
        self.loadcase[loadcase_name] = job

    def compare_results(self, metric: str) -> pd.DataFrame:
        """Return a table comparing a given metric across loadcases."""
        rows = []
        for lc_name, job in self.loadcase.items():
            val = job.results.get(metric)
            rows.append({"Loadcase": lc_name, metric: val})
        return pd.DataFrame(rows)



