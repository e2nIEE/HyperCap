"""Tests for hypercap.job — Job, Loadcase, ScenarioJob dataclass methods."""
from __future__ import annotations

import pandas as pd
import pytest
import networkx as nx

from hypercap.job import Job, Loadcase, ScenarioJob


# ══════════════════════════════════════════════════════════════
# Job
# ══════════════════════════════════════════════════════════════

class TestJob:

    def test_default_construction(self):
        job = Job()
        assert job.n_load_cases == 1
        assert job.graph is None
        assert job.model is None
        assert job.results == {}
        assert job.logs == []
        assert job.artifacts == {}
        assert job.params == {}

    def test_log_appends_message(self):
        job = Job()
        job.log("test message")
        assert len(job.logs) == 1
        assert "test message" in job.logs[0]

    def test_log_has_timestamp(self):
        job = Job()
        job.log("hello")
        assert job.logs[0].startswith("[")
        assert "] hello" in job.logs[0]

    def test_update_params(self):
        job = Job()
        job.update_params(foo=1, bar="x")
        assert job.params["foo"] == 1
        assert job.params["bar"] == "x"
        assert len(job.logs) == 1

    def test_update_params_multiple_calls(self):
        job = Job()
        job.update_params(a=1)
        job.update_params(b=2)
        assert job.params == {"a": 1, "b": 2}
        assert len(job.logs) == 2

    def test_set_graph(self):
        job = Job()
        G = nx.Graph()
        job.set_graph(G)
        assert job.graph is G
        assert len(job.logs) == 1

    def test_set_graph_replaces(self):
        job = Job()
        G1 = nx.Graph()
        G2 = nx.MultiGraph()
        job.set_graph(G1)
        job.set_graph(G2)
        assert job.graph is G2

    def test_set_model(self):
        from pyomo.environ import ConcreteModel
        job = Job()
        m = ConcreteModel(name="test")
        job.set_model(m)
        assert job.model is m
        assert len(job.logs) == 1

    def test_store_result(self):
        job = Job()
        job.store_result("cost", 123.4)
        assert job.results["cost"] == 123.4
        assert len(job.logs) == 1
        assert "cost" in job.logs[0]

    def test_store_result_overwrites(self):
        job = Job()
        job.store_result("x", 1)
        job.store_result("x", 2)
        assert job.results["x"] == 2

    def test_summary_empty(self):
        job = Job()
        df = job.summary()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert list(df.columns) == ["Metric", "Value"]

    def test_summary_with_results(self):
        job = Job()
        job.store_result("cost", 100.0)
        job.store_result("time", 5.0)
        df = job.summary()
        assert len(df) == 2
        assert set(df["Metric"]) == {"cost", "time"}


# ══════════════════════════════════════════════════════════════
# Loadcase
# ══════════════════════════════════════════════════════════════

class TestLoadcase:

    def test_construction(self):
        lc = Loadcase(name="peak", scaling_factors={"bus1": 1.2})
        assert lc.name == "peak"
        assert lc.scaling_factors == {"bus1": 1.2}
        assert lc.extra_params == {}

    def test_with_extra_params(self):
        lc = Loadcase(name="winter", scaling_factors={}, extra_params={"T": 273.15})
        assert lc.extra_params["T"] == 273.15


# ══════════════════════════════════════════════════════════════
# ScenarioJob
# ══════════════════════════════════════════════════════════════

class TestScenarioJob:

    def test_default_empty(self):
        sj = ScenarioJob()
        assert sj.loadcase == {}

    def test_add_result(self):
        sj = ScenarioJob()
        job = Job()
        sj.add_result("base", job)
        assert "base" in sj.loadcase
        assert sj.loadcase["base"] is job

    def test_compare_results(self):
        sj = ScenarioJob()
        j1 = Job()
        j1.store_result("cost", 100.0)
        j2 = Job()
        j2.store_result("cost", 200.0)
        sj.add_result("case1", j1)
        sj.add_result("case2", j2)

        df = sj.compare_results("cost")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert set(df["Loadcase"]) == {"case1", "case2"}
        assert set(df["cost"]) == {100.0, 200.0}

    def test_compare_results_missing_metric(self):
        sj = ScenarioJob()
        j1 = Job()
        sj.add_result("case1", j1)
        df = sj.compare_results("nonexistent")
        assert len(df) == 1
        assert df.iloc[0]["nonexistent"] is None
