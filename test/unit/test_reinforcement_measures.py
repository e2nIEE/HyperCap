"""Tests for hypercap.postprocessing.reinforcement_measures."""
from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from hypercap.postprocessing.reinforcement_measures import (
    _select_pipe_type,
    _select_line_type,
    get_line_voltage_kv,
    get_reinforcement_measures,
)
from hypercap.config.asset_catalogs import PIPE_CATALOG, LINE_CATALOG


# ══════════════════════════════════════════════════════════════
# _select_pipe_type
# ══════════════════════════════════════════════════════════════

class TestSelectPipeType:

    def test_exact_match(self):
        name, data = _select_pipe_type(0.020, PIPE_CATALOG)
        assert name == "DN20"
        assert data["diameter_m"] == 0.020

    def test_rounds_up(self):
        # 0.03 should round up to DN32 (0.032)
        name, data = _select_pipe_type(0.030, PIPE_CATALOG)
        assert name == "DN32"
        assert data["diameter_m"] == 0.032

    def test_above_max_returns_largest(self):
        name, data = _select_pipe_type(10.0, PIPE_CATALOG)
        assert data["diameter_m"] == max(v["diameter_m"] for v in PIPE_CATALOG.values())

    def test_very_small(self):
        name, data = _select_pipe_type(0.001, PIPE_CATALOG)
        assert name == "DN20"  # smallest

    def test_custom_catalog(self):
        catalog = {"S": {"diameter_m": 0.05, "cost_eur_per_km": 1000}}
        name, data = _select_pipe_type(0.04, catalog)
        assert name == "S"


# ══════════════════════════════════════════════════════════════
# _select_line_type
# ══════════════════════════════════════════════════════════════

class TestSelectLineType:

    def test_exact_match(self):
        name, data = _select_line_type(0.142, LINE_CATALOG)
        assert name == "NAYY_4x50"
        assert data["max_i_ka"] == 0.142

    def test_rounds_up(self):
        # 0.200 should round up to NAYY_4x120 (0.242)
        name, data = _select_line_type(0.200, LINE_CATALOG)
        assert name == "NAYY_4x120"

    def test_above_max_returns_largest(self):
        name, data = _select_line_type(10.0, LINE_CATALOG)
        assert data["max_i_ka"] == max(v["max_i_ka"] for v in LINE_CATALOG.values())


# ══════════════════════════════════════════════════════════════
# get_line_voltage_kv
# ══════════════════════════════════════════════════════════════

class TestGetLineVoltageKv:

    def test_returns_float(self):
        job = MagicMock()
        # Use a dict subclass that supports __getitem__ returning a MagicMock
        v_base = {("bus1"): MagicMock()}
        job.model.v_base_kv = v_base

        import hypercap.postprocessing.reinforcement_measures as rm
        with pytest.MonkeyPatch().context() as m:
            m.setattr(rm.pyo, "value", lambda x: 20.0)
            result = get_line_voltage_kv(job, ("bus1"))
        assert result == 20.0

    def test_returns_none_on_error(self):
        job = MagicMock()
        job.model = MagicMock()
        # Make pyo.value raise KeyError
        import hypercap.postprocessing.reinforcement_measures as rm
        with pytest.MonkeyPatch().context() as m:
            m.setattr(rm.pyo, "value", MagicMock(side_effect=KeyError))
            result = get_line_voltage_kv(job, "nonexistent")
        assert result is None


# ══════════════════════════════════════════════════════════════
# get_reinforcement_measures
# ══════════════════════════════════════════════════════════════

class TestGetReinforcementMeasures:

    @pytest.fixture
    def job_with_pipe_reinforcement(self):
        """Job with one pipe needing reinforcement."""
        df = pd.DataFrame({
            "pipe_diameter_expansion_m": [0.05],
            "pipe_diameter_m": [0.02],
            "pipe_diameter_expanded_m": [0.05],
            "pipe_length_km": [1.0],
            "line_s_expansion_mva": [0.0],
        }, index=pd.MultiIndex.from_tuples([((0, "A"), (0, "B"), 0)], names=["u", "v", "key"]))

        job = MagicMock()
        job.results = {
            "main_results": {
                "all": df,
            },
        }
        job.store_result = MagicMock()
        return job

    @pytest.fixture
    def job_with_line_reinforcement(self):
        """Job with one power line needing reinforcement."""
        df = pd.DataFrame({
            "pipe_diameter_expansion_m": [0.0],
            "line_s_expansion_mva": [5.0],
            "line_s_mva": [2.0],
            "line_s_mva_expanded": [5.0],
            "line_length_km": [2.0],
        }, index=pd.MultiIndex.from_tuples([((0, "A"), (0, "B"), 0)], names=["u", "v", "key"]))

        job = MagicMock()
        job.results = {
            "main_results": {"all": df},
        }
        job.store_result = MagicMock()

        # Mock model.v_base_kv
        v_mock = MagicMock()
        job.model = MagicMock()
        job.model.v_base_kv = {((0, "A")): v_mock}

        return job

    @pytest.fixture
    def job_with_pipe_reduction(self):
        """Job with one existing pipe suggested for downsizing."""
        df = pd.DataFrame({
            "pipe_diameter_expansion_m": [-0.03],
            "pipe_diameter_m": [0.08],
            "pipe_diameter_expanded_m": [0.05],
            "pipe_length_km": [1.0],
            "line_s_expansion_mva": [0.0],
        }, index=pd.MultiIndex.from_tuples([((0, "A"), (0, "B"), 0)], names=["u", "v", "key"]))

        job = MagicMock()
        job.results = {"main_results": {"all": df}}
        job.store_result = MagicMock()
        return job

    def test_pipe_reinforcement_generated(self, job_with_pipe_reinforcement):
        result = get_reinforcement_measures(job_with_pipe_reinforcement)
        assert "all" in result
        assert "pipes" in result
        assert "power_lines" in result
        df_all = result["all"]
        assert len(df_all) == 1
        assert df_all.iloc[0]["asset_type"] == "pipe"

    def test_pipe_has_suggested_type(self, job_with_pipe_reinforcement):
        result = get_reinforcement_measures(job_with_pipe_reinforcement)
        pipes_df = result["pipes"]
        assert "suggested_type" in pipes_df.columns
        assert pipes_df.iloc[0]["suggested_type"].startswith("DN")

    def test_pipe_has_cost(self, job_with_pipe_reinforcement):
        result = get_reinforcement_measures(job_with_pipe_reinforcement)
        pipes_df = result["pipes"]
        assert "estimated_cost_eur" in pipes_df.columns
        assert pipes_df.iloc[0]["estimated_cost_eur"] > 0

    def test_line_reinforcement_generated(self, job_with_line_reinforcement):
        # Patch pyo.value to return 20.0 for voltage
        import hypercap.postprocessing.reinforcement_measures as rm
        with pytest.MonkeyPatch().context() as m:
            m.setattr(rm.pyo, "value", lambda x: 20.0)
            result = get_reinforcement_measures(job_with_line_reinforcement)

        assert len(result["all"]) == 1
        assert result["all"].iloc[0]["asset_type"] == "power_line"

    def test_line_voltage_none_skips(self, job_with_line_reinforcement):
        # Make get_line_voltage_kv return None
        import hypercap.postprocessing.reinforcement_measures as rm
        with pytest.MonkeyPatch().context() as m:
            m.setattr(rm.pyo, "value", MagicMock(side_effect=KeyError))
            result = get_reinforcement_measures(job_with_line_reinforcement)

        # Line with no voltage should be skipped
        assert len(result["all"]) == 0

    def test_empty_results(self):
        df = pd.DataFrame({
            "pipe_diameter_expansion_m": [0.0],
            "line_s_expansion_mva": [0.0],
        }, index=pd.MultiIndex.from_tuples([((0, "A"), (0, "B"), 0)], names=["u", "v", "key"]))

        job = MagicMock()
        job.results = {"main_results": {"all": df}}
        job.store_result = MagicMock()

        result = get_reinforcement_measures(job)
        assert len(result["all"]) == 0
        assert isinstance(result["pipes"], pd.DataFrame)
        assert isinstance(result["power_lines"], pd.DataFrame)

    def test_store_result_called(self, job_with_pipe_reinforcement):
        get_reinforcement_measures(job_with_pipe_reinforcement)
        # store_result should be called with "reinforcement_measures"
        assert job_with_pipe_reinforcement.store_result.called
        call_args = job_with_pipe_reinforcement.store_result.call_args
        assert call_args[0][0] == "reinforcement_measures"

    def test_results_sorted_by_cost_descending(self):
        """Multiple measures should be sorted by cost descending."""
        df = pd.DataFrame({
            "pipe_diameter_expansion_m": [0.05, 0.10],
            "pipe_diameter_m": [0.02, 0.02],
            "pipe_diameter_expanded_m": [0.05, 0.10],
            "pipe_length_km": [1.0, 10.0],
            "line_s_expansion_mva": [0.0, 0.0],
        }, index=pd.MultiIndex.from_tuples(
            [((0, "A"), (0, "B"), 0), ((0, "C"), (0, "D"), 1)],
            names=["u", "v", "key"],
        ))

        job = MagicMock()
        job.results = {"main_results": {"all": df}}
        job.store_result = MagicMock()

        result = get_reinforcement_measures(job)
        df_all = result["all"]
        assert len(df_all) == 2
        costs = df_all["estimated_cost_eur"].tolist()
        assert costs == sorted(costs, reverse=True)

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_pipe_reduction_measure_flagged(self, job_with_pipe_reduction):
        """A negative diameter expansion yields a downsizing measure."""
        result = get_reinforcement_measures(job_with_pipe_reduction)
        df_all = result["all"]
        assert len(df_all) == 1
        row = df_all.iloc[0]
        assert row["asset_type"] == "pipe"
        assert bool(row["is_reduction"])
        assert "downsized" in row["measure"]
        assert np.isclose(row["current_diameter_m"], 0.08)
        assert np.isclose(row["required_diameter_m"], 0.05)
        # suggested is the smallest standard diameter >= required (DN50)
        assert row["suggested_type"] == "DN50"
        assert np.isclose(row["suggested_diameter_m"], 0.050)

    def test_pipe_expansion_measure_not_flagged(
            self, job_with_pipe_reinforcement):
        result = get_reinforcement_measures(job_with_pipe_reinforcement)
        df_all = result["all"]
        assert len(df_all) == 1
        assert not bool(df_all.iloc[0]["is_reduction"])

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_tiny_negative_expansion_skipped(self):
        """Negligible negative expansions produce no measure."""
        df = pd.DataFrame({
            "pipe_diameter_expansion_m": [-1e-9],
            "pipe_diameter_m": [0.08],
            "pipe_diameter_expanded_m": [0.08],
            "pipe_length_km": [1.0],
            "line_s_expansion_mva": [0.0],
        }, index=pd.MultiIndex.from_tuples([((0, "A"), (0, "B"), 0)], names=["u", "v", "key"]))

        job = MagicMock()
        job.results = {"main_results": {"all": df}}
        job.store_result = MagicMock()

        result = get_reinforcement_measures(job)
        assert len(result["all"]) == 0
