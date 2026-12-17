"""Tests for hypercap.optimization.graph helper functions."""
from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
import warnings
from unittest.mock import MagicMock

from hypercap.optimization.graph import (
    get_lat_lon_from_geo,
    _get_bus_type_all,
    _get_junction_type_all,
    _get_junction_type,
    _get_junction_mass_flow,
    _get_junction_mass_flow_all,
    _get_pipe_rel_roughness_all,
    _ensure_scaling_matrix,
    _accumulate_by_index,
)


# ══════════════════════════════════════════════════════════════
# get_lat_lon_from_geo
# ══════════════════════════════════════════════════════════════

class TestGetLatLonFromGeo:

    def test_dict_with_coordinates(self):
        geo = {"type": "Point", "coordinates": [51.3, 9.4]}
        lat, lon = get_lat_lon_from_geo(geo)
        assert lat == 51.3
        assert lon == 9.4

    def test_none_returns_default(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lat, lon = get_lat_lon_from_geo(None)
        assert lat == 0.0
        assert lon == 0.0

    def test_nan_returns_default(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lat, lon = get_lat_lon_from_geo(float("nan"))
        assert lat == 0.0
        assert lon == 0.0

    def test_json_string(self):
        import json
        geo_str = json.dumps({"type": "Point", "coordinates": [51.3, 9.4]})
        lat, lon = get_lat_lon_from_geo(geo_str)
        assert lat == 51.3
        assert lon == 9.4

    def test_python_literal_string(self):
        # Single-quoted dict string
        geo_str = "{'type': 'Point', 'coordinates': [51.3, 9.4]}"
        lat, lon = get_lat_lon_from_geo(geo_str)
        assert lat == 51.3
        assert lon == 9.4

    def test_empty_string_returns_default(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lat, lon = get_lat_lon_from_geo("")
        assert lat == 0.0
        assert lon == 0.0

    def test_invalid_string_returns_default(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lat, lon = get_lat_lon_from_geo("not json or dict")
        assert lat == 0.0
        assert lon == 0.0

    def test_dict_missing_coordinates(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lat, lon = get_lat_lon_from_geo({"type": "Point"})
        assert lat == 0.0
        assert lon == 0.0

    def test_dict_with_short_coordinates(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lat, lon = get_lat_lon_from_geo({"coordinates": [1.0]})
        assert lat == 0.0
        assert lon == 0.0

    def test_custom_default(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lat, lon = get_lat_lon_from_geo(None, default=(10.0, 20.0))
        assert lat == 10.0
        assert lon == 20.0


# ══════════════════════════════════════════════════════════════
# _get_bus_type_all
# ══════════════════════════════════════════════════════════════

class _FakeNet:
    """Simple dict-like net that supports 'in' checks."""
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __contains__(self, key):
        return key in self.__dict__


class TestGetBusTypeAll:

    def test_slack_and_pq(self):
        net = _FakeNet(
            bus=pd.DataFrame({"vn_kv": [20.0, 20.0, 20.0]}, index=[0, 1, 2]),
            ext_grid=pd.DataFrame({"bus": [0]}, index=[0]),
        )
        result = _get_bus_type_all(net)
        assert isinstance(result, pd.Series)
        assert result.at[0] == "slack"
        assert result.at[1] == "pq"
        assert result.at[2] == "pq"

    def test_no_ext_grid(self):
        net = _FakeNet(
            bus=pd.DataFrame({"vn_kv": [20.0]}, index=[0]),
            ext_grid=pd.DataFrame(),
        )
        result = _get_bus_type_all(net)
        assert result.at[0] == "pq"


# ══════════════════════════════════════════════════════════════
# _get_junction_type_all / _get_junction_type
# ══════════════════════════════════════════════════════════════

class TestGetJunctionType:

    def test_junction_type_all_slack_and_pq(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0, 1, 2]),
            ext_grid=pd.DataFrame({"junction": [0]}, index=[0]),
        )
        result = _get_junction_type_all(net)
        assert result.at[0] == "slack"
        assert result.at[1] == "pq"

    def test_junction_type_all_no_ext_grid(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0]),
            ext_grid=pd.DataFrame(),
        )
        result = _get_junction_type_all(net)
        assert result.at[0] == "pq"

    def test_junction_type_single_lookup(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0, 1]),
            ext_grid=pd.DataFrame({"junction": [0]}, index=[0]),
        )
        from hypercap.optimization import graph as graph_mod
        graph_mod._BUSJ_TYPE_CACHE.clear()
        assert _get_junction_type(net, 0) == "slack"
        assert _get_junction_type(net, 1) == "pq"

    def test_junction_type_invalid_idx(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0]),
            ext_grid=pd.DataFrame(),
        )
        from hypercap.optimization import graph as graph_mod
        graph_mod._BUSJ_TYPE_CACHE.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _get_junction_type(net, 999)
        assert result == "pq"


# ══════════════════════════════════════════════════════════════
# _get_junction_mass_flow_all / _get_junction_mass_flow
# ══════════════════════════════════════════════════════════════

class TestGetJunctionMassFlow:

    def test_all_with_source_and_sink(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0, 1, 2]),
            source=pd.DataFrame({"junction": [0], "mdot_kg_per_s": [5.0]}, index=[0]),
            sink=pd.DataFrame({"junction": [1], "mdot_kg_per_s": [3.0]}, index=[0]),
        )
        df = _get_junction_mass_flow_all(net, n_loadcases=1)
        assert df.shape == (3, 1)
        assert df.loc[0].iloc[0] == pytest.approx(5.0)
        assert df.loc[1].iloc[0] == pytest.approx(-3.0)
        assert df.loc[2].iloc[0] == pytest.approx(0.0)

    def test_all_empty(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0]),
            source=pd.DataFrame(),
            sink=pd.DataFrame(),
        )
        df = _get_junction_mass_flow_all(net, n_loadcases=2)
        assert df.shape == (1, 2)
        assert df.loc[0].tolist() == [0.0, 0.0]

    def test_single_lookup(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0, 1]),
            source=pd.DataFrame({"junction": [0], "mdot_kg_per_s": [10.0]}, index=[0]),
            sink=pd.DataFrame(),
        )
        from hypercap.optimization import graph as graph_mod
        graph_mod._MDOT_CACHE.clear()
        result = _get_junction_mass_flow(net, junction_idx=0, n_loadcases=1)
        assert result == [pytest.approx(10.0)]

    def test_single_lookup_invalid_idx(self):
        net = _FakeNet(
            junction=pd.DataFrame(index=[0]),
            source=pd.DataFrame(),
            sink=pd.DataFrame(),
        )
        from hypercap.optimization import graph as graph_mod
        graph_mod._MDOT_CACHE.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _get_junction_mass_flow(net, junction_idx=999, n_loadcases=2)
        assert result == [0.0, 0.0]


# ══════════════════════════════════════════════════════════════
# _get_pipe_rel_roughness_all
# ══════════════════════════════════════════════════════════════

class TestGetPipeRelRoughnessAll:

    def test_typical_values(self):
        net = MagicMock()
        net.pipe = pd.DataFrame({
            "diameter_m": [0.1, 0.2, 0.05],
            "k_mm": [0.1, 0.2, 0.05],
        }, index=[0, 1, 2])
        result = _get_pipe_rel_roughness_all(net)
        assert isinstance(result, pd.Series)
        assert result.at[0] == pytest.approx(0.1 / 1000 / 0.1)
        assert result.at[1] == pytest.approx(0.2 / 1000 / 0.2)
        assert result.at[2] == pytest.approx(0.05 / 1000 / 0.05)

    def test_zero_diameter(self):
        net = MagicMock()
        net.pipe = pd.DataFrame({
            "diameter_m": [0.0],
            "k_mm": [0.1],
        }, index=[0])
        result = _get_pipe_rel_roughness_all(net)
        assert result.at[0] == 1e6

    def test_empty_pipe(self):
        net = MagicMock()
        net.pipe = pd.DataFrame()
        result = _get_pipe_rel_roughness_all(net)
        assert len(result) == 0


# ══════════════════════════════════════════════════════════════
# _ensure_scaling_matrix
# ══════════════════════════════════════════════════════════════

class TestEnsureScalingMatrix:

    def test_none_df(self):
        result = _ensure_scaling_matrix(None, 3)
        assert result.shape == (0, 3)

    def test_empty_df(self):
        result = _ensure_scaling_matrix(pd.DataFrame(), 3)
        assert result.shape == (0, 3)

    def test_no_scaling_loadcases_column(self):
        df = pd.DataFrame({"p_mw": [1.0, 2.0]})
        result = _ensure_scaling_matrix(df, 2)
        assert result.shape == (2, 2)
        assert np.all(result == 1.0)

    def test_with_scaling_loadcases(self):
        df = pd.DataFrame({
            "p_mw": [1.0, 2.0],
            "scaling_loadcases": [[1.0, 2.0], [0.5, 1.5]],
        })
        result = _ensure_scaling_matrix(df, 2)
        assert result.shape == (2, 2)
        assert result[0, 0] == 1.0
        assert result[0, 1] == 2.0
        assert result[1, 0] == 0.5
        assert result[1, 1] == 1.5

    def test_length_mismatch_raises(self):
        df = pd.DataFrame({
            "scaling_loadcases": [[1.0, 2.0]],
        })
        with pytest.raises(ValueError, match="length"):
            _ensure_scaling_matrix(df, 3)


# ══════════════════════════════════════════════════════════════
# _accumulate_by_index
# ══════════════════════════════════════════════════════════════

class TestAccumulateByIndex:

    def test_basic_accumulation(self):
        target_index = pd.Index([0, 1, 2])
        elem_ids = np.array([0, 0, 1, 2])
        contrib = np.array([[1.0], [2.0], [3.0], [4.0]])
        result = _accumulate_by_index(target_index, elem_ids, contrib)
        assert result.shape == (3, 1)
        assert result[0, 0] == pytest.approx(3.0)  # 1.0 + 2.0
        assert result[1, 0] == pytest.approx(3.0)
        assert result[2, 0] == pytest.approx(4.0)

    def test_empty_contrib(self):
        target_index = pd.Index([0, 1])
        result = _accumulate_by_index(target_index, np.array([]), np.zeros((0, 2)))
        assert result.shape == (2, 2)

    def test_missing_label_ignored(self):
        target_index = pd.Index([0, 1])
        elem_ids = np.array([0, 99])  # 99 not in target_index
        contrib = np.array([[1.0], [2.0]])
        result = _accumulate_by_index(target_index, elem_ids, contrib)
        assert result[0, 0] == pytest.approx(1.0)
        assert result[1, 0] == pytest.approx(0.0)
