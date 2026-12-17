"""Tests for the MultiNet class and helper functions."""

import warnings

import numpy as np
import pandapower as ppo
import pandapipes as ppi
import pytest

from hypercap.optimization.multinet import (
    MultiNet,
    get_index_with_check,
    _check_index,
    _get_next_free_index,
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

class TestGetNextFreeIndex:
    def test_empty(self):
        assert _get_next_free_index([]) == 0

    def test_contiguous(self):
        assert _get_next_free_index([0, 1, 2]) == 3

    def test_gap(self):
        assert _get_next_free_index([0, 2]) == 1

    def test_full_range(self):
        assert _get_next_free_index(range(10)) == 10


class TestCheckIndex:
    def test_new_index_ok(self):
        _check_index([0, 1], 2, overwrite=False)

    def test_existing_no_overwrite_raises(self):
        with pytest.raises(UserWarning, match="already exists"):
            _check_index([0, 1], 0, overwrite=False)

    def test_existing_overwrite_warns(self):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            _check_index([0, 1], 0, overwrite=True)
            assert len(rec) == 1
            assert "overwritten" in str(rec[0].message)


class TestGetIndexWithCheck:
    def test_none_returns_next_free(self):
        assert get_index_with_check([0, 1, 2], None, False) == 3

    def test_specified_free_index(self):
        assert get_index_with_check([0, 2], 1, False) == 1

    def test_specified_taken_raises(self):
        with pytest.raises(UserWarning):
            get_index_with_check([0, 1], 0, False)

    def test_specified_taken_overwrite(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert get_index_with_check([0, 1], 0, True) == 0


# ---------------------------------------------------------------------------
# MultiNet
# ---------------------------------------------------------------------------

class TestMultiNetInit:
    def test_empty_nets(self):
        mn = MultiNet()
        assert mn.nets == {}

    def test_interconnections_columns(self):
        mn = MultiNet()
        assert list(mn.interconnections.columns) == [
            "name", "current_capacity_mw", "current_capacity_kg_per_s", "eta",
            "eta_th", "from_net", "from_bus", "to_net", "to_bus",
            "max_capacity_mw", "max_capacity_kg_per_s", "ic_type",
            "chp_group",
        ]

    def test_interconnections_empty(self):
        mn = MultiNet()
        assert len(mn.interconnections) == 0


class TestAddNet:
    def test_add_with_explicit_index(self):
        mn = MultiNet()
        net = ppo.create_empty_network()
        mn.add_net(net, index=0)
        assert 0 in mn.nets
        assert mn.nets[0] is net

    def test_add_auto_index(self):
        mn = MultiNet()
        net = ppo.create_empty_network()
        mn.add_net(net)
        assert 0 in mn.nets

    def test_add_multiple_auto_index(self):
        mn = MultiNet()
        mn.add_net(ppo.create_empty_network())
        mn.add_net(ppo.create_empty_network())
        assert set(mn.nets.keys()) == {0, 1}

    def test_add_duplicate_index_raises(self):
        mn = MultiNet()
        mn.add_net(ppo.create_empty_network(), index=0)
        with pytest.raises(UserWarning):
            mn.add_net(ppo.create_empty_network(), index=0)

    def test_add_duplicate_index_overwrite(self):
        mn = MultiNet()
        net1 = ppo.create_empty_network()
        net2 = ppo.create_empty_network()
        mn.add_net(net1, index=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mn.add_net(net2, index=0, overwrite=True)
        assert mn.nets[0] is net2

    def test_add_inserts_in_sorted_order(self):
        mn = MultiNet()
        mn.add_net(ppo.create_empty_network(), index=2)
        mn.add_net(ppo.create_empty_network(), index=0)
        assert list(mn.nets.keys()) == [0, 2]


class TestAddInterconnection:
    def test_add_basic(self):
        mn = MultiNet()
        mn.add_interconnection(from_net=0, from_bus=0, to_net=1, to_bus=0)
        assert len(mn.interconnections) == 1
        row = mn.interconnections.loc[0]
        assert row["from_net"] == 0
        assert row["to_net"] == 1

    def test_add_with_name(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0, name="ic1")
        assert mn.interconnections.loc[0, "name"] == "ic1"

    def test_add_with_capacities(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0,
                               current_capacity_mw=2.0,
                               current_capacity_kg_per_s=1.5,
                               eta=0.95,
                               max_capacity_mw=10.0,
                               max_capacity_kg_per_s=8.0)
        row = mn.interconnections.loc[0]
        assert row["current_capacity_mw"] == 2.0
        assert row["current_capacity_kg_per_s"] == 1.5
        assert row["eta"] == 0.95
        assert row["max_capacity_mw"] == 10.0
        assert row["max_capacity_kg_per_s"] == 8.0

    def test_add_with_ic_type(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0, ic_type="heat_pump")
        assert mn.interconnections.loc[0, "ic_type"] == "heat_pump"

    def test_add_default_ic_type(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0)
        assert mn.interconnections.loc[0, "ic_type"] == "grid_connection"

    def test_add_multiple_auto_index(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0)
        mn.add_interconnection(0, 1, 1, 1)
        assert list(mn.interconnections.index) == [0, 1]

    def test_add_with_explicit_index(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0, index=5)
        assert 5 in mn.interconnections.index

    def test_add_duplicate_index_raises(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0, index=0)
        with pytest.raises(UserWarning):
            mn.add_interconnection(0, 0, 1, 0, index=0)

    def test_add_duplicate_index_overwrite(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0, index=0, name="old")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mn.add_interconnection(0, 0, 1, 0, index=0, name="new", overwrite=True)
        assert mn.interconnections.loc[0, "name"] == "new"

    def test_add_sorts_index(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0, index=2)
        mn.add_interconnection(0, 0, 1, 0, index=0)
        assert list(mn.interconnections.index) == [0, 2]

    def test_default_capacities(self):
        mn = MultiNet()
        mn.add_interconnection(0, 0, 1, 0)
        row = mn.interconnections.loc[0]
        assert row["current_capacity_mw"] == 0.0
        assert row["current_capacity_kg_per_s"] == 0.0
        # eta defaults to NaN; config default is applied per ic_type later
        assert np.isnan(row["eta"])
        assert np.isnan(row["eta_th"])
        assert row["max_capacity_mw"] == 1e6
        assert row["max_capacity_kg_per_s"] == np.inf
        assert row["ic_type"] == "grid_connection"
        assert row["chp_group"] is None or pd.isna(row["chp_group"])


class TestMultiNetIntegration:
    """Integration tests using real pandapower/pandapipes nets."""

    def test_add_power_and_pipe_nets(self):
        mn = MultiNet()
        net_power = ppo.create_empty_network()
        ppo.create_buses(net_power, nr_buses=3, vn_kv=0.4)
        net_gas = ppi.create_empty_network(fluid="hgas")
        ppi.create_junctions(net_gas, nr_junctions=3, pn_bar=1.0, tfluid_k=283.15)

        mn.add_net(net_power, index=0)
        mn.add_net(net_gas, index=1)
        mn.add_interconnection(from_net=0, from_bus=0, to_net=1, to_bus=0)

        assert isinstance(mn.nets[0], ppo.pandapowerNet)
        assert isinstance(mn.nets[1], ppi.pandapipesNet)
        assert len(mn.interconnections) == 1
