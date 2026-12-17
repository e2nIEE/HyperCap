"""Tests for hypercap.preprocessing.converter.dhnx2pandapipes.

├── TestJunctionsSinksExtGrid → junctions, sinks, mass flows, ext_grid
└── TestPipesTable            → default and explicit pipe tables

Uses a lightweight fake DHNx ``ThermalNetwork`` (GeoDataFrames) together
with real pandapipes and CoolProp.
"""
from __future__ import annotations

from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pandapipes as ppi
import pytest
from CoolProp.CoolProp import PropsSI
from shapely.geometry import Point

from hypercap.preprocessing.converter.dhnx2pandapipes import (
    create_pandapipes_network_from_dhnx,
)

FEED_T_K = 273 + 80  # feed temperature as defined in the converter
CP_KJ_PER_KG_K = PropsSI("C", "T", FEED_T_K, "P", 3e5, "IF97::Water") * 0.001


@pytest.fixture
def dhnx_network():
    forks = gpd.GeoDataFrame(
        {"id_full": ["F-0"]},
        geometry=[Point(100.0, 200.0)],
        crs="EPSG:25832",
    )
    consumers = gpd.GeoDataFrame(
        {"id_full": ["C-0", "C-1"], "P_heat_kw": [60.0, 120.0]},
        geometry=[Point(0.0, 0.0), Point(50.0, 0.0)],
        crs="EPSG:25832",
    )
    producers = gpd.GeoDataFrame(
        {"id_full": ["P-0"]},
        geometry=[Point(-100.0, 0.0)],
        crs="EPSG:25832",
    )
    pipes = pd.DataFrame(
        {
            "from_node": ["P-0", "F-0", "F-0"],
            "to_node": ["F-0", "C-0", "C-1"],
            "length": [200.0, 100.0, 150.0],
            "type": ["primary", "secondary", "secondary"],
        }
    )
    return SimpleNamespace(
        components={
            "forks": forks,
            "consumers": consumers,
            "producers": producers,
            "pipes": pipes,
        }
    )


class TestJunctionsSinksExtGrid:

    def test_structure_without_ext_grid(self, dhnx_network):
        net = create_pandapipes_network_from_dhnx(dhnx_network)
        assert len(net.junction) == 4
        assert list(net.junction["name"]) == ["F-0", "C-0", "C-1", "P-0"]
        assert len(net.sink) == 2
        assert len(net.ext_grid) == 0
        assert len(net.pipe) == 3

    def test_ext_grid_at_producer_junction(self, dhnx_network):
        net = create_pandapipes_network_from_dhnx(dhnx_network, ext_grid=True)
        assert len(net.ext_grid) == 1
        assert net.ext_grid["junction"].iloc[0] == 3
        assert net.ext_grid["p_bar"].iloc[0] == pytest.approx(3.0)
        assert net.ext_grid["t_k"].iloc[0] == pytest.approx(FEED_T_K)

    def test_junction_parameters_and_geodata(self, dhnx_network):
        net = create_pandapipes_network_from_dhnx(dhnx_network)
        assert (net.junction["pn_bar"] == 3.0).all()
        assert (net.junction["tfluid_k"] == FEED_T_K).all()
        assert net.junction_geodata["x"].tolist() == [100.0, 0.0, 50.0, -100.0]
        assert net.junction_geodata["y"].tolist() == [200.0, 0.0, 0.0, 0.0]

    def test_sink_mass_flows_from_heat_demand(self, dhnx_network):
        net = create_pandapipes_network_from_dhnx(dhnx_network)
        expected = [
            60.0 / (CP_KJ_PER_KG_K * 30.0),
            120.0 / (CP_KJ_PER_KG_K * 30.0),
        ]
        assert net.sink["mdot_kg_per_s"].tolist() == pytest.approx(expected)
        assert net.sink["junction"].tolist() == [1, 2]
        assert list(net.sink["name"]) == ["C-0", "C-1"]


class TestPipesTable:

    def test_defaults_from_network_component(self, dhnx_network):
        net = create_pandapipes_network_from_dhnx(dhnx_network)
        assert (net.pipe["diameter_m"] == 0.0).all()
        assert (net.pipe["k_mm"] == 0.045).all()
        # pandapipes >= 0.13 renamed alpha_w_per_m2k to u_w_per_m2k
        assert net.pipe["u_w_per_m2k"].tolist() == pytest.approx([0.43] * 3)
        assert net.pipe["length_km"].tolist() == pytest.approx([0.2, 0.1, 0.15])
        assert net.pipe["text_k"].tolist() == pytest.approx([283.0] * 3)

    def test_pipe_type_forwarded(self, dhnx_network):
        net = create_pandapipes_network_from_dhnx(dhnx_network)
        assert list(net.pipe["type"]) == ["primary", "secondary", "secondary"]
        assert "pipe_type" not in net.pipe.columns

    def test_explicit_pipes_table(self, dhnx_network):
        pipes = pd.DataFrame(
            {
                "from_node": ["P-0", "F-0"],
                "to_node": ["F-0", "C-0"],
                "length": [200.0, 100.0],
                "diameter_m": [0.05, 0.06],
                "k_mm": [0.1, 0.1],
                "alpha_w_per_m2k": [0.3, 0.3],
                "type": ["primary", "secondary"],
            }
        )
        net = create_pandapipes_network_from_dhnx(dhnx_network, pipes=pipes)
        assert len(net.pipe) == 2
        assert net.pipe["from_junction"].tolist() == [3, 0]
        assert net.pipe["to_junction"].tolist() == [0, 1]
        assert net.pipe["diameter_m"].tolist() == pytest.approx([0.05, 0.06])
        assert "diameter_m" not in dhnx_network.components["pipes"].columns
