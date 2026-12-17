"""Tests for hypercap.preprocessing.heating_network — create_dhnx_network.

├── TestProvidedInputs       → all inputs given: no download, CRS, show
└── TestDownloadsAndProducer → OSM download paths, filtering, producer pick

``dhnx`` and ``osmnx`` are replaced with lightweight fakes via
``sys.modules`` so the tests run without the optional ``[preprocessing]``
extra and without network access.
"""
from __future__ import annotations

import sys
import types

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from hypercap.preprocessing.heating_network import create_dhnx_network


POLYGON = Polygon([(9.40, 51.30), (9.45, 51.30), (9.45, 51.33), (9.40, 51.33)])


class _FakeThermalNetwork:

    def __init__(self):
        self.components = {}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _poly(x, y):
    return Polygon([(x, y), (x + 0.001, y), (x + 0.001, y + 0.001), (x, y + 0.001)])


def _gdf_consumer(count=3):
    return gpd.GeoDataFrame(
        {"id": list(range(count))},
        geometry=[_poly(9.41 + 0.002 * i, 51.31) for i in range(count)],
        crs="EPSG:4326",
    )


def _gdf_lines():
    return gpd.GeoDataFrame(
        {"id": [0, 1]},
        geometry=[
            LineString([(9.40, 51.31), (9.44, 51.31)]),
            LineString([(9.44, 51.31), (9.44, 51.32)]),
        ],
        crs="EPSG:4326",
    )


def _gdf_producer():
    return gpd.GeoDataFrame(
        {"id": [0]},
        geometry=[_poly(9.40, 51.32)],
        crs="EPSG:4326",
    )


def _install_fake_dhnx(monkeypatch, capture):
    def process_geometry(lines, producers, consumers):
        capture["lines"] = lines
        capture["producers"] = producers
        capture["consumers"] = consumers
        return {
            "lines": lines.copy(),
            "producers": producers.copy(),
            "consumers": consumers.copy(),
            "pipes": lines.copy(),
            "forks": consumers.copy(),
        }

    dhnx = types.ModuleType("dhnx")
    network_mod = types.ModuleType("dhnx.network")
    network_mod.ThermalNetwork = _FakeThermalNetwork
    gistools = types.ModuleType("dhnx.gistools")
    connect_points = types.ModuleType("dhnx.gistools.connect_points")
    connect_points.process_geometry = process_geometry
    for name, mod in [
        ("dhnx", dhnx),
        ("dhnx.network", network_mod),
        ("dhnx.gistools", gistools),
        ("dhnx.gistools.connect_points", connect_points),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def _install_fake_osmnx(monkeypatch, buildings_gdf, streets_gdf, calls):
    osmnx = types.ModuleType("osmnx")

    def features_from_polygon(polygon, tags):
        calls.append(tags)
        if "building" in tags:
            return buildings_gdf
        return streets_gdf

    osmnx.features_from_polygon = features_from_polygon
    monkeypatch.setitem(sys.modules, "osmnx", osmnx)


class TestProvidedInputs:

    def test_no_download_when_all_provided(self, monkeypatch):
        calls = []
        capture = {}
        _install_fake_dhnx(monkeypatch, capture)
        _install_fake_osmnx(monkeypatch, None, None, calls)
        shown = []
        monkeypatch.setattr(plt, "show", lambda *a, **kw: shown.append(1))

        network, lines, consumers, producers = create_dhnx_network(
            POLYGON,
            gdf_consumer=_gdf_consumer(),
            gdf_lines_streets=_gdf_lines(),
            gdf_producer=_gdf_producer(),
            show=False,
        )

        assert calls == []
        assert shown == []
        assert isinstance(network, _FakeThermalNetwork)
        assert "consumers" in network.components
        assert "forks" in network.components

    def test_default_output_crs(self, monkeypatch):
        capture = {}
        _install_fake_dhnx(monkeypatch, capture)
        _install_fake_osmnx(monkeypatch, None, None, [])
        monkeypatch.setattr(plt, "show", lambda *a, **kw: None)

        network, lines, consumers, producers = create_dhnx_network(
            POLYGON,
            gdf_consumer=_gdf_consumer(),
            gdf_lines_streets=_gdf_lines(),
            gdf_producer=_gdf_producer(),
            show=False,
        )

        assert str(lines.crs) == "EPSG:25832"
        assert str(consumers.crs) == "EPSG:25832"
        assert str(producers.crs) == "EPSG:25832"
        assert str(capture["consumers"].crs) == "EPSG:25832"
        assert str(capture["lines"].crs) == "EPSG:25832"

    def test_custom_output_crs(self, monkeypatch):
        capture = {}
        _install_fake_dhnx(monkeypatch, capture)
        _install_fake_osmnx(monkeypatch, None, None, [])
        monkeypatch.setattr(plt, "show", lambda *a, **kw: None)

        network, lines, consumers, producers = create_dhnx_network(
            POLYGON,
            gdf_consumer=_gdf_consumer(),
            gdf_lines_streets=_gdf_lines(),
            gdf_producer=_gdf_producer(),
            crs_m="EPSG:32633",
            show=False,
        )

        assert str(consumers.crs) == "EPSG:32633"
        assert str(capture["producers"].crs) == "EPSG:32633"

    def test_show_true_displays_intermediate_plots(self, monkeypatch):
        _install_fake_dhnx(monkeypatch, {})
        _install_fake_osmnx(monkeypatch, None, None, [])
        shown = []
        monkeypatch.setattr(plt, "show", lambda *a, **kw: shown.append(1))

        create_dhnx_network(
            POLYGON,
            gdf_consumer=_gdf_consumer(),
            gdf_lines_streets=_gdf_lines(),
            gdf_producer=_gdf_producer(),
        )

        assert len(shown) == 2


class TestDownloadsAndProducer:

    def test_consumer_download_filters_and_assigns_power(self, monkeypatch):
        buildings = gpd.GeoDataFrame(
            {"osm_id": [1, 2, 3]},
            geometry=[
                _poly(9.41, 51.31),
                _poly(9.42, 51.31),
                Point(9.43, 51.31),
            ],
            crs="EPSG:4326",
        )
        calls = []
        _install_fake_dhnx(monkeypatch, {})
        _install_fake_osmnx(monkeypatch, buildings, None, calls)
        monkeypatch.setattr(plt, "show", lambda *a, **kw: None)

        _, _, consumers, producers = create_dhnx_network(
            POLYGON,
            gdf_lines_streets=_gdf_lines(),
            gdf_producer=_gdf_producer(),
            show=False,
        )

        assert len(calls) == 1
        assert "building" in calls[0]
        assert len(consumers) == 2
        assert consumers["geometry"].apply(lambda g: isinstance(g, Polygon)).all()
        powers = consumers["P_heat_kw"]
        assert ((powers >= 10) & (powers < 50)).all()

    def test_streets_download_filters_line_geometries(self, monkeypatch):
        streets_gdf = gpd.GeoDataFrame(
            {"osm_id": [1, 2, 3]},
            geometry=[
                LineString([(9.40, 51.31), (9.44, 51.31)]),
                MultiLineString([
                    [(9.40, 51.32), (9.41, 51.32)],
                    [(9.41, 51.32), (9.42, 51.32)],
                ]),
                _poly(9.42, 51.32),
            ],
            crs="EPSG:4326",
        )
        calls = []
        _install_fake_dhnx(monkeypatch, {})
        _install_fake_osmnx(monkeypatch, None, streets_gdf, calls)
        monkeypatch.setattr(plt, "show", lambda *a, **kw: None)

        _, lines, _, _ = create_dhnx_network(
            POLYGON,
            gdf_consumer=_gdf_consumer(),
            gdf_producer=_gdf_producer(),
            show=False,
        )

        assert len(calls) == 1
        assert "highway" in calls[0]
        assert len(lines) == 2
        assert set(lines["geometry"].geom_type) <= {"LineString", "MultiLineString"}

    def test_producer_picked_randomly_from_consumers(self, monkeypatch):
        _install_fake_dhnx(monkeypatch, {})
        _install_fake_osmnx(monkeypatch, None, None, [])
        monkeypatch.setattr(plt, "show", lambda *a, **kw: None)

        _, _, consumers, producers = create_dhnx_network(
            POLYGON,
            gdf_consumer=_gdf_consumer(count=3),
            gdf_lines_streets=_gdf_lines(),
            show=False,
        )

        assert len(producers) == 1
        # np.random.seed(42) → np.random.randint(3) == 2
        assert producers["id"].tolist() == [2]
        assert consumers["id"].tolist() == [0, 1]
