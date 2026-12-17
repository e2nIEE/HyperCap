"""Tests for hypercap.preprocessing.plotting.

├── TestPlotHeatingArea → heating area polygon on an OSM background
└── TestPlotGrids       → power/heat nets, interconnections, CRS forwarding

``contextily`` is replaced by a fake module before importing
``hypercap.preprocessing.plotting`` so that the tests run in CI (the
library is an optional install and would otherwise download map tiles).
Each test additionally pins ``plotting.ctx`` to a recording fake, so no
network access ever happens.
"""
from __future__ import annotations

import json
import sys
import types

import matplotlib.pyplot as plt
import pandas as pd
import pandapipes as ppi
import pandapower as ppo
import pytest
from shapely.geometry import Polygon


if "contextily" not in sys.modules:
    _fake_ctx = types.ModuleType("contextily")
    _fake_ctx.providers = types.SimpleNamespace(
        OpenStreetMap=types.SimpleNamespace(HOT="fake-hot")
    )
    _fake_ctx.add_basemap = lambda *args, **kwargs: None
    sys.modules["contextily"] = _fake_ctx

from hypercap.preprocessing import plotting


POLYGON = Polygon([(9.40, 51.30), (9.45, 51.30), (9.45, 51.33), (9.40, 51.33)])


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _recording_ctx(monkeypatch):
    calls = []

    def add_basemap(ax, *args, **kwargs):
        calls.append(kwargs)

    ctx = types.SimpleNamespace(
        providers=types.SimpleNamespace(
            OpenStreetMap=types.SimpleNamespace(HOT="fake-hot")
        ),
        add_basemap=add_basemap,
    )
    monkeypatch.setattr(plotting, "ctx", ctx)
    return calls


def _recording_show(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: shown.append(1))
    return shown


@pytest.fixture
def power_net():
    net = ppo.create_empty_network()
    coords = [(9.40, 51.30), (9.41, 51.30), (9.42, 51.31)]
    for _ in coords:
        ppo.create_bus(net, vn_kv=20.0)
    net.bus["geo"] = [
        json.dumps({"type": "Point", "coordinates": [lon, lat]})
        for lon, lat in coords
    ]
    net.line = pd.DataFrame({"from_bus": [0], "to_bus": [1]}, index=[0])
    net.ext_grid = pd.DataFrame({"bus": [0]}, index=[0])
    return net


@pytest.fixture
def heat_net():
    net = ppi.create_empty_network()
    coords = [(9.40, 51.30), (9.41, 51.30), (9.42, 51.31)]
    for _ in coords:
        ppi.create_junction(net, pn_bar=3.0, tfluid_k=353.15)
    net.junction["geo"] = [{"coordinates": [lon, lat]} for lon, lat in coords]
    net.pipe = pd.DataFrame({"from_junction": [0], "to_junction": [1]}, index=[0])
    return net


class TestPlotHeatingArea:

    def test_basemap_called_and_displayed(self, monkeypatch):
        calls = _recording_ctx(monkeypatch)
        shown = _recording_show(monkeypatch)

        plotting.plot_heating_area(POLYGON)

        assert len(calls) == 1
        assert calls[0].get("zoom") == 17
        assert "source" in calls[0]
        assert shown == [1]


class TestPlotGrids:

    def test_power_net(self, monkeypatch, power_net):
        calls = _recording_ctx(monkeypatch)
        shown = _recording_show(monkeypatch)

        plotting.plot_grids(power_net, plot_index=True)

        assert len(calls) == 1
        assert calls[0].get("zoom") == 10
        assert calls[0]["crs"].to_epsg() == 4647
        assert shown == [1]

    def test_heat_net_with_interconnections(self, monkeypatch, heat_net):
        calls = _recording_ctx(monkeypatch)
        shown = _recording_show(monkeypatch)
        interconnections = pd.DataFrame({"to_bus": [1]})

        plotting.plot_grids(
            [heat_net], interconnections=interconnections, plot_index=True
        )

        assert len(calls) == 1
        assert calls[0]["crs"].to_epsg() == 4647
        assert shown == [1]

    def test_both_nets_single_basemap(self, monkeypatch, power_net, heat_net):
        calls = _recording_ctx(monkeypatch)
        _recording_show(monkeypatch)

        plotting.plot_grids([power_net, heat_net])

        assert len(calls) == 1
        assert calls[0]["crs"].to_epsg() == 4647

    def test_custom_crs_forwarded(self, monkeypatch, power_net):
        calls = _recording_ctx(monkeypatch)
        _recording_show(monkeypatch)

        plotting.plot_grids(power_net, crs="EPSG:32633")

        assert calls[0]["crs"].to_epsg() == 32633
