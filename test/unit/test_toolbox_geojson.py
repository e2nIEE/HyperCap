"""Tests for hypercap.toolbox.toolbox — convert_geodata_to_geojson_pps."""
from __future__ import annotations

import json
import pytest
import pandas as pd

from hypercap.toolbox.toolbox import convert_geodata_to_geojson_pps


class _FakeNet:
    """Simple pandapipes-like net that supports 'del' and attribute access."""
    pass


def _make_net_with_geodata():
    net = _FakeNet()
    net.junction = pd.DataFrame({"geo": ["[]"]}, index=[0, 1])
    net.junction_geodata = pd.DataFrame(
        {"x": [10.0, 20.0], "y": [50.0, 51.0]},
        index=[0, 1],
    )
    net.pipe = pd.DataFrame({"geo": ["[]"]}, index=[0])
    # pandapipes stores coords as list of (x, y) tuples
    net.pipe_geodata = pd.DataFrame(
        {"coords": [[(10.0, 50.0), (15.0, 50.5), (20.0, 51.0)]]},
        index=[0],
    )
    return net


class TestConvertGeodataToGeojsonPps:

    def test_junction_geo_string(self):
        net = _make_net_with_geodata()
        convert_geodata_to_geojson_pps(net, delete=False, geo_mode="string")
        geo = json.loads(net.junction["geo"].at[0])
        assert geo["type"] == "Point"
        # yx mode (default): [y, x] = [50.0, 10.0]
        assert geo["coordinates"] == [50.0, 10.0]

    def test_junction_geo_dict(self):
        net = _make_net_with_geodata()
        convert_geodata_to_geojson_pps(net, delete=False, geo_mode="dict")
        geo = net.junction["geo"].at[0]
        assert isinstance(geo, dict)
        assert geo["type"] == "Point"
        assert geo["coordinates"] == [50.0, 10.0]

    def test_junction_geo_lonlat(self):
        net = _make_net_with_geodata()
        convert_geodata_to_geojson_pps(net, delete=False, lonlat=True, geo_mode="string")
        geo = json.loads(net.junction["geo"].at[0])
        # lonlat mode: [x, y] = [10.0, 50.0]
        assert geo["coordinates"] == [10.0, 50.0]

    def test_pipe_geo_string(self):
        net = _make_net_with_geodata()
        convert_geodata_to_geojson_pps(net, delete=False, geo_mode="string")
        geo = json.loads(net.pipe["geo"].at[0])
        assert geo["type"] == "LineString"
        # yx mode: coordinates are [y, x] pairs
        assert geo["coordinates"][0] == [50.0, 10.0]
        assert geo["coordinates"][-1] == [51.0, 20.0]

    def test_pipe_geo_lonlat(self):
        net = _make_net_with_geodata()
        convert_geodata_to_geojson_pps(net, delete=False, lonlat=True, geo_mode="string")
        geo = json.loads(net.pipe["geo"].at[0])
        # lonlat mode: coordinates are [x, y] pairs
        assert geo["coordinates"][0] == [10.0, 50.0]
        assert geo["coordinates"][-1] == [20.0, 51.0]

    def test_delete_geodata(self):
        net = _make_net_with_geodata()
        convert_geodata_to_geojson_pps(net, delete=True)
        assert not hasattr(net, "junction_geodata")
        assert not hasattr(net, "pipe_geodata")

    def test_keep_geodata(self):
        net = _make_net_with_geodata()
        convert_geodata_to_geojson_pps(net, delete=False)
        assert hasattr(net, "junction_geodata")
        assert hasattr(net, "pipe_geodata")

    def test_junction_missing_from_geodata(self):
        """Junctions not in junction_geodata should keep default '[]'."""
        net = _make_net_with_geodata()
        # Add a junction with no geodata
        net.junction = pd.DataFrame({"geo": ["[]"]}, index=[0, 1, 2])
        convert_geodata_to_geojson_pps(net, delete=False, geo_mode="string")
        assert net.junction["geo"].at[2] == "[]"

    def test_pipe_missing_from_geodata(self):
        """Pipes not in pipe_geodata should keep default '[]'."""
        net = _make_net_with_geodata()
        net.pipe = pd.DataFrame({"geo": ["[]"]}, index=[0, 1])
        convert_geodata_to_geojson_pps(net, delete=False, geo_mode="string")
        assert net.pipe["geo"].at[1] == "[]"
