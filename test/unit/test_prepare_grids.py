"""Tests for preprocessing.prepare_grids module."""

import json
import numpy as np
import pandas as pd
import pandapower as ppo
import pandapipes as ppi
import pytest

from hypercap.preprocessing.prepare_grids import (
    replace_valves_with_pipes,
    replace_switches_with_lines,
    _parse_geo,
    create_house_indices,
    _assign_by_index,
    _assign_by_geo,
)


# ══════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════

@pytest.fixture
def small_pandapipes_net():
    """Create a minimal pandapipes net with two junctions and a valve."""
    net = ppi.create_empty_network(fluid="water")
    ppi.create_junctions(net, nr_junctions=3, pn_bar=1.0, tfluid_k=293.15)
    ppi.create_pipe_from_parameters(net, from_junction=0, to_junction=1,
                                    length_km=0.1, diameter_m=0.05, k_mm=0.1)
    ppi.create_valve(net, junction=1, element=2, et="ju", diameter_m=0.04)
    return net


@pytest.fixture
def small_pandapower_net():
    """Create a minimal pandapower net with a bus-bus switch."""
    net = ppo.create_empty_network()
    ppo.create_buses(net, nr_buses=4, vn_kv=20.0)
    ppo.create_ext_grid(net, bus=0)
    ppo.create_line(net, from_bus=0, to_bus=1, length_km=1.0,
                    std_type="NAYY 4x150 SE")
    ppo.create_switch(net, bus=2, element=3, et="b")
    ppo.create_load(net, bus=3, p_mw=0.1)
    return net


@pytest.fixture
def paired_nets():
    """Create paired pandapower and pandapipes nets with matching indices."""
    net_power = ppo.create_empty_network()
    ppo.create_buses(net_power, nr_buses=4, vn_kv=20.0)
    ppo.create_ext_grid(net_power, bus=0)
    ppo.create_loads(net_power, buses=[1, 2, 3], p_mw=[0.1, 0.2, 0.3])

    net_heat = ppi.create_empty_network(fluid="water")
    ppi.create_junctions(net_heat, nr_junctions=4, pn_bar=1.0, tfluid_k=293.15)
    ppi.create_sinks(net_heat, junctions=[1, 2, 3], mdot_kg_per_s=[0.5, 0.4, 0.3])

    return net_power, net_heat


@pytest.fixture
def geo_paired_nets():
    """Create paired nets with geo data for geo-based assignment."""
    net_power = ppo.create_empty_network()
    ppo.create_buses(net_power, nr_buses=3, vn_kv=20.0)
    ppo.create_ext_grid(net_power, bus=0)
    ppo.create_loads(net_power, buses=[1, 2], p_mw=[0.1, 0.2])
    net_power.bus["geo"] = None
    net_power.bus.at[1, "geo"] = json.dumps({"type": "Point", "coordinates": [10.0, 50.0]})
    net_power.bus.at[2, "geo"] = json.dumps({"type": "Point", "coordinates": [11.0, 51.0]})

    net_heat = ppi.create_empty_network(fluid="water")
    ppi.create_junctions(net_heat, nr_junctions=3, pn_bar=1.0, tfluid_k=293.15)
    ppi.create_sinks(net_heat, junctions=[1, 2], mdot_kg_per_s=[0.5, 0.4])
    net_heat.junction["geo"] = None
    net_heat.junction.at[1, "geo"] = json.dumps({"type": "Point", "coordinates": [10.01, 50.01]})
    net_heat.junction.at[2, "geo"] = json.dumps({"type": "Point", "coordinates": [11.01, 51.01]})

    return net_power, net_heat


# ══════════════════════════════════════════════════════════════
# replace_valves_with_pipes
# ══════════════════════════════════════════════════════════════

class TestReplaceValvesWithPipes:
    def test_replaces_valve_with_pipe(self, small_pandapipes_net):
        net = small_pandapipes_net
        assert len(net.valve) == 1
        replace_valves_with_pipes(net)
        assert len(net.valve) == 0
        assert len(net.pipe) == 2

    def test_replacement_pipe_properties(self, small_pandapipes_net):
        net = small_pandapipes_net
        replace_valves_with_pipes(net)
        replacement = net.pipe[net.pipe.name == "replacement_pipe_valve_0"]
        assert len(replacement) == 1
        assert replacement.length_km.iloc[0] == pytest.approx(1e-3 / 1000)
        assert replacement.diameter_m.iloc[0] == pytest.approx(0.04)

    def test_fallback_diameter_from_net(self, small_pandapipes_net):
        net = small_pandapipes_net
        net.valve.loc[0, "diameter_m"] = np.nan
        replace_valves_with_pipes(net, fallback_diameter_from_net=True)
        replacement = net.pipe[net.pipe.name == "replacement_pipe_valve_0"]
        assert replacement.diameter_m.iloc[0] == pytest.approx(0.05)

    def test_fallback_diameter_default(self, small_pandapipes_net):
        net = small_pandapipes_net
        net.valve.loc[0, "diameter_m"] = np.nan
        replace_valves_with_pipes(net, fallback_diameter_from_net=False)
        replacement = net.pipe[net.pipe.name == "replacement_pipe_valve_0"]
        assert replacement.diameter_m.iloc[0] == pytest.approx(1.0)

    def test_keep_valves_when_remove_false(self, small_pandapipes_net):
        net = small_pandapipes_net
        replace_valves_with_pipes(net, remove_valves=False)
        assert len(net.valve) == 1
        assert len(net.pipe) == 2

    def test_no_valves_no_op(self, small_pandapipes_net):
        net = small_pandapipes_net
        net.valve.drop(net.valve.index, inplace=True)
        replace_valves_with_pipes(net)
        assert len(net.pipe) == 1

    def test_custom_short_length(self, small_pandapipes_net):
        net = small_pandapipes_net
        replace_valves_with_pipes(net, short_length_m=0.5)
        replacement = net.pipe[net.pipe.name == "replacement_pipe_valve_0"]
        assert replacement.length_km.iloc[0] == pytest.approx(0.5 / 1000)


# ══════════════════════════════════════════════════════════════
# replace_switches_with_lines
# ══════════════════════════════════════════════════════════════

class TestReplaceSwitchesWithLines:
    def test_replaces_bus_bus_switch(self, small_pandapower_net):
        net = small_pandapower_net
        assert len(net.switch) == 1
        replace_switches_with_lines(net)
        assert len(net.switch) == 0
        assert len(net.line) == 2

    def test_replacement_line_properties(self, small_pandapower_net):
        net = small_pandapower_net
        replace_switches_with_lines(net)
        replacement = net.line[net.line.name == "replacement_line_switch_0"]
        assert len(replacement) == 1
        assert replacement.length_km.iloc[0] == pytest.approx(1e-6)

    def test_keep_switches_when_remove_false(self, small_pandapower_net):
        net = small_pandapower_net
        replace_switches_with_lines(net, remove_switches=False)
        assert len(net.switch) == 1
        assert len(net.line) == 2

    def test_no_switches_no_op(self, small_pandapower_net):
        net = small_pandapower_net
        net.switch.drop(net.switch.index, inplace=True)
        replace_switches_with_lines(net)
        assert len(net.line) == 1

    def test_only_bus_bus_switches_replaced(self, small_pandapower_net):
        net = small_pandapower_net
        ppo.create_switch(net, bus=0, element=0, et="l")
        replace_switches_with_lines(net, remove_switches=True)
        assert len(net.switch) == 1
        assert net.switch.iloc[0].et == "l"

    def test_custom_short_length(self, small_pandapower_net):
        net = small_pandapower_net
        replace_switches_with_lines(net, short_length_km=0.001)
        replacement = net.line[net.line.name == "replacement_line_switch_0"]
        assert replacement.length_km.iloc[0] == pytest.approx(0.001)


# ══════════════════════════════════════════════════════════════
# _parse_geo
# ══════════════════════════════════════════════════════════════

class TestParseGeo:
    def test_none_returns_none(self):
        assert _parse_geo(None) is None

    def test_nan_returns_none(self):
        assert _parse_geo(float("nan")) is None

    def test_dict_input(self):
        geo = {"type": "Point", "coordinates": [10.0, 50.0]}
        result = _parse_geo(geo)
        assert result == (10.0, 50.0)

    def test_json_string_input(self):
        geo = json.dumps({"type": "Point", "coordinates": [10.0, 50.0]})
        result = _parse_geo(geo)
        assert result == (10.0, 50.0)

    def test_python_repr_string_input(self):
        geo = "{'type': 'Point', 'coordinates': [10.0, 50.0]}"
        result = _parse_geo(geo)
        assert result == (10.0, 50.0)

    def test_no_coordinates_returns_none(self):
        geo = {"type": "Point"}
        assert _parse_geo(geo) is None

    def test_empty_coordinates_returns_none(self):
        geo = {"type": "Point", "coordinates": []}
        assert _parse_geo(geo) is None

    def test_invalid_json_string(self):
        result = _parse_geo("not valid json or python")
        assert result is None

    def test_invalid_type_returns_none(self):
        assert _parse_geo(42) is None

    def test_floats_returned(self):
        geo = {"coordinates": ["1.0", "2.0"]}
        result = _parse_geo(geo)
        assert result == (1.0, 2.0)
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)


# ══════════════════════════════════════════════════════════════
# create_house_indices — index mode
# ══════════════════════════════════════════════════════════════

class TestCreateHouseIndicesIndexMode:
    def test_index_mode_assigns_ids(self, paired_nets):
        net_power, net_heat = paired_nets
        create_house_indices(net_power, net_heat, mode="index")
        assert net_heat.junction.at[1, "to_house"] == 0
        assert net_heat.junction.at[2, "to_house"] == 1
        assert net_heat.junction.at[3, "to_house"] == 2

    def test_index_mode_assigns_power_from_house(self, paired_nets):
        net_power, net_heat = paired_nets
        create_house_indices(net_power, net_heat, mode="index")
        assert net_power.bus.at[1, "from_house"] == 0
        assert net_power.bus.at[2, "from_house"] == 1
        assert net_power.bus.at[3, "from_house"] == 2

    def test_index_mode_no_matching_bus(self, paired_nets):
        net_power, net_heat = paired_nets
        net_power.load.drop(net_power.load.index, inplace=True)
        create_house_indices(net_power, net_heat, mode="index")
        assert net_power.bus.at[1, "from_house"] is None

    def test_index_mode_junction_without_sink(self, paired_nets):
        net_power, net_heat = paired_nets
        net_heat.sink.drop(net_heat.sink.index, inplace=True)
        create_house_indices(net_power, net_heat, mode="index")
        assert net_power.bus.at[1, "from_house"] is None

    def test_columns_initialized(self, paired_nets):
        net_power, net_heat = paired_nets
        create_house_indices(net_power, net_heat, mode="index")
        assert "to_house" in net_heat.junction.columns
        assert "from_house" in net_power.bus.columns


# ══════════════════════════════════════════════════════════════
# create_house_indices — geo mode
# ══════════════════════════════════════════════════════════════

class TestCreateHouseIndicesGeoMode:
    def test_geo_mode_assigns_ids(self, geo_paired_nets):
        net_power, net_heat = geo_paired_nets
        create_house_indices(net_power, net_heat, mode="geo")
        assert net_heat.junction.at[1, "to_house"] == 0
        assert net_heat.junction.at[2, "to_house"] == 1
        assert net_power.bus.at[1, "from_house"] == 0
        assert net_power.bus.at[2, "from_house"] == 1

    def test_geo_mode_max_distance_filters(self, geo_paired_nets):
        net_power, net_heat = geo_paired_nets
        create_house_indices(net_power, net_heat, mode="geo", max_distance=0.001)
        assert net_heat.junction.at[1, "to_house"] is None
        assert net_power.bus.at[1, "from_house"] is None

    def test_geo_mode_no_geo_data(self, paired_nets):
        net_power, net_heat = paired_nets
        net_heat.junction["geo"] = None
        net_power.bus["geo"] = None
        create_house_indices(net_power, net_heat, mode="geo")
        assert net_power.bus.at[1, "from_house"] is None

    def test_geo_mode_junction_without_geo_skipped(self, geo_paired_nets):
        net_power, net_heat = geo_paired_nets
        net_heat.junction.at[1, "geo"] = None
        create_house_indices(net_power, net_heat, mode="geo")
        assert net_heat.junction.at[1, "to_house"] is None
        assert net_heat.junction.at[2, "to_house"] == 0


# ══════════════════════════════════════════════════════════════
# create_house_indices — invalid mode
# ══════════════════════════════════════════════════════════════

class TestCreateHouseIndicesInvalidMode:
    def test_invalid_mode_raises(self, paired_nets):
        net_power, net_heat = paired_nets
        with pytest.raises(ValueError, match="Unknown mode"):
            create_house_indices(net_power, net_heat, mode="invalid")
