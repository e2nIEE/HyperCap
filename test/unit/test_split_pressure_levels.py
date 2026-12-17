"""Tests for hypercap.preprocessing.split_pressure_levels."""
from __future__ import annotations

import numpy as np
import pytest
import pandapipes as ppi

from hypercap.preprocessing.split_pressure_levels import split_by_pressure_levels


def _split_two_level(net):
    """Split the two-level test net and return ``(hp_net, lp_net, report)``."""
    sub_nets, report = split_by_pressure_levels(net)
    assert list(sub_nets) == ["HP", "MP"]
    return sub_nets["HP"], sub_nets["MP"], report


def _two_level_net():
    """Net with an HP chain, one active regulator, and a loaded LP tree.

    Layout:
      ext_grid(0) - 0-1-2  |active pc 2->3|  3 - 4, 3 - 5, 4 - 6
                                              |open inactive pc 6->7|
                                              7 - 8

    LP sinks at junctions 4, 5, 7, 8; sink 2 carries no scaling vector.
    """
    net = ppi.create_empty_network("hgas")
    ppi.create_junctions(net, 9, pn_bar=1.0, tfluid_k=293.15)
    ppi.create_ext_grid(net, junction=0, p_bar=3.0, t_k=293.15)

    ppi.create_pipes_from_parameters(
        net,
        from_junctions=[0, 1], to_junctions=[1, 2],
        length_km=[0.2, 0.3], diameter_m=[0.1053, 0.1053], k_mm=[0.1, 0.1])

    ppi.create_pressure_control(net, from_junction=2, to_junction=3,
                                controlled_junction=3, controlled_p_bar=0.5)

    ppi.create_pipes_from_parameters(
        net,
        from_junctions=[3, 3, 4], to_junctions=[4, 5, 6],
        length_km=[0.5, 0.1, 0.1], diameter_m=[0.06, 0.06, 0.06],
        k_mm=[0.1, 0.1, 0.1])

    ppi.create_pressure_control(net, from_junction=6, to_junction=7,
                                controlled_junction=7, controlled_p_bar=0.4,
                                control_active=False, loss_coefficient=2.0)
    ppi.create_pipe_from_parameters(net, from_junction=7, to_junction=8,
                                    length_km=0.1, diameter_m=0.06)

    ppi.create_sinks(net, junctions=[4, 5, 7, 8],
                     mdot_kg_per_s=[0.5, 0.3, 0.2, 0.1])
    net.sink["scaling_loadcases"] = [[1.0, 0.5], [1.0, 0.2], None, [1.0, 1.0]]
    return net


class TestSplitBasic:

    def test_junctions_split_at_active_regulator(self):
        hp_net, lp_net, _ = _split_two_level(_two_level_net())
        assert list(hp_net.junction.index) == [0, 1, 2]
        assert list(lp_net.junction.index) == [3, 4, 5, 6, 7, 8]

    def test_pipe_partition(self):
        hp_net, lp_net, _ = _split_two_level(_two_level_net())
        # HP keeps its two chain pipes; LP keeps its tree, the 7-8 pipe,
        # and the replacement pipe for the open inactive regulator.
        assert len(hp_net.pipe) == 2
        assert len(lp_net.pipe) == 5

    def test_press_controls_dropped_in_both_nets(self):
        hp_net, lp_net, _ = _split_two_level(_two_level_net())
        assert len(hp_net.press_control) == 0
        assert len(lp_net.press_control) == 0

    def test_hp_keeps_original_ext_grid_only(self):
        hp_net, _, _ = _split_two_level(_two_level_net())
        assert len(hp_net.ext_grid) == 1
        assert "virtual_slack" not in hp_net.ext_grid.columns

    def test_lp_gets_virtual_slack(self):
        _, lp_net, _ = _split_two_level(_two_level_net())
        assert len(lp_net.ext_grid) == 1
        row = lp_net.ext_grid.iloc[0]
        assert bool(row["virtual_slack"])
        assert np.isclose(row["p_bar"], 0.5)
        assert int(row["junction"]) == 3
        assert row["name"] == "virtual_regulator_ext_grid_pc_0"

    def test_lp_sinks_kept(self):
        _, lp_net, _ = _split_two_level(_two_level_net())
        assert list(lp_net.sink.index) == [0, 1, 2, 3]
        assert np.allclose(lp_net.sink["mdot_kg_per_s"], [0.5, 0.3, 0.2, 0.1])

    def test_open_inactive_regulator_converted_to_pipe(self):
        with pytest.warns(UserWarning, match="inactive control"):
            _, lp_net, _ = _split_two_level(_two_level_net())
        replacement = lp_net.pipe[
            lp_net.pipe["name"] == "replacement_pipe_press_control_1"]
        assert len(replacement) == 1
        assert np.isclose(replacement["length_km"].iloc[0], 1e-6)

    def test_hp_virtual_sink_mirrors_lp_demand(self):
        hp_net, _, _ = _split_two_level(_two_level_net())
        assert len(hp_net.sink) == 1
        row = hp_net.sink.iloc[0]
        assert int(row["junction"]) == 2
        assert np.isclose(row["mdot_kg_per_s"], 1.1)
        assert row["name"] == "virtual_regulator_sink_pc_0"

    def test_hp_virtual_sink_scaling_is_mdot_weighted_average(self):
        hp_net, _, _ = _split_two_level(_two_level_net())
        scaling = hp_net.sink["scaling_loadcases"].iloc[0]
        # (0.5*[1,.5] + 0.3*[1,.2] + 0.2*[1,1] + 0.1*[1,1]) / 1.1
        expected = [1.0, (0.25 + 0.06 + 0.2 + 0.1) / 1.1]
        assert np.allclose(scaling, expected)

    def test_report_contents(self):
        _, _, report = _split_two_level(_two_level_net())
        assert len(report) == 1
        row = report.iloc[0]
        assert int(row["press_control_id"]) == 0
        assert int(row["from_junction"]) == 2
        assert int(row["to_junction"]) == 3
        assert int(row["controlled_junction"]) == 3
        assert np.isclose(row["controlled_p_bar"], 0.5)
        assert row["assigned_sinks"] == [0, 1, 2, 3]
        assert int(row["n_assigned_sinks"]) == 4
        assert np.isclose(row["mirrored_mdot_kg_per_s"], 1.1)

    def test_original_net_untouched(self):
        net = _two_level_net()
        _split_two_level(net)
        assert len(net.press_control) == 2
        assert len(net.sink) == 4
        assert "virtual_slack" not in net.ext_grid.columns
        assert "replacement_pipe_press_control_1" not in set(net.pipe["name"])


class TestSplitEdgeCases:

    def test_no_press_controls_raises(self):
        net = ppi.create_empty_network("hgas")
        ppi.create_junctions(net, 2, pn_bar=1.0, tfluid_k=293.15)
        with pytest.raises(ValueError, match="no press_control"):
            _split_two_level(net)

    def test_closed_regulator_only_raises(self):
        """A single out-of-service controller leaves no active element."""
        net = ppi.create_empty_network("hgas")
        ppi.create_junctions(net, 4, pn_bar=1.0, tfluid_k=293.15)
        ppi.create_ext_grid(net, junction=0, p_bar=3.0)
        ppi.create_pipes_from_parameters(
            net, from_junctions=[0, 2], to_junctions=[1, 3],
            length_km=[0.1, 0.1], diameter_m=[0.1, 0.1])
        ppi.create_pressure_control(net, from_junction=1, to_junction=2,
                                    controlled_junction=2,
                                    controlled_p_bar=0.5, in_service=False)
        ppi.create_sink(net, junction=3, mdot_kg_per_s=0.2)
        with pytest.raises(ValueError, match="no active press_control"):
            _split_two_level(net)

    def test_closed_regulator_strands_loaded_zone(self):
        """A loaded zone without any active regulator cannot be supplied."""
        net = ppi.create_empty_network("hgas")
        ppi.create_junctions(net, 5, pn_bar=1.0, tfluid_k=293.15)
        ppi.create_ext_grid(net, junction=0, p_bar=3.0)
        ppi.create_pipes_from_parameters(
            net, from_junctions=[0, 2], to_junctions=[1, 3],
            length_km=[0.1, 0.1], diameter_m=[0.1, 0.1])
        ppi.create_pressure_control(net, from_junction=1, to_junction=2,
                                    controlled_junction=2,
                                    controlled_p_bar=0.5)
        ppi.create_pressure_control(net, from_junction=3, to_junction=4,
                                    controlled_junction=4,
                                    controlled_p_bar=0.4, in_service=False)
        ppi.create_sink(net, junction=4, mdot_kg_per_s=0.2)
        with pytest.raises(ValueError,
                           match="cannot be supplied"):
            _split_two_level(net)

    def test_regulator_with_bypass_raises(self):
        net = ppi.create_empty_network("hgas")
        ppi.create_junctions(net, 4, pn_bar=1.0, tfluid_k=293.15)
        ppi.create_ext_grid(net, junction=0, p_bar=3.0)
        ppi.create_pipes_from_parameters(
            net, from_junctions=[0, 1, 1, 2], to_junctions=[1, 2, 3, 3],
            length_km=[0.1, 0.1, 0.1, 0.1],
            diameter_m=[0.1, 0.1, 0.1, 0.1])
        # bypass 2-3 keeps both controller junctions in one zone
        ppi.create_pressure_control(net, from_junction=1, to_junction=3,
                                    controlled_junction=3,
                                    controlled_p_bar=0.5)
        with pytest.raises(ValueError, match="separate two pressure zones"):
            _split_two_level(net)
