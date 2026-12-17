"""Tests for hypercap.postprocessing.extract_results."""
from __future__ import annotations

import pytest
import networkx as nx
from unittest.mock import MagicMock, patch

from hypercap.postprocessing.extract_results import (
    extract_edge_data,
    assign_data_to_graph,
    diameter_discretization,
)


# ══════════════════════════════════════════════════════════════
# extract_edge_data
# ══════════════════════════════════════════════════════════════

class TestExtractEdgeData:

    def test_regular_edge_5_index(self):
        """5-element key (no loadcase)."""
        pyomo_var = MagicMock()
        pyomo_var.__iter__ = lambda self: iter([
            (0, "A", 0, "B", 0),
            (0, "B", 0, "C", 1),
        ])
        # Each key returns a component with value()
        comp0 = MagicMock()
        comp0_value = MagicMock(return_value=1.5)
        # The function uses pyomo.environ.value(comp), so we patch value
        with patch("hypercap.postprocessing.extract_results.value") as mock_value:
            mock_value.side_effect = [1.5, 2.5]
            data = extract_edge_data(pyomo_var)

        assert data == {
            ((0, "A"), (0, "B"), 0): 1.5,
            ((0, "B"), (0, "C"), 1): 2.5,
        }

    def test_interconnection_edge_6_index(self):
        """6-element key (with loadcase)."""
        pyomo_var = MagicMock()
        pyomo_var.__iter__ = lambda self: iter([
            ("lc1", 0, "A", 1, "B", 0),
        ])
        with patch("hypercap.postprocessing.extract_results.value") as mock_value:
            mock_value.return_value = 3.0
            data = extract_edge_data(pyomo_var)

        assert data == {((0, "A"), (1, "B"), 0): 3.0}

    def test_invalid_key_length_raises(self):
        pyomo_var = MagicMock()
        pyomo_var.__iter__ = lambda self: iter([
            (1, 2, 3),  # length 3
        ])
        with pytest.raises(ValueError, match="Unexpected key length"):
            extract_edge_data(pyomo_var)

    def test_empty_var(self):
        pyomo_var = MagicMock()
        pyomo_var.__iter__ = lambda self: iter([])
        with patch("hypercap.postprocessing.extract_results.value"):
            data = extract_edge_data(pyomo_var)
        assert data == {}


# ══════════════════════════════════════════════════════════════
# assign_data_to_graph
# ══════════════════════════════════════════════════════════════

class TestAssignDataToGraph:

    def test_multigraph_updates_edges(self):
        G = nx.MultiGraph()
        G.add_node((0, "A"))
        G.add_node((0, "B"))
        G.add_edge((0, "A"), (0, "B"), key=0, type="pipe")

        pyomo_var = MagicMock()
        pyomo_var.__iter__ = lambda self: iter([
            (0, "A", 0, "B", 0),
        ])

        job = MagicMock()
        job.graph = G
        job.model = MagicMock()
        job.model.test_var = pyomo_var

        with patch("hypercap.postprocessing.extract_results.value", return_value=5.0):
            result = assign_data_to_graph(job, "test_var")

        assert G[(0, "A")][(0, "B")][0]["test_var"] == 5.0
        assert result is G

    def test_simple_graph_updates_edges(self):
        G = nx.Graph()
        G.add_node((0, "A"))
        G.add_node((0, "B"))
        G.add_edge((0, "A"), (0, "B"))

        pyomo_var = MagicMock()
        pyomo_var.__iter__ = lambda self: iter([
            (0, "A", 0, "B", 0),
        ])

        job = MagicMock()
        job.graph = G
        job.model = MagicMock()
        job.model.test_var = pyomo_var

        with patch("hypercap.postprocessing.extract_results.value", return_value=7.0):
            assign_data_to_graph(job, "test_var")

        assert G[(0, "A")][(0, "B")]["test_var"] == 7.0

    def test_missing_graph_raises(self):
        job = MagicMock()
        job.graph = None
        job.model = MagicMock()
        with pytest.raises(ValueError, match="both graph and model"):
            assign_data_to_graph(job, "test_var")

    def test_missing_model_raises(self):
        job = MagicMock()
        job.graph = nx.Graph()
        job.model = None
        with pytest.raises(ValueError, match="both graph and model"):
            assign_data_to_graph(job, "test_var")

    def test_log_called(self):
        G = nx.MultiGraph()
        G.add_node((0, "A"))
        G.add_node((0, "B"))
        G.add_edge((0, "A"), (0, "B"), key=0)

        pyomo_var = MagicMock()
        pyomo_var.__iter__ = lambda self: iter([
            (0, "A", 0, "B", 0),
        ])

        job = MagicMock()
        job.graph = G
        job.model = MagicMock()
        job.model.test_var = pyomo_var

        with patch("hypercap.postprocessing.extract_results.value", return_value=1.0):
            assign_data_to_graph(job, "test_var")

        job.log.assert_called()


# ══════════════════════════════════════════════════════════════
# diameter_discretization
# ══════════════════════════════════════════════════════════════

class TestDiameterDiscretization:

    def test_multigraph_snaps_up(self):
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        # Add an edge with a non-standard diameter
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=0.07)

        diameter_discretization(G)

        d = G["A"]["B"][0]["discrete_diameter_m"]
        dn = G["A"]["B"][0]["discrete_DN"]
        # 0.07 should snap up to the next standard diameter (0.0825 → DN80)
        assert d >= 0.07
        assert d == pytest.approx(0.0825, rel=1e-3)
        assert dn == 80

    def test_below_threshold_sets_zero(self):
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=0.001)

        diameter_discretization(G)

        assert G["A"]["B"][0]["discrete_diameter_m"] == 0.0
        assert G["A"]["B"][0]["discrete_DN"] is None

    def test_simple_graph(self):
        G = nx.Graph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", edge_diameter_expansion_m=0.15)

        diameter_discretization(G)

        d = G["A"]["B"]["discrete_diameter_m"]
        assert d >= 0.15
        assert d == pytest.approx(0.1593, rel=1e-3)

    def test_missing_attr_defaults_zero(self):
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0)  # no expansion attr

        diameter_discretization(G)

        assert G["A"]["B"][0]["discrete_diameter_m"] == 0.0
        assert G["A"]["B"][0]["discrete_DN"] is None

    def test_custom_diameter_map(self):
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=0.03)

        custom_map = {
            "DN": [25, 40],
            "diameter": [0.025, 0.040],
        }
        diameter_discretization(G, diameter_map=custom_map)

        assert G["A"]["B"][0]["discrete_diameter_m"] == pytest.approx(0.040)
        assert G["A"]["B"][0]["discrete_DN"] == 40

    def test_above_largest_snaps_to_max(self):
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=10.0)

        diameter_discretization(G)

        d = G["A"]["B"][0]["discrete_diameter_m"]
        # Should snap to the largest available
        assert d == pytest.approx(0.4954, rel=1e-3)

    def test_custom_attribute_names(self):
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, my_expansion=0.05)

        diameter_discretization(
            G,
            expansion_attr="my_expansion",
            discrete_d_attr="my_d",
            discrete_dn_attr="my_dn",
        )

        assert "my_d" in G["A"]["B"][0]
        assert "my_dn" in G["A"]["B"][0]
        assert G["A"]["B"][0]["my_d"] > 0

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_negative_expansion_snaps_from_existing(self):
        """Reduction: target = existing diameter + negative expansion."""
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=-0.03,
                   pipe_diameter_m=0.10)

        diameter_discretization(G)

        # target 0.10 - 0.03 = 0.07 -> snaps up to 0.0825 (DN80)
        d = G["A"]["B"][0]["discrete_diameter_m"]
        dn = G["A"]["B"][0]["discrete_DN"]
        assert d == pytest.approx(0.0825, rel=1e-3)
        assert dn == 80

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_tiny_negative_reduction_treated_as_no_change(self):
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=-0.001,
                   pipe_diameter_m=0.10)

        diameter_discretization(G)

        assert G["A"]["B"][0]["discrete_diameter_m"] == 0.0
        assert G["A"]["B"][0]["discrete_DN"] is None

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_negative_expansion_below_existing_capped_at_zero(self):
        """Reducing below diameter zero means the pipe is removed."""
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=-0.05,
                   pipe_diameter_m=0.02)

        diameter_discretization(G)

        assert G["A"]["B"][0]["discrete_diameter_m"] == 0.0
        assert G["A"]["B"][0]["discrete_DN"] is None

    @pytest.mark.skip(reason="diameter reduction inactive in v0.1.0")
    def test_negative_expansion_missing_existing_diameter(self):
        """Without a recorded existing diameter, the default is zero."""
        G = nx.MultiGraph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", key=0, edge_diameter_expansion_m=-0.03)

        diameter_discretization(G)

        assert G["A"]["B"][0]["discrete_diameter_m"] == 0.0
        assert G["A"]["B"][0]["discrete_DN"] is None
