"""Tests for hypercap.postprocessing.plotting.folium_plot.
# ├── TestNodeLatlon          → CRS-Transformation, pos-Override, leerer Graph
# ├── TestBuildColormap       → Wertebereich, konstante Werte, fehlende Attribute
# ├── TestNetFilter           → Intra-Net vs. IC-Erkennung
# ├── TestFormatEdgeAttributes→ Rundung, geometry-Ausschluss
# ├── TestApplyPerpOffset     → Offset-Richtung und -Größe
# ├── TestIterEdges           → Filterung, fehlende Koordinaten
# └── TestPlotGraphFolium     → Integrationstests (Map-Erzeugung, HTML-Output)
"""
import folium
import pytest

pytestmark = pytest.mark.plotting

from hypercap.postprocessing.plotting.folium_plot import (
    _apply_perp_offset,
    _build_colormap,
    _format_edge_attributes,
    _iter_edges,
    _make_net_filter,
    _node_latlon_from_graph,
    plot_graph_folium,
)


# ══════════════════════════════════════════════════════════════
# Unit tests: _node_latlon_from_graph
# ══════════════════════════════════════════════════════════════

class TestNodeLatlon:

    def test_wgs84_no_transform(self, simple_graph_wgs84):
        """Nodes in WGS84 should pass through unchanged."""
        result = _node_latlon_from_graph(simple_graph_wgs84, origin_crs=None)

        assert "A" in result
        assert result["A"] == pytest.approx((51.31, 9.47), abs=1e-6)
        assert result["B"] == pytest.approx((51.32, 9.48), abs=1e-6)

    def test_epsg4647_transforms_to_wgs84(self, simple_multigraph):
        """EPSG:4647 coordinates should be transformed to WGS84 range."""
        result = _node_latlon_from_graph(simple_multigraph, origin_crs=4647)

        for node, (lat, lon) in result.items():
            # Kassel area: lat ~51, lon ~9
            assert 50.0 < lat < 53.0, f"lat {lat} out of range for node {node}"
            assert 8.0 < lon < 11.0, f"lon {lon} out of range for node {node}"

    def test_pos_override(self, simple_graph_wgs84):
        """Explicit pos dict should override node attributes."""
        pos = {"A": (52.0, 10.0), "B": (52.1, 10.1), "C": (52.2, 10.2)}
        result = _node_latlon_from_graph(simple_graph_wgs84, pos=pos, origin_crs=None)

        assert result["A"] == (52.0, 10.0)

    def test_empty_graph_raises(self):
        """Empty graph should raise ValueError."""
        import networkx as nx
        G = nx.MultiGraph()
        with pytest.raises(ValueError, match="No node coordinates"):
            _node_latlon_from_graph(G)


# ══════════════════════════════════════════════════════════════
# Unit tests: _build_colormap
# ══════════════════════════════════════════════════════════════

class TestBuildColormap:

    def test_colormap_range(self, simple_multigraph):
        """Colormap vmin/vmax should match data range."""
        cmap = _build_colormap(
            simple_multigraph, "capacity_expansion_mw",
            ("green", "yellow", "red"), "test"
        )
        # Values are 2.5, 7.0, 1.5
        assert cmap.vmin == pytest.approx(1.5)
        assert cmap.vmax == pytest.approx(7.0)

    def test_constant_values_no_zero_span(self, simple_graph_wgs84):
        """If all values are equal, colormap should avoid zero span."""
        # Set all to same value
        for u, v, k, d in simple_graph_wgs84.edges(keys=True, data=True):
            d["test_val"] = 5.0

        cmap = _build_colormap(
            simple_graph_wgs84, "test_val",
            ("green", "red"), "test"
        )
        assert cmap.vmin < cmap.vmax

    def test_missing_attr_defaults_to_zero(self, simple_graph_wgs84):
        """Missing attribute should default to 0.0, not crash."""
        cmap = _build_colormap(
            simple_graph_wgs84, "nonexistent_attr",
            ("green", "red"), "test"
        )
        assert cmap.vmin == pytest.approx(-0.5)
        assert cmap.vmax == pytest.approx(0.5)


# ══════════════════════════════════════════════════════════════
# Unit tests: _make_net_filter
# ══════════════════════════════════════════════════════════════

class TestNetFilter:

    def test_intra_net_filter(self):
        """Filter for net 0 should accept only edges within net 0."""
        extractor = lambda n: n[0] if isinstance(n, tuple) else 0
        f = _make_net_filter(0, extractor)

        assert f((0, "A"), (0, "B"), {}) is True
        assert f((1, "C"), (1, "D"), {}) is False
        assert f((0, "A"), (1, "C"), {}) is False

    def test_ic_filter(self):
        """IC filter should accept only cross-net edges."""
        extractor = lambda n: n[0] if isinstance(n, tuple) else 0
        f = _make_net_filter("ic", extractor)

        assert f((0, "A"), (1, "C"), {}) is True
        assert f((0, "A"), (0, "B"), {}) is False


# ══════════════════════════════════════════════════════════════
# Unit tests: _format_edge_attributes
# ══════════════════════════════════════════════════════════════

class TestFormatEdgeAttributes:

    def test_basic_formatting(self):
        html = _format_edge_attributes({"diameter": 0.12345678, "type": "pipe"})
        # sig=3 default: short value is 3-significant-digit rounded,
        # exact value is embedded underneath
        assert "0.123" in html
        assert "0.12345678" in html
        assert "pipe" in html
        assert "<table" in html

    def test_geometry_excluded(self):
        html = _format_edge_attributes({"geometry": "LINESTRING(...)", "val": 1})
        assert "geometry" not in html
        assert "val" in html

    def test_integer_preserved(self):
        html = _format_edge_attributes({"count": 42})
        assert "42" in html


# ══════════════════════════════════════════════════════════════
# Unit tests: _apply_perp_offset
# ══════════════════════════════════════════════════════════════

class TestApplyPerpOffset:

    def test_zero_offset_unchanged(self):
        result = _apply_perp_offset(51.0, 9.0, 51.1, 9.1, offset_m=0, ref_lat=51.05)
        assert result == (51.0, 9.0, 51.1, 9.1)

    def test_nonzero_offset_shifts_coordinates(self):
        lat1, lon1, lat2, lon2 = _apply_perp_offset(
            51.0, 9.0, 51.0, 9.001, offset_m=10, ref_lat=51.0
        )
        # East-west segment → offset should shift in lat (north/south)
        assert lat1 != 51.0
        assert lat2 != 51.0
        # lon should also shift slightly (perpendicular to segment)
        assert abs(lon1 - 9.0) < 1e-6  # mostly lat change for E-W segment

    def test_same_point_unchanged(self):
        result = _apply_perp_offset(51.0, 9.0, 51.0, 9.0, offset_m=10, ref_lat=51.0)
        assert result == (51.0, 9.0, 51.0, 9.0)

    def test_offset_magnitude(self):
        """~10m offset should produce ~0.00009° lat change."""
        lat1, lon1, lat2, lon2 = _apply_perp_offset(
            51.0, 9.0, 51.0, 9.01, offset_m=10, ref_lat=51.0
        )
        dlat = abs(lat1 - 51.0)
        expected = 10.0 / 111_320.0  # ~0.0000898°
        assert dlat == pytest.approx(expected, rel=0.01)


# ══════════════════════════════════════════════════════════════
# Unit tests: _iter_edges
# ══════════════════════════════════════════════════════════════

class TestIterEdges:

    def test_all_edges_without_filter(self, simple_multigraph):
        node_latlon = _node_latlon_from_graph(simple_multigraph, origin_crs=4647)
        edges = list(_iter_edges(simple_multigraph, node_latlon, net_filter=None))
        assert len(edges) == 3  # 2 intra-net + 1 IC

    def test_filtered_edges(self, simple_multigraph):
        node_latlon = _node_latlon_from_graph(simple_multigraph, origin_crs=4647)
        extractor = lambda n: n[0] if isinstance(n, tuple) else 0
        net_filter = _make_net_filter(0, extractor)

        edges = list(_iter_edges(simple_multigraph, node_latlon, net_filter=net_filter))
        assert len(edges) == 1  # only net-0 edge

    def test_missing_node_coords_skipped(self, simple_multigraph):
        """Edges with nodes not in node_latlon should be skipped."""
        # Only include one node
        node_latlon = {(0, "A"): (51.3, 9.5)}
        edges = list(_iter_edges(simple_multigraph, node_latlon, net_filter=None))
        assert len(edges) == 0


# ══════════════════════════════════════════════════════════════
# Integration tests: plot_graph_folium
# ══════════════════════════════════════════════════════════════

class TestPlotGraphFolium:

    def test_returns_folium_map(self, simple_multigraph):
        """Should return a valid folium.Map object."""
        m = plot_graph_folium(
            simple_multigraph,
            value_attrs=["capacity_expansion_mw"],
            origin_crs=4647,
            group_by_net=False,
        )
        assert isinstance(m, folium.Map)

    def test_multi_attr_layers(self, simple_multigraph):
        """Multiple attributes should create multiple layers."""
        m = plot_graph_folium(
            simple_multigraph,
            value_attrs=["discrete_diameter_m", "capacity_expansion_mw"],
            origin_crs=4647,
            group_by_net=False,
        )
        assert isinstance(m, folium.Map)
        # Check HTML contains both layer names
        html = m._repr_html_()
        assert "discrete_diameter_m" in html
        assert "capacity_expansion_mw" in html

    def test_group_by_net(self, simple_multigraph):
        """Grouped layers should include net sub-groups."""
        m = plot_graph_folium(
            simple_multigraph,
            value_attrs=["capacity_expansion_mw"],
            origin_crs=4647,
            group_by_net=True,
            net_extractor=lambda n: n[0] if isinstance(n, tuple) else 0,
        )
        assert isinstance(m, folium.Map)

    def test_ic_layer(self, simple_multigraph):
        """IC value attrs should render CircleMarkers."""
        m = plot_graph_folium(
            simple_multigraph,
            value_attrs=["ic_p_mw"],
            origin_crs=4647,
            group_by_net=True,
            ic_value_attrs=["ic_p_mw"],
            net_extractor=lambda n: n[0] if isinstance(n, tuple) else 0,
        )
        assert isinstance(m, folium.Map)

    def test_wgs84_no_crs(self, simple_graph_wgs84):
        """WGS84 graph should work without origin_crs."""
        m = plot_graph_folium(
            simple_graph_wgs84,
            value_attrs=["capacity_expansion_mw"],
            origin_crs=None,
            group_by_net=False,
        )
        assert isinstance(m, folium.Map)

    def test_save_html(self, simple_multigraph, tmp_path):
        """Map should be saveable to HTML."""
        m = plot_graph_folium(
            simple_multigraph,
            value_attrs=["capacity_expansion_mw"],
            origin_crs=4647,
            group_by_net=False,
        )
        out_file = tmp_path / "test_map.html"
        m.save(str(out_file))
        assert out_file.exists()
        assert out_file.stat().st_size > 1000  # non-trivial HTML

    def test_custom_colors_and_names(self, simple_multigraph):
        """Custom colormap and layer names should be accepted."""
        m = plot_graph_folium(
            simple_multigraph,
            value_attrs=["discrete_diameter_m", "ic_p_mw"],
            origin_crs=4647,
            group_by_net=False,
            cmap_colors_list=[("blue", "white", "red"), ("black", "gray", "white")],
            layer_names=["Diameter", "IC Power"],
        )
        html = m._repr_html_()
        assert "Diameter" in html
        assert "IC Power" in html

    def test_single_edge_graph(self):
        """Minimal graph with one edge should not crash."""
        import networkx as nx
        G = nx.MultiGraph()
        G.add_node("X", lat=51.0, lon=9.0)
        G.add_node("Y", lat=51.1, lon=9.1)
        G.add_edge("X", "Y", key=0, val=42.0)

        m = plot_graph_folium(
            G, value_attrs=["val"], origin_crs=None, group_by_net=False,
        )
        assert isinstance(m, folium.Map)