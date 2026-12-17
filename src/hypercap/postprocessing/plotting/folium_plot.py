"""
Folium-based interactive map plotting for hypercap graphs.

Usage:
    from hypercap.postprocessing.plotting.folium_plot import plot_expansion_multi
    plot_expansion_multi(job, crs=4647)
"""

import math
import os
import webbrowser

import folium
from branca.colormap import LinearColormap as LC
from folium import Popup, Tooltip
from folium import plugins
from pyproj import Transformer

from hypercap.postprocessing.extract_results import (
    assign_data_to_graph,
    diameter_discretization,
)


# ══════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════

def plot_expansion_multi(job, crs=4647, swap_xy=True, open_browser: bool = False):
    """Plot expansion results on an interactive Folium map.

    Parameters
    ----------
    job : hypercap.job.Job
        Completed job with graph and results.
    crs : int, optional
        EPSG code of the node coordinates in the graph (default ``4647``).
    swap_xy : bool, optional
        If ``True``, treat node ``'lat'`` as easting (x) and ``'lon'`` as
        northing (y) (default ``True``).
    open_browser : bool, optional
        If ``True``, open the saved map in the default web browser
        (default ``False``).

    Returns
    -------
    folium.Map
        The generated map (also saved to ``graph_folium.html``; pass
        ``open_browser=True`` to open it in a web browser).
    """
    G = job.graph
    origin_crs = crs if crs != 4326 else None

    edge_types = {data.get("type") for _, _, _, data in G.edges(keys=True, data=True)}
    has_pipes = bool(edge_types & {"liquid_pipe", "gas_pipe"})
    has_power = bool(edge_types & {"power_line"})
    has_ic = bool(edge_types & {"interconnection"})

    if has_pipes:
        G = diameter_discretization(G, expansion_attr="pipe_diameter_expanded_m")

    value_attrs = []
    layer_names = []
    ic_value_attrs = []

    if has_pipes:
        value_attrs.append("discrete_diameter_m")
        layer_names.append("Diameter (discrete) [m]")
    if has_power:
        value_attrs.append("line_s_expansion_mva")
        layer_names.append("Line expansion [MVA]")
    if has_ic:
        value_attrs.append("ic_p_mw")
        layer_names.append("Interconnection power [MW]")
        ic_value_attrs.append("ic_p_mw")
        value_attrs.append("ic_mdot_kg_per_s")
        layer_names.append("Interconnection mass flow [kg/s]")
        ic_value_attrs.append("ic_mdot_kg_per_s")

    value_attrs.append("capacity_expansion_mw")
    layer_names.append("Capacity expansion [MW]")
    if has_ic:
        ic_value_attrs.append("capacity_expansion_mw")

    net_extractor = lambda n: n[0] if isinstance(n, tuple) else 0
    nets_present = sorted({net_extractor(n) for n in G.nodes()}, key=str)
    multi_net = len(nets_present) > 1

    m = plot_graph_folium(
        G,
        value_attrs=value_attrs,
        origin_crs=origin_crs,
        layer_names=layer_names,
        ic_value_attrs=ic_value_attrs or None,
        line_weight=5,
        group_by_net=multi_net,
        net_extractor=net_extractor,
        show_parent=True,
        show_nets={n: True for n in nets_present},
        expandable_control=multi_net,
        grouped_control_collapsed=False,
        zero_color="#AAAAAA",
        swap_xy=swap_xy,
    )

    path = os.path.abspath("graph_folium.html")
    m.save(path)
    if open_browser:
        webbrowser.open(path)
    return m


def plot_graph_folium(
    G,
    value_attrs,
    pos=None,
    tiles="HOT",
    zoom_start=14,
    cmap_colors_list=None,
    origin_crs=None,
    layer_names=None,
    ic_value_attrs=None,
    group_by_net=False,
    net_extractor=lambda n: n[0] if isinstance(n, tuple) else 0,
    nets_order=None,
    dash_by_net=None,
    offset_m_by_net=None,
    line_weight=3,
    line_opacity=0.85,
    show_parent=True,
    show_nets=None,
    expandable_control=True,
    grouped_control_collapsed=False,
    zero_color="#000000",
    zero_threshold=0.0,
    ic_zero_threshold=None,
    swap_xy=False,
):
    """Render a NetworkX graph as an interactive Folium map.

    Builds one toggleable layer per attribute in ``value_attrs`` (and,
    optionally, an interconnection layer), coloured by a per-attribute
    linear colormap. When ``group_by_net`` is set each attribute layer is
    split into per-network subgroups using ``net_extractor``.

    Parameters
    ----------
    G : networkx.Graph
        Graph with node coordinate attributes and edge value attributes.
    value_attrs : list of str
        Edge attribute names to plot, one per layer.
    pos : dict, optional
        Explicit node -> coordinate mapping. If ``None``, coordinates are
        read from node attributes.
    tiles : str, optional
        Folium tile layer name or URL (default ``"HOT"``).
    zoom_start : int, optional
        Initial zoom level (default ``14``).
    cmap_colors_list : list of tuple, optional
        Per-attribute colormap colour triples. Defaults to a built-in list.
    origin_crs : int or str, optional
        EPSG code of the input coordinates. ``None`` means already WGS84.
    layer_names : list of str, optional
        Display names for the layers (defaults to ``value_attrs``).
    ic_value_attrs : list of str, optional
        Subset of ``value_attrs`` drawn as interconnection markers.
    group_by_net : bool, optional
        If ``True``, split each layer into per-network subgroups
        (default ``False``).
    net_extractor : callable, optional
        Function mapping a node to its network id
        (default first tuple element, else ``0``).
    nets_order : list, optional
        Explicit ordering of network ids.
    dash_by_net : dict, optional
        Per-net dash-array patterns for edges.
    offset_m_by_net : dict, optional
        Per-net perpendicular edge offsets in metres.
    line_weight : int, optional
        Edge line weight (default ``3``).
    line_opacity : float, optional
        Edge line opacity (default ``0.85``).
    show_parent : bool, optional
        Show the parent feature groups in multi-net mode (default ``True``).
    show_nets : dict, optional
        Per-net visibility flags for subgroups.
    expandable_control : bool, optional
        Use a grouped (expandable) layer control (default ``True``).
    grouped_control_collapsed : bool, optional
        Collapse grouped control by default (default ``False``).
    zero_color : str, optional
        Colour for edges at/below ``zero_threshold`` (default ``"#000000"``).
    zero_threshold : float, optional
        Value below which ``zero_color`` is used (default ``0.0``).
    ic_zero_threshold : float, optional
        Separate zero threshold for interconnection layers.
    swap_xy : bool, optional
        Swap ``lat``/``lon`` node attributes before transforming
        (default ``False``).

    Returns
    -------
    folium.Map
        The assembled map with layer controls.
    """
    node_latlon = _node_latlon_from_graph(G, pos=pos, origin_crs=origin_crs, swap_xy=swap_xy)

    lat_vals = [lat for lat, _ in node_latlon.values()]
    lon_vals = [lon for _, lon in node_latlon.values()]
    center = (sum(lat_vals) / len(lat_vals), sum(lon_vals) / len(lon_vals))
    if tiles == "HOT":
        m = folium.Map(
            location=center,
            zoom_start=zoom_start,
            tiles="https://{s}.tile.openstreetmap.fr/hot/{z}/{x}/{y}.png",
            attr="© OpenStreetMap contributors, Humanitarian OpenStreetMap Team",
        )
    else:
        m = folium.Map(
            location=center,
            zoom_start=zoom_start,
            tiles=tiles,
        )

    if group_by_net:
        nets = sorted({net_extractor(n) for n in G.nodes()}, key=str)
        if nets_order is not None:
            nets = [n for n in nets_order if n in set(nets)]
        if "ic" not in nets:
            nets = nets + ["ic"]
        if show_nets is None:
            show_nets = {n: True for n in nets}
    else:
        nets = [None]
        show_nets = {None: True}

    dash_by_net = _default_dash(nets, dash_by_net)
    offset_m_by_net = _default_offset(nets, offset_m_by_net)

    if cmap_colors_list is None:
        default_cmps = [
            ("green", "yellow", "red"),
            ("blue", "purple", "magenta"),
            ("orange", "gold", "darkred"),
            ("#2ca02c", "#ff7f0e", "#1f77b4"),
        ]
        cmap_colors_list = [default_cmps[i % len(default_cmps)]
                            for i in range(len(value_attrs))]

    if layer_names is None:
        layer_names = list(value_attrs)

    grouped_layers = {}

    for idx, (attr, cm_colors, lname) in enumerate(zip(value_attrs, cmap_colors_list, layer_names)):
        colormap = _build_colormap(G, attr, cm_colors, lname)

        if ic_value_attrs and attr in ic_value_attrs:
            attr_nets = nets
        else:
            attr_nets = [n for n in nets if n != "ic"]

        if group_by_net:
            parent_fg = folium.FeatureGroup(
                name=lname, show=show_parent, overlay=True, control=False
            )
            parent_fg.add_to(m)
            grouped_layers[lname] = []

            for net in attr_nets:
                subgroup_name = f"{lname} – net {net}"
                subgroup = plugins.FeatureGroupSubGroup(
                    parent_fg, name=subgroup_name,
                    show=show_nets.get(net, True),
                )
                subgroup.add_to(m)
                net_filter = _make_net_filter(net, net_extractor)
                grouped_layers[lname].append(subgroup)

                if net == "ic":
                    _plot_ic_layer(
                        G, node_latlon=node_latlon, value_attr=attr,
                        colormap=colormap, feature_group=subgroup,
                        net_filter=net_filter, zero_color=zero_color,
                        zero_threshold=(ic_zero_threshold if ic_zero_threshold is not None
                                        else zero_threshold),
                        radius=6, line_opacity=line_opacity,
                    )
                else:
                    _plot_attr_layer(
                        G, node_latlon=node_latlon, value_attr=attr,
                        layer_name=subgroup_name, feature_group=subgroup,
                        net_filter=net_filter,
                        dash_array=dash_by_net.get(net),
                        offset_m=offset_m_by_net.get(net, 0),
                        line_weight=line_weight, line_opacity=line_opacity,
                        colormap=colormap, zero_color=zero_color,
                        zero_threshold=zero_threshold,
                    )
        else:
            # First layer visible, rest hidden → user can switch
            fg = folium.FeatureGroup(
                name=lname,
                show=(idx == 0),  # only first layer visible by default
                overlay=True,
                control=True,     # ← appears in LayerControl!
            )
            fg.add_to(m)

            _plot_attr_layer(
                G, node_latlon=node_latlon, value_attr=attr,
                layer_name=lname, feature_group=fg,
                net_filter=None,
                dash_array=None,
                offset_m=0,
                line_weight=line_weight, line_opacity=line_opacity,
                colormap=colormap, zero_color=zero_color,
                zero_threshold=zero_threshold,
            )

        colormap.add_to(m)

    if group_by_net and expandable_control:
        plugins.GroupedLayerControl(
            groups=grouped_layers,
            collapsed=grouped_control_collapsed,
            autoZIndex=True,
            exclusive_groups=False,
        ).add_to(m)
    else:
        folium.LayerControl(collapsed=False).add_to(m)

    return m

def _node_latlon_from_graph(G, pos=None, origin_crs=None, swap_xy=False):
    """Build a node -> (lat, lon) mapping in EPSG:4326.

    Parameters
    ----------
    G : networkx.Graph
        Graph with node coordinate attributes.
    pos : dict or None
        Explicit node -> (coord1, coord2) mapping. If ``None`` coordinates
        are read from node attributes.
    origin_crs : int or str or None
        EPSG code of input coordinates. ``None`` means already WGS84.
    swap_xy : bool
        If ``True``, swap the ``'lat'`` and ``'lon'`` node attributes before
        transforming. Use when the graph stores easting in ``'lat'`` and
        northing in ``'lon'``.

    Returns
    -------
    dict
        Mapping node -> ``(lat, lon)``.

    Raises
    ------
    ValueError
        If no node coordinates are available.
    """
    transformer = None
    if origin_crs and str(origin_crs) != "4326":
        transformer = Transformer.from_crs(origin_crs, 4326, always_xy=True)

    node_latlon = {}

    if pos is not None:
        for n, p in pos.items():
            if swap_xy:
                x, y = p[0], p[1]   # p = (easting, northing) after swap
            else:
                x, y = p[1], p[0]   # p = (lat, lon) → x=lon, y=lat

            if transformer:
                lon, lat = transformer.transform(x, y)
                node_latlon[n] = (lat, lon)
            else:
                node_latlon[n] = (y, x)  # (lat, lon)
    else:
        for n, d in G.nodes(data=True):
            raw_lat = d.get("lat", 0.0)
            raw_lon = d.get("lon", 0.0)

            if swap_xy:
                # 'lat' attr = easting (x), 'lon' attr = northing (y)
                easting, northing = raw_lat, raw_lon
            else:
                # 'lat' attr = northing (y), 'lon' attr = easting (x)
                easting, northing = raw_lon, raw_lat

            if transformer:
                # always_xy: transform(x=easting, y=northing) → (lon, lat)
                lon, lat = transformer.transform(easting, northing)
                node_latlon[n] = (lat, lon)
            else:
                # No CRS → assume already WGS84: lat=northing, lon=easting
                node_latlon[n] = (northing, easting)

    if not node_latlon:
        raise ValueError("No node coordinates available to compute map center.")

    return node_latlon


def _build_colormap(G, attr, colors, caption):
    """Build a LinearColormap spanning all edge values for ``attr``.

    Parameters
    ----------
    G : networkx.Graph
        Graph whose edges carry attribute ``attr``.
    attr : str
        Edge attribute name used to compute the value range.
    colors : tuple
        Colormap colour stops.
    caption : str
        Colormap legend caption.

    Returns
    -------
    branca.colormap.LinearColormap
        Colormap scaled to the attribute's value range (with a small
        fallback range if all values are equal or absent).
    """
    if G.is_multigraph():
        vals = [data.get(attr, 0.0) for _, _, _, data in G.edges(keys=True, data=True)]
    else:
        vals = [data.get(attr, 0.0) for _, _, data in G.edges(data=True)]

    vals = [v for v in vals if v is not None]
    if not vals:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = min(vals), max(vals)
        if vmin == vmax:
            vmin, vmax = vmin - 0.5, vmax + 0.5

    return LC(colors=colors, vmin=vmin, vmax=vmax, caption=caption)


def _make_net_filter(net, net_extractor):
    """Return an edge filter function selecting edges of ``net``.

    For ``net == "ic"`` the filter selects interconnection edges (whose
    endpoints belong to different networks); otherwise it selects edges
    whose both endpoints belong to ``net``.

    Parameters
    ----------
    net : object
        Network identifier, or ``"ic"`` for interconnections.
    net_extractor : callable
        Function mapping a node to its network id.

    Returns
    -------
    callable
        ``(u, v, data) -> bool`` filter function.
    """
    if net == "ic":
        return lambda u, v, data: net_extractor(u) != net_extractor(v)
    return lambda u, v, data: (net_extractor(u) == net) and (net_extractor(v) == net)


def _default_dash(nets, dash_by_net):
    """Return per-net dash-array patterns, using ``dash_by_net`` if provided.

    Parameters
    ----------
    nets : list
        Ordered list of network ids (including possibly ``"ic"``).
    dash_by_net : dict or None
        User-supplied dash patterns; if ``None`` sensible defaults are used.

    Returns
    -------
    dict
        Mapping network id -> dash-array string (or ``None`` for solid).
    """
    if dash_by_net is not None:
        return dash_by_net
    result = {n: None for n in nets}
    if len(nets) >= 2:
        result[nets[1]] = "6,6"
    if len(nets) >= 3:
        result[nets[2]] = "2,8"
    if "ic" in result:
        result["ic"] = "4,4"
    return result


def _default_offset(nets, offset_m_by_net):
    """Return per-net perpendicular offsets, using ``offset_m_by_net`` if provided.

    Parameters
    ----------
    nets : list
        Ordered list of network ids (including possibly ``"ic"``).
    offset_m_by_net : dict or None
        User-supplied offsets; if ``None`` sensible defaults are used.

    Returns
    -------
    dict
        Mapping network id -> offset in metres.
    """
    if offset_m_by_net is not None:
        return offset_m_by_net
    result = {n: 0 for n in nets}
    if len(nets) >= 2:
        result[nets[1]] = 3
    if len(nets) >= 3:
        result[nets[2]] = -3
    if "ic" in result:
        result["ic"] = -3
    return result


def _format_edge_attributes(
    display_data, skip=("geometry",), sig=3, show_exact=True, main_attr=None
):
    """HTML table: rounded value, exact value underneath."""
    rows = []
    for k, val in display_data.items():
        if k in skip:
            continue

        short = _fmt_value(val, sig=sig)
        exact = _fmt_exact(val)

        sub = ""
        if show_exact and isinstance(val, float) and short != exact:
            sub = (f"<div style='color:#999;font-size:9px;line-height:1.1'>"
                   f"{exact}</div>")

        is_main = (k == main_attr)
        key_style = "padding:1px 6px 1px 0;white-space:nowrap;"
        val_style = "padding:1px 0;"
        if is_main:
            key_style += "color:#000;"
            val_style += "font-size:13px;font-weight:bold;"
        else:
            key_style += "color:#555;"

        rows.append(
            f"<tr>"
            f"<td style='{key_style}'><b>{k}</b></td>"
            f"<td style='{val_style}'>{short}{sub}</td>"
            f"</tr>"
        )

    return ("<table style='border-collapse:collapse;font-family:monospace;"
            "font-size:11px'>" + "".join(rows) + "</table>")


def _apply_perp_offset(lat1, lon1, lat2, lon2, offset_m, ref_lat):
    """Offset a segment perpendicularly by ``offset_m`` metres (planar approx).

    Parameters
    ----------
    lat1, lon1 : float
        Start point coordinates in degrees.
    lat2, lon2 : float
        End point coordinates in degrees.
    offset_m : float
        Perpendicular offset distance in metres.
    ref_lat : float
        Reference latitude used to convert metres to degrees of longitude.

    Returns
    -------
    tuple
        ``(lat1, lon1, lat2, lon2)`` of the offset segment, or the input
        coordinates if no offset is applied.
    """
    if not offset_m or (lat1 == lat2 and lon1 == lon2):
        return lat1, lon1, lat2, lon2

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(ref_lat))

    dx = (lon2 - lon1) * m_per_deg_lon
    dy = (lat2 - lat1) * m_per_deg_lat
    seg_len = math.hypot(dx, dy)
    if seg_len == 0:
        return lat1, lon1, lat2, lon2

    nx = -dy / seg_len
    ny = dx / seg_len

    dlon = (nx * offset_m) / m_per_deg_lon
    dlat = (ny * offset_m) / m_per_deg_lat

    return lat1 + dlat, lon1 + dlon, lat2 + dlat, lon2 + dlon


def _plot_attr_layer(
    G, node_latlon, value_attr, colormap,
    layer_name=None, feature_group=None, net_filter=None,
    dash_array=None, offset_m=0.0, line_weight=3,
    line_opacity=0.85, zero_color="#000000", zero_threshold=0.0,
    cmap_colors=None, value_sig=6,          # <-- new
):
    fg = feature_group or folium.FeatureGroup(name=layer_name or value_attr, show=True)

    edge_index = 0
    for u, v, key, data in _iter_edges(G, node_latlon, net_filter):
        coord_u = node_latlon[u]
        coord_v = node_latlon[v]

        raw = data.get(value_attr, 0.0)
        val = 0.0 if raw is None else float(raw)

        # NaN-safe + symmetric around zero
        if math.isnan(val) or abs(val) <= zero_threshold:
            color = zero_color
        else:
            color = colormap(val)

        if offset_m:
            ref_lat = (coord_u[0] + coord_v[0]) / 2.0
            seg = [_apply_perp_offset(
                coord_u[0], coord_u[1], coord_v[0], coord_v[1],
                offset_m=offset_m, ref_lat=ref_lat,
            )]
            seg = [(seg[0][0], seg[0][1]), (seg[0][2], seg[0][3])]
        else:
            seg = [coord_u, coord_v]

        # put the plotted attribute first so it's always visible
        display_data = {value_attr: val, "edge_index": edge_index, "u": u, "v": v}
        if key is not None:
            display_data["key"] = key
        display_data.update({k: d for k, d in data.items() if k != value_attr})

        html_table = _format_edge_attributes(display_data, sig=value_sig)

        folium.PolyLine(
            locations=seg, color=color, weight=line_weight,
            opacity=line_opacity, dash_array=dash_array,
            tooltip=Tooltip(html_table, sticky=True),
            popup=Popup(html_table, max_width=320),
        ).add_to(fg)

        edge_index += 1

    return fg


def _plot_ic_layer(
    G, node_latlon, value_attr, colormap, feature_group,
    net_filter=None, zero_color="#000000", zero_threshold=0.0,
    radius=12, line_opacity=0.85, value_sig=6,     # <-- new
):
    for u, v, key, data in _iter_edges(G, node_latlon, net_filter):
        lat_u, lon_u = node_latlon[u]
        lat_v, lon_v = node_latlon[v]
        lat_mid = (lat_u + lat_v) / 2
        lon_mid = (lon_u + lon_v) / 2

        raw = data.get(value_attr, 0.0)
        val = 0.0 if raw is None else float(raw)

        if math.isnan(val) or abs(val) <= zero_threshold:
            color = zero_color
        else:
            color = colormap(val)

        display_data = {value_attr: val, "u": u, "v": v}
        if key is not None:
            display_data["key"] = key
        display_data.update({k: d for k, d in data.items() if k != value_attr})

        html_table = _format_edge_attributes(display_data, sig=value_sig)

        folium.CircleMarker(
            location=(lat_mid, lon_mid), radius=radius,
            color=color, fill=True, fill_color=color,
            fill_opacity=line_opacity, opacity=line_opacity,
            tooltip=folium.Tooltip(html_table, sticky=True),
            popup=folium.Popup(html_table, max_width=320),
        ).add_to(feature_group)




def _fmt_value(v, sig=3):
    """Short, rounded display value."""
    if v is None:
        return "–"
    if isinstance(v, bool) or isinstance(v, int):
        return str(v)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)

    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "∞" if x > 0 else "-∞"
    if x == 0.0:
        return "0"
    return f"{x:.{sig}g}"


def _fmt_exact(v):
    """Full precision, no information loss."""
    if isinstance(v, float):
        return repr(v)          # 1e-07, 0.30000000000000004
    return str(v)

def _iter_edges(G, node_latlon, net_filter=None):
    """Yield ``(u, v, key, data)`` for edges passing the filter.

    Edges whose endpoints are missing from ``node_latlon`` or rejected by
    ``net_filter`` are skipped. For simple graphs ``key`` is ``None``.

    Parameters
    ----------
    G : networkx.Graph
        Graph to iterate.
    node_latlon : dict
        Mapping node -> ``(lat, lon)``.
    net_filter : callable, optional
        ``(u, v, data) -> bool`` edge filter.

    Yields
    ------
    tuple
        ``(u, v, key, data)`` for each passing edge.
    """
    if G.is_multigraph():
        for u, v, key, data in G.edges(keys=True, data=True):
            if u not in node_latlon or v not in node_latlon:
                continue
            if net_filter and not net_filter(u, v, data):
                continue
            yield u, v, key, data
    else:
        for u, v, data in G.edges(data=True):
            if u not in node_latlon or v not in node_latlon:
                continue
            if net_filter and not net_filter(u, v, data):
                continue
            yield u, v, None, data