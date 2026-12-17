"""Georeferenced plotting helpers for the input grids.
"""
import json
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point, LineString
import contextily as ctx
import pandapower as ppo
import pandapipes as ppi

def plot_heating_area(polygon):
    """Plot a polygonal heating area on an OpenStreetMap background.

    Parameters
    ----------
    polygon : shapely.geometry.Polygon
        Polygon (in EPSG:4326) of the area to display.
    """
    gdf = gpd.GeoDataFrame({"name": ["Test"]}, geometry=[polygon], crs="EPSG:4326")

    gdf_3857 = gdf.to_crs(epsg=3857)

    fig, ax = plt.subplots(figsize=(8, 8))

    gdf_3857.plot(
        ax=ax,
        facecolor="lightblue",
        edgecolor="blue",
        linewidth=2,
        alpha=0.2
    )

    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.HOT, zoom=17)

    ax.set_axis_off()

    plt.tight_layout()
    plt.show()



def plot_grids(nets, interconnections=None, plot_index=False, crs="EPSG:4647" ):
    """Plot power and/or heating grids on an OpenStreetMap background.

    Parameters
    ----------
    nets : pandapowerNet | pandapipesNet | list of those
        Single network or a list of networks to plot.
    interconnections : pandas.DataFrame, optional
        DataFrame with a ``to_bus`` column used to highlight
        interconnection junctions (default ``None``).
    plot_index : bool, optional
        If True, annotate each bus/junction with its index
        (default ``False``).
    """

    # Optional: if you use offsets, otherwise set to 0
    offset_x = 0
    offset_y = 5
    plt.ioff()
    if not isinstance(nets, (list, tuple)):
        nets = [nets]
        
    gdf_bus = None
    gdf_line = None
    gdf_pipe = None
    gdf_junction = None
    gdf_ext = None
    gdf_interconnection = None

    for net in nets:
        if isinstance(net, ppo.pandapowerNet):

            geo_p = net.bus["geo"].apply(json.loads)
            bus_points = []
            for idx, g in geo_p.items():
                lon = g["coordinates"][0] + offset_x
                lat = g["coordinates"][1] + offset_y
                bus_points.append(Point(lon, lat))
            gdf_bus = gpd.GeoDataFrame(
                {"bus": net.bus.index},
                geometry=bus_points,
                crs=crs
            )
            ext_buses = net.ext_grid["bus"].values
            gdf_ext = gdf_bus[gdf_bus["bus"].isin(ext_buses)]

            line_geoms = []
            for _, row in net.line.iterrows():
                i = row["from_bus"]
                j = row["to_bus"]
                x1, y1 = geo_p[i]["coordinates"]
                x2, y2 = geo_p[j]["coordinates"]
                line_geoms.append(
                    LineString([
                        (x1 + offset_x, y1 + offset_y),
                        (x2 + offset_x, y2 + offset_y)
                    ])
                )
            gdf_line = gpd.GeoDataFrame(
                {"line": net.line.index},
                geometry=line_geoms,
                crs=crs
            )

        if isinstance(net, ppi.pandapipesNet):
            geo_h = net.junction["geo"]
            junction_points = []
            for idx, g in geo_h.items():
                x = g["coordinates"][0]
                y = g["coordinates"][1]
                junction_points.append(Point(x, y))

            gdf_junction = gpd.GeoDataFrame(
                {"junction": net.junction.index},
                geometry=junction_points,
                crs=crs
            )



            pipe_geoms = []
            for _, row in net.pipe.iterrows():
                i = row["from_junction"]
                j = row["to_junction"]

                x1, y1 = geo_h[i]["coordinates"]
                x2, y2 = geo_h[j]["coordinates"]

                pipe_geoms.append(LineString([(x1, y1), (x2, y2)]))

            gdf_pipe = gpd.GeoDataFrame(
                {"pipe": net.pipe.index},
                geometry=pipe_geoms,
                crs=crs
            )
    if interconnections is not None:
        to_buses = interconnections["to_bus"].unique()
        gdf_interconnection = gdf_junction[
            gdf_junction["junction"].isin(to_buses)
        ].copy()

    fig, ax = plt.subplots(figsize=(8, 8))

    if gdf_line is not None:
        gdf_line.plot(ax=ax, color="orange", linewidth=1.2, label="power grid")

    if gdf_bus is not None:
        gdf_bus.plot(ax=ax, color="orange", markersize=12)

        if plot_index:
            for _, row in gdf_bus.iterrows():
                x, y = row.geometry.x, row.geometry.y
                ax.text(
                    x, y,
                    str(row["bus"]),
                    fontsize=8,
                    color="black",
                    ha="left",
                    va="bottom"
                )

    if gdf_pipe is not None:
        gdf_pipe.plot(ax=ax, color="blue", linewidth=1.2, linestyle="--", label="pipe grid")

    if gdf_junction is not None:
        gdf_junction.plot(ax=ax, color="blue", markersize=12)

        if plot_index:
            for _, row in gdf_junction.iterrows():
                x, y = row.geometry.x, row.geometry.y
                ax.text(
                    x, y,
                    str(row["junction"]),
                    fontsize=8,
                    color="black",
                    ha="left",
                    va="bottom"
                )

    if gdf_ext is not None:
        gdf_ext.plot(ax=ax, color="red", markersize=50, label="ext grid")

    if gdf_interconnection is not None:
        gdf_interconnection.plot(ax=ax, color="cyan", markersize=50, label="interconnection")

    if gdf_bus is not None:
        gdf_crs = gdf_bus.copy()
    else:
        gdf_crs = gdf_junction.copy()

    ctx.add_basemap(
        ax,
        source=ctx.providers.OpenStreetMap.HOT,
        crs=gdf_crs.crs,
        zoom=10
    )
    ax.legend()
    ax.set_axis_off()
    plt.show(block=True)