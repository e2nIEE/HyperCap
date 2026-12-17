import os
import warnings
import json

warnings.simplefilter(action="ignore", category=FutureWarning)

import pandas as pd
import pandapower as ppo
import pandapipes as ppi
import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx
from shapely.geometry import Point, LineString, Polygon

from hypercap.run import run_full_job
from hypercap.toolbox.toolbox import convert_geodata_to_geojson_pps
from hypercap.preprocessing.heating_network import create_dhnx_network
from hypercap.preprocessing.converter.dhnx2pandapipes import (
    create_pandapipes_network_from_dhnx,
)
from hypercap.preprocessing.prepare_grids import create_house_indices
from hypercap.postprocessing.plotting.folium_plot import plot_expansion_multi

notebook_dir = os.getcwd()
repo_root = os.path.abspath(os.path.join(notebook_dir, ".."))
file_path_power = os.path.join(
    repo_root, "test", "integration", "network_files", "example_lv_power_grid.json"
)
# Normalize the path
file_path_power = os.path.normpath(file_path_power)

net_power = ppo.from_json(file_path_power)

# Optional: add coordinate offsets here (keep at 0 otherwise)
offset_x = 0
offset_y = 0
# ---------------------------------------------------------
# 1) Extract bus coordinates
# ---------------------------------------------------------
geo_p = net_power.bus["geo"].apply(json.loads)
bus_points = []
for idx, g in geo_p.items():
    lon = g["coordinates"][0] + offset_x
    lat = g["coordinates"][1] + offset_y
    bus_points.append(Point(lon, lat))
gdf_bus = gpd.GeoDataFrame(
    {"bus": net_power.bus.index},
    geometry=bus_points,
    crs="EPSG:4647"
)
# ---------------------------------------------------------
# 2) Create line geometries
# ---------------------------------------------------------
line_geoms = []
for _, row in net_power.line.iterrows():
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
    {"line": net_power.line.index},
    geometry=line_geoms,
    crs="EPSG:4647"
)
# ---------------------------------------------------------
# 3) Plot
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 8))
gdf_line.plot(ax=ax, color="orange", linewidth=1.2)
gdf_bus.plot(ax=ax, color="red", markersize=12)
# Add basemap (only works correctly for EPSG:3857)
ctx.add_basemap(
    ax,
    source=ctx.providers.OpenStreetMap.Mapnik,
    crs=gdf_bus.crs
)
ax.set_axis_off()
plt.title("Power grid with OSM background")
plt.show()

bbox_example = [(9.548492, 51.137362),
                (9.550123, 51.136736),
                (9.551711, 51.139206),
                (9.55008, 51.140411),
                (9.547055, 51.139139)]

polygon_example = Polygon(bbox_example)

gdf = gpd.GeoDataFrame({"name": ["Test"]}, geometry=[polygon_example], crs="EPSG:4326")

# ---------------------------------------------------------
# 2) Transform to web mercator (for OSM tiles)
# ---------------------------------------------------------
gdf_3857 = gdf.to_crs(epsg=3857)

# ---------------------------------------------------------
# 3) Plot
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 8))

gdf_3857.plot(
    ax=ax,
    facecolor="lightblue",   # fill color
    edgecolor="blue",         # edge color
    linewidth=2,
    alpha=0.2                 # transparency (0 = invisible, 1 = opaque)
)

# Add OSM background
ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik)

# Hide the axes
ax.set_axis_off()

plt.tight_layout()
plt.show()

dhnx_network, gdf_lines_streets, gdf_houses, gdf_gen = create_dhnx_network(polygon_example)

net_heating = create_pandapipes_network_from_dhnx(dhnx_network, ext_grid=True)
convert_geodata_to_geojson_pps(net_heating, lonlat=True, geo_mode=None)
create_house_indices(net_power, net_heating)

offset_x = 10
offset_y = 0

plt.figure(figsize=(10, 8))

# xh = [g["coordinates"][0] for g in net_heating.junction["geo"]]
# yh = [g["coordinates"][1] for g in net_heating.junction["geo"]]
# for _, row in net_heating.pipe.iterrows():
#     i = row["from_junction"]
#     j = row["to_junction"]
#     xh1, yh1 = net_heating.junction.geo[i]["coordinates"]
#     xh2, yh2 = net_heating.junction.geo[j]["coordinates"]
#     plt.plot([xh1, xh2], [yh1, yh2], color="gray", linewidth=1, alpha=0.6)
# plt.scatter(xh, yh, s=10, c="steelblue", label="heating net")

geo_p = net_power.bus["geo"].apply(json.loads)
xp = [g["coordinates"][0] + offset_x for g in geo_p]
yp = [g["coordinates"][1] + offset_y for g in geo_p]
for _, row in net_power.line.iterrows():
    i = row["from_bus"]
    j = row["to_bus"]
    x1, y1 = geo_p[i]["coordinates"]
    x2, y2 = geo_p[j]["coordinates"]
    plt.plot(
        [x1 + offset_x, x2 + offset_x],
        [y1 + offset_y, y2 + offset_y],
        color="orange",
        linewidth=1.2
    )
plt.scatter(xp, yp, s=12, c="red", label="power net")

plt.axis("equal")
plt.legend()
plt.title("Heating and power net")
plt.show()

df_ic = pd.DataFrame(
    [
        [0, 36, 1, 36, 0, 0, 2.5, 100, 100],
        # [0, 52, 1, 52, 0, 0, 2.5, 100, 100],
        # [0, 20, 1, 20, 0, 0, 2.5, 100, 100],
    ],
    columns=[
        "from_net", "from_bus", "to_net", "to_bus",
        "current_capacity_mw", "current_capacity_kg_per_s",
        "eta", "max_capacity_mw", "max_capacity_kg_per_s",
    ]
)

nets = [net_power, net_heating]

job, result = run_full_job(nets,
                           interconnections_df=df_ic,
                           min_diameter=0.005,
                           use_default_loadcases=False,
                           interconnection=True,
                           heatpumps=True)

plot_expansion_multi(job)