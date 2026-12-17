"""Import and preprocessing of heating networks based on DHNx.
"""
import numpy as np
from shapely.geometry import Polygon
import matplotlib.pyplot as plt


def create_dhnx_network(polygon, gdf_consumer=None, gdf_lines_streets=None,
                        gdf_producer=None, crs_m="EPSG:25832", show=True):
    """Build a DHNx ``ThermalNetwork`` from OSM data within a polygon.

    Streets, buildings (consumers) and a producer are fetched from OSM
    (unless supplied), processed with ``process_geometry`` and assembled
    into a ``ThermalNetwork``.

    Parameters
    ----------
    polygon : shapely.geometry.Polygon
        Area of interest (EPSG:4326) used to query OSM features.
    gdf_consumer : geopandas.GeoDataFrame, optional
        Pre-selected consumer buildings. When ``None`` they are
        downloaded from OSM and assigned a random heat demand
        (10-50 kW).
    gdf_lines_streets : geopandas.GeoDataFrame, optional
        Pre-selected street geometries. When ``None`` they are
        downloaded from OSM.
    gdf_producer : geopandas.GeoDataFrame, optional
        Pre-selected producer building. When ``None`` one consumer is
        picked at random to act as the producer.
    crs_m : str, optional
        Projected metric CRS used for the geometry processing
        (default ``"EPSG:25832"``, UTM Zone 32N).
    show : bool, optional
        Whether to display the intermediate plots (default
        ``True``).

    Returns
    -------
    tuple
        ``(network, gdf_lines_streets, gdf_consumer, gdf_producer)`` where
        ``network`` is the assembled ``dhnx.network.ThermalNetwork``.
    """
    # select the street types you want to consider as DHS routes
    streets = dict({
        'highway': ["motorway",
                    "trunk",
                    "primary",
                    "secondary",
                    "tertiary",
                    "residential",
                    "unclassified",
                    "service",
                    "living_street",
                    "pedestrian",
                    "track",
                    # "path",
                    # "footway",
                ]
    })


    # select the building types you want to import
    buildings = dict({
        'building': ["residential",
                    "apartments",
                    "house",
                    "detached",
                    "terrace",
                    "commercial",
                    "retail",
                    "industrial",
                    "public",
                    "school",
                    "university",
                    "hospital",
                    "dormitory",
                    "hotel",
                    "kindergarten",
                    "train_station",
                    "office",
                    "yes"
        ]
    })
    if gdf_consumer is None:
        import osmnx as ox
        gdf_consumer = ox.features_from_polygon(polygon, tags=buildings)
        # Make sure that only polygon geometries are used
        gdf_consumer = gdf_consumer[gdf_consumer['geometry'].apply(
            lambda x: isinstance(x, Polygon))]
        # The houses need a maximum thermal power. For this example, we set it
        # to a random value between 10 and 50 kW for all houses
        np.random.seed(42)
        gdf_consumer['P_heat_kw'] = \
            np.random.randint(10, 50, size=len(gdf_consumer))

    if gdf_lines_streets is None:
        import osmnx as ox
        gdf_lines_streets = ox.features_from_polygon(polygon, tags=streets)
        # Only geometry of type 'LineString' and 'MultiLineString' is allowed
        gdf_lines_streets = gdf_lines_streets[gdf_lines_streets['geometry'].geom_type.isin(['LineString', 'MultiLineString'])]



    # We need one (or more) buildings that we call "generators".
    # Choose one among the buildings at random and move it to a new GeoDataFrame
    if gdf_producer is None:
        np.random.seed(42)
        id_generator = np.random.randint(len(gdf_consumer))
        gdf_producer = gdf_consumer.iloc[[id_generator]].copy()
        gdf_consumer.drop(index=gdf_consumer.index[id_generator], inplace=True)

    gdf_lines_streets = gdf_lines_streets.to_crs(crs_m)
    gdf_consumer = gdf_consumer.to_crs(crs_m)
    gdf_producer = gdf_producer.to_crs(crs_m)

    fig, ax = plt.subplots()
    gdf_lines_streets.plot(ax=ax, color='blue')
    gdf_producer.plot(ax=ax, color='orange')
    gdf_consumer.plot(ax=ax, color='green')
    plt.title('Geometry before processing')
    if show:
        plt.show()

    # process the geometry
    from dhnx.gistools.connect_points import process_geometry
    tn_input = process_geometry(
        lines=gdf_lines_streets,
        producers=gdf_producer,
        consumers=gdf_consumer,
        # projected_crs=4326,
        # method="boundary",  # select the method of how to connect the buildings
    )

    _, ax = plt.subplots()
    tn_input['consumers'].plot(ax=ax, color='green')
    tn_input['producers'].plot(ax=ax, color='red')
    tn_input['pipes'].plot(ax=ax, color='blue')
    tn_input['forks'].plot(ax=ax, color='grey')
    plt.title('Geometry after processing')
    if show:
        plt.show()

    # # initialize a ThermalNetwork
    from dhnx.network import ThermalNetwork
    network = ThermalNetwork()

    for k, v in tn_input.items():
        network.components[k] = v

    return network, gdf_lines_streets, gdf_consumer, gdf_producer









