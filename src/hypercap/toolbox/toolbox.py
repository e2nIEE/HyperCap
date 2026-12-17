"""General-purpose helpers (geodata conversion, file IO, list
utilities).
"""
import json

def convert_geodata_to_geojson_pps(net, delete=True, lonlat=False, geo_mode="string"):
    """Convert pandapipes geodata tables to GeoJSON-like ``geo`` columns.

    Writes point geometries for junctions and line-string geometries for
    pipes into ``net.junction.geo`` and ``net.pipe.geo``. Optionally drops
    the original ``*_geodata`` tables afterwards.

    Parameters
    ----------
    net : pandapipes.pandapipesNet
        Network whose geodata is converted in place.
    delete : bool, optional
        If ``True`` (default), delete ``net.junction_geodata`` and
        ``net.pipe_geodata`` after conversion.
    lonlat : bool, optional
        If ``True``, interpret coordinates as (longitude, latitude);
        otherwise (x, y) ordering is used (default ``False``).
    geo_mode : str, optional
        ``"string"`` stores JSON-serialised geometries (default),
        otherwise stores Python dicts.
    """
    net.junction["geo"] = "[]"
    a, b = "xy" if lonlat else "yx"

    for bidx in net.junction.index:
        if bidx not in net.junction_geodata.index:
            continue
        t = {"type": "Point",
             "coordinates":[net.junction_geodata[a].at[bidx],
                            net.junction_geodata[b].at[bidx]]}
        net.junction.geo.at[bidx] = json.dumps(t) if geo_mode == "string" else t
    net.pipe["geo"] = "[]"
    for lidx in net.pipe.index:
        if lidx not in net.pipe_geodata.index:
            continue
        gs = {"type": "LineString",
              "coordinates":[([y, x] if not lonlat else [x, y])
                              for x, y in net.pipe_geodata.coords.at[lidx]]}
        net.pipe.geo.at[lidx] = json.dumps(gs) if geo_mode == "string" else gs

    if delete:
        del net.pipe_geodata
        del net.junction_geodata