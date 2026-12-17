"""Read solved Pyomo variables back into NetworkX and pandas
structures.
"""
import networkx as nx
import bisect
from pyomo.environ import value

def extract_edge_data(pyomo_var):
    """Read a Pyomo edge Var into a dict keyed for NetworkX.

    The variable is indexed by
    ``(from_net, from_node, to_net, to_node, edge_idx)`` (regular edges)
    or ``(lc, from_net, from_node, to_net, to_node, edge_idx)`` for
    interconnections. The returned dict is keyed by
    ``((u_net, u_node), (v_net, v_node), edge_idx)``.

    Parameters
    ----------
    pyomo_var : pyomo.environ.Var
        Pyomo variable indexed by edge tuples as described above.

    Returns
    -------
    dict
        Mapping ``((u_net, u_node), (v_net, v_node), edge_idx) -> value``.

    Raises
    ------
    ValueError
        If a key has neither length 5 nor 6.
    """
    data = {}
    for key in pyomo_var:
        # interconnections: 6 Indizes
        if len(key) == 6:
            lc, f_net, f_node, t_net, t_node, eidx = key
        # regular edges: 5 Indizes
        elif len(key) == 5:
            f_net, f_node, t_net, t_node, eidx = key
            lc = None
        else:
            raise ValueError(f"Unexpected key length {len(key)} for {key}")

        comp = pyomo_var[key]
        val = value(comp)

        u = (f_net, f_node)
        v = (t_net, t_node)
        edge_key = (u, v, eidx)

        if lc is not None:
            # Zeitreihe als Dict sammeln
            data[edge_key] = val
            #data.setdefault(edge_key, {})[lc] = val
        else:
            # Zeitloser Wert
            data[edge_key] = val

    return data



def assign_data_to_graph(job, var_name):
    """Update ``job.graph`` edge attributes from a Pyomo variable in ``job.model``.

    Parameters
    ----------
    job : hypercap.job.Job
        The job containing the graph and Pyomo model.
    var_name : str
        Name of the Pyomo variable (also used as the edge attribute name).

    Returns
    -------
    networkx.Graph
        ``job.graph`` updated with the new edge attribute.

    Raises
    ------
    ValueError
        If ``job.graph`` or ``job.model`` is ``None``.
    """
    if job.graph is None or job.model is None:
        raise ValueError("Job must have both graph and model before assigning data.")

    pyomo_var = getattr(job.model, var_name)
    data_map = extract_edge_data(pyomo_var)  # must already handle Pyomo Var → {(u,v,key): value}

    is_multi = isinstance(job.graph, (nx.MultiGraph, nx.MultiDiGraph))

    for (u, v, eidx), val in data_map.items():
        if is_multi:
            if job.graph.has_edge(u, v, key=eidx):
                job.graph[u][v][eidx][var_name] = val
        else:
            if job.graph.has_edge(u, v):
                job.graph[u][v][var_name] = val

    job.log(f"Assigned data for variable '{var_name}' to graph edges.")
    return job.graph



def diameter_discretization(
        G,
        diameter_map=None,
        expansion_attr="edge_diameter_expansion_m",
        threshold=6e-3,
        discrete_d_attr="discrete_diameter_m",
        discrete_dn_attr="discrete_DN"
):
    """Snap each edge's continuous expansion to the smallest standard diameter.

    Reads ``expansion_attr`` from every edge and rounds it up to the nearest
    standard diameter from ``diameter_map``. If ``abs(expansion) < threshold``
    the diameter is set to 0 (no expansion). Two new edge attributes are
    written back: ``discrete_d_attr`` (diameter in metres) and
    ``discrete_dn_attr`` (the corresponding DN, or ``None`` if 0).

    Negative expansion values (diameter reductions) are interpreted
    relative to the existing pipe: the target diameter is
    ``pipe_diameter_m + expansion`` and the smallest standard diameter
    greater than or equal to that target is selected.

    Parameters
    ----------
    G : networkx.Graph
        Graph whose edges carry the continuous expansion attribute.
    diameter_map : dict, optional
        Mapping with keys ``"DN"`` (list of nominal diameters) and
        ``"diameter"`` (list of actual diameters in metres). Defaults to a
        built-in DN table.
    expansion_attr : str, optional
        Name of the continuous expansion edge attribute
        (default ``"edge_diameter_expansion_m"``).
    threshold : float, optional
        Magnitude below which the expansion is treated as zero
        (default ``6e-3``).
    discrete_d_attr : str, optional
        Name of the output diameter attribute
        (default ``"discrete_diameter_m"``).
    discrete_dn_attr : str, optional
        Name of the output DN attribute (default ``"discrete_DN"``).

    Returns
    -------
    networkx.Graph
        The input graph ``G`` with the two discrete attributes added.
    """
    if diameter_map is None:
        # diameter_map = {
        #     "DN": [20, 25, 32, 40, 50, 65, 80, 100, 125, 150, 200, 250],
        #     "diameter": [0.0217, 0.0273, 0.0360, 0.0419, 0.0539, 0.0697, 0.0825, 0.1071, 0.1317, 0.1593, 0.2065, 0.2640]
        # }
        diameter_map = {
            "DN": [
                20, 25, 32, 40, 50, 65, 80, 100,
                125, 150, 200, 250, 300, 350,
                400, 450, 500
            ],
            "diameter": [
                0.0217, 0.0273, 0.0360, 0.0419,
                0.0539, 0.0697, 0.0825, 0.1071,
                0.1317, 0.1593, 0.2065, 0.2640,
                0.3097, 0.3397, 0.3938, 0.4444,
                0.4954
            ]
        }

    # sort them by diameter so we can bisect
    paired = sorted(zip(diameter_map["diameter"], diameter_map["DN"]))
    std_diams, std_dns = zip(*paired)  # two parallel sorted tuples

    def snap_value(val):
        """Snap ``val`` to ``(diameter_m, DN)``, or ``(0.0, None)`` if ~zero."""
        # if it's essentially zero, return (0, None)
        if abs(val) < threshold:
            return 0.0, None
        idx = bisect.bisect_left(std_diams, val)
        if idx >= len(std_diams):
            idx = len(std_diams) - 1
        return std_diams[idx], std_dns[idx]

    if G.is_multigraph():
        edge_iter = G.edges(keys=True, data=True)
    else:
        # unify API: for simple Graph we yield key=None
        edge_iter = ((u, v, None, data) for u, v, data in G.edges(data=True))

    for u, v, k, data in edge_iter:
        cont = data.get(expansion_attr, 0.0)
        if cont < 0:
            # Diameter reduction: discretize the reduced final diameter
            # (existing diameter plus the negative expansion). Reductions
            # smaller than the threshold are treated as no change, and a
            # reduction below the existing diameter is capped at zero.
            if abs(cont) < threshold:
                cont = 0.0
            else:
                cont = cont + float(data.get("pipe_diameter_m", 0.0))
                if cont < 0:
                    cont = 0.0
        d_m, dn = snap_value(cont)
        data[discrete_d_attr] = d_m
        data[discrete_dn_attr] = dn

    return G

