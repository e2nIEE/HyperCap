"""Conversion of DHNx thermal networks into pandapipes networks.
"""
import pandapipes as pp
from CoolProp.CoolProp import PropsSI

def create_pandapipes_network_from_dhnx(network, pipes=None, ext_grid=False):
    """Convert a DHNx ``ThermalNetwork`` into a pandapipes network.

    Creates junctions for forks, consumers and producers, sinks for the
    consumers, optional ext_grids for the producers and pipes from the
    DHNx pipe table. Consumer mass flows are derived from the heat demand
    using the IF97 water heat capacity at the feed temperature.

    Parameters
    ----------
    network : dhnx.network.ThermalNetwork
        DHNx thermal network to convert.
    pipes : pandas.DataFrame, optional
        Pipe table to use. When ``None`` the network's pipe component is
        used and default ``diameter_m``, ``k_mm`` and ``alpha_w_per_m2k``
        values are set.
    ext_grid : bool, optional
        If True, create an ext_grid at each producer junction
        (default ``False``).

    Returns
    -------
    pandapipes.pandapipesNet
        The created pandapipes heating network.
    """
    dT = 30  # [K]
    pressure_net = 3  # [bar] (Pressure at the heat supply)
    pressure_pn = 3
    feed_temp = 273 + 80  # 80 °C (Feed-in temperature at the heat supply)
    ext_temp = 273 + 10  # 10 °C (temperature of the ground)
    p = pressure_net * 100000 # pressure in [Pa]

    forks = network.components['forks']
    consumers = network.components['consumers']
    producers = network.components['producers']

    if pipes is None:
        pipes = network.components['pipes']
        pipes['diameter_m'] = 0.0
        pipes["k_mm"] = 0.045
        pipes["alpha_w_per_m2k"] = 0.43


    cp = PropsSI('C', 'T', feed_temp, 'P', p, 'IF97::Water') * 0.001  # [kJ/(kg K)]
    consumers['massflow'] = consumers['P_heat_kw'].apply(lambda x: x / (cp * dT))

    pp_net = pp.create_empty_network(fluid="water")

    for index, fork in forks.iterrows():
        point = fork.geometry
        pp.create_junction(
            pp_net, pn_bar=pressure_pn, tfluid_k=feed_temp,
            height_m=0.0, geodata=(point.x, point.y), name=fork['id_full']
        )

    for index, consumer in consumers.iterrows():
        point = consumer.geometry
        pp.create_junction(
            pp_net, pn_bar=pressure_pn, tfluid_k=feed_temp,
            height_m=0.0, geodata=(point.x, point.y), name=consumer['id_full']
        )

    for index, producer in producers.iterrows():
        point = producer.geometry
        pp.create_junction(
            pp_net, pn_bar=pressure_pn, tfluid_k=feed_temp,
            height_m=0.0, geodata=(point.x, point.y), name=producer['id_full']
        )

    for index, consumer in consumers.iterrows():
        pp.create_sink(
            pp_net,
            junction=pp_net.junction.index[
                pp_net.junction['name'] == consumer['id_full']][0],
            mdot_kg_per_s=consumer['massflow'],
            name=consumer['id_full']
        )

    if ext_grid is True:
        #EXTRENAL GRID as slip (Schlupf)
        for index, producer in producers.iterrows():
           pp.create_ext_grid(
               pp_net,
               junction=pp_net.junction.index[
                   pp_net.junction['name'] == producer['id_full']][0],
               p_bar=pressure_net,
               t_k=feed_temp,
               name=producer['id_full'],
           )

    for index, pipe in pipes.iterrows():
        pp.create_pipe_from_parameters(
            pp_net,
            from_junction=pp_net.junction.index[
                pp_net.junction['name'] == pipe['from_node']][0],
            to_junction=pp_net.junction.index[
                pp_net.junction['name'] == pipe['to_node']][0],
            length_km=pipe['length'] / 1000,  # convert to km
            diameter_m=pipe["diameter_m"],
            k_mm=pipe["k_mm"],
            alpha_w_per_m2k=pipe["alpha_w_per_m2k"],
            text_k=ext_temp,
            type=pipe["type"],
            #ame=pipe['id'],
        )

    return pp_net



