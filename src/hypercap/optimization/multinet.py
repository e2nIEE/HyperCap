"""MultiNet container grouping pandapower/pandapipes nets of all
carriers together with their interconnection table.
"""
from collections.abc import Collection
import warnings

import numpy as np
import pandas as pd
import pandapower as ppo
import pandapipes as ppi


class MultiNet:
    """Container holding multiple pandapower/pandapipes nets and their interconnections.

    Attributes
    ----------
    nets : dict[int, pandapowerNet | pandapipesNet]
        Ordered mapping from net index to the net object.
    interconnections : pandas.DataFrame
        Table describing every interconnection (grid connection or heat
        pump) between nets, including capacities and limits.
    """

    def __init__(self):
        """Initialize an empty MultiNet with no nets and an empty interconnection table."""
        self.nets = dict()
        self.interconnections = pd.DataFrame(
            columns=["name", "current_capacity_mw", "current_capacity_kg_per_s", "eta",
                     "eta_th", "from_net", "from_bus", "to_net", "to_bus", "max_capacity_mw",
                     "max_capacity_kg_per_s", "ic_type", "chp_group"],
        )

    def add_net(
            self,
            net: ppo.pandapowerNet | ppi.pandapipesNet,
            index: int = None,
            overwrite: bool = False,
    ) -> None:
        """
        This function adds a single pandapower or pandapipes net to the multinet.

        Parameters
        ----------
        net : ppo.pandapowerNet | ppi.pandapipesNet
            The pandapower or pandapipes net to be added to the multinet.
        index : int, optional
            The index of the added net in the 'nets' dictionary. If no Index is specified, the next
            free index is used.
        overwrite : bool, optional
            A flag that indicates weather an existing net with the specified index should be
            overwritten. Defaults to False, which means that an error is output if the specified
            index is already used.
        """
        index = get_index_with_check(self.nets.keys(), index, overwrite)
        self.nets[index] = net
        if index < max(self.nets.keys()):
            self.nets = {key: self.nets[key] for key in sorted(self.nets.keys())}

    def add_interconnection(
            self,
            from_net: int,
            from_bus: int,
            to_net: int,
            to_bus: int,
            current_capacity_mw: float = 0.0,
            current_capacity_kg_per_s: float = 0.0,
            eta: float = np.nan,
            max_capacity_mw: float = 1e6,#np.inf,
            max_capacity_kg_per_s: float = np.inf,
            ic_type="grid_connection",
            chp_group=None,
            name: str = None,
            index: int = None,
            overwrite: bool = False,
            eta_th: float = np.nan,

    ):
        """
        This function adds an interconnection between two nets of the multinet.

        Parameters
        ----------
        from_net : int
            The index of the first net (the key of the net in the 'nets' dictionary)
        from_bus : int
            The index of the bus in the first net.
        to_net : int
            The index of the seconds net (the key of the net in the 'nets' dictionary)
        to_bus : int
            The index of the bus in the second net.
        current_capacity_mw : float, optional
            The current capacity of the interconnection on the power side in MW.
            Defaults to 0.0 MW.
        current_capacity_kg_per_s : float, optional
            The current capacity of the interconnection on the pipe side in kg per s.
            Defaults to 0.0 kg per s.
        eta: float, optional
            The efficiency factor of the interconnection technology.
            Semantics depend on ``ic_type``: for ``"heat_pump"`` it is
            the COP, for ``"electrolyzer"`` the electrical-to-hydrogen
            efficiency, for ``"chp"`` the electrical efficiency, and for
            ``"grid_connection"``/custom types the coupling efficiency.
            Defaults to NaN (config default is used per ic_type).
        max_capacity_mw : float, optional
            The maximum capacity of the interconnection on the power side in MW.
            Defaults to infinity.
        max_capacity_kg_per_s : float, optional
            The maximum capacity of the interconnection on the pipe side in kg per s.
            Defaults to infinity.
        ic_type : str, optional
            The type of interconnection technology. Supported built-in types are
            ``"grid_connection"``, ``"heat_pump"``, ``"electrolyzer"``, and
            ``"chp"``.  Custom user-defined types are also accepted.
            Defaults to ``"grid_connection"``.
        chp_group : str or int, optional
            Group identifier linking two CHP interconnection edges (gas→power
            and gas→heat) that belong to the same physical CHP unit.  Only
            relevant when ``ic_type == "chp"``.  Defaults to None.
        name: str, optional
            The name of the interconnection. Defaults to None.
        index : int, optional
            The index of the added interconnection in the 'interconnections' DataFrame. If no index
            is specified, the next free index is used.
        overwrite : bool, optional
            A flag that indicates weather an existing interconnection with the specified index
            should be overwritten. Defaults to False, which means an error is output if the
            specified index is already used.
        eta_th: float, optional
            Thermal efficiency for CHP units.  Defaults to NaN (config
            default ``chp_eta_th`` is used).  Only relevant when
            ``ic_type == "chp"``.
        """
        index = get_index_with_check(self.interconnections.index, index, overwrite)
        self.interconnections.loc[index] = [name, current_capacity_mw, current_capacity_kg_per_s,
                                            eta, eta_th, from_net, from_bus, to_net, to_bus,
                                            max_capacity_mw, max_capacity_kg_per_s, ic_type,
                                            chp_group]
        if index < self.interconnections.index.max():
            self.interconnections.sort_index(inplace=True)


def get_index_with_check(indexes: Collection[int], index: int, overwrite: bool) -> int:
    """
    This function checks whether the specified index is already contained in the current index
    list, or searches for the next free index if none is specified.

    Parameters
    ----------
    indexes : Collection[int]
        The current index list to check.
    index : int
        The index to check.
    overwrite : bool
        A flag that indicates whether an entry should be overwritten if the index is already
        contained in the current index list.

    Returns
    -------
    index : int
        Returns the specified index if the check was successful, or the next free index if none was
        specified.
    """
    _check_index(indexes, index, overwrite)
    if index is None:
        index = _get_next_free_index(indexes)
    return index


def _check_index(indexes: Collection[int], index: int, overwrite: bool) -> None:
    """
    This function checks whether the specified index is already contained in the current index
    list. If it is already contained, either a warning is given (if overwrite is False) or the
    current entry is overwritten (if overwrite is True).

    Parameters
    ----------
    indexes : Collection[int]
        The current index list to check.
    index : int
        The index to check.
    overwrite : bool
        A flag that indicates whether an entry should be overwritten if the index is already
        contained in the current index list.
    """
    if index in indexes:
        if overwrite:
            warnings.warn(f"An entry with index {index} existed in the current index list. "
                          f"This entry will now be overwritten.")
        else:
            raise UserWarning(f"An entry with index {index} already exists in the current index "
                              f"list. Please choose a different index.")


def _get_next_free_index(indexes: Collection[int]) -> int:
    """
    This function searches for the next free index in the current index list.

    Parameters
    ----------
    indexes : Collection[int]
        The current index list to check.

    Returns
    -------
    index : int
        Returns the next free index in the current index list.
    """
    return next(i for i in range(len(indexes) + 1) if i not in indexes)
