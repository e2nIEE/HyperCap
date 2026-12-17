installation
============

HyperCap is a Python package for multi-energy grid planning. It is installed
from the repository root with ``pip`` (Python 3.10+ recommended):

.. code-block:: console

   pip install -e .

The editable install (``-e``) is recommended for development. For end users,
replace it with a regular ``pip install .`` or install a built wheel.

Optional extras
---------------

Feature dependencies are grouped into extras so you only install what you need:

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Extra
     - Contents / purpose
   * - ``[geo]``
     - ``osmnx``, ``contextily``, ``folium`` — OpenStreetMap data import and
       interactive map plotting.
   * - ``[preprocessing]``
     - ``dhnx``, ``oemof`` — district heating network import and OSM-based
       network generation.
   * - ``[plotting]``
     - ``plotly``, ``igraph``, ``seaborn`` — extended result visualization.
   * - ``[solvers]``
     - ``pyscipopt`` (default SCIP solver) and IPOPT for NLP problems.
   * - ``[docs]``
     - Sphinx and themes needed to build this documentation.
   * - ``[test]``
     - pytest, coverage and notebook test tooling.
   * - ``[all]``
     - Everything above in one command.

To install everything at once:

.. code-block:: console

   pip install -e ".[all]"

Solver setup
------------

HyperCap solves the planning problem through Pyomo and needs a MILP solver.
The default solver is **SCIP** (free, open source):

.. code-block:: console

   pip install pyscipopt

No further setup is required; ``pyscipopt`` ships pre-compiled binaries in its
wheels for Windows, Linux, and macOS.

Gurobi (optional)
~~~~~~~~~~~~~~~~~

If you have a Gurobi license (e.g. an academic license), you can switch the
solver in the configuration (``solver.name = "gurobi"``) after installing the
``gurobipy`` package. Academic licenses are available free of charge at
https://www.gurobi.com/academia/.

IPOPT (optional, NLP only)
~~~~~~~~~~~~~~~~~~~~~~~~~~

Some non-linear helper workflows use IPOPT. **Do not** use
``pip install ipopt`` on Windows — it will fail looking for C++ compilers.
Instead, install the pre-compiled standalone executable:

1. Go to the official COIN-OR Ipopt GitHub Releases page:
   https://github.com/coin-or/Ipopt/releases
2. Download the latest Windows binary .zip file
   (e.g. ``Ipopt-3.14.19-win64-msvs2022-md.zip``).
3. Extract the downloaded .zip file.
4. Open the extracted ``bin`` folder.
5. Copy ``ipopt.exe`` **and** all the ``.dll`` files in that folder.
6. Paste all of those files directly into your active Python ``Scripts``
   folder, e.g. for a standard Python 3.12 installation:
   ``C:\Users\YourUsername\AppData\Local\Programs\Python\Python312\Scripts\``

On Linux and macOS, ``pip install ipopt==3.11.1`` works out of the box.
