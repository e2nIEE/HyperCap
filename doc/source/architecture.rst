architecture
============

HyperCap plans cost-optimal reinforcement and expansion of coupled
energy grids. It takes pandapower and pandapipes networks as input,
translates them into a single mixed-integer linear program (MILP) via
`Pyomo <https://pyomo.readthedocs.io>`_, solves it with SCIP or Gurobi,
and maps the optimal solution back onto the original networks. The
whole pipeline is orchestrated by one entry point,
:func:`hypercap.run.run_full_job`.

This page describes how the package is organized and how data flows
through the pipeline. For step-by-step usage, see :doc:`manual` and the
tutorials under ``tutorials/``.

Package layout
--------------

The importable package lives in ``src/hypercap``:

.. code-block:: text

   src/hypercap/
   |-- job.py               # Job dataclass: config, graph, model, results, logs
   |-- run.py               # run_full_job(): one-call pipeline entry point
   |-- workflow.py          # graph setup + solver invocation (workflow steps)
   |-- config/
   |   |-- config.py        # GridConfig dataclasses (mirrors config_default.toml)
   |   `-- asset_catalogs.py # PIPE_CATALOG / LINE_CATALOG reference tables
   |-- preprocessing/
   |   |-- prepare_grids.py # loadcase handling, house indices, grid cleanup
   |   |-- heating_network.py, split_pressure_levels.py, plotting.py
   |   `-- converter/       # dhnx2pandapipes import (needs [preprocessing] extra)
   |-- optimization/
   |   |-- multinet.py       # MultiNet: container for nets + interconnections
   |   |-- graph.py          # networkx graph abstraction of all nets
   |   |-- model.py          # create_model_from_graph(): builds the Pyomo model
   |   |-- pandapower2model.py, pandapipes2model.py   # per-carrier variables/constraints
   |   |-- objective.py      # investment cost objective function
   |   `-- interconnections.py  # built-in + custom coupling elements
   |-- postprocessing/
   |   |-- result_handling.py         # get_results_df(), get_cost_breakdown()
   |   |-- extract_results.py         # solution extraction helpers
   |   |-- reinforcement_measures.py  # catalog-based asset selection
   |   `-- plotting/folium_plot.py    # plot_expansion_multi() interactive map
   `-- toolbox/             # hydraulic equations and small shared helpers

Pipeline stages
---------------

The pipeline executed by :func:`hypercap.run.run_full_job` consists of
five stages. Between stages, all intermediate artifacts are attached to
the :class:`~hypercap.job.Job` object, so a finished run can be
inspected afterwards without re-running anything.

1. Input networks and MultiNet assembly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Inputs are standard `pandapower <https://www.pandapower.org>`_ and
`pandapipes <https://www.pandapipes.org>`_ ``Net`` objects (power grids
and heat/gas pipe networks). They are wrapped in a
:class:`~hypercap.optimization.multinet.MultiNet`, which stores the
ordered list of nets plus the interconnection table that couples them.
Optional couplings are either passed explicitly via
``interconnections_df`` (see :doc:`manual`) or created automatically for
heat pumps (matching buses/junctions by house identifier).

2. Graph abstraction
~~~~~~~~~~~~~~~~~~~~

``setup_graph`` (in ``workflow.py``, built by ``graph.py``) merges all
nets and interconnections into a single undirected ``networkx`` graph.
Nodes carry loads/generations per loadcase and their carrier type; edges
store geometry, existing capacities and precomputed hydraulic
characteristics (friction coefficients, achievable mass flows per
candidate diameter, bridge bounds). Heavy table lookups are cached at
module level so repeated graph builds stay fast.

3. Pyomo model
~~~~~~~~~~~~~~

``create_model_from_graph`` translates the graph into a ``ConcreteModel``:

* **Pipe diameters** are modeled by disaggregated flow variables on a
  candidate set of diameter breakpoints (``optimization.diameter_breakpoints_*``
  in the configuration); per-breakpoint flow constraints encode the
  hydraulic capacity of each diameter. In v0.1.0 diameters can only be
  *increased* (reinforcement/expansion); diameter reduction is dormant
  (``hydraulic.allow_diameter_reduction`` is deprecated).
* **Power lines** are reinforced by choosing a type from
  ``LINE_CATALOG``; thermal limits are enforced as per-type capacity
  bounds.
* **Interconnections** (grid connections, heat pumps, electrolyzers, CHP
  units, custom types) couple carriers through capacity variables and
  the efficiency parameters in ``[thermal]``.
* **Loadcases** are represented by per-loadcase flow variables; sinks,
  loads and scaling factors from the input nets define the demand
  scenarios.
* The **objective** sums fixed and variable investment costs for pipes,
  power lines, interconnections and coupling assets
  (``objective.py``, configured in ``[cost]``).

4. Solving and validation
~~~~~~~~~~~~~~~~~~~~~~~~~

``run_pyomo_model`` dispatches to the configured solver — ``scip`` (via
executable), ``scip_direct`` (via the ``pyscipopt`` Python interface),
or ``gurobi`` — with gap, time limit and tolerance options from
``[solver]``. The result is then validated in ``run.py``: only runs with
a usable (proven optimal or incumbent) solution continue to
postprocessing; everything else returns ``(job, None)`` with a log
message instead of raising.

5. Postprocessing
~~~~~~~~~~~~~~~~~

Finally ``run.py`` extracts:

* the expansion result dataframe (:func:`~hypercap.postprocessing.result_handling.get_results_df`),
  one row per branch element with the chosen capacity, flows and costs,
* a cost breakdown by component group
  (:func:`~hypercap.postprocessing.result_handling.get_cost_breakdown`),
* reinforcement measures
  (:func:`~hypercap.postprocessing.reinforcement_measures.get_reinforcement_measures`):
  for every reinforced element the smallest sufficient asset from the
  ``PIPE_CATALOG`` / ``LINE_CATALOG`` reference tables is selected.

All of these are stored on ``job.results`` (see :doc:`manual`).
``plot_expansion_multi`` renders the input networks and chosen measures
on an interactive folium map.

Configuration model
--------------------

All tunables live in :class:`~hypercap.config.config.GridConfig`, a tree
of dataclasses whose defaults mirror the shipped
``src/hypercap/config/config_default.toml``. ``GridConfig`` can be used
directly (with attribute overrides), loaded from a modified TOML file via
:meth:`~hypercap.config.config.GridConfig.from_file`, or tweaked through
``**kwargs`` passed to :func:`~hypercap.run.run_full_job`. Keeping the
dataclass and the TOML file in sync is a project invariant — the
defaults in ``config_default.toml`` are the single source of truth.

Extending HyperCap
-------------------

* **Custom interconnection types**: new coupling technologies can be
  registered as ``CustomInterconnectionType`` entries in
  ``cfg.optimization.custom_ic_types`` without touching the model code.
  See ``tutorials/custom_interconnection_example.ipynb``.
* **New asset catalogs**: the reference tables in
  ``hypercap/config/asset_catalogs.py`` can be adapted/extended to
  match a utility's stock inventory; postprocessing picks measures from
  them automatically.
* **Own workflows**: the stages are also usable individually (build a
  ``Job``, call ``setup_graph``, ``create_model_from_graph``,
  ``run_pyomo_model`` ...) when something other than the default
  end-to-end flow is needed.
