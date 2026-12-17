user manual
===========

HyperCap optimizes the reinforcement and expansion of coupled power,
heat and gas networks. This manual walks through the inputs, the
configuration layer, how to run an optimization and how to read the
results. For the package structure and the pipeline internals, see
:doc:`architecture`.

Quick start
-----------

.. code-block:: python

   import pandapipes as pps
   from hypercap.run import run_full_job

   net = pps.from_json("my_heating_grid.json")     # pandapipes net
   job, result = run_full_job(net)                 # full pipeline in one call

``run_full_job`` accepts a single net or a list of mixed
pandapower/pandapipes nets, runs preprocessing, optimization and
postprocessing, and returns ``(job, expansion_result_df)``. A complete
executable example in the form of a notebook can be found in
``tutorials/getting_started.ipynb`` (see
:doc:`tutorials/getting_started`).

Inputs
------

Networks
~~~~~~~~

Inputs are standard `pandapower <https://www.pandapower.org>`_ ``Net``
objects (power grids) and `pandapipes <https://www.pandapipes.org>`_
``Net`` objects (heat or gas pipe networks). Requirements:

* Sinks/loads define one column per **loadcase** sink/load values (or a
  single column for a single scenario). With
  ``general.use_default_loadcases = true``, default loadcases are
  generated from the net data.
* Branch elements (pipes, lines) should carry a ``length_km`` and, for
  plotting, ``geo`` coordinates.
* Gas networks should reference a valid pandapipes fluid; gas-specific
  parameters can be overridden through the ``[hydraulic.gas]`` config
  section or ``run_full_job`` kwargs (as in the
  ``gas_capacity_switch.ipynb`` tutorial).
* **Slack-side capacities** are optional inputs. In pipe nets, the
  ``ext_grid`` table accepts a ``capacity_mw`` column with the
  existing feed-in capacity [MW]; heating-water feed-in converts
  through :math:`c_p\,\Delta T`, fuel gas through the lower heating
  value. Without the column the existing capacity is zero, so any
  positive feed-in already requires a (costed) expansion. In power
  nets, a transformer connecting the external grid to the studied
  grid is folded onto its low-voltage bus together with the ext grid,
  and the transformer's ``sn_mva`` counts as the existing transformer
  capacity.

Interconnections
~~~~~~~~~~~~~~~~

Couplings between carriers are described by an
``interconnections_df`` passed to :func:`~hypercap.run.run_full_job`
( activated with ``general.interconnection = true``, or the equivalent
``interconnection=True`` kwarg). Each row requires at least:

+-------------------------------+-----------------------------------------------+
| Column                        | Meaning                                       |
+===============================+===============================================+
| ``from_net``, ``to_net``      | Indices of the source and target net in the   |
|                               | supplied ``nets`` list                        |
+-------------------------------+-----------------------------------------------+
| ``from_bus``, ``to_bus``      | Bus (power) / junction (pipe) indices on both |
|                               | sides                                         |
+-------------------------------+-----------------------------------------------+
| ``ic_type``                   | One of the built-in types:                    |
|                               | ``"grid_connection"``, ``"heat_pump"``,       |
|                               | ``"decentralized_heat_pump"``,                |
|                               | ``"electrolyzer"``, ``"chp"`` — or a custom   |
|                               | type registered via                           |
|                               | ``cfg.optimization.custom_ic_types``          |
+-------------------------------+-----------------------------------------------+
| ``current_capacity_mw`` /     | Already existing coupling capacity to keep    |
| ``current_capacity_kg_per_s`` |                                               |
+-------------------------------+-----------------------------------------------+
| ``max_capacity_mw`` /         | Upper bound for the optimized coupling        |
| ``max_capacity_kg_per_s``     | capacity                                      |
+-------------------------------+-----------------------------------------------+
| ``eta`` (, ``eta_th``)        | Optional per-unit efficiency overrides. For   |
|                               | heat pumps the COP; for CHP units ``eta_th``  |
|                               | is the thermal efficiency.                    |
+-------------------------------+-----------------------------------------------+

CHP units span two rows (gas→power and gas→heat) that share a
``chp_group`` identifier. Decentralized heat pumps can also be created
automatically from matching ``from_house``/``to_house`` labels by
setting ``general.heatpumps = true``. Worked examples:
``tutorials/chp_example.ipynb``,
``tutorials/electrolyzer_example.ipynb`` and
``tutorials/custom_interconnection_example.ipynb``.

Configuration
-------------

Everything is configured through the
:class:`~hypercap.config.config.GridConfig` dataclass. Three equivalent
ways exist:

.. code-block:: python

   # 1. defaults + attribute overrides
   from hypercap.config.config import GridConfig
   cfg = GridConfig()
   cfg.solver.tee = False

   # 2. from a (modified copy of a) TOML file
   cfg = GridConfig.from_file("my_config.toml")

   # 3. through kwargs — applied on top of the config argument
   job, result = run_full_job(net, min_diameter=0, max_flow_velocity=20)

The shipped defaults live in
``src/hypercap/config/config_default.toml`` whose section names map
one-to-one to the dataclass attributes. The most relevant keys per
section (full API details in :mod:`hypercap.config.config`):

**``[general]`` — pipeline switches**


+---------------------------+--------------------------------------------------+
| Key                       | Purpose                                          |
+===========================+==================================================+
| ``use_default_loadcases`` | Auto-generate default loadcases from sink/load   |
|                           | data instead of using the table columns.         |
+---------------------------+--------------------------------------------------+
| ``interconnection``       | Activate explicit interconnections from          |
|                           | ``interconnections_df``.                         |
+---------------------------+--------------------------------------------------+
| ``heatpumps``             | Auto-create decentralized heat pumps from house  |
|                           | indices (needs ``[geo]``-free `from_house`/      |
|                           | `to_house` labels on buses/junctions).           |
+---------------------------+--------------------------------------------------+
| ``electrolyzer`` /        | Toggle coupling-technology side costs in the     |
| ``chp``,                  | objective.                                       |
| ``one_ic_constraint``     |                                                  |
+---------------------------+--------------------------------------------------+

**``[cost]`` — investment cost parameters**

Fixed per-kilometer costs (``pipe_fixed_eur_per_km``,
``power_line_fixed_eur_per_km``, ``ic_fixed_eur``, ``hp_fixed_eur``,
...) plus variable costs that scale with capacity
(``pipe_variable_eur_per_m_km``,
``power_line_variable_eur_per_mva_km``, ``ic_variable_eur_per_mw``,
``hp_variable_eur_per_mw``, ...). The slack-expansion pairs
``trafo_fixed_eur`` / ``trafo_variable_eur_per_mva`` (power-grid
transformers at the slack bus) and ``slack_junction_fixed_eur`` /
``slack_junction_variable_eur_per_mva`` (pipe-network ext-grid
feed-in) price the feed-in side of the grid; their shipped defaults
(10 000 EUR fixed, 3 000 EUR per MVA/MW) are *preliminary
placeholders* — calibrate them for your use case. The multiplier
``capacity_exceeded_cost_factor`` applies a surcharge to the share
of a capacity-limited element (pipe ``max_diameter_m``, line
``max_capacity_mva``) built above its limit. A curated set is shown
in ``config_default.toml``; per-element fixed/variable split mirrors
typical utility annuity models.

**``[hydraulic]`` (``.liquid`` / ``.gas``) — hydraulic limits**

+------------------------------------------+---------------------------------------+
| Key                                      | Purpose                               |
+==========================================+=======================================+
| ``min_diameter_m`` / ``max_diameter_m``  | Diameter bounds for pipe              |
|                                          | reinforcement.                        |
+------------------------------------------+---------------------------------------+
| ``max_flow_velocity_m_per_s``,           | Global flow bounds.                   |
| ``mdot_max_kg_per_s``                    |                                       |
+------------------------------------------+---------------------------------------+
| ``liquid.rel_press_limit_Pa_per_m``,     | Maxmimum specific/absolute pressure   |
| ``liquid.abs_press_limit_Pa``            | drop for heating grids.               |
+------------------------------------------+---------------------------------------+
| ``gas.specific_gas_constant_J_per_kgK``, | Gas parameters (methane defaults, use |
| ``gas.compressibility_factor``,          | hydrogen values for H2 studies),      |
| ``gas.p_min_bar``, ``gas.p_max_bar``,    | pressure window and specific Δ(p²)    |
| ``gas.max_dp2_per_m_bar2``               | gradient.                             |
+------------------------------------------+---------------------------------------+
| ``slack_junction_loading_max_percent``   | Maximum admissible utilization of     |
|                                          | ext-grid feed-in capacity [%]; below  |
|                                          | 100 creates a strategic feed-in       |
|                                          | reserve.                              |
+------------------------------------------+---------------------------------------+

**``[thermal]`` — conversion efficiencies**

``delta_T_K`` (temperature spread), ``heat_pump_cop``,
``electrolyzer_eta``, ``chp_eta_el`` / ``chp_eta_th`` and the lower
heating values ``lhv_h2_J_per_kg`` / ``lhv_ng_J_per_kg``.

**``[electrical]`` — electrical loading limits**

``voltage_level_kv`` (not used at the moment) plus the loading
reserves ``line_loading_max_percent`` and
``trafo_loading_max_percent``: the maximum admissible utilization
[%] of existing-plus-expanded line ratings and slack-transformer
ratings. Because the octagonal apparent-power approximation of the
power flow (see :doc:`formulation`) admits a true loading of up to
about 8 % above the modelled rating, practical studies keep a
reserve — e.g. 90 % — instead of 100 %.

**``[optimization]`` — model granularity**

``n_diameter_breakpoints`` and the explicit
``diameter_breakpoints_liquid_m`` / ``diameter_breakpoints_gas_m`` lists
define the discrete diameter candidates per pipe; more breakpoints mean
finer granularity at the cost of model size.
``diameter_expansion_eps_m`` regularizes the expansion indicator.
``hydraulic.allow_diameter_reduction`` is deprecated — keep it ``false``.

**``[solver]`` — solver control**

+----------------------+-------------------------------------------------------+
| Key                  | Purpose                                               |
+======================+=======================================================+
| ``name``             | ``"scip"`` (default), ``"scip_direct"`` or            |
|                      | ``"gurobi"``.                                         |
+----------------------+-------------------------------------------------------+
| ``io``               | Pyomo solver I/O mode (used by the ``gurobi`` path).  |
+----------------------+-------------------------------------------------------+
| ``time_limit_s``     | Solver wall-clock limit.                              |
+----------------------+-------------------------------------------------------+
| ``mip_gap``          | Relative optimality gap (default 3%).                 |
+----------------------+-------------------------------------------------------+
| ``threads``,         | Parallelism, feasibility tolerance, numerical focus   |
| ``feasibility_tol``, | (Gurobi section only).                                |
| ``numeric_focus``    |                                                       |
+----------------------+-------------------------------------------------------+
| ``tee``              | Stream the solver console log (default: on).          |
+----------------------+-------------------------------------------------------+

When ``tee`` is off, HyperCap additionally silences SCIP's internal
message handler (``display/verblevel = 0``): runs stay quiet and the
in-process solver cannot deadlock on console output in interactive
front ends such as Jupyter kernels.

Running an optimization
-----------------------

:func:`~hypercap.run.run_full_job` is the single entry point:

.. code-block:: python

   job, result = run_full_job(
       nets,                      # one net or list of mixed nets
       interconnections_df=None,  # optional coupling table
       config=cfg,                # GridConfig (defaults if omitted)
       raise_on_failure=False,     # raise instead of returning (job, None)
       **kwargs,                  # config overrides, e.g. min_diameter=0
   )

If the solver does not produce a usable solution, postprocessing is
skipped and ``(job, None)`` is returned; the reason is logged on
``job.logs``. Any solver exception is likewise caught and logged unless
``raise_on_failure=True``. Check ``job.results["termination_condition"]``
for the solver outcome.

Reading results
---------------

Everything is collected on the :class:`~hypercap.job.Job` object:

* ``job.config`` / ``job.logs`` — the effective configuration and a
  full timestamped run log.
* ``job.results["termination_condition"]`` / ``["solver_status"]`` —
  solver outcome.
* ``job.results["main_results"]`` — per-carrier dataframes of the
  optimal solution (``"pipes"``, ``"power_lines"``, ``"all"``), with the
  sibling ``main_results_df`` for the combined view.
* ``job.results["cost_breakdown"]`` — total cost decomposition
  (``pipes_eur``, ``power_lines_eur``, ``interconnections_eur``,
  ``heat_pumps_eur``, ``total_meur``, ...). ``pipe_reduction_savings_eur``
  is a dormant field in v0.1.0.
* ``job.results["reinforcement_measures"]`` — the concrete assets to
  build: for every reinforced element the smallest sufficient asset from
  the reference catalogs ``PIPE_CATALOG`` / ``LINE_CATALOG``
  (``hypercap.config.asset_catalogs``) is selected.
* the second return value (``expansion_result_df``, from
  :func:`~hypercap.postprocessing.result_handling.get_results_df`) is a
  flat dataframe of the expansion result — one row per branch element.
* slack-side expansion results live on the model in v0.1.0: read the
  added transformer rating ``trafo_s_expansion_mva`` and the added
  ext-grid feed-in ``slack_junction_expansion_mw`` (plus the
  ``trafo_built`` / ``slack_junction_built`` switches) from
  ``job.model`` after a successful run, e.g.
  ``pyo.value(job.model.trafo_s_expansion_mva[key])``. They are not
  yet part of the ``main_results`` dataframes.

For an interactive map of the network and the chosen measures, use
:func:`~hypercap.postprocessing.plotting.folium_plot.plot_expansion_multi`
(requires the ``[geo]`` extra; the map is also saved to
``graph_folium.html``; pass ``open_browser=True`` to open it in a
browser). A full result tour is in
``tutorials/Result_Extraction.ipynb``.

Troubleshooting
---------------

* **"No executable found for solver 'scip'"** — the default ``scip``
  mode drives the ``scip`` executable (SCIP >= 8 ships with AMPL support)
  and needs it on the PATH. Without it, the optimization ends with
  ``(job, None)``; Pyomo logs a corresponding warning and the reason is on
  ``job.logs``. Either install the SCIP executable, or switch to
  ``cfg.solver.name = "scip_direct"`` (SCIP via the ``pyscipopt`` Python
  interface, no executable needed), or use Gurobi.
* **Optimization returns ``(job, None)``** — check ``job.logs`` and
  ``job.results["termination_condition"]``. Common causes: infeasible
  hydraulic limits (raise pressure-drop limits or ``max_diameter_m``),
  or the solver hitting ``time_limit_s`` without an incumbent solution.
* **Solver too slow** — increase ``mip_gap``, reduce
  ``n_diameter_breakpoints``, or set ``solver.tee = true`` to watch
  progress.
* **Numerical issues** — tune ``feasibility_tol`` and ``numeric_focus``
  (Gurobi) or the SCIP equivalents; the reference CI baseline uses the
  shipped defaults.
