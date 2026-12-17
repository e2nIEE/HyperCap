.. HyperCap documentation master file, created by
   sphinx-quickstart on Tue Mar 31 11:04:31 2026.

Welcome to HyperCap's documentation!
=====================================

**HyperCap** is a multi-energy grid planning toolbox: it computes
cost-optimal reinforcement and expansion of coupled electricity, gas and
heating networks. Input grids are standard ``pandapower``/``pandapipes``
``Net`` objects; HyperCap translates them into a single mixed-integer
linear program (MILP) via
`Pyomo <https://pyomo.readthedocs.io>`_, solves it with SCIP or Gurobi,
and maps the optimal solution — pipe diameters, line types, coupling
assets and their full cost breakdown — back onto the original networks.
The whole pipeline is orchestrated by one call to
:func:`~hypercap.run.run_full_job`.

.. figure:: _static/hypercap_pipeline.svg
   :alt: HyperCap pipeline: input grids flow through graph setup, MILP optimization and solving to results
   :align: center
   :width: 96%

   One call to ``run_full_job`` runs the full pipeline; all intermediate
   artifacts stay attached to the :class:`~hypercap.job.Job` object for
   inspection.

New here? Start with :doc:`installation`, then walk through the
:doc:`tutorials/getting_started` tutorial. The :doc:`architecture` page
explains how the package is structured and how data flows through the
pipeline; the :doc:`manual` is the complete reference for inputs,
configuration options, running optimizations and troubleshooting.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Installation & Set-up

   installation

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: User Guide

   architecture
   formulation
   manual

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Tutorials & Examples

   tutorials/getting_started
   tutorials/gas_capacity_switch

Installation & Set-up
---------------------------

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :doc:`installation`
     - A guide to installing the HyperCap library and setting up the environment.

User Guide
---------------------------

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :doc:`architecture`
     - How HyperCap is structured: jobs, the workflow pipeline and the role of each subpackage.
   * - :doc:`formulation`
     - Mathematical formulation: hydraulics, piecewise diameters, power flow and the investment objective.
   * - :doc:`manual`
     - Reference manual: inputs, configuration options, running optimizations and troubleshooting.

Tutorials & Examples
---------------------------

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :doc:`tutorials/getting_started`
     - Introduction: set up an example heating grid, run an optimization and inspect the results.
   * - :doc:`tutorials/gas_capacity_switch`
     - Interactive example: assessment of converting a municipal gas network to hydrogen.

Core System
-----------

.. autosummary::
   :toctree: _autosummary
   :recursive:
   :caption: Core System

   hypercap.job
   hypercap.workflow
   hypercap.run
   hypercap.config
   hypercap.toolbox

Data Pipeline
-------------

.. autosummary::
   :toctree: _autosummary
   :recursive:
   :caption: Data Pipeline

   hypercap.preprocessing
   hypercap.optimization
   hypercap.postprocessing


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`