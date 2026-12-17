# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-17

First public release of HyperCap, a planning toolbox for the joint expansion of
multi-energy grids (electricity, heating, gas) built on pandapower/pandapipes
and Pyomo.

### Added

- Full expansion pipeline (``hypercap.run_full_job``): preprocessing → graph
  construction → Pyomo model → solve → result extraction, with support for
  heating grids, power grids, gas grids and their interconnections.
- Interconnection technologies: grid connections, heat pumps, electrolyzers,
  CHP units, and user-defined custom coupling types via ``CustomInterconnectionType``.
- Load-case support with per-element scaling factors.
- Preprocessing utilities: DHNx greenfield heating-network planning
  (openstreetmap-based), network preparation, pressure-level splitting for gas
  grids.
- Postprocessing: expansion result dataframe, cost breakdown, reinforcement
  measures, interactive folium plots.
- Solvers: SCIP (free default, also via direct interface) and Gurobi.
- Dataclass-based configuration (``GridConfig``) with TOML overrides and a
  fully commented default configuration file.
- Documentation (Sphinx), tutorials for all main use cases, unit, integration,
  validation and performance test suites with GitHub Actions CI.

### Notes

- The diameter-reduction feature (shrinking existing pipes, credited via
  ``cost.pipe_reduction_savings_eur_per_m_km``) is **inactive by default**; it
  only takes effect when the deprecated
  ``hydraulic.allow_diameter_reduction`` flag is explicitly enabled.
