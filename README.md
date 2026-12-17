# HyperCap

[![CI](https://github.com/e2nIEE/HyperCap/actions/workflows/run_tests_main.yml/badge.svg)](https://github.com/e2nIEE/HyperCap/actions/workflows/run_tests_main.yml)
[![Docs build](https://github.com/e2nIEE/HyperCap/actions/workflows/docs.yml/badge.svg)](https://github.com/e2nIEE/HyperCap/actions/workflows/docs.yml)
[![Docs online](https://img.shields.io/badge/docs-online-brightgreen.svg)](https://e2nIEE.github.io/HyperCap/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)

**HyperCap** is a multi-energy grid planning toolbox: it computes cost-optimal
capacity expansion for coupled electricity, gas and heating networks as a
mixed-integer linear program (MILP), built on
[Pyomo](https://pyomo.readthedocs.io/),
[pandapower](https://www.pandapower.org/) and
[pandapipes](https://pandapipes.readthedocs.io/).

**Documentation:** https://e2nIEE.github.io/HyperCap/

Given one or more pandapower/pandapipes networks, HyperCap selects pipe
diameters and line cross-sections from technology catalogs, sizes new grid
connections, heat pumps, electrolyzers, CHPs or custom interconnection
technologies between the carriers, and returns the required reinforcement
measures and a full cost breakdown.

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/e2nIEE/HyperCap.git
cd HyperCap
pip install -e ".[all]"
```

This installs all extras (geo, preprocessing, plotting, docs, test, solvers)
plus the
default open-source MIP solver stack
([SCIP](https://www.scipopt.org/), whose binaries ship with `pyscipopt`).
Gurobi is optionally supported — install `gurobipy` with a valid license and
select it via `config.solver.name = "gurobi"` (see the
[installation docs](https://e2nIEE.github.io/HyperCap/installation.html) for details).

Individual extras can be installed as needed, e.g. `pip install -e ".[geo]"`.

## Quickstart

```python
import pandapower as ppo
import pandapipes as pps
from hypercap.run import run_full_job
from hypercap.config import GridConfig

# load or create your grids (pandapower / pandapipes nets)
net_power = ppo.from_json("power_grid.json")
net_heat = pps.from_json("heating_grid.json")

cfg = GridConfig()  # hydraulic, thermal and cost parameters
job, result_df = run_full_job(
    net_heat,          # single net …
    config=cfg,
)
# … or plan several carriers jointly, coupled by interconnections:
job, result_df = run_full_job(
    [net_power, net_heat],
    config=cfg,
    interconnection=True,
)
```

`result_df` lists every edge's capacity expansion (MW) and investment cost;
`job.results` additionally contains the cost breakdown and reinforcement
measures. The `tutorials/` directory contains executable Jupyter notebooks
covering the workflow, result extraction, and technology examples (CHP,
electrolyzer, gas capacity switching, custom interconnection types).

## Features

- **Multi-carrier planning**: joint MILP expansion of power, gas and heating
  grids with a shared objective and loadcases
- **Interconnection technologies**: grid connections, heat pumps,
  electrolyzers, CHPs, and user-defined custom types with efficiency and
  power-sign configuration
- **Loadcases**: multiple operating points (feed-in and heavy load by
  default) harmonized across all carriers
- **Technology catalogs**: discrete pipe diameters and line types with
  fixed + variable investment cost models
- **Postprocessing**: per-edge results, cost breakdown, reinforcement
  measures, and interactive map plotting via
  [folium](https://python-visualization.github.io/folium/)
- **Solvers**: SCIP (default, open source) or Gurobi (optional)

## Testing & Documentation

```bash
# fast test suite (no solver runs)
pytest -m "not slow and not perf and not xlarge" test/

# documentation (Sphinx)
pip install -e ".[docs]"
sphinx-build -M html doc/source doc/build
```

## License

BSD 3-Clause — see [LICENSE](LICENSE).

## Authors

Florian Hirschmann, Erik Prade and Carl Ritzenhoff — University of Kassel.
