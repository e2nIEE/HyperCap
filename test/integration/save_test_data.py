"""
save_validation_data.py

Saves INPUT data needed to run hypercap optimization in tests,
plus simulation GROUND TRUTH to compare against.
"""

import json
from pathlib import Path

import networkx as nx

FIXTURES_DIR = Path("test/validation/fixtures")


def save_power_validation(job_before_optimization, pp_net, output_dir=None):
    """
    Save data for power-grid validation.

    Parameters
    ----------
    job_before_optimization : Job
        Job with graph BEFORE optimization (has loads, topology, but no results).
        Alternatively: just the graph + config.
    pp_net : pandapowerNet
        pandapower network AFTER runpp() — this is the ground truth.
    """
    import pandapower as pp

    out = Path(output_dir) if output_dir else FIXTURES_DIR / "power"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Save INPUT graph (before optimization)
    G_input = job_before_optimization.graph
    _save_graph(G_input, out / "input_graph.json")

    # 2. Save ground truth simulation
    pp.runpp(pp_net)
    assert pp_net.converged, "Powerflow did not converge!"
    pp.to_json(pp_net, str(out / "pp_net.json"))
    print(f"  ✓ pp_net.json ({len(pp_net.line)} lines)")

    # 3. Save config
    _save_config(job_before_optimization.config, out / "config.toml")

    # 4. Save load cases if present
    if hasattr(job_before_optimization, "load_cases"):
        _save_json(job_before_optimization.load_cases, out / "load_cases.json")

    _verify_files(out, ["input_graph.json", "pp_net.json", "config.toml"])


def save_pipe_validation(job, pps_net, output_dir=None):
    """
    Save BEFORE optimization.
    job.graph should be the INPUT graph (before create_model_from_graph).
    """
    import pandapipes as pps

    out = Path(output_dir).resolve() if output_dir else FIXTURES_DIR / "pipe"
    out.mkdir(parents=True, exist_ok=True)
    print(f"  Output directory: {out}")

    _save_graph(job.graph, out / "input_graph.json")

    pps.pipeflow(pps_net)
    pps.to_json(pps_net, str(out / "pps_net.json"))
    print(f"  ✓ pps_net.json ({len(pps_net.pipe)} pipes)")

    _save_config(job.config, out / "config.toml")

    # Save n_load_cases
    meta = {"n_load_cases": int(job.n_load_cases)}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"  ✓ meta.json")

    _verify_files(out, ["input_graph.json", "pps_net.json", "config.toml", "meta.json"])


def save_coupled_validation(job_before_optimization, pp_net, pps_net, output_dir=None):
    """Save both grids for coupled validation."""
    import pandapower as pp
    import pandapipes as pps

    out = Path(output_dir) if output_dir else FIXTURES_DIR / "coupled"
    out.mkdir(parents=True, exist_ok=True)

    _save_graph(job_before_optimization.graph, out / "input_graph.json")

    pp.runpp(pp_net)
    pp.to_json(pp_net, str(out / "pp_net.json"))

    pps.pipeflow(pps_net)
    pps.to_json(pps_net, str(out / "pps_net.json"))

    _save_config(job_before_optimization.config, out / "config.toml")

    if hasattr(job_before_optimization, "load_cases"):
        _save_json(job_before_optimization.load_cases, out / "load_cases.json")

    _verify_files(out, ["input_graph.json", "pp_net.json", "pps_net.json", "config.toml"])


# ══════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════

def _save_graph(G, path: Path):
    print(f"  Saving graph to {path}...")

    def default_serializer(obj):
        if hasattr(obj, "item"):
            return obj.item()
        if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes)):
            return list(obj)
        return str(obj)

    data = nx.node_link_data(G, edges="edges")
    path.write_text(json.dumps(data, default=default_serializer, indent=2))

    size_kb = path.stat().st_size / 1024
    print(f"  ✓ {path.name} ({size_kb:.0f} KB, "
          f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")


def _save_config(config, path: Path):
    config.save(path)
    print(f"  ✓ {path.name}")


def _save_json(obj, path: Path):
    def default_serializer(o):
        if hasattr(o, "item"):  # numpy scalar (int64, float64, etc.)
            return o.item()
        if hasattr(o, "__iter__") and not isinstance(o, (str, bytes)):
            return list(o)
        return str(o)

    path.write_text(json.dumps(obj, default=default_serializer, indent=2))
    print(f"  ✓ {path.name}")


def _verify_files(directory, expected):
    print(f"\n  Verification ({directory}):")
    for f in expected:
        p = directory / f
        status = f"✓ {p.stat().st_size / 1024:.0f} KB" if p.exists() else "✗ MISSING"
        print(f"    {f}: {status}")