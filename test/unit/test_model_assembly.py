"""Unit tests for model.create_model_from_graph — full assembly (solver-free).

Verifies that the assembled model contains all power/pipe/IC components,
that interconnection constraints are gated by the general config flags,
that job.model is set, and that single-carrier graphs build with an
empty counterpart.
"""
from __future__ import annotations

import pyomo.environ as pyo
import pytest

from hypercap.config.config import GridConfig
from hypercap.optimization.model import create_model_from_graph

P1 = (1, 0, 1, 1, 0)


def _cfg(**flags):
    cfg = GridConfig()
    for name, value in flags.items():
        setattr(cfg.general, name, value)
    return cfg


class TestAssembleCoupledGraph:

    def test_default_config_no_ic_constraints(self, synthetic_coupled_graph, model_job):
        job = model_job(synthetic_coupled_graph, n_load_cases=2)
        m = create_model_from_graph(job)

        assert job.model is m
        assert len(m.loadcases) == 2
        assert len(m.buses) == 3
        assert len(m.lines) == 2
        assert len(m.junctions) == 3
        assert len(m.pipes) == 2
        assert len(m.interconnection_edges) == 1

        # IC vars/params exist but coupling constraints are gated off
        assert hasattr(m, "ic_p_mw")
        assert not hasattr(m, "edge_interconnection_constraint")

        # objective attached wherever IC costs enter or not
        assert m.objective.sense == pyo.minimize

    def test_interconnection_flag_adds_ic_constraints(
            self, synthetic_coupled_graph, model_job):
        cfg = _cfg(interconnection=True)
        job = model_job(synthetic_coupled_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        assert len(m.edge_interconnection_constraint) == 2 * 1
        assert not hasattr(m, "ic_exactly_one")

    def test_one_ic_flag_adds_exactly_one(self, synthetic_coupled_graph, model_job):
        cfg = _cfg(interconnection=True)
        cfg.general.one_ic_constraint = True
        job = model_job(synthetic_coupled_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        assert len(m.edge_interconnection_constraint) == 2
        assert hasattr(m, "ic_exactly_one")

    def test_heatpump_flag_alone_gates_constraints(
            self, synthetic_coupled_graph, model_job):
        cfg = _cfg(heatpumps=True)
        job = model_job(synthetic_coupled_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        assert hasattr(m, "edge_interconnection_constraint")

    def test_custom_ic_types_gate_constraints(
            self, synthetic_coupled_graph, model_job):
        cfg = GridConfig()
        cfg.general.custom_ic_types = ["magic_converter"]
        job = model_job(synthetic_coupled_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        assert hasattr(m, "edge_interconnection_constraint")

    def test_chp_flag_gates_constraints(self, synthetic_coupled_graph, model_job):
        cfg = _cfg(chp=True)
        job = model_job(synthetic_coupled_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        assert hasattr(m, "edge_interconnection_constraint")


class TestAssembleSingleCarrierGraphs:

    def test_power_only(self, synthetic_power_graph, model_job):
        job = model_job(synthetic_power_graph, n_load_cases=2)
        m = create_model_from_graph(job)

        assert len(m.buses) == 3
        assert len(m.lines) == 2
        # pipe side empty but present
        assert len(m.pipes) == 0
        assert len(m.interconnection_edges) == 0
        # objective safely evaluates on empty pipe set
        assert pyo.value(m.total_investment_costs_meur, exception=False) is not None

    def test_pipe_only(self, synthetic_pipe_graph, model_job):
        job = model_job(synthetic_pipe_graph, n_load_cases=2)
        m = create_model_from_graph(job)

        assert len(m.junctions) == 3
        assert len(m.pipes) == 2
        # power side: lines set empty and no buses attribute
        assert len(m.lines) == 0
        assert not hasattr(m, "buses")
        assert len(m.interconnection_edges) == 0
        assert hasattr(m, "objective")

    def test_two_loadcases_full_component_counts(
            self, synthetic_coupled_graph, model_job):
        cfg = _cfg(interconnection=True)
        job = model_job(synthetic_coupled_graph, n_load_cases=2, config=cfg)
        m = create_model_from_graph(job)

        # spot-check the dimension of coupled components
        assert len(m.bus_p_mw) == 2 * 3
        assert len(m.pipe_mass_flow_kg_per_s) == 2 * 2
        assert len(m.ic_p_mw) == 2 * 1
        assert len(m.edge_interconnection_constraint) == 2

    def test_default_gridconfig_flags_false(self, synthetic_coupled_graph, model_job):
        """On default flags, not a single IC-coupling constraint is built."""
        job = model_job(synthetic_coupled_graph, n_load_cases=2)
        assert job.config.general.interconnection is False
        assert job.config.general.heatpumps is False
        assert job.config.general.electrolyzer is False
        assert job.config.general.chp is False
        assert job.config.general.custom_ic_types == []
        m = create_model_from_graph(job)
        assert not hasattr(m, "edge_interconnection_constraint")
