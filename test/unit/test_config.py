"""Tests for hypercap.config.config — GridConfig, loading, properties."""
from __future__ import annotations

import pytest
from dataclasses import dataclass
from pathlib import Path

from hypercap.config.config import (
    GridConfig,
    GeneralConfig,
    LiquidHydraulicConfig,
    GasHydraulicConfig,
    HydraulicConfig,
    ThermalConfig,
    ElectricalConfig,
    CostConfig,
    SolverConfig,
    OptimizationConfig,
    DiameterBreakpointsConfig,
    _recursive_update,
    _apply_kwargs_to_config,
)


class TestGridConfigDefaults:

    def test_default_construction(self):
        cfg = GridConfig()
        assert isinstance(cfg.general, GeneralConfig)
        assert isinstance(cfg.hydraulic, HydraulicConfig)
        assert isinstance(cfg.thermal, ThermalConfig)
        assert isinstance(cfg.electrical, ElectricalConfig)
        assert isinstance(cfg.cost, CostConfig)
        assert isinstance(cfg.solver, SolverConfig)

    def test_default_values(self):
        cfg = GridConfig()
        assert cfg.general.scaling == "none"
        assert cfg.hydraulic.liquid.rel_press_limit_Pa_per_m == 250.0
        assert cfg.hydraulic.gas.compressibility_factor == 0.95
        assert cfg.thermal.delta_T_K == 30.0
        assert cfg.electrical.voltage_level_kv == 20.0
        assert cfg.solver.name == "scip"
        assert cfg.solver.time_limit_s == 300

    def test_optimization_defaults(self):
        opt = GridConfig().optimization
        assert opt.n_diameter_breakpoints == 6
        assert opt.h_disag_ub_floor == 1e-6
        assert opt.diameter_expansion_eps_m == 1e-5


class TestGridConfigProperties:

    def test_PA2_TO_BAR2(self):
        cfg = GridConfig()
        assert cfg.PA2_TO_BAR2 == 1e-10

    def test_D_MIN_D_MAX(self):
        cfg = GridConfig()
        assert cfg.D_MIN == 0.020
        assert cfg.D_MAX == 0.500

    def test_G(self):
        cfg = GridConfig()
        assert cfg.G == 9.81

    def test_MDOT_MAX(self):
        cfg = GridConfig()
        assert cfg.MDOT_MAX == 500.0

    def test_MAX_DP_PER_M(self):
        cfg = GridConfig()
        assert cfg.MAX_DP_PER_M == 250.0

    def test_M_PHI_LIQUID(self):
        cfg = GridConfig()
        assert cfg.M_PHI_LIQUID == 200.0

    def test_M_PHI_GAS(self):
        cfg = GridConfig()
        expected = cfg.hydraulic.gas.p_max_bar ** 2 - cfg.hydraulic.gas.p_min_bar ** 2
        assert cfg.M_PHI_GAS == expected

    def test_MAX_DP2_PER_M_BAR2(self):
        cfg = GridConfig()
        assert cfg.MAX_DP2_PER_M_BAR2 == 0.001

    def test_Z(self):
        cfg = GridConfig()
        assert cfg.Z == 0.95

    def test_R_GAS(self):
        cfg = GridConfig()
        assert cfg.R_GAS == 518.0

    def test_Q_EPS(self):
        cfg = GridConfig()
        assert cfg.Q_EPS == 1e-6

    def test_D_BREAKPOINTS_LIQUID_sorted(self):
        cfg = GridConfig()
        bps = cfg.D_BREAKPOINTS_LIQUID
        assert bps == sorted(bps)
        assert len(bps) > 0

    def test_D_BREAKPOINTS_GAS_sorted(self):
        cfg = GridConfig()
        bps = cfg.D_BREAKPOINTS_GAS
        assert bps == sorted(bps)
        assert len(bps) > 0


class TestGasHydraulicConfigProperties:

    def test_M_phi_bar2(self):
        g = GasHydraulicConfig()
        assert g.M_phi_bar2 == g.p_max_bar ** 2 - g.p_min_bar ** 2

    def test_PA2_TO_BAR2(self):
        g = GasHydraulicConfig()
        assert g.PA2_TO_BAR2 == 1e-10


class TestGridConfigFromDict:

    def test_override_liquid_pressure(self):
        cfg = GridConfig.from_dict({"hydraulic": {"liquid": {"rel_press_limit_Pa_per_m": 500.0}}})
        assert cfg.hydraulic.liquid.rel_press_limit_Pa_per_m == 500.0
        # other defaults preserved
        assert cfg.hydraulic.gas.compressibility_factor == 0.95

    def test_override_nested(self):
        cfg = GridConfig.from_dict({
            "hydraulic": {"gas": {"compressibility_factor": 0.9}},
            "thermal": {"delta_T_K": 40.0},
        })
        assert cfg.hydraulic.gas.compressibility_factor == 0.9
        assert cfg.thermal.delta_T_K == 40.0

    def test_unknown_key_skipped(self):
        cfg = GridConfig.from_dict({"unknown_key": 42})
        assert not hasattr(cfg, "unknown_key")

    def test_empty_dict(self):
        cfg = GridConfig.from_dict({})
        assert cfg.hydraulic.liquid.rel_press_limit_Pa_per_m == 250.0


class TestGridConfigToFile:

    def test_to_dict(self):
        cfg = GridConfig()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert "hydraulic" in d
        assert "liquid" in d["hydraulic"]
        assert d["hydraulic"]["liquid"]["rel_press_limit_Pa_per_m"] == 250.0

    def test_save_and_load(self, tmp_path):
        cfg = GridConfig()
        cfg.thermal.delta_T_K = 42.0
        path = tmp_path / "test_config.toml"
        cfg.save(path)
        assert path.exists()

        cfg2 = GridConfig.from_file(path)
        assert cfg2.thermal.delta_T_K == 42.0


class TestGridConfigFromFile:

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            GridConfig.from_file("/nonexistent/path.toml")

    def test_load_default_config(self):
        default_path = Path(__file__).resolve().parents[2] / "src" / "hypercap" / "config" / "default_config.toml"
        if default_path.exists():
            cfg = GridConfig.from_file(default_path)
            assert isinstance(cfg, GridConfig)


class TestRecursiveUpdate:

    def test_updates_field(self):
        cfg = GridConfig()
        _recursive_update(cfg, {"thermal": {"delta_T_K": 50.0}})
        assert cfg.thermal.delta_T_K == 50.0

    def test_skips_unknown_key(self):
        cfg = GridConfig()
        _recursive_update(cfg, {"nonexistent": 1})
        assert not hasattr(cfg, "nonexistent")

    def test_preserves_other_fields(self):
        cfg = GridConfig()
        _recursive_update(cfg, {"thermal": {"delta_T_K": 50.0}})
        assert cfg.hydraulic.liquid.rel_press_limit_Pa_per_m == 250.0


class TestApplyKwargsToConfig:

    def test_min_diameter(self):
        cfg = GridConfig()
        _apply_kwargs_to_config(cfg, {"min_diameter": 0.05})
        assert cfg.hydraulic.min_diameter_m == 0.05

    def test_rel_press_limit(self):
        cfg = GridConfig()
        _apply_kwargs_to_config(cfg, {"rel_press_limit": 500.0})
        assert cfg.hydraulic.liquid.rel_press_limit_Pa_per_m == 500.0

    def test_solver_name(self):
        cfg = GridConfig()
        _apply_kwargs_to_config(cfg, {"solver": "scip"})
        assert cfg.solver.name == "scip"

    def test_time_limit(self):
        cfg = GridConfig()
        _apply_kwargs_to_config(cfg, {"time_limit": 600})
        assert cfg.solver.time_limit_s == 600

    def test_mip_gap(self):
        cfg = GridConfig()
        _apply_kwargs_to_config(cfg, {"mip_gap": 0.05})
        assert cfg.solver.mip_gap == 0.05

    def test_delta_T_K(self):
        cfg = GridConfig()
        _apply_kwargs_to_config(cfg, {"delta_T_K": 40.0})
        assert cfg.thermal.delta_T_K == 40.0

    def test_unknown_key_ignored(self):
        cfg = GridConfig()
        _apply_kwargs_to_config(cfg, {"unknown": 1})
        assert not hasattr(cfg, "unknown")


class TestDiameterBreakpointsOverrides:

    def test_dict_style_liquid_override_is_sorted(self):
        cfg = GridConfig.from_dict({"optimization": {
            "diameter_breakpoints_liquid_m": {"values": [0.5, 0.1, 0.3]}}})
        assert cfg.optimization.diameter_breakpoints.liquid_m == [0.1, 0.3, 0.5]

    def test_dict_style_gas_override_is_sorted(self):
        cfg = GridConfig.from_dict({"optimization": {
            "diameter_breakpoints_gas_m": {"values": [0.35, 0.05, 0.2]}}})
        assert cfg.optimization.diameter_breakpoints.gas_m == [0.05, 0.2, 0.35]

    def test_direct_update_on_breakpoints_config(self):
        bp = DiameterBreakpointsConfig()
        _recursive_update(bp, {"diameter_breakpoints_liquid_m": {"values": [0.5, 0.1]}})
        assert bp.liquid_m == [0.1, 0.5]

    def test_list_style_ignored(self):
        default = GridConfig()
        cfg = GridConfig.from_dict({"optimization": {
            "diameter_breakpoints_liquid_m": [0.5, 0.1]}})
        assert cfg.optimization.diameter_breakpoints.liquid_m == \
            default.optimization.diameter_breakpoints.liquid_m

    def test_dict_without_values_ignored(self):
        default = GridConfig()
        cfg = GridConfig.from_dict({"optimization": {
            "diameter_breakpoints_gas_m": {"diameters": [0.1]}}})
        assert cfg.optimization.diameter_breakpoints.gas_m == \
            default.optimization.diameter_breakpoints.gas_m


class TestRecursiveUpdateValuesPass:

    def test_values_list_is_not_assigned(self):
        """A 'values' list must be consumed by the parent, not assigned."""
        @dataclass
        class _HasValues:
            values: list = None

        obj = _HasValues(values=[1, 2, 3])
        _recursive_update(obj, {"values": [9, 9]})
        assert obj.values == [1, 2, 3]
