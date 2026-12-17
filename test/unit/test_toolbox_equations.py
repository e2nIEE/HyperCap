"""Tests for hypercap.toolbox.equations — pure math functions."""
from __future__ import annotations

import math
import numpy as np
import pytest

from hypercap.toolbox.equations import (
    nikuradse_lambda_fully_rough,
    max_velocity_from_dp_per_m,
    max_velocity_from_dp2_per_m_gas,
    pipe_capacity_mw,
    gas_pipe_chemical_power_mw,
    electrical_capacity_mw,
    _gas_pipe_capacity,
)


# ══════════════════════════════════════════════════════════════
# nikuradse_lambda_fully_rough
# ══════════════════════════════════════════════════════════════

class TestNikuradse:

    def test_typical_values(self):
        # d=0.1 m, k=0.1 mm → k/d = 1e-3
        lam = nikuradse_lambda_fully_rough(0.1, 0.1)
        expected = 1.0 / ((-2.0 * math.log10((1e-3) / 3.71)) ** 2)
        assert lam == pytest.approx(expected, rel=1e-9)

    def test_returns_float(self):
        assert isinstance(nikuradse_lambda_fully_rough(0.1, 0.1), float)

    def test_zero_diameter(self):
        assert nikuradse_lambda_fully_rough(0.0, 0.1) == 0.0

    def test_negative_diameter(self):
        assert nikuradse_lambda_fully_rough(-0.1, 0.1) == 0.0

    def test_zero_roughness(self):
        assert nikuradse_lambda_fully_rough(0.1, 0.0) == 0.0

    def test_negative_roughness(self):
        assert nikuradse_lambda_fully_rough(0.1, -1.0) == 0.0

    def test_string_inputs_handled(self):
        # Should not raise; returns a valid float
        result = nikuradse_lambda_fully_rough("0.1", "0.1")
        assert isinstance(result, float)
        assert result > 0

    def test_invalid_string_returns_zero(self):
        assert nikuradse_lambda_fully_rough("abc", 0.1) == 0.0

    def test_large_diameter_small_friction(self):
        lam_big = nikuradse_lambda_fully_rough(1.0, 0.01)
        lam_small = nikuradse_lambda_fully_rough(0.02, 0.1)
        # Larger, smoother pipe → lower friction factor
        assert lam_big < lam_small


# ══════════════════════════════════════════════════════════════
# max_velocity_from_dp_per_m
# ══════════════════════════════════════════════════════════════

class TestMaxVelocityFromDpPerM:

    def test_returns_positive_float(self):
        v = max_velocity_from_dp_per_m(250.0, 0.1, 980.0, 0.001, 0.1)
        assert v is not None
        assert isinstance(v, float)
        assert v > 0

    def test_laminar_only_regime(self):
        # Very high viscosity, small diameter → laminar
        # b = 32 * eta / d^2, v = dpL / b
        d, eta, dpL = 0.001, 1.0, 100.0
        b = 32.0 * eta / (d ** 2)
        expected = dpL / b
        # Make 'a' negligible by using zero roughness
        v = max_velocity_from_dp_per_m(dpL, d, 1000.0, eta, 0.0)
        assert v == pytest.approx(expected, rel=1e-6)

    def test_zero_diameter_returns_zero(self):
        assert max_velocity_from_dp_per_m(250.0, 0.0, 980.0, 0.001, 0.1) == 0

    def test_zero_density_returns_zero(self):
        assert max_velocity_from_dp_per_m(250.0, 0.1, 0.0, 0.001, 0.1) == 0

    def test_zero_viscosity_returns_zero(self):
        assert max_velocity_from_dp_per_m(250.0, 0.1, 980.0, 0.0, 0.1) == 0

    def test_zero_dp_returns_zero(self):
        assert max_velocity_from_dp_per_m(0.0, 0.1, 980.0, 0.001, 0.1) == 0

    def test_negative_inputs_return_zero(self):
        assert max_velocity_from_dp_per_m(-250.0, 0.1, 980.0, 0.001, 0.1) == 0
        assert max_velocity_from_dp_per_m(250.0, -0.1, 980.0, 0.001, 0.1) == 0

    def test_larger_diameter_higher_velocity(self):
        # With same dp/L, larger pipe → higher velocity
        v_small = max_velocity_from_dp_per_m(250.0, 0.05, 980.0, 0.001, 0.1)
        v_large = max_velocity_from_dp_per_m(250.0, 0.20, 980.0, 0.001, 0.1)
        assert v_large > v_small


# ══════════════════════════════════════════════════════════════
# max_velocity_from_dp2_per_m_gas
# ══════════════════════════════════════════════════════════════

class TestMaxVelocityFromDp2PerMGas:

    def test_scalar_input_returns_scalar(self):
        v = max_velocity_from_dp2_per_m_gas(0.005, 0.1, 0.72, 0.1, 0.95, 518.0, 293.15)
        assert np.isscalar(v) or v.shape == ()
        assert float(v) > 0

    def test_array_input(self):
        d = np.array([0.05, 0.1, 0.2])
        rho = np.array([0.72, 0.72, 0.72])
        k = np.array([0.1, 0.1, 0.1])
        v = max_velocity_from_dp2_per_m_gas(0.005, d, rho, k, 0.95, 518.0, 293.15)
        assert v.shape == (3,)
        assert np.all(v > 0)

    def test_larger_diameter_higher_velocity(self):
        v_small = float(max_velocity_from_dp2_per_m_gas(0.005, 0.05, 0.72, 0.1, 0.95, 518.0, 293.15))
        v_large = float(max_velocity_from_dp2_per_m_gas(0.005, 0.20, 0.72, 0.1, 0.95, 518.0, 293.15))
        assert v_large > v_small

    def test_zero_diameter_returns_zero(self):
        v = float(max_velocity_from_dp2_per_m_gas(0.005, 0.0, 0.72, 0.1, 0.95, 518.0, 293.15))
        assert v == 0.0

    def test_zero_rho_returns_zero(self):
        v = float(max_velocity_from_dp2_per_m_gas(0.005, 0.1, 0.0, 0.1, 0.95, 518.0, 293.15))
        assert v == 0.0


# ══════════════════════════════════════════════════════════════
# pipe_capacity_mw
# ══════════════════════════════════════════════════════════════

class TestPipeCapacityMw:

    def test_typical_values(self):
        # d=0.1, rho=980, cp=4.18 kJ/kgK, dT=30, v=2 m/s
        cap = pipe_capacity_mw(0.1, 980.0, 4.18, 30.0, 2.0)
        assert cap > 0
        # A = pi * 0.01 / 4, m_dot = 980 * A * 2
        A = math.pi * 0.01 / 4
        m_dot = 980 * A * 2
        expected = m_dot * 4180 * 30 / 1e6
        assert cap == pytest.approx(expected, rel=1e-9)

    def test_zero_diameter(self):
        assert pipe_capacity_mw(0.0, 980.0, 4.18, 30.0, 2.0) == 0

    def test_zero_velocity(self):
        assert pipe_capacity_mw(0.1, 980.0, 4.18, 30.0, 0.0) == 0

    def test_zero_delta_t(self):
        assert pipe_capacity_mw(0.1, 980.0, 4.18, 0.0, 2.0) == 0

    def test_negative_inputs_return_zero(self):
        assert pipe_capacity_mw(-0.1, 980.0, 4.18, 30.0, 2.0) == 0
        assert pipe_capacity_mw(0.1, -980.0, 4.18, 30.0, 2.0) == 0
        assert pipe_capacity_mw(0.1, 980.0, -4.18, 30.0, 2.0) == 0

    def test_invalid_input_returns_none(self):
        assert pipe_capacity_mw("abc", 980.0, 4.18, 30.0, 2.0) is None

    def test_scales_with_velocity(self):
        cap1 = pipe_capacity_mw(0.1, 980.0, 4.18, 30.0, 1.0)
        cap2 = pipe_capacity_mw(0.1, 980.0, 4.18, 30.0, 2.0)
        assert cap2 == pytest.approx(2 * cap1, rel=1e-9)


# ══════════════════════════════════════════════════════════════
# gas_pipe_chemical_power_mw
# ══════════════════════════════════════════════════════════════

class TestGasPipeChemicalPowerMw:

    def test_typical_values(self):
        # d=0.1, rho=0.72, v=10, lhv=50e6 J/kg
        power = gas_pipe_chemical_power_mw(0.1, 0.72, 10.0, 50.0e6)
        assert power > 0
        A = math.pi * 0.01 / 4
        m_dot = 0.72 * A * 10
        expected = m_dot * 50e6 / 1e6
        assert power == pytest.approx(expected, rel=1e-9)

    def test_zero_diameter(self):
        assert gas_pipe_chemical_power_mw(0.0, 0.72, 10.0, 50.0e6) == 0.0

    def test_zero_velocity(self):
        assert gas_pipe_chemical_power_mw(0.1, 0.72, 0.0, 50.0e6) == 0.0

    def test_zero_rho(self):
        assert gas_pipe_chemical_power_mw(0.1, 0.0, 10.0, 50.0e6) == 0.0

    def test_zero_lhv(self):
        assert gas_pipe_chemical_power_mw(0.1, 0.72, 10.0, 0.0e6) == 0.0

    def test_negative_inputs(self):
        assert gas_pipe_chemical_power_mw(-0.1, 0.72, 10.0, 50.0e6) == 0.0
        assert gas_pipe_chemical_power_mw(0.1, 0.72, -10.0, 50.0e6) == 0.0

    def test_invalid_returns_none(self):
        assert gas_pipe_chemical_power_mw("abc", 0.72, 10.0, 50.0e6) is None

    def test_scales_with_velocity(self):
        p1 = gas_pipe_chemical_power_mw(0.1, 0.72, 5.0, 50.0e6)
        p2 = gas_pipe_chemical_power_mw(0.1, 0.72, 10.0, 50.0e6)
        assert p2 == pytest.approx(2 * p1, rel=1e-9)


# ══════════════════════════════════════════════════════════════
# electrical_capacity_mw
# ══════════════════════════════════════════════════════════════

class TestElectricalCapacityMw:

    def test_typical_values(self):
        # I=0.35 kA, V=20 kV
        cap = electrical_capacity_mw(0.35, 20.0)
        assert cap == pytest.approx(math.sqrt(3) * 0.35 * 20.0)

    def test_with_power_factor(self):
        cap = electrical_capacity_mw(0.35, 20.0, 0.9)
        assert cap == pytest.approx(math.sqrt(3) * 0.35 * 20.0 * 0.9)

    def test_none_inputs(self):
        assert electrical_capacity_mw(None, 20.0) is None
        assert electrical_capacity_mw(0.35, None) is None

    def test_invalid_returns_none(self):
        assert electrical_capacity_mw("abc", 20.0) is None

    def test_zero_current(self):
        assert electrical_capacity_mw(0.0, 20.0) == 0.0


# ══════════════════════════════════════════════════════════════
# _gas_pipe_capacity (private, uses cfg)
# ══════════════════════════════════════════════════════════════

class TestGasPipeCapacityPrivate:

    @pytest.fixture
    def cfg(self):
        from dataclasses import dataclass, field

        @dataclass
        class MockGas:
            max_dp2_per_m_bar2: float = 0.005
            compressibility_factor: float = 0.95
            specific_gas_constant_J_per_kgK: float = 518.0

        @dataclass
        class MockLiquid:
            rel_press_limit_Pa_per_m: float = 250.0

        @dataclass
        class MockHydraulic:
            max_flow_velocity_m_per_s: float = 20.0
            liquid: MockLiquid = field(default_factory=MockLiquid)
            gas: MockGas = field(default_factory=MockGas)

        @dataclass
        class MockCfg:
            hydraulic: MockHydraulic = field(default_factory=MockHydraulic)

            @property
            def MAX_DP2_PER_M_BAR2(self):
                return self.hydraulic.gas.max_dp2_per_m_bar2

            @property
            def Z(self):
                return self.hydraulic.gas.compressibility_factor

            @property
            def R_GAS(self):
                return self.hydraulic.gas.specific_gas_constant_J_per_kgK

        return MockCfg()

    def test_typical_gas_pipe(self, cfg):
        data = {
            "pipe_diameter_expanded_m": 0.1,
            "rho": 0.72,
            "lhv": 50.0e6,
            "pipe_friction_mm": 0.1,
            "tfluid_k": 293.15,
        }
        cap = _gas_pipe_capacity(data, cfg)
        assert cap > 0

    def test_zero_diameter(self, cfg):
        data = {"pipe_diameter_expanded_m": 0.0, "rho": 0.72, "lhv": 50.0e6}
        assert _gas_pipe_capacity(data, cfg) == 0.0

    def test_negative_diameter(self, cfg):
        data = {"pipe_diameter_expanded_m": -0.1, "rho": 0.72, "lhv": 50.0e6}
        assert _gas_pipe_capacity(data, cfg) == 0.0
