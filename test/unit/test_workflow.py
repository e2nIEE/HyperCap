"""Tests for hypercap.workflow — build_quality_report, diagnose_nan_inf."""
from __future__ import annotations

import pytest
import pyomo.environ as pyo
from unittest.mock import MagicMock

from hypercap.workflow import build_quality_report, diagnose_nan_inf


# ══════════════════════════════════════════════════════════════
# build_quality_report
# ══════════════════════════════════════════════════════════════

class TestBuildQualityReport:

    def _make_model_with_objective(self, obj_value=42.0):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(initialize=1.0)
        m.obj = pyo.Objective(expr=m.x * obj_value)
        return m

    def _make_model_with_constraint(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(initialize=5.0)
        m.obj = pyo.Objective(expr=m.x)
        m.c = pyo.Constraint(expr=m.x >= 3.0)
        return m

    def _make_model_with_violation(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(initialize=1.0)
        m.obj = pyo.Objective(expr=m.x)
        # x=1 but constraint says x >= 3
        m.c = pyo.Constraint(expr=m.x >= 3.0)
        return m

    def _make_results(self):
        results = MagicMock()
        results.solver.status = "ok"
        results.solver.termination_condition = "optimal"
        results.solver.message = "Solver finished"
        results.solver.iterations = 10
        results.solver.time = 5.0
        return results

    def test_returns_dict(self):
        m = self._make_model_with_objective()
        r = self._make_results()
        report = build_quality_report(m, r)
        assert isinstance(report, dict)

    def test_solver_status(self):
        m = self._make_model_with_objective()
        r = self._make_results()
        report = build_quality_report(m, r)
        assert report["solver_status"] == "ok"

    def test_termination_condition(self):
        m = self._make_model_with_objective()
        r = self._make_results()
        report = build_quality_report(m, r)
        assert report["termination_condition"] == "optimal"

    def test_solver_message(self):
        m = self._make_model_with_objective()
        r = self._make_results()
        report = build_quality_report(m, r)
        assert report["solver_message"] == "Solver finished"

    def test_iterations(self):
        m = self._make_model_with_objective()
        r = self._make_results()
        report = build_quality_report(m, r)
        assert report["iterations"] == 10

    def test_solver_time(self):
        m = self._make_model_with_objective()
        r = self._make_results()
        report = build_quality_report(m, r)
        assert report["solver_time_sec"] == 5.0

    def test_objectives(self):
        m = self._make_model_with_objective(obj_value=42.0)
        r = self._make_results()
        report = build_quality_report(m, r)
        assert "obj" in report["objectives"]
        assert report["objectives"]["obj"] == pytest.approx(42.0)

    def test_num_violated_constraints_zero(self):
        m = self._make_model_with_constraint()  # x=5 >= 3 → no violation
        r = self._make_results()
        report = build_quality_report(m, r)
        assert report["num_violated_constraints"] == 0

    def test_num_violated_constraints_with_violation(self):
        m = self._make_model_with_violation()  # x=1 >= 3 → violation
        r = self._make_results()
        report = build_quality_report(m, r)
        assert report["num_violated_constraints"] == 1
        assert len(report["violations_sample"]) == 1
        assert report["violations_sample"][0]["type"] == "below_lower"

    def test_max_violations_limit(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(initialize=0.0)
        m.obj = pyo.Objective(expr=m.x)
        # Create 3 violated constraints
        m.c1 = pyo.Constraint(expr=m.x >= 1.0)
        m.c2 = pyo.Constraint(expr=m.x >= 2.0)
        m.c3 = pyo.Constraint(expr=m.x >= 3.0)
        r = self._make_results()
        report = build_quality_report(m, r, max_violations=2)
        assert report["num_violated_constraints"] == 3
        assert len(report["violations_sample"]) == 2  # limited to max_violations

    def test_variables_sample(self):
        m = self._make_model_with_objective()
        r = self._make_results()
        report = build_quality_report(m, r)
        assert "variables_sample" in report
        assert len(report["variables_sample"]) > 0

    def test_variables_sample_limit_20(self):
        m = pyo.ConcreteModel()
        m.obj = pyo.Objective(expr=0)
        m.x = pyo.Var(range(30), initialize=1.0)
        r = self._make_results()
        report = build_quality_report(m, r)
        assert len(report["variables_sample"]) <= 20

    def test_coefficient_range_basic(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var([1, 2], initialize=1.0)
        m.obj = pyo.Objective(expr=m.x[1])
        m.c = pyo.Constraint(expr=1e-2 * m.x[1] + 1e3 * m.x[2] <= 5.0)
        report = build_quality_report(m, self._make_results())
        cr = report["coefficient_range"]
        assert cr["min_abs_coefficient"] == pytest.approx(1e-2)
        assert cr["max_abs_coefficient"] == pytest.approx(1e3)
        assert cr["range_ratio"] == pytest.approx(1e5)
        assert cr["n_coefficients"] == 2
        assert cr["n_rows"] == 1
        assert cr["n_rows_skipped"] == 0

    def test_coefficient_range_quadratic_and_rhs(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var([1, 2], initialize=0.5, bounds=(0, 1))
        m.y = pyo.Var(initialize=0.5, bounds=(0, 1))
        m.obj = pyo.Objective(expr=m.x[1])
        # bilinear perspective-style row plus a tiny RHS
        m.persp = pyo.Constraint(expr=m.x[1] ** 2 <= m.x[2] * m.y)
        m.tiny = pyo.Constraint(expr=1e-8 * m.x[1] <= m.x[2])
        report = build_quality_report(m, self._make_results())
        cr = report["coefficient_range"]
        # 1e-8 linear + 1.0 quadratic (x1*x2 after expansion)
        assert cr["min_abs_coefficient"] == pytest.approx(1e-8)
        assert cr["max_abs_coefficient"] == pytest.approx(1.0)
        assert cr["n_rows"] == 2

    def test_coefficient_range_no_constraints(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(initialize=1.0)
        m.obj = pyo.Objective(expr=m.x)
        report = build_quality_report(m, self._make_results())
        cr = report["coefficient_range"]
        assert cr["min_abs_coefficient"] is None
        assert cr["max_abs_coefficient"] is None
        assert cr["range_ratio"] is None
        assert cr["n_rows"] == 0


# ══════════════════════════════════════════════════════════════
# diagnose_nan_inf
# ══════════════════════════════════════════════════════════════

class TestDiagnoseNanInf:

    def test_clean_model_no_warnings(self, caplog):
        import logging
        m = pyo.ConcreteModel()
        m.x = pyo.Param(initialize=1.0)
        m.y = pyo.Expression(expr=2.0)
        with caplog.at_level(logging.INFO, logger="hypercap.workflow"):
            diagnose_nan_inf(m)
        # Should find no NaN/Inf
        assert "No NaN/Inf found." in caplog.text

    def test_nan_param_warns(self, caplog):
        import logging
        m = pyo.ConcreteModel()
        m.bad = pyo.Param(initialize=float("nan"))
        with caplog.at_level(logging.WARNING, logger="hypercap.workflow"):
            diagnose_nan_inf(m)
        assert "NaN" in caplog.text or "PARAM" in caplog.text

    def test_inf_expression_warns(self, caplog):
        import logging
        m = pyo.ConcreteModel()
        m.bad = pyo.Expression(expr=float("inf"))
        with caplog.at_level(logging.WARNING, logger="hypercap.workflow"):
            diagnose_nan_inf(m)
        assert "EXPR" in caplog.text or "NaN" in caplog.text

    def test_does_not_raise(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Param(initialize=5.0)
        diagnose_nan_inf(m)  # should not raise
