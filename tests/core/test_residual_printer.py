# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Tests for the c128 residual printer.

The tests cover operation breadth, complex step derivative correctness, real
model value parity, Klein linearization parity, and cfunc compilation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from SymbolicDSGE.core import parse_config, compile_model
from SymbolicDSGE._ckernels.core import klein_preprocess, residual_eval
from _oracles.core import _approximate_system_numeric
from SymbolicDSGE._symbolic_printers import ResidualLayout, build_cfunc
from _residual_call import residual_caller

C = np.complex128


def _run_expr(expr: sp.Expr, order: list[sp.Symbol]):
    slot = {s.name: ("cur", i) for i, s in enumerate(order)}
    layout = ResidualLayout(slot=slot, n_var=len(order), n_par=0, n_exog=0)
    fn = residual_caller([expr], layout)
    ref = sp.lambdify(order, expr, "numpy")

    def run(values: tuple[complex, ...]) -> tuple[complex, complex]:
        cur = np.array(values, dtype=C)
        out = fn(
            np.zeros(len(order), C),
            cur,
            np.zeros(len(order), C),
            np.zeros(0, C),
            np.zeros(0, C),
        )
        return complex(out[0]), complex(ref(*values))

    return run


def test_expr_value_parity():
    x, y = sp.symbols("x y")
    exprs = [
        x + y,
        x - y,
        -x,
        x * y,
        x / y,
        2 * x + 3 * y,
        x - 2 * y,
        sp.Rational(3, 2) * x * y,
        x**2,
        x**3,
        x**5,
        x**-1,
        x**-2,
        sp.sqrt(x),
        x ** sp.Rational(5, 2),
        x ** sp.Rational(-1, 2),
        sp.exp(x),
        sp.log(x),
        sp.exp(x) * y - x**2,
        x**y,  # symbolic exponent -> cpow
        (x + y) ** 2,  # compound base -> bound to a temp
        1 / (1 + x**2),
    ]
    rng = np.random.default_rng(0)
    for expr in exprs:
        run = _run_expr(expr, [x, y])
        for _ in range(15):
            # Positive real dominant inputs keep log and sqrt on the principal branch.
            vals = (
                rng.uniform(0.5, 2.0) + 1j * rng.uniform(-0.3, 0.3),
                rng.uniform(0.5, 2.0) + 1j * rng.uniform(-0.3, 0.3),
            )
            got, want = run(vals)
            np.testing.assert_allclose(
                got, want, rtol=1e-9, atol=1e-11, err_msg=str(expr)
            )


@pytest.mark.parametrize(
    "expr_factory,analytic",
    [
        (lambda x: x**2, lambda v: 2 * v),
        (lambda x: x**3, lambda v: 3 * v**2),
        (lambda x: 1 / x, lambda v: -1 / v**2),
    ],
)
def test_ipow_complex_step_correct_for_negative_base(expr_factory, analytic):
    # Repeated multiply integer powers give the correct complex step derivative
    # even where a negative base would hit the branch cut under `**`.
    x = sp.Symbol("x")
    layout = ResidualLayout(slot={"x": ("cur", 0)}, n_var=1, n_par=0, n_exog=0)
    fn = residual_caller([expr_factory(x)], layout)
    v0, h = -0.7, 1e-100
    out = fn(
        np.zeros(1, C),
        np.array([v0 + 1j * h], dtype=C),
        np.zeros(1, C),
        np.zeros(0, C),
        np.zeros(0, C),
    )
    assert out[0].imag / h == pytest.approx(analytic(v0), rel=1e-10)


def _compiled(path: Path):
    model = parse_config(path)
    return model, compile_model(model)


def _param_vector(config, compiled, dtype):
    return np.fromiter(
        config.calibration.parameters.values(), dtype=dtype, count=compiled.n_par
    )


@pytest.mark.parametrize("model_path", ["test", "post82"], indirect=True)
def test_printer_matches_reference_residual_values(model_path):
    model, compiled = _compiled(model_path)
    layout = ResidualLayout.from_compiled(compiled)
    fn = residual_caller(compiled.objective_eqs, layout)
    par = _param_vector(model, compiled, C)

    rng = np.random.default_rng(1)
    n = layout.n_var
    for _ in range(10):
        fwd = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(C)
        cur = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(C)
        prev = np.zeros_like(cur)
        eps = np.zeros(layout.n_exog, C)
        got = fn(fwd, cur, prev, eps, par)
        want = residual_eval(
            compiled.construct_objective_cfunc().address,
            fwd,
            cur,
            prev,
            eps,
            par,
            len(compiled.objective_eqs),
        )
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("model_path", ["test", "post82"], indirect=True)
def test_printer_linearization_matches_reference(model_path):
    model, compiled = _compiled(model_path)
    layout = ResidualLayout.from_compiled(compiled)
    fn = residual_caller(compiled.objective_eqs, layout)

    ss = np.zeros(layout.n_var, dtype=np.float64)
    par = _param_vector(model, compiled, np.float64)

    # Native cfunc linearization (klein_preproc complex-step) is the reference;
    # the same cfunc complex-stepped through the oracle must match.
    a_ref, b_ref, c_ref, d_ref = klein_preprocess(
        fn.cfunc.address, ss, par, layout.n_var, layout.n_exog
    )
    a_new, b_new, c_new, d_new = _approximate_system_numeric(fn, ss, par, layout.n_exog)

    np.testing.assert_allclose(a_new, a_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(b_new, b_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(c_new, c_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(d_new, d_ref, rtol=1e-10, atol=1e-12)


def test_build_cfunc_compiles_to_address(compiled_test):
    compiled = compiled_test
    layout = ResidualLayout.from_compiled(compiled)
    cf = build_cfunc(compiled.objective_eqs, layout)
    assert isinstance(cf.address, int) and cf.address != 0
