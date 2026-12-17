# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ctypes

import numpy as np
import pytest
import sympy as sp

from SymbolicDSGE._symbolic_printers import (
    BicomplexOps,
    C128Ops,
    ConstraintLayout,
    MeasurementLayout,
    ResidualLayout,
    build_cfunc,
    build_constraint_cfunc,
    build_measurement_cfunc,
)
from _residual_call import residual_caller

C = np.complex128
# A value no evaluation produces: still there after a call, the cfunc never
# wrote its output (#716).
SENTINEL = 12345.0


def test_residual_printer_matches_sympy_values() -> None:
    cur_x, cur_y, beta = sp.symbols("cur_x cur_y beta")
    layout = ResidualLayout(
        slot={"cur_x": ("cur", 0), "cur_y": ("cur", 1), "beta": ("par", 0)},
        n_var=2,
        n_par=1,
        n_exog=0,
    )
    exprs = [
        sp.exp(cur_x) + beta * cur_y**2 - 1 / (1 + cur_x),
        sp.log(cur_y) + sp.sqrt(cur_x),
    ]

    fn = residual_caller(exprs, layout)
    cur = np.array([1.2 + 0.1j, 0.7 - 0.05j], dtype=C)
    par = np.array([0.8 + 0.0j], dtype=C)
    got = fn(np.zeros(2, dtype=C), cur, np.zeros(2, dtype=C), np.zeros(0, dtype=C), par)

    ref = sp.lambdify((cur_x, cur_y, beta), exprs, "numpy")
    want = np.asarray(ref(cur[0], cur[1], par[0]), dtype=C)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_residual_printer_build_cfunc_compiles_bicomplex() -> None:
    fwd_x, cur_x, beta = sp.symbols("fwd_x cur_x beta")
    layout = ResidualLayout(
        slot={
            "fwd_x": ("fwd", 0),
            "cur_x": ("cur", 0),
            "beta": ("par", 0),
        },
        n_var=1,
        n_par=1,
        n_exog=0,
    )

    cf = build_cfunc([beta * sp.exp(fwd_x) + cur_x**2], layout, BicomplexOps())

    assert isinstance(cf.address, int) and cf.address != 0


def test_measurement_layout_normalizes_observables(compiled_test) -> None:
    layout = MeasurementLayout.from_compiled(compiled_test, ["Rate", "Infl"])

    assert layout.observable_indices == (0, 1)
    assert layout.n_expr == compiled_test.n_obs
    assert layout.n_var == compiled_test.n_var
    assert layout.n_par == compiled_test.n_par
    for i, name in enumerate(compiled_test.var_names):
        assert layout.slot[f"cur_{name}"] == ("vars", i)
    for j, param in enumerate(compiled_test.calib_params):
        assert layout.slot[param] == ("par", j)


def test_measurement_cfunc_writes_outputs() -> None:
    beta = sp.Symbol("beta")
    cur_x, cur_y = sp.symbols("cur_x cur_y")
    layout = MeasurementLayout(
        slot={"cur_x": ("vars", 0), "cur_y": ("vars", 1), "beta": ("par", 0)},
        n_var=2,
        n_par=1,
        n_obs=2,
    )
    exprs = [
        cur_x + beta * cur_y,
        sp.exp(cur_y) + sp.sqrt(cur_x**2),
    ]

    cf = build_measurement_cfunc(exprs, layout)
    state = np.array([1.25, 0.4], dtype=np.float64)
    params = np.array([0.75], dtype=np.float64)
    out = np.empty(2, dtype=np.float64)

    ptr = ctypes.POINTER(ctypes.c_double)
    cf.ctypes(
        state.ctypes.data_as(ptr),
        params.ctypes.data_as(ptr),
        out.ctypes.data_as(ptr),
    )

    expected = np.array(
        [
            state[0] + params[0] * state[1],
            np.exp(state[1]) + np.sqrt(state[0] ** 2),
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


def _f64_call(cf, *inputs, n_out):
    ptr = ctypes.POINTER(ctypes.c_double)
    bufs = [np.ascontiguousarray(a, dtype=np.float64) for a in inputs]
    out = np.full(n_out, SENTINEL, dtype=np.float64)
    cf.ctypes(*(b.ctypes.data_as(ptr) for b in bufs), out.ctypes.data_as(ptr))
    return out


_X, _BETA = sp.symbols("cur_x beta")


@pytest.mark.parametrize(
    ("ops", "expr", "x"),
    [
        (C128Ops(), _BETA / _X, [0.0]),
        (BicomplexOps(), _BETA / _X, [0.0, 0.0]),
        (BicomplexOps(), sp.log(_X), [0.0, 0.0]),
        (BicomplexOps(), sp.sqrt(_X), [-1.0, 0.0]),
    ],
    ids=["c128-div", "bicomplex-div", "bicomplex-log", "bicomplex-sqrt"],
)
def test_residual_cfunc_writes_at_a_singular_point(ops, expr, x) -> None:
    layout = ResidualLayout(
        slot={"cur_x": ("cur", 0), "beta": ("par", 0)}, n_var=1, n_par=1, n_exog=0
    )
    cf = build_cfunc([expr], layout, ops)
    w = ops.elems_per_var
    cur = np.array(x, dtype=C)
    par = np.array([0.8] + [0.0] * (w - 1), dtype=C)
    zeros = np.zeros(w, dtype=C)
    out = np.full(w, SENTINEL, dtype=C)
    ptr = ctypes.POINTER(ctypes.c_double)
    bufs = [zeros, cur, zeros, np.zeros(0, dtype=C), par]
    cf.ctypes(*(b.ctypes.data_as(ptr) for b in bufs), out.ctypes.data_as(ptr))

    assert not np.isin(out, SENTINEL).any()
    assert not np.isfinite(out).all()


def test_measurement_cfunc_writes_at_a_zero_divisor() -> None:
    layout = MeasurementLayout(
        slot={"cur_x": ("vars", 0), "cur_y": ("vars", 1)}, n_var=2, n_par=0, n_obs=1
    )
    cf = build_measurement_cfunc([sp.sympify("cur_x / cur_y")], layout)
    out = _f64_call(cf, [1.0, 0.0], np.zeros(0), n_out=1)

    assert out[0] == np.inf


def test_constraint_cfunc_writes_at_a_zero_divisor() -> None:
    layout = ConstraintLayout(
        slot={"cur_x": ("cur", 0), "cur_y": ("cur", 1)},
        n_var=2,
        n_par=0,
        constraint_names=("ratio",),
    )
    ratio = sp.sympify("cur_x / cur_y")
    cf, _ = build_constraint_cfunc([ratio >= 1, ratio < 1], layout)
    out = _f64_call(cf, [1.0, 0.0], np.zeros(0), n_out=2)

    assert not np.isin(out, SENTINEL).any()
    assert not np.isfinite(out).all()
