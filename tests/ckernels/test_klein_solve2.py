# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Fused ``sgu_klein_solve2`` against the staged shims it replaces.

The fused driver runs the same three kernels on the same buffers in the same
order; the staging it removes was copies, not arithmetic. So parity here is
exact rather than approximate, for the reason it is exact in
``test_klein_solve1``: a tolerance would hide a real divergence.

What the staged path materialized in Python and handed straight back was the
residual Hessian, which no Python caller ever read. Asserting on the second-order
blocks is what licenses keeping it native.
"""

from __future__ import annotations

import numpy as np
import pytest

from SymbolicDSGE._ckernels.core import (
    bicomplex_hessian,
    klein_preprocess,
    klein_solve1,
    second_order,
    sgu_klein_solve2,
)
from SymbolicDSGE.core import parse_config, compile_model
from SymbolicDSGE.core.resolvers import resolve_ss_seed, shock_covariance

# The three (n_var, n_state, n_ctrl, n_exog) shapes test_klein_solve1 covers.
MODELS = ["rbc_second_order", "test", "post82"]

OUTPUTS = (
    "ss",
    "f",
    "p",
    "stab",
    "eig",
    "gxx",
    "hxx",
    "gxu",
    "hxu",
    "guu",
    "huu",
    "gss",
    "hss",
    "A",
    "B",
)


def _model(path):
    model = parse_config(path)
    compiled = compile_model(model)
    calib = model.calibration.parameters
    par = np.array([float(calib[p]) for p in compiled.calib_params], dtype=np.float64)
    seed = resolve_ss_seed(model, compiled.layout)
    Q = shock_covariance(model)
    return model, compiled, par, seed, Q


def _staged(compiled, par, seed, Q):
    """The call sequence ``_solve_second_order`` ran before it was fused."""
    addr = compiled.construct_objective_cfunc().address
    bc_addr = compiled.construct_objective_cfunc_bicomplex().address
    n_eq = len(compiled.var_names)
    n_state = compiled.n_state

    _, ss, f, p, stab, eig, A, B = klein_solve1(
        addr, seed, par, compiled._incidence, n_state, compiled.n_exog
    )
    # The second-order stage takes the pencil, which the fused solve keeps
    # internal, so the staged reference rebuilds it at the same steady state.
    a, b, _, _ = klein_preprocess(addr, ss, par, n_eq, compiled.n_exog)
    f_xx = bicomplex_hessian(bc_addr, ss, par, compiled.n_exog, n_eq)
    blocks = second_order(a, b, f_xx, f, p, B, Q, n_state)
    return (ss, f, p, stab, eig, *blocks, A, B)


def _assert_same(got, want):
    for name, g, w in zip(OUTPUTS, got, want):
        if name == "stab":
            assert g == w
        else:
            np.testing.assert_array_equal(g, w, err_msg=name)


@pytest.mark.parametrize("model_path", MODELS, indirect=True)
def test_matches_the_staged_shims_exactly(model_path):
    _, compiled, par, seed, Q = _model(model_path)

    _, *got = sgu_klein_solve2(
        compiled.construct_objective_cfunc().address,
        compiled.construct_objective_cfunc_bicomplex().address,
        seed,
        par,
        Q,
        compiled._incidence,
        compiled.n_state,
        compiled.n_exog,
    )

    _assert_same(got, _staged(compiled, par, seed, Q))


@pytest.mark.parametrize("model_path", MODELS, indirect=True)
def test_python_wrapper_carries_the_native_outputs(model_path):
    """``sgu_solve`` must hand back the tensors and state space it was given."""
    from SymbolicDSGE.core.solver_backend import sgu_solve

    model, compiled, par, seed, Q = _model(model_path)
    pert = sgu_solve(model, compiled, par, seed)

    assert pert.order == 2
    got = (
        pert.steady_state,
        pert.f,
        pert.p,
        pert.stab,
        pert.eig,
        pert.gxx,
        pert.hxx,
        pert.gxu,
        pert.hxu,
        pert.guu,
        pert.huu,
        pert.gss,
        pert.hss,
        pert.A,
        pert.B,
    )
    _assert_same(got, _staged(compiled, par, seed, Q))


@pytest.mark.parametrize("model_path", MODELS, indirect=True)
def test_first_order_block_matches_the_first_order_solve(model_path):
    """The second-order solve must not perturb the first order it is built on."""
    _, compiled, par, seed, Q = _model(model_path)

    _, ss1, f1, p1, stab1, eig1, A1, B1 = klein_solve1(
        compiled.construct_objective_cfunc().address,
        seed,
        par,
        compiled._incidence,
        compiled.n_state,
        compiled.n_exog,
    )
    second = sgu_klein_solve2(
        compiled.construct_objective_cfunc().address,
        compiled.construct_objective_cfunc_bicomplex().address,
        seed,
        par,
        Q,
        compiled._incidence,
        compiled.n_state,
        compiled.n_exog,
    )
    ss2, f2, p2, stab2, eig2 = second[1:6]
    A2, B2 = second[-2:]

    assert stab2 == stab1
    for name, g, w in (
        ("ss", ss2, ss1),
        ("f", f2, f1),
        ("p", p2, p1),
        ("eig", eig2, eig1),
        ("A", A2, A1),
        ("B", B2, B1),
    ):
        np.testing.assert_array_equal(g, w, err_msg=name)


def test_rejects_a_covariance_of_the_wrong_shape(post82_test_model_path):
    """Q is read at (n_exog, n_exog); a mismatch would walk off its buffer. A
    singular Q is not rejected: the risk correction integrates against the
    covariance rather than factoring it, so a zero Q simply means no risk."""
    _, compiled, par, seed, Q = _model(post82_test_model_path)

    with pytest.raises(ValueError, match=r"shape \(n_exog, n_exog\)"):
        sgu_klein_solve2(
            compiled.construct_objective_cfunc().address,
            compiled.construct_objective_cfunc_bicomplex().address,
            seed,
            par,
            np.eye(compiled.n_exog + 1),
            compiled._incidence,
            compiled.n_state,
            compiled.n_exog,
        )
