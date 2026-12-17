# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Native steady-state solve (#248, #709): F(ss, ss) = 0 by a trust region, then Newton.

Validated against the known RBC steady state (a stronger oracle than a same-math
twin), the trivial zero steady state of a linear model, and the far seed of
#709, from which Dynare's trust region reaches the analytical steady state.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import sympy as sp

from SymbolicDSGE._ckernels.core._core import steady_state_solve
from SymbolicDSGE.core import compile_model
from SymbolicDSGE.core import parse_config
from _oracles.core import compiled_residual


@pytest.fixture(scope="module")
def rbc(parsed_rbc_so, compiled_rbc_so):
    """``(compiled, par, cfunc, residual, true_ss)`` for the levels RBC."""
    compiled = compiled_rbc_so
    calib = parsed_rbc_so.calibration.parameters
    par = np.array([float(calib[p]) for p in compiled.calib_params], dtype=np.float64)
    cf = compiled.construct_objective_cfunc()
    eq = compiled_residual(compiled)
    # The seed sizes the solve, so it spans the compiled layout: a lag aux sits
    # where its origin does, the lifted shock and tfp at 0.
    levels = {
        "k": float(calib[sp.Symbol("k_ss")]),
        "c": float(calib[sp.Symbol("c_ss")]),
    }
    true_ss = np.array(
        [levels.get(re.sub(r"_lag\d+$", "", name), 0.0) for name in compiled.var_names],
        dtype=np.float64,
    )
    return compiled, par, cf, eq, true_ss


def _perturbed(compiled, true_ss, capital, consumption, tfp):
    """A seed off the steady state, one entry per declared variable."""
    seed = true_ss.copy()
    seed[compiled.idx["k"]] *= capital
    seed[compiled.idx["c"]] *= consumption
    seed[compiled.idx["z"]] += tfp
    return seed


def _resid_norm(eq, ss, par, n_exog):
    # The steady state holds every date at the same point, with no innovation.
    point = ss.astype(np.complex128)
    r = eq(
        point,
        point,
        point,
        np.zeros(n_exog, np.complex128),
        par.astype(np.complex128),
    )
    return float(np.max(np.abs(np.real(r))))


def _model_inputs(path):
    model = parse_config(path)
    compiled = compile_model(model)
    calib = model.calibration.parameters
    par = np.array([float(calib[p]) for p in compiled.calib_params], dtype=np.float64)
    return model, compiled, par, compiled.construct_objective_cfunc()


def test_solve_rbc_from_exact_seed(rbc):
    compiled, par, cf, eq, true_ss = rbc
    ss = steady_state_solve(cf.address, true_ss.copy(), par, compiled.n_exog)
    assert _resid_norm(eq, ss, par, compiled.n_exog) < 1e-10
    # z is exactly linear -> stays at 0; k, c match the (rounded) config to ~1e-6.
    np.testing.assert_allclose(ss, true_ss, rtol=1e-6, atol=1e-8)


def test_solve_rbc_from_perturbed_seed(rbc):
    compiled, par, cf, eq, true_ss = rbc
    seed = _perturbed(compiled, true_ss, capital=1.1, consumption=0.9, tfp=0.05)
    ss = steady_state_solve(cf.address, seed, par, compiled.n_exog)
    assert _resid_norm(eq, ss, par, compiled.n_exog) < 1e-10
    np.testing.assert_allclose(ss, true_ss, rtol=1e-6, atol=1e-8)


def test_solve_far_seed_of_issue_709(rbc_multishock_test_model_path):
    # Plain Newton left the domain from here; the trust region keeps c > 0.
    model, compiled, par, cf = _model_inputs(rbc_multishock_test_model_path)
    calib = model.calibration.parameters
    seed = np.zeros(len(compiled.var_names), dtype=np.float64)
    seed[compiled.idx["k"]] = 0.001
    seed[compiled.idx["c"]] = 0.001
    ss = steady_state_solve(cf.address, seed, par, compiled.n_exog)
    np.testing.assert_allclose(
        ss[compiled.idx["k"]], float(calib[sp.Symbol("k_ss")]), rtol=1e-10
    )
    np.testing.assert_allclose(
        ss[compiled.idx["c"]], float(calib[sp.Symbol("c_ss")]), rtol=1e-10
    )


def test_solve_infeasible_seed_raises(rbc):
    # exp(z) overflows at the seed, so the residual is non-finite before any step.
    compiled, par, cf, _eq, true_ss = rbc
    seed = true_ss.copy()
    seed[compiled.idx["z"]] = 1e3
    with pytest.raises(ValueError, match="infeasible"):
        steady_state_solve(cf.address, seed, par, compiled.n_exog)


def test_solve_unit_root_off_its_seed_raises(gali_2015_test_model_path):
    # A unit root leaves the static Jacobian singular: only the exact seed clears.
    _model, compiled, par, cf = _model_inputs(gali_2015_test_model_path)
    seed = np.full(len(compiled.var_names), 0.01, dtype=np.float64)
    with pytest.raises(ValueError, match="singular"):
        steady_state_solve(cf.address, seed, par, compiled.n_exog)


@pytest.mark.parametrize("model_path", ["test", "post82"], indirect=True)
def test_solve_linear_model_zero_steady_state(model_path):
    # A (log-)linear model clears at ss = 0: seeded there, the solve takes no
    # step and returns the seed bit for bit.
    _model, compiled, par, cf = _model_inputs(model_path)
    seed = np.zeros(len(compiled.var_names), dtype=np.float64)
    ss = steady_state_solve(cf.address, seed, par, compiled.n_exog)
    np.testing.assert_array_equal(ss, seed)
