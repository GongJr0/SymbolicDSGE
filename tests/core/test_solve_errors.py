# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

# type: ignore
"""Solve failures: the class a kernel status raises and what its message carries."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from SymbolicDSGE._ckernels.core._solve_errors import SolveStatus
from SymbolicDSGE.core import parse_config, compile_model, solve_model
from SymbolicDSGE.core.solver_backend import (
    _FAILURES,
    DecisionRuleError,
    SteadyStateError,
)

MODELS = Path(__file__).resolve().parents[1] / "fixtures" / "models"

# `_classify` walks `compiled.var_names`, the canonical layout, which leads with
# the lagged variables. Gali (2015) lags y, i, nu, a, z, and p; and leads pi and y_gap.
_GALI_STATES = ("y", "i", "nu", "a", "z", "p")
_GALI_JUMPS = ("pi", "y_gap")


def _no_fixed_point_yaml() -> str:
    """A drift: the residual is a nonzero constant and its Jacobian is zero."""
    return textwrap.dedent(
        """
        name: "NO_FIXED_POINT"
        variables: [x]
        shocks:
          - e
        equations:
          model:
            drift: "x(t) = x(t-1) + 1 + e"
          observables: {}
        calibration:
          parameters:
            sig: 0.01
          shocks:
            std:
              e: sig
            corr: {}
        """
    )


def _overflowing_residual_yaml() -> str:
    """A seed that overflows the first residual evaluation."""
    return textwrap.dedent(
        """
        name: "OVERFLOWING_RESIDUAL"
        variables: [x]
        ss_seed:
          x: x_seed
        shocks:
          - e
        equations:
          model:
            growth: "x(t) = exp(x(t-1)) + e"
          observables: {}
        calibration:
          parameters:
            x_seed: 1000.0
            sig: 0.01
          shocks:
            std:
              e: sig
            corr: {}
        """
    )


def _compiled(path: Path):
    model = parse_config(path)
    return model, compile_model(model)


def _written(tmp_path: Path, name: str, spec: str):
    path = tmp_path / f"{name}.yaml"
    path.write_text(spec, encoding="utf-8")
    return _compiled(path)


def _params(config, **overrides) -> dict[str, float]:
    params = {
        str(name): float(value) for name, value in config.calibration.parameters.items()
    }
    params.update(overrides)
    return params


@pytest.fixture(scope="module")
def gali():
    return _compiled(MODELS / "gali_2015.yaml")


def test_no_stable_solution_carries_the_partition_and_the_eigenvalues(gali):
    model, compiled = gali
    with pytest.raises(DecisionRuleError) as exc:
        solve_model(
            model, compiled=compiled, parameters=_params(model, rho_a=1.8), order=1
        )

    err = exc.value
    assert err.status is SolveStatus.NO_STABLE_SOLUTION
    assert err.states == _GALI_STATES
    assert err.jumps == _GALI_JUMPS
    assert err.mixed == ()
    assert len(err.states) == compiled.n_state

    # The verdict is fewer stable roots than states, which the reported
    # eigenvalues have to agree with.
    assert (abs(err.eig) < 1.0).sum() < compiled.n_state

    message = str(err)
    assert "Code: NO_STABLE_SOLUTION" in message
    assert (
        f"State space: {len(_GALI_STATES)} state(s) {_GALI_STATES}, {len(_GALI_JUMPS)} jump(s) {_GALI_JUMPS}"
        in message
    )
    assert "Generalized eigenvalues:" in message
    assert "occurring at both dates" not in message


def test_a_variable_at_both_dates_is_counted_in_each_block(
    parsed_rbc_so, compiled_rbc_so
):
    with pytest.raises(DecisionRuleError) as exc:
        solve_model(
            parsed_rbc_so,
            compiled=compiled_rbc_so,
            parameters=_params(parsed_rbc_so, rho=1.8),
            order=2,
        )

    err = exc.value
    assert err.status is SolveStatus.NO_STABLE_SOLUTION
    assert err.states == ("k", "z")
    assert err.jumps == ("z", "c")
    assert err.mixed == ("z",)

    message = str(err)
    assert "State space: 2 state(s) ('k', 'z'), 2 jump(s) ('z', 'c')" in message
    assert "('z',) occurring at both dates and counted in each" in message


def test_singular_steady_state_jacobian_reports_no_partition(tmp_path):
    model, compiled = _written(tmp_path, "no_fixed_point", _no_fixed_point_yaml())
    with pytest.raises(SteadyStateError) as exc:
        solve_model(model, compiled=compiled, parameters=_params(model))

    err = exc.value
    assert err.status is SolveStatus.SS_SINGULAR
    message = str(err)
    assert "Code: SS_SINGULAR (-901)" in message
    assert "State space:" not in message
    assert "Generalized eigenvalues:" not in message


def test_overflowing_seed_is_infeasible(tmp_path):
    model, compiled = _written(
        tmp_path, "overflowing_residual", _overflowing_residual_yaml()
    )
    with pytest.raises(SteadyStateError) as exc:
        solve_model(model, compiled=compiled, parameters=_params(model), order=1)

    assert exc.value.status is SolveStatus.SS_INFEASIBLE_SEED
    assert "State space:" not in str(exc.value)


def test_nan_seed_residual_is_infeasible(rbc_multishock_test_model_path):
    # #708: from c = k = 0 the residual turns NaN, which a max-norm skipping NaN
    # measured as zero, reporting a NaN steady state as converged and failing
    # later in QZ.
    model = parse_config(rbc_multishock_test_model_path)
    with pytest.raises(SteadyStateError) as exc:
        solve_model(model, ss_seed={"c": 0.0, "k": 0.0})

    assert exc.value.status is SolveStatus.SS_INFEASIBLE_SEED


def test_every_status_has_a_failure_row():
    assert set(_FAILURES) == set(SolveStatus)
