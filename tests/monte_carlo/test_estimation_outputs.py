# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

# type: ignore
"""Monte Carlo estimation steps against the single-run estimator.

Each replication of an estimation step is the estimator's own problem on that
replication's data, so a retained replication has to reproduce what
``Estimator.mle``/``Estimator.map`` return on the same panel.
"""

from __future__ import annotations

import numpy as np
import pytest

from SymbolicDSGE.core.solved_model import SolvedModel
from SymbolicDSGE.estimation import Estimator, make_prior
from SymbolicDSGE.filters import LinearKalman
from SymbolicDSGE.monte_carlo import MCPipeline
from SymbolicDSGE.monte_carlo.step_factories import (
    map_step,
    mle_step,
    raw_model_data_step,
)

T = 40
N_REP = 3
N_RETAIN = 2

_BOUNDS = {"psi_pi": (1.0, 5.0), "rho_r": (0.0, 0.99)}
_START = {"psi_pi": 2.0, "rho_r": 0.8}
_PRIORS = {
    "psi_pi": make_prior(
        distribution="normal",
        parameters={"mean": 2.0, "std": 0.5},
        transform="identity",
    ),
    "rho_r": make_prior(
        distribution="normal",
        parameters={"mean": 0.8, "std": 0.1},
        transform="identity",
    ),
}
_FACTORIES = {"mle": mle_step, "map": map_step}
_ESTIMATED = {"mle": ("psi_pi", "rho_r"), "map": _PRIORS}


def _windows(y_post82) -> np.ndarray:
    """One distinct ``T``-row window of the POST82 panel per replication."""
    y = y_post82.to_numpy()
    return np.stack([y[r : r + T] for r in range(N_REP)])


@pytest.mark.parametrize("kind", ["mle", "map"])
def test_a_retained_replication_matches_the_single_run_estimator(
    solved_post82: SolvedModel, y_post82, kind: str
) -> None:
    compiled = solved_post82.compiled
    panel = _windows(y_post82)
    ss_seed = solved_post82.policy.steady_state
    pipeline = MCPipeline(
        raw_model_data_step(
            "data",
            observables=panel,
            observable_names=tuple(compiled.observable_names),
        ),
        _FACTORIES[kind](
            "est",
            n_retain=N_RETAIN,
            target="reference",
            obs_source="data",
            obs_field="observables",
            estimated_params=_ESTIMATED[kind],
            filter=LinearKalman(),
            ss_seed=ss_seed,
            theta0=_START,
            bounds=_BOUNDS,
        ),
    )

    out = pipeline.run({"reference": solved_post82}, n_rep=N_REP, verbosity=0)
    result = out.estimations["est"]

    assert result.n_retained == N_RETAIN
    for idx, rep in enumerate(result.retained_reps):
        estimator = Estimator(
            config=solved_post82.config,
            compiled=compiled,
            y=panel[rep],
            observables=compiled.observable_names,
            filter=LinearKalman(),
            estimated_params=_ESTIMATED[kind],
            ss_seed=ss_seed,
        )
        run = getattr(estimator, kind)
        single = run(theta0=_START, bounds=_BOUNDS)
        replication = result.replication(idx)

        assert single.success and single.cov_status == 0

        assert list(replication.theta) == list(single.theta)
        np.testing.assert_allclose(
            list(replication.theta.values()), list(single.theta.values()), rtol=1e-8
        )
        np.testing.assert_allclose(replication.vcov, single.vcov, rtol=1e-8)
        assert replication.nfev == single.nfev
        assert replication.nit == single.nit
        if kind == "mle":
            assert replication.loglik == pytest.approx(single.loglik, rel=1e-10)
        else:
            assert replication.logpost == pytest.approx(single.logpost, rel=1e-10)
            assert replication.logprior == pytest.approx(single.logprior, rel=1e-10)
