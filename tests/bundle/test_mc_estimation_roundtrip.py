# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Estimation outputs across a bundle write and read.

The meta records no shapes: every array's axes come from ``n_retained`` and the
number of estimated parameters, and ``vcov`` is stored flattened to two axes.
"""

from __future__ import annotations

import numpy as np
import pytest

from SymbolicDSGE.bundle import BundleBuilder, load_bundle
from SymbolicDSGE.core.solved_model import SolvedModel
from SymbolicDSGE.estimation import make_prior
from SymbolicDSGE.monte_carlo import MCPipeline
from SymbolicDSGE.monte_carlo.mc_constructs import MCEstimationResult
from SymbolicDSGE.monte_carlo.step_factories import (
    map_step,
    mle_step,
    raw_model_data_step,
)

T = 40
N_REP = 3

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

_ARRAYS = (
    "theta",
    "vcov",
    "logpost",
    "logprior",
    "nfev",
    "nit",
    "bk_violations",
    "retained_reps",
    "_raw_cov_status",
)


def _pipeline(solved: SolvedModel, y_post82, *steps) -> MCPipeline:
    y = y_post82.to_numpy()
    return MCPipeline(
        raw_model_data_step(
            "data",
            observables=np.stack([y[r : r + T] for r in range(N_REP)]),
            observable_names=tuple(solved.compiled.observable_names),
        ),
        *steps,
    )


def _step(solved: SolvedModel, kind: str, name: str = "est", **kwargs):
    return _FACTORIES[kind](
        name,
        target="reference",
        obs_source="data",
        obs_field="observables",
        estimated_params=_ESTIMATED[kind],
        ss_seed=solved.policy.steady_state,
        theta0=_START,
        bounds=_BOUNDS,
        **kwargs,
    )


def _roundtrip(
    solved: SolvedModel,
    pipeline: MCPipeline,
    tmp_path,
    *,
    as_parquet: bool = True,
) -> tuple[dict[str, MCEstimationResult], dict[str, MCEstimationResult]]:
    """Run, bundle, reload; return the run's estimations beside the reloaded ones."""
    result = pipeline.run({"reference": solved}, n_rep=N_REP, verbosity=0)
    target = (
        BundleBuilder(created_by="estimation-roundtrip")
        .add_mc(pipeline, result=result, as_parquet=as_parquet)
        .write(tmp_path / "estimations.sdsge")
    )
    loaded = load_bundle(target)
    assert loaded.mc is not None and loaded.mc.result is not None
    return dict(result.estimations), dict(loaded.mc.result.estimations)


def _assert_same(before: MCEstimationResult, after: MCEstimationResult) -> None:
    assert (after.n_rep, after.n_retained) == (before.n_rep, before.n_retained)
    assert after.kind == before.kind
    assert tuple(after.param_names) == tuple(before.param_names)
    assert after._optimizer_config == before._optimizer_config
    for name in _ARRAYS:
        original = getattr(before, name)
        restored = getattr(after, name)
        assert restored.shape == original.shape, name
        assert restored.dtype == original.dtype, name
        np.testing.assert_array_equal(restored, original, err_msg=name)


@pytest.mark.parametrize("kind", ["mle", "map"])
def test_an_estimation_round_trips_every_field(
    solved_post82: SolvedModel, y_post82, kind: str, tmp_path
) -> None:
    pipeline = _pipeline(solved_post82, y_post82, _step(solved_post82, kind))

    before, after = _roundtrip(solved_post82, pipeline, tmp_path)

    _assert_same(before["est"], after["est"])


def test_estimations_round_trip_through_csv_members(
    solved_post82: SolvedModel, y_post82, tmp_path
) -> None:
    pipeline = _pipeline(solved_post82, y_post82, _step(solved_post82, "map"))

    before, after = _roundtrip(solved_post82, pipeline, tmp_path, as_parquet=False)

    for name in _ARRAYS:
        np.testing.assert_allclose(
            getattr(after["est"], name), getattr(before["est"], name), err_msg=name
        )


def test_retaining_nothing_still_restores_the_shapes(
    solved_post82: SolvedModel, y_post82, tmp_path
) -> None:
    """No trace members are written, so every axis comes from the meta."""
    pipeline = _pipeline(
        solved_post82, y_post82, _step(solved_post82, "mle", n_retain=0)
    )

    _, after = _roundtrip(solved_post82, pipeline, tmp_path)

    k = len(_START)
    assert (after["est"].n_rep, after["est"].n_retained) == (N_REP, 0)
    assert after["est"].theta.shape == (0, k)
    assert after["est"].vcov.shape == (0, k, k)
    assert after["est"].logpost.shape == (0,)
    assert after["est"].nfev.shape == (0,)
    assert after["est"].retained_reps.shape == (0,)


def test_estimations_round_trip_keyed_by_step_name(
    solved_post82: SolvedModel, y_post82, tmp_path
) -> None:
    pipeline = _pipeline(
        solved_post82,
        y_post82,
        _step(solved_post82, "mle", "mle"),
        _step(solved_post82, "map", "map", n_retain=2),
    )

    before, after = _roundtrip(solved_post82, pipeline, tmp_path)

    assert set(after) == {"mle", "map"}
    for name in after:
        _assert_same(before[name], after[name])


def test_a_pipeline_without_estimations_reloads_empty(
    solved_post82: SolvedModel, y_post82, tmp_path
) -> None:
    pipeline = _pipeline(solved_post82, y_post82)

    _, after = _roundtrip(solved_post82, pipeline, tmp_path)

    assert after == {}
