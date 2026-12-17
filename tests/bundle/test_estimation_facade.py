# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json

import numpy as np
import pytest
from numpy import float64

from SymbolicDSGE._ckernels.estimation import EstimStatus
from SymbolicDSGE.bayesian.priors import make_prior
from SymbolicDSGE.bundle.builder import BundleBuilder
from SymbolicDSGE.bundle.parquet import collapse_columns, from_parquet_columns
from SymbolicDSGE.estimation import Estimator
from SymbolicDSGE.estimation.optimizers import LBFGSB
from SymbolicDSGE.estimation.results import MAPResult

from tests._result_helpers import make_mcmc_result

#: The one estimated parameter, and the observables of the reference model.
PARAM = "rho_u"
OBSERVABLES = ["Infl", "Rate"]


@pytest.fixture
def estimator(solved_test) -> Estimator:
    """An estimator over the model the bundle carries, with one estimated parameter.

    ``test.yaml`` declares no ``calibration.measurement_noise``, so R is the
    explicit override the constructor requires, and it rides the spec as one.
    """
    config = solved_test.config
    compiled = solved_test.compiled
    return Estimator(
        config=config,
        compiled=compiled,
        y=np.zeros((6, len(OBSERVABLES)), dtype=np.float64),
        observables=OBSERVABLES,
        estimated_params={
            PARAM: make_prior(
                distribution="normal",
                parameters={"mean": 0.7, "std": 0.1},
                transform="identity",
                transform_kwargs={},
            )
        },
        R=np.eye(len(OBSERVABLES), dtype=np.float64),
    )


def _optimization_result() -> MAPResult:
    return MAPResult(
        theta={PARAM: float64(0.71)},
        nfev=12,
        nit=4,
        optimizer_config={
            "optimizer": LBFGSB(maxiter=20),
            "bounds": {PARAM: [-1.0, 1.0]},
        },
        status=EstimStatus.OK,
        logpost=float64(-1.5),
        logprior=float64(-0.5),
    )


def test_facade_flattens_optimization_run(estimator, parsed_test) -> None:
    builder = (
        BundleBuilder()
        .add_model("reference", parsed_test)
        .add_estimation(estimator, result=_optimization_result())
    )
    _, files = builder.build()

    # the spec carries construction state only
    spec = json.loads(files["estimation/spec.json"])
    assert spec["estimated_params"] == [PARAM]
    assert spec["observables"] == OBSERVABLES
    assert spec["priors"][PARAM]["distribution"] == "normal"  # reversed from live Prior
    assert np.array_equal(spec["R"], np.eye(len(OBSERVABLES)).tolist())
    assert "method" not in spec and "method_kwargs" not in spec

    # the run's own arguments ride the result
    result_doc = json.loads(files["estimation/result.json"])
    assert result_doc["type"] == "map"
    config = result_doc["data"]["optimizer_config"]
    assert config["optimizer"]["method"] == "L-BFGS-B"
    assert config["bounds"] == {PARAM: [-1.0, 1.0]}

    assert "estimation/observed.parquet" in files


def test_facade_flattens_mcmc_run_with_posterior(estimator, parsed_test) -> None:
    rng = np.random.default_rng(0)
    mcmc = make_mcmc_result(
        param_names=[PARAM],
        samples=rng.standard_normal((1, 10, 1)),
        logpost_trace=rng.standard_normal((1, 10)),
        logjac_trace=rng.standard_normal((1, 10)),
        sampler_config={
            "adapt": True,
            "proposal_scale": 0.2,
            "random_state": 7,
            "map_optimizer": LBFGSB(),
        },
    )

    builder = (
        BundleBuilder()
        .add_model("reference", parsed_test)
        .add_estimation(estimator, result=mcmc)
    )
    _, files = builder.build()

    spec = json.loads(files["estimation/spec.json"])
    assert spec["estimated_params"] == [PARAM]

    # draw counts and sampler tuning ride the result's meta, not the spec
    meta = json.loads(files["estimation/result.json"])["data"]
    assert meta["n_draws"] == 10
    assert meta["burn_in"] == 2
    assert meta["sampler_config"]["proposal_scale"] == 0.2
    assert meta["sampler_config"]["random_state"] == 7

    # posterior auto-extracted from the live result
    assert "estimation/posterior.parquet" in files
    posterior = collapse_columns(
        from_parquet_columns(files["estimation/posterior.parquet"])
    )
    np.testing.assert_allclose(posterior["samples"], mcmc.samples.reshape(10, 1))
