# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from pathlib import Path

import numpy as np

from SymbolicDSGE.monte_carlo import MCPipeline
from SymbolicDSGE.monte_carlo.step_factories import simulation_step
from SymbolicDSGE.bundle.builder import BundleBuilder
from SymbolicDSGE.bundle.loader import load_bundle
from SymbolicDSGE.core.shock.generators import Shock
from SymbolicDSGE.bundle.parquet import collapse_columns, from_parquet_columns
from SymbolicDSGE.core.solved_model import SolvedModel
from SymbolicDSGE.estimation import Estimator
from SymbolicDSGE.estimation.results import MCMCResult
from SymbolicDSGE.estimation.spec import EstimatorParams, EstimatorSpec

from tests._result_helpers import make_mcmc_result


def _estimation_spec(y, *, names=("beta", "sigma")) -> EstimatorSpec:
    return EstimatorSpec(
        y=np.asarray(y).tolist(),
        params=EstimatorParams(
            observables=["Infl", "Rate"],
            filter_mode="linear",
            P0=None,
            R=None,
            estimated_params=list(names),
            priors=None,
            ss_seed=None,
            x0=None,
            jitter=0.0,
            symmetrize=True,
            joseph_cov=True,
        ),
    )


def test_full_bundle_round_trip(tmp_path: Path, parsed_test, compiled_test) -> None:
    rng = np.random.default_rng(0)
    observed = rng.standard_normal((20, 2))
    posterior = {
        "samples": rng.standard_normal((1, 50, 2)),
        "logpost": rng.standard_normal((1, 50)),
        "logjac": rng.standard_normal((1, 50)),
    }
    result = make_mcmc_result(
        param_names=["beta", "sigma"],
        samples=posterior["samples"],
        logpost_trace=posterior["logpost"],
        logjac_trace=posterior["logjac"],
        burn_in=10,
    )
    pipeline = MCPipeline(simulation_step("sim", target="reference", T=50))

    builder = (
        BundleBuilder(created_by="test-suite")
        .add_model(
            "reference",
            parsed_test,
            compile_kwargs={},
        )
        .add_estimation(_estimator(observed, parsed_test, compiled_test), result=result)
        .add_mc(pipeline)
        .add_raw_data("series", "a,b\n1,2.5\n3,4.5\n")
        .set_simulation(
            "reference",
            T=8,
            shocks={"u": Shock(dist="norm", seed=42, loc=0.0)},
        )
    )
    target = builder.write(tmp_path / "model.sdsge")

    loaded = load_bundle(target)

    # model rebuilt and usable
    assert isinstance(loaded.models["reference"], SolvedModel)
    assert "dgp" not in loaded.models
    sim = loaded.models["reference"].sim(8)
    assert sim.X.shape[0] == 8

    # estimation
    assert loaded.estimation is not None
    assert loaded.estimation.estimator.estimated_params == ["beta", "sigma"]
    assert loaded.estimation.estimator.observables == ["Infl", "Rate"]
    assert isinstance(loaded.estimation.result, MCMCResult)
    assert (
        loaded.estimation.result.accepted_burn_in,
        loaded.estimation.result.accepted_in_sample,
    ) == (result.accepted_burn_in, result.accepted_in_sample)
    assert loaded.estimation.result.accept_rate == result.accept_rate
    np.testing.assert_allclose(np.asarray(loaded.estimation.estimator.y), observed)
    np.testing.assert_allclose(loaded.estimation.result.samples, posterior["samples"])
    np.testing.assert_allclose(
        loaded.estimation.result.logpost_trace, posterior["logpost"]
    )
    np.testing.assert_allclose(
        loaded.estimation.result.logjac_trace, posterior["logjac"]
    )

    # monte carlo
    assert loaded.mc is not None
    rebuilt = loaded.mc.pipeline.to_spec().steps
    assert [s.meta["step_type"] for s in rebuilt] == ["simulation"]
    assert loaded.mc.result is None  # no result attached

    # simulation prefill
    assert loaded.simulation is not None
    prefill = loaded.simulation["reference"]
    assert prefill["T"] == 8
    (prefill_shock,) = prefill["shocks"]
    assert prefill_shock.target == ("u",)
    assert prefill_shock.seed == 42

    # manifest integrity
    assert loaded.manifest.created_by == "test-suite"
    assert set(loaded.manifest.checksums) == {m.path for m in loaded.manifest.members}


def test_add_estimation_accepts_live_mcmc_result(parsed_test) -> None:
    import json

    rng = np.random.default_rng(1)
    mcmc = make_mcmc_result(
        param_names=["a", "b"],
        samples=rng.standard_normal((1, 5, 2)),
        logpost_trace=rng.standard_normal((1, 5)),
        logjac_trace=rng.standard_normal((1, 5)),
        burn_in=0,
    )
    spec = _estimation_spec(rng.standard_normal((4, 2)), names=("a", "b"))

    builder = (
        BundleBuilder()
        .add_model("reference", parsed_test)
        .add_estimation(_estimation_source(spec), result=mcmc)
    )
    _, files = builder.build()

    # live result projected to meta, tagged mcmc
    payload = json.loads(files["estimation/result.json"])
    assert payload["type"] == "mcmc"
    assert payload["data"]["accepted_in_sample"] == mcmc.accepted_in_sample
    # posterior auto-extracted from the live result (not passed explicitly)
    assert "estimation/posterior.parquet" in files
    posterior = collapse_columns(
        from_parquet_columns(files["estimation/posterior.parquet"])
    )
    np.testing.assert_allclose(posterior["samples"], mcmc.samples.reshape(5, 2))
    np.testing.assert_allclose(posterior["logpost"], mcmc.logpost_trace.reshape(5))


def test_raw_data_member_round_trips(tmp_path: Path) -> None:
    builder = BundleBuilder().add_raw_data("series", "a,b\n1,2.5\n3,4.5\n")
    _, files = builder.build()
    columns = collapse_columns(from_parquet_columns(files["data/series.parquet"]))
    assert list(columns["a"]) == [1, 3]
    np.testing.assert_allclose(columns["b"].astype(float), [2.5, 4.5])


def test_csv_passthrough_member(tmp_path: Path) -> None:
    builder = BundleBuilder().add_raw_data("series", "a,b\n1,2\n", as_parquet=False)
    manifest, files = builder.build()
    assert "data/series.csv" in files
    assert manifest.members[0].format == "csv"


def _estimation_source(spec: EstimatorSpec) -> Any:
    """Stands in for the live estimator: ``add_estimation`` asks only for its spec.

    Write-only tests use this to encode parameter names no model declares. A
    test that loads the bundle back needs :func:`_estimator` instead, since the
    loader rebuilds the estimator the spec describes.
    """
    return SimpleNamespace(to_spec=lambda: spec)


def _estimator(y: Any, parsed_test, compiled_test) -> Estimator:
    """A live estimator over the bundled model, in the shape a loader rebuilds.

    ``test.yaml`` declares no ``kalman:`` section, so ``R`` is passed
    explicitly; without one the estimator a bundle describes cannot be built.
    """
    return Estimator(
        config=parsed_test,
        compiled=compiled_test,
        y=np.asarray(y, dtype=np.float64),
        observables=["Infl", "Rate"],
        estimated_params=["beta", "sigma"],
        R=np.eye(2) * 1e-4,
    )
