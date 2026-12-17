# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Loader coverage driven by a real .sdsge fixture + targeted rebuild branches."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from SymbolicDSGE.bundle import loader as L
from SymbolicDSGE.bundle.loader import (
    LoadedBundle,
    LoadedEstimation,
    LoadedMC,
    load_bundle,
)
from SymbolicDSGE.core.shock import DistributionTable
from SymbolicDSGE.core.solved_model import SolvedModel
from SymbolicDSGE.estimation.optimizers import LBFGSB
from SymbolicDSGE.estimation.results import MCMCResult, MAPResult, OptimizationResult

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "bundle_fixture.sdsge"


def test_load_bundle_fixture_end_to_end():
    loaded = load_bundle(FIXTURE)
    assert isinstance(loaded, LoadedBundle)
    # models re-parsed + re-solved
    assert isinstance(loaded.models["reference"], SolvedModel)
    assert isinstance(loaded.models["dgp"], SolvedModel)
    # estimation: MCMC result rebuilt from metadata + posterior traces
    assert isinstance(loaded.estimation, LoadedEstimation)
    assert isinstance(loaded.estimation.result, MCMCResult)
    y = np.asarray(loaded.estimation.estimator.y)
    assert y.ndim == 2
    assert loaded.estimation.result.samples.ndim == 3
    # monte carlo: runnable pipeline + document + traces
    assert isinstance(loaded.mc, LoadedMC)
    assert loaded.mc.pipeline is not None
    # the fixture predates smoother steps, so it reloads with none
    assert loaded.mc.result is not None
    assert loaded.mc.result.smoothers == {}
    # shock pool: the tabulated entry lifts back into a table, the native one
    # beside it still rides inline
    (datagen,) = [
        step
        for step in loaded.mc.pipeline.to_spec().steps
        if step.meta["step_type"] == "simulation"
    ]
    native, tabulated = datagen.meta["kwargs"]["shocks"]
    assert native.target == ("e_g", "e_z")
    assert native.dist == "norm"
    assert tabulated.target == ("e_r",)
    assert isinstance(tabulated.dist, DistributionTable)
    assert tabulated.dist.q.shape == (1024,)
    assert tabulated.dist_kwargs == {"loc": 1.0}
    # simulation prefill: sim kwargs, its shock entry rebuilt beside the pool's
    assert loaded.simulation is not None
    prefill = loaded.simulation["reference"]
    assert prefill["T"] == 200
    (prefill_shock,) = prefill["shocks"]
    assert prefill_shock.target == ("e_r",)
    assert prefill_shock.dist == "t"
    assert prefill_shock.dist_kwargs == {"df": 3}


_OPT_META = {
    "theta": {"a": 1.0, "b": -2.0},
    "vcov": None,
    "nfev": 7,
    "nit": 3,
    "status": 0,
    "cov_status": 0,
    "optimizer_config": {"optimizer": {"method": "L-BFGS-B", "params": {}}},
    "logpost": -1.5,
    "logprior": -0.5,
}

_MCMC_META = {
    "param_names": ["a"],
    "accepted_burn_in": 1,
    "accepted_in_sample": 3,
    "wall_seconds": 2.0,
    "init_seconds": 0.25,
    "burn_in_seconds": 0.25,
    "in_sample_seconds": 1.5,
    "n_chains": 1,
    "n_draws": 3,
    "burn_in": 1,
    "thin": 1,
    "sampler_config": {
        "adapt": True,
        "map_optimizer": {"method": "L-BFGS-B", "params": {}},
    },
}


def test_rebuild_optimization_result():
    res = MAPResult.from_spec(_OPT_META)
    assert isinstance(res, (MAPResult, OptimizationResult))
    assert res.theta["a"] == pytest.approx(1.0)
    assert res.nfev == 7


def test_rebuild_mcmc_result_requires_traces():
    with pytest.raises(ValueError, match="requires an 'estimation_trace'"):
        L._rebuild_mcmc_result(_MCMC_META, None)
    with pytest.raises(ValueError, match="requires an 'estimation_trace'"):
        L._rebuild_mcmc_result(_MCMC_META, {"samples": np.zeros((3, 1))})  # no logpost


def test_rebuild_mcmc_result_ok():
    posterior = {
        "samples": np.zeros((1, 3, 1), dtype=np.float64),
        "logpost": np.zeros((1, 3), dtype=np.float64),
        "logjac": np.zeros((1, 3), dtype=np.float64),
    }
    res = L._rebuild_mcmc_result(_MCMC_META, posterior)
    assert isinstance(res, MCMCResult)
    assert res.n_draws == 3 and res.thin == 1


def test_load_estimation_optimization_result_dispatch(parsed_test, compiled_test):
    # A non-mcmc estimation_result routes through _rebuild_optimization_result,
    # with no estimation_data / estimation_trace members present.
    spec_member = SimpleNamespace(path="spec.json", model_name="reference")
    result_member = SimpleNamespace(path="result.json")

    data_member = SimpleNamespace(path="observed.csv", format="csv", columns=None)

    def members_by_kind(kind):
        if kind == "estimation_spec":
            return [spec_member]
        if kind == "estimation_result":
            return [result_member]
        if kind == "estimation_data":
            return [data_member]
        return []

    manifest = SimpleNamespace(members_by_kind=members_by_kind)
    spec_json = json.dumps(
        {
            "observables": ["Infl", "Rate"],
            "filter_mode": "linear",
            "filter_params": {
                "jitter": 0.0,
                "symmetrize": True,
                "joseph_cov": True,
            },
            "P0": None,
            "R": [[1e-4, 0.0], [0.0, 1e-4]],
            "estimated_params": ["beta"],
            "priors": None,
            "ss_seed": None,
        }
    )
    result_json = json.dumps({"type": "map", "data": _OPT_META})

    archive = SimpleNamespace(
        read_text=lambda path: spec_json if path == "spec.json" else result_json,
        read=lambda path: b"y.0,y.1\n1.0,2.0\n3.0,4.0\n",
    )
    reference = SimpleNamespace(compiled=compiled_test, config=parsed_test)

    loaded = L._load_estimation(archive, manifest, {"reference": reference})
    assert isinstance(loaded.result, OptimizationResult)
    np.testing.assert_allclose(np.asarray(loaded.estimator.y), [[1.0, 2.0], [3.0, 4.0]])

    # An estimation section is not loadable without a model to bind to, nor
    # without the data the estimator conditions on.
    with pytest.raises(ValueError, match="associated with it.*reference.*not present"):
        L._load_estimation(archive, manifest, None)

    bare = SimpleNamespace(
        members_by_kind=lambda kind: [spec_member] if kind == "estimation_spec" else []
    )
    with pytest.raises(ValueError, match="estimation_data"):
        L._load_estimation(archive, bare, {"reference": reference})


def test_dropped_column_reads_back_as_the_authors_nans():
    # An all-null float column carries no values, so Parquet drops it. The shape
    # its step's meta recorded is what rebuilds it, NaN-filled as authored.
    out = L._mc_array({}, "art.value", (2, 2))
    assert out.shape == (2, 2)
    assert np.all(np.isnan(out))
