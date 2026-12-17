# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Optimization result containers for DSGE model estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy import float64
from numpy.typing import NDArray

from ..._ckernels.estimation import EstimStatus
from ...core.config import ModelConfig
from ..optimizers import Optimizer
from ..spec import (
    OptimizationResultSpec,
    MLEResultSpec,
    MAPResultSpec,
)

NDF = NDArray[np.float64]
NDI = NDArray[np.int64]


@dataclass(frozen=True)
class OptimizationResult:
    """Point estimate optimization result container.

    Attributes
    ----------
    theta : dict[str, float]
        Optimal parameter vector in the constrained space, keyed by parameter names.
    nfev : int
        Number of function evaluations performed by the optimizer.
    nit : int | None
        Number of iterations performed by the optimizer. None if not applicable.
    optimizer_config : dict[str, Any]
        Configuration to reproduce the optimization run (optimizer method, bounds, options).
    vcov : NDArray[float64] | None
        Covariance matrix at the optimum, reported in parameter space.
    status : EstimStatus
        Optimizer exit status code: 0 if successful.
    cov_status : EstimStatus
        Status of the covariance computation: 0 if successful, otherwise indicates why it was not computed.
    success
    message
    se
    """

    theta: dict[str, float]
    nfev: int
    nit: int | None
    #: Call configuration for the ``mle``/``map`` run (optimizer ``method``,
    #: ``bounds``, ``options``) — recorded so the run is reconstructable.
    optimizer_config: dict[str, Any]
    #: Asymptotic covariance at the optimum reported in parameter space.
    #: ``None`` when the run was asked not to compute it; NaN throughout
    #: if any error was encountered during the hessian construction.
    vcov: NDF | None = field(default=None, kw_only=True)
    #: Optimizer exit status code.
    status: EstimStatus = field(kw_only=True)
    #: 0 when the covariance was produced, otherwise why it was not.
    cov_status: EstimStatus = field(default=EstimStatus.OK, kw_only=True)

    @property
    def success(self) -> bool:
        """Whether the optimization run was successful."""
        return self.status == EstimStatus.OK

    @property
    def message(self) -> str:
        """Human-readable message describing the optimization result."""
        return self.status.message

    @property
    def se(self) -> dict[str, float] | None:
        """Standard errors of the constrained parameters, derived from the covariance.

        Returns
        -------
        dict[str, float] | None
            Standard errors keyed by parameter names, or ``None`` if the covariance was not computed.

        """
        if self.vcov is None:
            return None
        return {k: float(np.sqrt(self.vcov[i, i])) for i, k in enumerate(self.theta)}

    def common_spec(self) -> OptimizationResultSpec:
        """Base spec for JSON-serialization of MLE and MAP result containers.

        Returns
        -------
        OptimizationResultSpec
            Shared components of point estimate results.

        """
        conf = dict(self.optimizer_config)
        conf["optimizer"] = conf["optimizer"].to_spec()
        return OptimizationResultSpec(
            theta={k: float(v) for k, v in self.theta.items()},
            nfev=int(self.nfev),
            nit=int(self.nit) if self.nit is not None else None,
            optimizer_config=conf,
            vcov=self.vcov.tolist() if self.vcov is not None else None,
            status=int(self.status),
            cov_status=int(self.cov_status),
        )

    def apply_to(self, config: ModelConfig) -> ModelConfig:
        """Return a new config with the parameter values set to the point estimate.

        Parameters
        ----------
        config : ModelConfig
            Config to take as a base.
            Must contain all parameter names in the result's ``theta``.

        Returns
        -------
        ModelConfig
            New config object with updated parameters.

        """
        return config.with_parameters(self.theta)


@dataclass(frozen=True)
class MLEResult(OptimizationResult):
    """Maximum-likelihood point estimate result."""

    loglik: float

    def to_spec(self) -> MLEResultSpec:
        """Return a JSON-serializable dict representation of the result."""
        return MLEResultSpec(**self.common_spec(), loglik=float(self.loglik))

    @classmethod
    def from_spec(cls, data: MLEResultSpec) -> MLEResult:
        """Construct a MLEResult from a JSON-serializable dict representation."""
        conf = dict(data["optimizer_config"])
        conf["optimizer"] = Optimizer.from_spec(conf["optimizer"])
        return cls(
            theta={k: float(v) for k, v in data["theta"].items()},
            nfev=int(data["nfev"]),
            nit=int(data["nit"]) if data["nit"] is not None else None,
            optimizer_config=conf,
            vcov=(
                np.asarray(data["vcov"], dtype=float64)
                if data["vcov"] is not None
                else None
            ),
            status=EstimStatus(data["status"]),
            cov_status=EstimStatus(data["cov_status"]),
            loglik=float(data["loglik"]),
        )


@dataclass(frozen=True)
class MAPResult(OptimizationResult):
    """Maximum-a-posteriori point estimate result."""

    logpost: float
    logprior: float

    def to_spec(self) -> MAPResultSpec:
        """Return a JSON-serializable dict representation of the result."""
        return MAPResultSpec(
            **self.common_spec(),
            logpost=float(self.logpost),
            logprior=float(self.logprior),
        )

    @classmethod
    def from_spec(cls, data: MAPResultSpec) -> MAPResult:
        """Construct a MAPResult from a JSON-serializable dict representation."""
        conf = dict(data["optimizer_config"])
        conf["optimizer"] = Optimizer.from_spec(conf["optimizer"])
        return cls(
            theta={k: float(v) for k, v in data["theta"].items()},
            nfev=int(data["nfev"]),
            nit=int(data["nit"]) if data["nit"] is not None else None,
            optimizer_config=conf,
            vcov=(
                np.asarray(data["vcov"], dtype=float64)
                if data["vcov"] is not None
                else None
            ),
            status=EstimStatus(data["status"]),
            cov_status=EstimStatus(data["cov_status"]),
            logpost=float(data["logpost"]),
            logprior=float(data["logprior"]),
        )
