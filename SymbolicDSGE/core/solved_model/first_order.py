# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""First-order (Klein) solved model."""

from __future__ import annotations
from typing import Mapping, Sequence

from numpy import float64, ndarray
import numpy as np

import pandas as pd

from . import moments as m
from .base import SolvedModel
from ..shock.spec import ShockSpec, simulation_shock_matrix
from ..solver_backend import FirstOrderSolution
from ..compiled_model import CompiledModel
from ..config import ModelConfig
from ..sim_result import StatePath

from ..._ckernels.core import simulate_linear_states_into


class FirstOrderSolvedModel(SolvedModel[FirstOrderSolution]):
    """A model solved to first order: one time-invariant rule.

    Parameters
    ----------
    compiled : CompiledModel
        The compiled model, containing the linearized equations and other metadata.
    policy : FirstOrderSolution
        The first-order decision rule solution.
    """

    def __init__(
        self, config: ModelConfig, compiled: CompiledModel, policy: FirstOrderSolution
    ) -> None:
        super().__init__(config, compiled, policy)

    def _simulate_state_matrix(
        self,
        T: int,
        shocks: ShockSpec | None = None,
        shock_scale: float = 1,
        x0: Mapping[str, float] | list[float] | ndarray | None = None,
    ) -> StatePath:
        x0_arr = self._initial_state(x0)
        shock_mat = simulation_shock_matrix(
            self.config,
            self.compiled,
            T=T,
            shocks=shocks,
            shock_scale=shock_scale,
        )
        X = np.empty((T, self.compiled.n_var), dtype=float64)
        simulate_linear_states_into(
            self.policy.A,
            self.policy.B,
            x0_arr,
            shock_mat,
            X,
            self.policy.steady_state,
        )
        return StatePath(X, shocks=shock_mat)

    def mean(self) -> pd.Series:
        return m.fo_mean(self.policy, self.config, self.compiled)

    def std(self, measurement_noise: bool = False) -> pd.Series:
        return m.fo_std(self.policy, self.config, self.compiled, measurement_noise)

    def cov(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_cov(self.policy, self.config, self.compiled, measurement_noise)

    def corr(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_corr(self.policy, self.config, self.compiled, measurement_noise)

    def autocov(self, n_lags: int) -> pd.DataFrame:
        return m.fo_autocov(self.policy, self.config, self.compiled, n_lags)

    def autocorr(self, n_lags: int, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_autocorr(
            self.policy, self.config, self.compiled, n_lags, measurement_noise
        )

    def var_decomp(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_variance_decomposition(
            self.policy, self.config, self.compiled, measurement_noise=measurement_noise
        )

    def fevd(
        self,
        horizon: int | Sequence[int],
        measurement_noise: bool = False,
    ) -> pd.DataFrame:
        return m.fo_fevd(
            self.policy, self.config, self.compiled, horizon, measurement_noise
        )
