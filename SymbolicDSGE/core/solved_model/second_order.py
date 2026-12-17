# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Second-order solved model."""

from __future__ import annotations
from typing import Mapping, Sequence

from numpy import ndarray

import pandas as pd

from . import moments as m
from .base import SolvedModel
from ..shock.spec import ShockSpec, simulation_shock_matrix
from ..solver_backend import SecondOrderSolution
from ..compiled_model import CompiledModel
from ..config import ModelConfig
from ..sim_result import StatePath
from ..._ckernels.core import simulate_second_order_pruned


class SecondOrderSolvedModel(SolvedModel[SecondOrderSolution]):
    """A model solved to second order: the first-order rule plus corrections.

    Parameters
    ----------
    compiled : CompiledModel
        The compiled model, containing the linearized equations and other metadata.
    policy : SecondOrderSolution
        The second-order decision rule solution.
    """

    def __init__(
        self, config: ModelConfig, compiled: CompiledModel, policy: SecondOrderSolution
    ) -> None:
        super().__init__(config, compiled, policy)

    def _simulate_state_matrix(
        self,
        T: int,
        shocks: ShockSpec | None = None,
        shock_scale: float = 1,
        x0: Mapping[str, float] | list[float] | ndarray | None = None,
    ) -> StatePath:
        n_state = self.compiled.n_state

        policy = self.policy

        x0_state = self._initial_state(x0)[:n_state]
        shock_mat = simulation_shock_matrix(
            self.config,
            self.compiled,
            T=T,
            shocks=shocks,
            shock_scale=shock_scale,
        )

        X = simulate_second_order_pruned(
            policy.p,
            policy.f,
            policy.B,
            policy.hxx,
            policy.gxx,
            policy.hxu,
            policy.gxu,
            policy.huu,
            policy.guu,
            policy.hss,
            policy.gss,
            x0_state,
            shock_mat,
            policy.steady_state,
        )
        return StatePath(X, shocks=shock_mat)

    def mean(self) -> pd.Series:
        return m.so_mean(self.policy, self.config, self.compiled)

    def std(self, measurement_noise: bool = False) -> pd.Series:
        return m.so_std(self.policy, self.config, self.compiled, measurement_noise)

    def cov(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.so_cov(self.policy, self.config, self.compiled, measurement_noise)

    def corr(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.so_corr(self.policy, self.config, self.compiled, measurement_noise)

    def autocov(self, n_lags: int) -> pd.DataFrame:
        return m.so_autocov(self.policy, self.config, self.compiled, n_lags)

    def autocorr(self, n_lags: int, measurement_noise: bool = False) -> pd.DataFrame:
        return m.so_autocorr(
            self.policy, self.config, self.compiled, n_lags, measurement_noise
        )

    def var_decomp(self, measurement_noise: bool = False) -> pd.DataFrame:
        """Unconditional variance decomposition of the first-order part of the solution.

        The shares are fractions of the first-order variance.

        Parameters
        ----------
        measurement_noise : bool
            Whether to include measurement noise for observables.

        Returns
        -------
        pd.DataFrame
            Variance decompositions as fractions of total variance,
            with variables/observables as rows.
        """
        return m.fo_variance_decomposition(
            self.policy, self.config, self.compiled, measurement_noise=measurement_noise
        )

    def fevd(
        self,
        horizon: int | Sequence[int],
        measurement_noise: bool = False,
    ) -> pd.DataFrame:
        """Variance decomposition of the first-order part of the solution over specified horizons.

        The shares are fractions of the first-order forecast error variance.

        Parameters
        ----------
        horizon : int | Sequence[int]
            The horizon(s) over which to compute the variance decomposition.
        measurement_noise : bool
            Whether to include measurement noise for observables.

        Returns
        -------
        pd.DataFrame
            Variance decompositions as fractions of total variance per horizon.
            A (horizon, variable/observable) MultiIndex is returned.
        """
        return m.fo_fevd(
            self.policy, self.config, self.compiled, horizon, measurement_noise
        )
