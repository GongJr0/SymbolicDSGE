# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Piecewise-linear (OccBin) solved model."""

from __future__ import annotations
from typing import Mapping, Sequence
from numpy import float64, int64, ndarray, fromiter
from numpy.typing import NDArray

import pandas as pd

from . import moments as m
from .base import SolvedModel, NDF
from .first_order import FirstOrderSolvedModel
from ..shock.generators import Shock, ShockPath
from ..shock.spec import ShockSpec, simulation_shock_matrix
from ..solver_backend import PiecewiseSolution
from ..compiled_model import CompiledModel
from ..config import ModelConfig
from ..sim_result import OccBinDiagnostics, SimResult, StatePath
from ..._ckernels.occbin import occbin_sim

NDI = NDArray[int64]


class PiecewiseSolvedModel(SolvedModel[PiecewiseSolution]):
    """A model whose policy is path dependent, one rule per date and regime.

    Parameters
    ----------
    compiled : CompiledModel
        The compiled model, containing the linearized equations and other metadata.
    policy : PiecewiseSolution
        The piecewise decision rule solution, carrying one rule per date and regime.
    """

    def __init__(
        self, config: ModelConfig, compiled: CompiledModel, policy: PiecewiseSolution
    ) -> None:
        super().__init__(config, compiled, policy)

    def _simulate_state_matrix(
        self,
        T: int,
        shocks: ShockSpec | None = None,
        shock_scale: float = 1,
        x0: Mapping[str, float] | list[float] | ndarray | None = None,
        *,
        check_ahead_periods: int = 200,
        max_check_ahead_periods: int = -1,
        max_iter: int = 30,
        init_regime: NDI | None = None,
        curb_retrench: bool = False,
        reset_regime: bool = False,
        reset_check_ahead: bool = False,
    ) -> StatePath:
        pol = self.policy
        conf = self.config
        comp = self.compiled
        x0_arr = self._initial_state(x0)[: comp.n_state]

        shock_mat = simulation_shock_matrix(conf, comp, T, shocks, shock_scale)
        constraint = comp.construct_constraint_func()
        par = fromiter(
            conf.calibration.parameters.values(), dtype=float64, count=comp.n_par
        )

        X, regimes, diag = occbin_sim(
            a=pol.a,
            b=pol.b,
            c=pol.c,
            d=pol.d,
            cst=pol.cst,
            ghx_ref=pol.ghx_ref,
            ss=pol.steady_state,
            par=par,
            cond_addr=constraint.address,
            inclusive=constraint.inclusive,
            n_constraint=constraint.n_constraint,
            shocks=shock_mat,
            x_init=x0_arr,
            check_ahead_periods=check_ahead_periods,
            max_check_ahead_periods=max_check_ahead_periods,
            n_periods=T,
            max_iter=max_iter,
            init_regime=init_regime,
            curb_retrench=curb_retrench,
            reset_regime=reset_regime,
            reset_check_ahead=reset_check_ahead,
        )
        diagnostics = OccBinDiagnostics(
            diag["T_used"].astype(int64),
            diag["iters"].astype(int64),
            diag["max_err"].astype(float64),
            diag["periodic"].astype(int64),
        )

        # The perturbation kernels denominate their rows as they write them.
        # occbin_sim has no steady-state argument, so this path adds it here.
        X += pol.steady_state

        return StatePath(X, shocks=shock_mat, regimes=regimes, diagnostics=diagnostics)

    def mean(self) -> pd.Series:
        return m.fo_mean(self.policy.ref, self.config, self.compiled)

    def std(self, measurement_noise: bool = False) -> pd.Series:
        return m.fo_std(self.policy.ref, self.config, self.compiled, measurement_noise)

    def cov(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_cov(self.policy.ref, self.config, self.compiled, measurement_noise)

    def corr(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_corr(self.policy.ref, self.config, self.compiled, measurement_noise)

    def autocov(self, n_lags: int) -> pd.DataFrame:
        return m.fo_autocov(self.policy.ref, self.config, self.compiled, n_lags)

    def autocorr(self, n_lags: int, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_autocorr(
            self.policy.ref, self.config, self.compiled, n_lags, measurement_noise
        )

    def var_decomp(self, measurement_noise: bool = False) -> pd.DataFrame:
        return m.fo_variance_decomposition(
            self.policy.ref,
            self.config,
            self.compiled,
            measurement_noise=measurement_noise,
        )

    def fevd(
        self,
        horizon: int | Sequence[int],
        measurement_noise: bool = False,
    ) -> pd.DataFrame:
        return m.fo_fevd(
            self.policy.ref, self.config, self.compiled, horizon, measurement_noise
        )

    def sim(
        self,
        T: int,
        shocks: (
            Mapping[str | Sequence[str], Shock | NDF]
            | Sequence[Shock | ShockPath]
            | None
        ) = None,
        shock_scale: float = 1.0,
        x0: Mapping[str, float] | list[float] | ndarray | None = None,
        observables: bool = False,
        *,
        check_ahead_periods: int = 200,
        max_check_ahead_periods: int = -1,
        max_iter: int = 30,
        init_regime: NDI | None = None,
        curb_retrench: bool = False,
        reset_regime: bool = False,
        reset_check_ahead: bool = False,
    ) -> SimResult:
        """Simulate the model over T periods, solving the constraints per date.

        Each shock date is solved by guess and verify: a regime sequence is
        proposed over the look-ahead horizon, the path it implies is checked
        against the conditions, and the guess is latched until it stops moving.
        The returned :class:`SimResult` therefore also carries
        :attr:`~SimResult.regimes` and :attr:`~SimResult.diagnostics`.

        The keyword-only arguments control that search. Their defaults are
        Dynare's ``occbin.simul`` defaults except where noted.

        Parameters
        ----------
        T : int
            Number of time periods to simulate.

        shocks : Mapping[str | Sequence[str], Shock | ndarray] | Sequence[Shock | ShockPath], optional
            The shock spec, in either shape. A mapping keys each entry from the
            outside: a key naming one shock or several (drawn jointly), against
            a :class:`Shock` to draw from or a raw ``(T,)``/``(T, k)`` path. A
            sequence takes entries that name themselves, each a :class:`Shock`
            bound by :meth:`~Shock.joint` or :meth:`~Shock.independent`, or a
            :class:`ShockPath`. When ``None``, all shocks are zero.

            Each date's innovation is a surprise: agents solve as though no
            further shock arrives.

        shock_scale : float, optional
            A scaling factor applied to all shocks. The response is not
            proportional to it here, since the regime a path realizes depends on
            how far the shock pushes the model.

        x0 : Mapping[str, float] | list[float] | ndarray, optional
            Initial state at ``t - 1``, in levels. A sequence covers every
            compiled variable in declaration order, minted lags included; a
            mapping names only the variables it sets. What it leaves out, and
            everything when this is None, starts at the reference steady state.
            Whether a constraint binds depends on where the model starts, so
            this is a modelling choice rather than a formality.

        observables : bool, optional
            If True, compute and include observable variables in the output.

        check_ahead_periods : int, optional
            The expectation horizon (how far ahead each guess looks).

        max_check_ahead_periods : int, optional
            How far a guess may grow when it still binds at its last date.
            ``-1`` takes a budget of ``ceil(sqrt(check_ahead_periods))`` past the
            horizon; passing ``check_ahead_periods`` itself forbids growth and
            forces the last date relaxed instead. Dynare's default is unbounded,
            which is not reachable here: growth is reserved up front in a
            caller-owned arena.

        max_iter : int, optional
            Guess-and-verify passes a date may take before it is reported as
            unconverged.

        init_regime : ndarray, optional
            A starting guess, one row per shock date in the layout
            :attr:`~SimResult.regimes` can feed back in. It may cover the
            leading dates only, and the rest carry the previous date's converged
            guess shifted forward. Rows shorter than the horizon relax into the tail;
            longer ones raise the horizon to their own length, up to the growth cap.
            All relaxed by default, and it seeds the search rather than fixing the answer.

        curb_retrench : bool, optional
            Give up one binding date per pass instead of every date the latch
            wants relaxed. Damps a guess that oscillates.

        reset_regime : bool, optional
            Start every date from the all-relaxed guess rather than the previous
            date's, shifted.

        reset_check_ahead : bool, optional
            Let a reset also drop a horizon that grew back to
            ``check_ahead_periods``. Only meaningful with ``reset_regime``.

        Returns
        -------
        SimResult
            The piecewise path in levels, with the realized regimes and the
            per-date convergence record beside it.
        """
        path = self._simulate_state_matrix(
            T,
            shocks,
            shock_scale,
            x0=x0,
            check_ahead_periods=check_ahead_periods,
            max_check_ahead_periods=max_check_ahead_periods,
            max_iter=max_iter,
            init_regime=init_regime,
            curb_retrench=curb_retrench,
            reset_regime=reset_regime,
            reset_check_ahead=reset_check_ahead,
        )
        return self._assemble_simulation(path, observables)

    def sim_reference(
        self,
        T: int,
        shocks: (
            Mapping[str | Sequence[str], Shock | NDF]
            | Sequence[Shock | ShockPath]
            | None
        ) = None,
        shock_scale: float = 1.0,
        x0: Mapping[str, float] | list[float] | ndarray | None = None,
        observables: bool = False,
    ) -> SimResult:
        return FirstOrderSolvedModel(self.config, self.compiled, self.policy.ref).sim(
            T, shocks, shock_scale, x0=x0, observables=observables
        )
