# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core._shocks import NativeShockPlan
from ...estimation.backend import EstimDTO
from ...estimation.optimizers import Optimizer
from ...monte_carlo.native_lowering import FloatInputBinding

from ._arenas import ArenaAllocation

from ..._diag_tests.distributions import (
    DistributionParameter,
    ReferenceDistribution,
)

NDF = NDArray[np.float64]
NDI = NDArray[np.int64]

class NativeRunResult(NamedTuple):
    status: int
    halt_rep_idx: int
    halt_step_idx: int
    halt_status: int
    wall_elapsed_s: float
    step_elapsed_s_by_worker: NDF | None
    step_counts_by_worker: NDI | None
    retained_reps: dict[str, NDI]

class NativeStep:
    @property
    def name(self) -> str: ...
    @property
    def test_distribution(self) -> ReferenceDistribution | None: ...
    @property
    def test_df(
        self,
    ) -> DistributionParameter | tuple[DistributionParameter, ...] | None: ...
    @property
    def param_names(self) -> tuple[str, ...] | None: ...

DEFAULT_DDOF: int
DEFAULT_OFFSET: float
DEFAULT_ORDER: int
DEFAULT_WINDOW: int
DEFAULT_INTERCEPT: bool
DEFAULT_MAX_ITER: int
DEFAULT_TOL: float
DEFAULT_L1_RATIO: float
DEFAULT_RIDGE_GS_CRITERION: int
DEFAULT_ELASTIC_NET_GS_CRITERION: int
DEFAULT_ROBUST: bool
DEFAULT_WALD_KIND: int
DEFAULT_WALD_KERNEL: int
DEFAULT_WALD_BANDWIDTH_MODE: int
DEFAULT_WALD_MANUAL_BANDWIDTH: int
DEFAULT_LJUNG_BOX_LAGS: int
DEFAULT_BREUSCH_GODFREY_LAGS: int
DEFAULT_T_BREAK: int

def payload_step(name: str, value: ArrayLike) -> NativeStep: ...
def raw_model_data_step(
    name: str,
    states: ArrayLike | None = None,
    shocks: ArrayLike | None = None,
    observables: ArrayLike | None = None,
) -> NativeStep: ...
def simulate1_step(
    name: str,
    measurement_addr: int,
    T: int,
    n_var: int,
    n_exog: int,
    n_par: int,
    n_obs: int,
    shocks: NativeShockPlan | None = None,
) -> NativeStep: ...
def simulate2_step(
    name: str,
    measurement_addr: int,
    T: int,
    n_state: int,
    n_ctrl: int,
    n_exog: int,
    n_par: int,
    n_obs: int,
    shocks: NativeShockPlan | None = None,
) -> NativeStep: ...
def filter_linear_step(
    name: str,
    T: int,
    n_var: int,
    n_obs: int,
    n_exog: int,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
) -> NativeStep: ...
def filter_extended_step(
    name: str,
    measurement_addr: int,
    jacobian_addr: int,
    T: int,
    n_var: int,
    n_obs: int,
    n_exog: int,
    n_par: int,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
) -> NativeStep: ...
def filter_unscented_step(
    name: str,
    measurement_addr: int,
    T: int,
    n_state: int,
    n_ctrl: int,
    n_exog: int,
    n_obs: int,
    n_par: int,
    alpha: float,
    beta: float,
    kappa: float,
    symmetrize: bool,
    jitter: float,
) -> NativeStep: ...
def smoother_linear_step(
    name: str,
    T: int,
    n_var: int,
    n_obs: int,
    n_exog: int,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
) -> NativeStep: ...
def smoother_extended_step(
    name: str,
    measurement_addr: int,
    jacobian_addr: int,
    T: int,
    n_var: int,
    n_obs: int,
    n_exog: int,
    n_par: int,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
) -> NativeStep: ...
def smoother_unscented_step(
    name: str,
    measurement_addr: int,
    T: int,
    n_state: int,
    n_ctrl: int,
    n_exog: int,
    n_obs: int,
    n_par: int,
    alpha: float,
    beta: float,
    kappa: float,
    symmetrize: bool,
    jitter: float,
) -> NativeStep: ...
def transform_step(
    name: str,
    kind: str,
    n: int,
    p: int,
    ddof: int = 0,
    offset: float = 0.0,
    order: int = 1,
    window: int = 10,
    function_address: int = 0,
    backing: object | None = None,
    output_n: int = -1,
    output_p: int = -1,
) -> NativeStep: ...
def ols_step(name: str, n: int, p: int, intercept: bool = True) -> NativeStep: ...
def ridge_step(
    name: str, n: int, p: int, alpha: float, intercept: bool = True
) -> NativeStep: ...
def ridge_gs_step(
    name: str,
    n: int,
    p: int,
    start: float,
    stop: float,
    num: int,
    criterion: int = 1,
    intercept: bool = True,
) -> NativeStep: ...
def lasso_step(
    name: str,
    n: int,
    p: int,
    alpha: float,
    max_iter: int = 1000,
    tol: float = 1e-10,
    intercept: bool = True,
) -> NativeStep: ...
def lasso_gs_step(
    name: str,
    n: int,
    p: int,
    start: float,
    stop: float,
    num: int,
    max_iter: int = 1000,
    tol: float = 1e-10,
    intercept: bool = True,
) -> NativeStep: ...
def elastic_net_step(
    name: str,
    n: int,
    p: int,
    alpha: float,
    l1_ratio: float = 0.5,
    max_iter: int = 1000,
    tol: float = 1e-10,
    intercept: bool = True,
) -> NativeStep: ...
def elastic_net_gs_step(
    name: str,
    n: int,
    p: int,
    start: float,
    stop: float,
    num: int,
    l1_ratio: float = 0.5,
    criterion: int = 3,
    max_iter: int = 1000,
    tol: float = 1e-10,
    intercept: bool = True,
) -> NativeStep: ...
def wald_step(
    name: str,
    target: ArrayLike,
    n: int,
    q: int,
    manual_bandwidth: int = 0,
    kernel_id: int = 0,
    bandwidth_mode: int = 3,
    kind: int = 0,
) -> NativeStep: ...
def ljung_box_step(name: str, n: int, lags: int = 10) -> NativeStep: ...
def jarque_bera_step(name: str, n: int) -> NativeStep: ...
def breusch_pagan_step(
    name: str, n: int, k: int, robust: bool = False
) -> NativeStep: ...
def breusch_godfrey_step(name: str, n: int, k: int, lags: int = 1) -> NativeStep: ...
def cusum_step(name: str, n: int, p: int) -> NativeStep: ...
def cusumsq_step(name: str, n: int, p: int) -> NativeStep: ...
def chow_step(name: str, n: int, p: int, t_break: int = 10) -> NativeStep: ...
def estimation_step(
    name: str,
    ctx_dto: EstimDTO,
    theta0: NDF,
    lo: NDF,
    hi: NDF,
    has_priors: bool,
    opt: Optimizer,
    cov_fd_step_scale: float,
    cov_fd_absolute_floor: float,
    param_names: Sequence[str],
) -> NativeStep: ...
def run(
    allocation: ArenaAllocation,
    steps: Sequence[NativeStep],
    input_bindings: Sequence[Sequence[FloatInputBinding]] | None = None,
    fail_fast: bool = False,
    profile_steps: bool = False,
) -> NativeRunResult: ...
