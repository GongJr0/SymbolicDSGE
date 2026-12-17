# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Native estimation kernels: the packed log-prior program and the correlation
covariance transforms.

If the extension is not built, importing this module raises ``ImportError``.
"""

from ._prior_program import (
    cov_from_unconstrained,
    unconstrained_from_corr_chol,
)
from ._estimation import (
    run_estimation,
    run_mcmc,
    loglik,
    logprior,
    logpost,
)

from ._mcmc_diagnostics import (
    ess_rhat,
    bulk_ess_rn_rhat,
    ess_quantile,
    hpd_intervals,
    mcse_quantile,
    marginal_kde,
)

from ._status import EstimStatus

__all__ = [
    "EstimStatus",
    "run_mcmc",
    "run_estimation",
    "loglik",
    "logprior",
    "logpost",
    "cov_from_unconstrained",
    "unconstrained_from_corr_chol",
    "ess_rhat",
    "bulk_ess_rn_rhat",
    "ess_quantile",
    "hpd_intervals",
    "mcse_quantile",
    "marginal_kde",
]
