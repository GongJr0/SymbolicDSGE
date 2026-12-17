# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Coverage for estimator module-level helpers and small edge branches."""

from __future__ import annotations

import numpy as np
from numpy import float64

from SymbolicDSGE.estimation.results import MCMCResult

from tests._result_helpers import make_mcmc_result


def _mcmc_result() -> MCMCResult:
    return make_mcmc_result(
        param_names=["a"],
        samples=np.zeros((1, 2, 1), dtype=float64),
        sampler_config={"adapt": True},
    )
