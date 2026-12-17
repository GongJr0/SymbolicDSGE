# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Status enum and message mappings for estimation routines."""
from enum import IntEnum, unique

cdef extern from "../_common/sdsge_common.h":
    int SDSGE_OK

cdef extern from "../optim/optim.h":
    int SDSGE_OPTIM_EMAXITER
    int SDSGE_OPTIM_EMAXFUN
    int SDSGE_OPTIM_ELINESEARCH

cdef extern from "estimation.h":
    int SDSGE_ESTIMATION_ENOTSPD
    int SDSGE_ESTIMATION_EHESSIAN
    int SDSGE_ESTIMATION_ECOVNOTRUN

cdef extern from "mcmc.h":
    int SDSGE_MCMC_EPOINTINIT
    int SDSGE_MCMC_ENOTRUN


@unique
class EstimStatus(IntEnum):
    """Codes produced by the native estimation routines."""
    OK = SDSGE_OK
    EMAXITER = SDSGE_OPTIM_EMAXITER
    EMAXFUN = SDSGE_OPTIM_EMAXFUN
    ELINESEARCH = SDSGE_OPTIM_ELINESEARCH
    ENOTSPD = SDSGE_ESTIMATION_ENOTSPD
    EHESSIAN = SDSGE_ESTIMATION_EHESSIAN
    ECOVNOTRUN = SDSGE_ESTIMATION_ECOVNOTRUN
    EPOINTINIT = SDSGE_MCMC_EPOINTINIT
    ENOTRUN = SDSGE_MCMC_ENOTRUN

    @property
    def message(self) -> str:
        """Return a human-readable message for the status code."""
        return _MESSAGES[self]


_MESSAGES = {
    EstimStatus.OK: "Routine terminated successfully.",
    EstimStatus.EMAXITER: "Maximum iterations reached.",
    EstimStatus.EMAXFUN: "Maximum function evaluations reached.",
    EstimStatus.ELINESEARCH: "Line search failed.",
    EstimStatus.ENOTSPD: ("Hessian at the evaluated point is "
                          "not symmetric positive definite."),
    EstimStatus.EHESSIAN: ("The finite-difference Hessian could not be "
                           "computed at the evaluated point."),
    EstimStatus.ECOVNOTRUN: ("Parameter covariance computation did not run "
                             "due to an optimizer failure. See `status`."),
    EstimStatus.EPOINTINIT: ("Multi-chain initial point search failed: A parameter "
                             "vector with finite log-posterior could not be found. "
                             "Lower `init_scale`."),
    EstimStatus.ENOTRUN: ("The chain did not run due to an upstream error "
                          "before sampling. Check the error messages on other chains."),
}
