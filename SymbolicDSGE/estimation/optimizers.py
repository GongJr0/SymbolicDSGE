"""Config containers for optimizers used in estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, ClassVar


def _check_count(opt: "Optimizer", name: str) -> None:
    value = getattr(opt, name)
    if not isinstance(value, int) or value < 1:
        raise ValueError(
            f"{type(opt).__name__}.{name} must be a positive integer; got {value!r}."
        )


def _check_real(opt: "Optimizer", name: str, *, allow_zero: bool) -> None:
    value = getattr(opt, name)
    if (
        not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        sign = "non-negative" if allow_zero else "positive"
        raise ValueError(
            f"{type(opt).__name__}.{name} must be finite and {sign}; got {value!r}."
        )


@dataclass
class Optimizer:
    method: ClassVar[str]
    maxiter: int = 15000
    maxfun: int = 15000

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _check_count(self, "maxiter")
        _check_count(self, "maxfun")

    def to_spec(self) -> dict[str, Any]:
        """Convert the optimizer to a specification dictionary."""
        return {
            "method": self.method,
            "params": {f.name: getattr(self, f.name) for f in fields(self)},
        }

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> Optimizer:
        """Create an optimizer from a specification dictionary."""
        by_method = {c.method: c for c in Optimizer.__subclasses__()}
        return by_method[spec["method"]](**spec["params"])


@dataclass
class NelderMead(Optimizer):
    """
    Nelder-Mead optimization algorithm configuration.

    Parameters
    ----------
    maxiter : int
        Maximum number of iterations for the optimization algorithm. The optimization will stop if this limit is reached.
    maxfun : int
        Maximum number of function evaluations for the optimization algorithm. The optimization will stop if this limit is reached.
    xatol : float
        Nelder-Mead convergence criterion. The optimization will stop when the change in the parameter vector is less than ``xatol``.
    fatol : float
        Nelder-Mead convergence criterion. The optimization will stop when the change in the objective function is less than ``fatol``.
    """

    method: ClassVar[str] = "Nelder-Mead"
    xatol: float = 1e-4
    fatol: float = 1e-4

    def _validate(self) -> None:
        super()._validate()
        _check_real(self, "xatol", allow_zero=True)
        _check_real(self, "fatol", allow_zero=True)


@dataclass
class LBFGSB(Optimizer):
    """
    L-BFGS-B optimization algorithm configuration.

    Parameters
    ----------
    maxiter : int
        Maximum number of iterations for the optimization algorithm. The optimization will stop if this limit is reached.
    maxfun : int
        Maximum number of function evaluations for the optimization algorithm. The optimization will stop if this limit is reached.
    maxcor : int
        L-BFGS-B memory parameter. The number of previous gradients and updates to store for approximating the inverse Hessian matrix.
        Larger values may improve convergence but increase memory usage.
    maxls : int
        Maximum number of line search steps for the optimization algorithm. The optimization will stop if this limit is reached.
    ftol : float
        L-BFGS-B convergence criterion. The optimization will stop when the change in the objective function is less than ``ftol``.
    gtol : float
        L-BFGS-B convergence criterion. The optimization will stop when the projected gradient is less than ``gtol``.
    fd_step : float | None
        Step size for finite difference approximation of gradients. If ``None``, the algorithm will choose an appropriate step size automatically.
    """

    method: ClassVar[str] = "L-BFGS-B"
    maxcor: int = 10
    maxls: int = 20
    ftol: float = 2.22e-9
    gtol: float = 1e-5
    fd_step: float | None = None

    def _validate(self) -> None:
        super()._validate()
        _check_count(self, "maxcor")
        _check_count(self, "maxls")
        _check_real(self, "ftol", allow_zero=True)
        _check_real(self, "gtol", allow_zero=True)
        if self.fd_step is not None:
            _check_real(self, "fd_step", allow_zero=False)
