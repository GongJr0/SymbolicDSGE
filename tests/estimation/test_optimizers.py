# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

# type: ignore
import re

import numpy as np
import pytest

from SymbolicDSGE.estimation import LBFGSB, NelderMead

_INVALID_COUNTS = [-1, 1.0, np.int64(5), "10", None]
_INVALID_REALS = [-1e-9, float("nan"), float("inf"), "1e-4", None]


def _message(cls, name, rule):
    return re.escape(f"{cls.__name__}.{name} must be {rule}")


@pytest.mark.parametrize("cls", [LBFGSB, NelderMead])
@pytest.mark.parametrize("name", ["maxiter", "maxfun"])
def test_caps_accept_zero(cls, name):
    assert getattr(cls(**{name: 0}), name) == 0


@pytest.mark.parametrize("cls", [LBFGSB, NelderMead])
@pytest.mark.parametrize("name", ["maxiter", "maxfun"])
@pytest.mark.parametrize("value", _INVALID_COUNTS)
def test_caps_reject_anything_but_a_non_negative_int(cls, name, value):
    with pytest.raises(ValueError, match=_message(cls, name, "a non-negative integer")):
        cls(**{name: value})


@pytest.mark.parametrize("name", ["maxcor", "maxls"])
@pytest.mark.parametrize("value", [0, *_INVALID_COUNTS])
def test_lbfgsb_counts_reject_anything_but_a_positive_int(name, value):
    with pytest.raises(ValueError, match=_message(LBFGSB, name, "a positive integer")):
        LBFGSB(**{name: value})


@pytest.mark.parametrize(
    ("cls", "name"),
    [(LBFGSB, "ftol"), (LBFGSB, "gtol"), (NelderMead, "xatol"), (NelderMead, "fatol")],
)
@pytest.mark.parametrize("value", [0, 0.0, 1e-12])
def test_tolerances_accept_zero_and_positive_reals(cls, name, value):
    assert getattr(cls(**{name: value}), name) == value


@pytest.mark.parametrize(
    ("cls", "name"),
    [(LBFGSB, "ftol"), (LBFGSB, "gtol"), (NelderMead, "xatol"), (NelderMead, "fatol")],
)
@pytest.mark.parametrize("value", _INVALID_REALS)
def test_tolerances_reject_negative_non_finite_and_non_real(cls, name, value):
    with pytest.raises(
        ValueError, match=_message(cls, name, "finite and non-negative")
    ):
        cls(**{name: value})


@pytest.mark.parametrize("value", [None, 1e-6])
def test_fd_step_accepts_none_and_a_positive_step(value):
    assert LBFGSB(fd_step=value).fd_step == value


@pytest.mark.parametrize("value", [0.0, -1e-6, float("nan"), float("inf"), "1e-6"])
def test_fd_step_rejects_anything_but_a_positive_finite_real(value):
    with pytest.raises(
        ValueError, match=_message(LBFGSB, "fd_step", "finite and positive")
    ):
        LBFGSB(fd_step=value)


def _mutated():
    opt = LBFGSB()
    opt.maxcor = 0
    return opt


def test_mle_validates_the_optimizer_at_the_call(post82_estimator):
    with pytest.raises(ValueError, match=_message(LBFGSB, "maxcor", "a positive")):
        post82_estimator().mle(optimizer=_mutated())


def test_map_validates_the_optimizer_at_the_call(mcmc_estimator):
    with pytest.raises(ValueError, match=_message(LBFGSB, "maxcor", "a positive")):
        mcmc_estimator.map(optimizer=_mutated())


def test_mcmc_validates_the_map_optimizer_at_the_call(mcmc_estimator):
    with pytest.raises(ValueError, match=_message(LBFGSB, "maxcor", "a positive")):
        mcmc_estimator.mcmc(n_draws=1, map_optimizer=_mutated())
