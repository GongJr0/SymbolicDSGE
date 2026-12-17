# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Second-order theoretical moments against Dynare's pruned state space.

Goldens from ``tests/fixtures/dynare/make_rbc_multishock_second_order_goldens.m``:
the three-shock correlated RBC, whose AR(2) discount factor puts a complex root
pair in the state transition. Dynare reports the declared variables, ``g_obs``
among them, which is an observable on our side and so reaches the moments
through the second-order measurement expansion. Its decompositions at order 2
are those of the first-order part of the solution, as ours are.

The fixture declares no ``varobs``, so Dynare has no measurement error here; the
noise switch shares its code with first order and is covered there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from SymbolicDSGE.core.resolvers import shock_covariance
from tests.fixtures.goldens import load_dynare

RTOL = 1e-9
# Dynare zeroes covariances below 1e-12.
ATOL = 1e-10


@pytest.fixture(scope="module")
def dyn():
    return load_dynare("rbc_multishock_second_order_goldens").mom


@pytest.fixture(scope="module")
def names(dyn):
    """Dynare's rows, which name our variables and observables as they are."""
    return list(dyn.names)


def _close(sdsge, dyn_value):
    np.testing.assert_allclose(sdsge, dyn_value, rtol=RTOL, atol=ATOL)


def _autocov(dyn):
    """(K, n, n) from Dynare's autocorrelations, which it stores normalized."""
    sd = np.sqrt(np.diag(dyn.var))
    return dyn.autocorr * np.outer(sd, sd)


# --- inputs -----------------------------------------------------------------


def test_dynares_rows_are_ours(solved_multishock, names):
    assert set(names) <= set(solved_multishock.mean().index)


def test_shock_covariance_matches_sigma_e(solved_multishock, dyn):
    assert solved_multishock.compiled.shock_names == dyn.exo_names
    np.testing.assert_allclose(shock_covariance(solved_multishock.config), dyn.Sigma_e)


# --- moments ----------------------------------------------------------------


def test_mean(solved_multishock, dyn, names):
    _close(solved_multishock.mean()[names], dyn.mean)


def test_std(solved_multishock, dyn, names):
    _close(solved_multishock.std()[names], np.sqrt(np.diag(dyn.var)))


def test_cov(solved_multishock, dyn, names):
    _close(solved_multishock.cov().loc[names, names], dyn.var)


def test_corr(solved_multishock, dyn, names):
    _close(solved_multishock.corr().loc[names, names], dyn.corr)


def test_autocov(solved_multishock, dyn, names):
    K = int(dyn.ar)
    rows = pd.MultiIndex.from_product([range(1, K + 1), names])
    sdsge = solved_multishock.autocov(K).loc[rows, names].to_numpy()
    _close(sdsge.reshape(K, len(names), -1), _autocov(dyn))


def test_autocorr(solved_multishock, dyn, names):
    K = int(dyn.ar)
    _close(
        solved_multishock.autocorr(K).loc[names],
        np.diagonal(dyn.autocorr, axis1=1, axis2=2).T,
    )


# --- decompositions ---------------------------------------------------------


def test_var_decomp(solved_multishock, dyn, names):
    _close(solved_multishock.var_decomp().loc[names], dyn.vardec / 100)


def test_fevd(solved_multishock, dyn, names):
    steps = dyn.steps.astype(int).tolist()
    # Loaded with the trailing axis moved first; back to (nsteps, nvar, nexo).
    dyn_value = np.transpose(dyn.cond_vardec, (2, 1, 0))
    rows = pd.MultiIndex.from_product([steps, names])
    sdsge = solved_multishock.fevd(steps).loc[rows].to_numpy()
    _close(sdsge.reshape(len(steps), len(names), -1), dyn_value)
