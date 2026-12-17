# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""First-order theoretical moments against Dynare, Gali (2015) ch. 3.

Goldens from ``tests/fixtures/dynare/make_gali_2015_moments_goldens.m``. The
model has an exact unit root that ``p``, ``w``, and ``m_nominal`` load on, a
correlation between ``eps_a`` and ``eps_z``, and measurement noise on both
observables; the script sets the last two, and the fixture below mirrors them.

Dynare moments never include measurement noise, so the ``measurement_noise``
oracles add ``H`` to Dynare's ``var``. Its ``_ME`` decompositions are compared
directly.
"""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from SymbolicDSGE.core import parse_config, solve_model
from SymbolicDSGE.core.resolvers import measurement_covariance, shock_covariance
from tests.fixtures.goldens import load_dynare

RTOL = 1e-9
# Dynare zeroes covariances below 1e-12.
ATOL = 1e-10

DYNARE_TO_OURS = {"pi_ann": "obs_pi_ann", "i_ann": "obs_i_ann"}


@pytest.fixture(scope="module")
def dyn():
    return load_dynare("gali_2015_moments_goldens").mom


@pytest.fixture(scope="module")
def solved(dyn, gali_2015_test_model_path):
    sd = np.sqrt(np.diag(dyn.Sigma_e))
    a, z = dyn.exo_names.index("eps_a"), dyn.exo_names.index("eps_z")
    meas = dict(zip(dyn.varobs, np.sqrt(np.diag(dyn.H))))

    config = parse_config(gali_2015_test_model_path)
    config.calibration.parameters["corr_eps_a_eps_z"] = float(
        dyn.Sigma_e[a, z] / (sd[a] * sd[z])
    )
    config.calibration.shocks.corr[("eps_a", "eps_z")] = "corr_eps_a_eps_z"
    return solve_model(
        config,
        parameters={
            "meas_obs_pi_ann": float(meas["pi_ann"]),
            "meas_obs_i_ann": float(meas["i_ann"]),
        },
    )


@pytest.fixture(scope="module")
def names(dyn):
    """Our labels in Dynare's declaration order."""
    return [DYNARE_TO_OURS.get(n, n) for n in dyn.endo_names]


def _close(ours, expected):
    np.testing.assert_allclose(ours, expected, rtol=RTOL, atol=ATOL)


def _var(dyn, noise):
    if not noise:
        return dyn.var
    obs = [dyn.endo_names.index(v) for v in dyn.varobs]
    out = dyn.var.copy()
    out[np.ix_(obs, obs)] += dyn.H
    return out


def _autocov(dyn):
    """(K, n, n) from Dynare's autocorrelations, which it stores normalized."""
    sd = np.sqrt(np.diag(dyn.var))
    return dyn.autocorr * np.outer(sd, sd)


def _with_noise(dyn, shares, me_shares):
    """Append a noise column: Dynare's _ME rows, zero elsewhere."""
    noise = np.where(np.isnan(shares[..., :1]), np.nan, 0.0)
    out = np.concatenate((shares, noise), axis=-1)
    out[..., [dyn.endo_names.index(v) for v in dyn.me_rows], :] = me_shares
    return out


# --- inputs -----------------------------------------------------------------


def test_outputs_are_dynares_variables(solved, names):
    assert sorted(solved.mean().index) == sorted(names)


def test_shock_covariance_matches_sigma_e(solved, dyn):
    assert solved.compiled.shock_names == dyn.exo_names
    np.testing.assert_allclose(shock_covariance(solved.config), dyn.Sigma_e)


def test_measurement_covariance_matches_h(solved, dyn):
    obs = [DYNARE_TO_OURS[v] for v in dyn.varobs]
    np.testing.assert_allclose(
        measurement_covariance(solved.config, observables=obs), dyn.H
    )


# --- moments ----------------------------------------------------------------


def test_mean(solved, dyn, names):
    _close(solved.mean()[names], dyn.mean)


@pytest.mark.parametrize("noise", [False, True])
def test_std(solved, dyn, names, noise):
    _close(
        solved.std(measurement_noise=noise)[names], np.sqrt(np.diag(_var(dyn, noise)))
    )


@pytest.mark.parametrize("noise", [False, True])
def test_cov(solved, dyn, names, noise):
    _close(solved.cov(measurement_noise=noise).loc[names, names], _var(dyn, noise))


@pytest.mark.parametrize("noise", [False, True])
def test_corr(solved, dyn, names, noise):
    var = _var(dyn, noise)
    sd = np.sqrt(np.diag(var))
    _close(
        solved.corr(measurement_noise=noise).loc[names, names], var / np.outer(sd, sd)
    )


def test_autocov(solved, dyn, names):
    K = int(dyn.ar)
    rows = pd.MultiIndex.from_product([range(1, K + 1), names])
    ours = solved.autocov(K).loc[rows, names].to_numpy().reshape(K, len(names), -1)
    _close(ours, _autocov(dyn))


@pytest.mark.parametrize("noise", [False, True])
def test_autocorr(solved, dyn, names, noise):
    K = int(dyn.ar)
    own = np.diagonal(_autocov(dyn), axis1=1, axis2=2).T
    _close(
        solved.autocorr(K, measurement_noise=noise).loc[names],
        own / np.diag(_var(dyn, noise))[:, None],
    )


# --- decompositions ---------------------------------------------------------


@pytest.mark.parametrize("noise", [False, True])
def test_var_decomp(solved, dyn, names, noise):
    expected = dyn.vardec / 100
    if noise:
        expected = _with_noise(dyn, expected, dyn.vardec_me / 100)
    _close(solved.var_decomp(measurement_noise=noise).loc[names], expected)


@pytest.mark.parametrize("noise", [False, True])
def test_fevd(solved, dyn, names, noise):
    steps = dyn.steps.astype(int).tolist()
    # Loaded with the trailing axis moved first; back to (nsteps, nvar, nexo).
    expected = np.transpose(dyn.cond_vardec, (2, 1, 0))
    if noise:
        expected = _with_noise(
            dyn, expected, np.transpose(dyn.cond_vardec_me, (2, 1, 0))
        )
    rows = pd.MultiIndex.from_product([steps, names])
    ours = solved.fevd(steps, measurement_noise=noise).loc[rows].to_numpy()
    _close(ours.reshape(len(steps), len(names), -1), expected)
