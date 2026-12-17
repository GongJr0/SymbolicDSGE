# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""The Schur Lyapunov solve against Dynare's ``lyapunov_symm``.

Goldens from ``tests/fixtures/dynare/make_gali_2015_moments_goldens.m``: the
state block of Gali (2015) ch. 3, whose roots are real, and a synthetic case
with a complex pair. Both carry one exact unit root. ``U`` spans the unit-root
Schur vectors and is unique only up to rotation, so its projector is compared.

The three-mode solve ``X = X x1 A x2 A x3 A + R`` has no Dynare counterpart and
is checked against its defining equation. ``A`` is a block-diagonal spectrum
moved off quasi-triangular form by a fixed well-conditioned similarity, so the
Schur blocks the solve meets are known; three complex pairs put every leaf
size, 1 to 8 unknowns, through it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import block_diag

from SymbolicDSGE._ckernels.core import moments as m
from tests.fixtures.goldens import load_dynare

SDSGE_LYAPUNOV_UNIT_ROOT = -1903


@pytest.fixture(scope="module")
def lyap():
    return load_dynare("gali_2015_moments_goldens").lyap


@pytest.mark.parametrize("case", ["gali", "synthetic"])
def test_lyapunov_matches_lyapunov_symm(lyap, case):
    A, W, X, U = (getattr(lyap, f"{case}_{k}") for k in "AWXU")
    U = U.reshape(A.shape[0], -1)

    status, X_ours, U_ours = m.lyapunov(A, W)

    assert status == 0
    assert U_ours.shape == U.shape
    np.testing.assert_allclose(X_ours, X, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(U_ours @ U_ours.T, U @ U.T, atol=1e-12)


def _pair(r: float, theta: float) -> np.ndarray:
    return r * np.array(
        [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
    )


def _system(blocks, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    T = block_diag(*[np.atleast_2d(b) for b in blocks])
    n = T.shape[0]
    S = np.eye(n) + 0.1 * rng.standard_normal((n, n))
    R = rng.standard_normal((n, n, n))
    return S @ T @ np.linalg.inv(S), (R + R.transpose(0, 2, 1)) / 2


SPECTRA = {
    "two_pairs_two_reals": [_pair(0.9, 0.6), 0.7, _pair(0.8, 1.1), -0.5],
    "adjacent_pairs": [_pair(0.95, 0.3), _pair(0.7, 2.0), 0.4],
    "all_real": [0.9, -0.6, 0.3, 0.75, 0.1],
    "near_unit_pair": [_pair(0.9977, 0.05), 0.5, 0.2],
    "three_pairs": [_pair(0.85, 0.4), _pair(0.6, 1.3), _pair(0.9, 2.5)],
}


@pytest.mark.parametrize("blocks", SPECTRA.values(), ids=SPECTRA.keys())
def test_lyapunov3_solves_the_equation(blocks):
    A, R = _system(blocks, seed=7)

    status, X = m.lyapunov3(A, R)

    assert status == 0
    residual = X - np.einsum("ai,bj,ck,ijk->abc", A, A, A, X) - R
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)
    np.testing.assert_array_equal(X, X.transpose(0, 2, 1))


def test_lyapunov3_scalar_is_the_closed_form():
    status, X = m.lyapunov3(np.array([[0.8]]), np.array([[[2.0]]]))

    assert status == 0
    assert X[0, 0, 0] == pytest.approx(2.0 / (1.0 - 0.8**3), rel=1e-15)


def test_lyapunov3_reports_a_unit_root():
    A, R = _system([_pair(0.9, 0.6), 1.0, 0.5], seed=3)

    status, _ = m.lyapunov3(A, R)

    assert status == SDSGE_LYAPUNOV_UNIT_ROOT


def test_lyapunov3_rejects_r_asymmetric_in_its_last_two_indices():
    A, R = _system([0.5, 0.3], seed=0)
    R[0, 0, 1] += 1.0

    with pytest.raises(ValueError, match="symmetric"):
        m.lyapunov3(A, R)
