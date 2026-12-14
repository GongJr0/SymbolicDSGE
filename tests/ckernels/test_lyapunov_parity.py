"""The Schur Lyapunov solve against Dynare's ``lyapunov_symm``.

Goldens from ``tests/fixtures/dynare/make_gali_2015_moments_goldens.m``: the
state block of Gali (2015) ch. 3, whose roots are real, and a synthetic case
with a complex pair. Both carry one exact unit root. ``U`` spans the unit-root
Schur vectors and is unique only up to rotation, so its projector is compared.
"""

from __future__ import annotations

import numpy as np
import pytest

from SymbolicDSGE._ckernels.core import moments as m
from tests.fixtures.goldens import load_dynare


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
