# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Dynare parity for the three-shock correlated RBC at second order.

The decision rule, the risk correction against a full covariance rather than one
variance, and the pruned simulation and IRF paths with all three innovations
live at once. Goldens come raw from
``tests/fixtures/dynare/make_rbc_multishock_second_order_goldens.m``; every
alignment with sdsge layout is here.

This fixture exists for what the single-shock one in test_second_order_rbc.py
cannot reach: every cross term between distinct innovations, a full shock
covariance, a correlated ghs2, and, through the AR(2) discount factor, a complex
root pair in the state transition.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from SymbolicDSGE._ckernels.core._core import bicomplex_hessian, klein_preprocess
from SymbolicDSGE.core.resolvers import shock_covariance
from SymbolicDSGE._ckernels.core import second_order
from tests.fixtures.goldens import load_dynare

_MS_STDS = ("sig_z", "sig_d", "sig_g")
_MS_CORRS = {(0, 1): "corr_zd", (0, 2): "corr_zg", (1, 2): "corr_dg"}
_MS_SHOCKS = ("e_z", "e_d", "e_g")
_MS_LINEAR_STATES = ("z", "d", "g", "d_lag1")

#: Dynare carries d(-2) through an auxiliary variable holding d(-1), which is
#: our lag aux of d.
_DYNARE_TO_SDSGE = {"AUX_ENDO_LAG_3_1": "d_lag1"}


@pytest.fixture(scope="module")
def golden():
    return load_dynare("rbc_multishock_second_order_goldens")


def _sdsge(names: list[str]) -> list[str]:
    return [_DYNARE_TO_SDSGE.get(n, n) for n in names]


def _ms_preproc(solved):
    """(a, b, f_xx) at the solved steady state, enough to re-run the solve with a
    covariance."""
    compiled = solved.compiled
    par = np.array(
        [float(solved.config.calibration.parameters[p]) for p in compiled.calib_params],
        dtype=np.float64,
    )
    n_eq = len(compiled.var_names)
    ss = solved.policy.steady_state
    cf = compiled.construct_objective_cfunc()
    cf_bc = compiled.construct_objective_cfunc_bicomplex()
    a, b, _, _ = klein_preprocess(cf.address, ss, par, n_eq, compiled.n_exog)
    return a, b, bicomplex_hessian(cf_bc.address, ss, par, compiled.n_exog, n_eq)


def _ms_covariance(solved) -> np.ndarray:
    """The 3x3 innovation covariance the yaml calibrates, read straight off the
    parameters."""
    calib = solved.config.calibration.parameters
    stds = np.array([float(calib[sp.Symbol(s)]) for s in _MS_STDS])
    corr = np.eye(3)
    for (i, j), name in _MS_CORRS.items():
        corr[i, j] = corr[j, i] = float(calib[sp.Symbol(name)])
    return corr * np.outer(stds, stds)


def _stack(h: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The state and control blocks of one tensor as Dynare's stacked rule. Our
    canonical order is states then controls, so ``compiled.idx`` indexes it."""
    return np.concatenate([h, g])


def _ms_axes(compiled, dr) -> tuple[list[str], list[int], list[int], list[int]]:
    """Dynare's DR rows we carry as variables, and the (row, state column, shock
    column) permutations from sdsge order to the golden's."""
    rows = [n for n in _sdsge(dr.dr_names) if n in compiled.idx]
    ri = [compiled.idx[n] for n in rows]
    si = [compiled.idx[n] for n in _sdsge(dr.state_names)]
    ei = [compiled.shock_names.index(n) for n in dr.exo_names]
    return rows, ri, si, ei


def _dr_rows(dr, rows: list[str]) -> list[int]:
    names = _sdsge(dr.dr_names)
    return [names.index(n) for n in rows]


def test_multishock_first_order_matches_dynare(solved_multishock, golden):
    """ghx and ghu with three shocks."""
    solved, compiled = solved_multishock, solved_multishock.compiled
    pol, dr = solved.policy, golden.dr
    rows, ri, si, ei = _ms_axes(compiled, dr)
    gi = _dr_rows(dr, rows)

    ghx = _stack(np.real(pol.p), np.real(pol.f))[np.ix_(ri, si)]
    ghu = np.real(pol.B)[np.ix_(ri, ei)]

    np.testing.assert_allclose(ghx, dr.ghx[gi], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(ghu, dr.ghu[gi], rtol=1e-10, atol=1e-11)


def test_multishock_second_order_matches_dynare(solved_multishock, golden):
    """ghxx, ghxu and ghuu with three shocks, every DR row we carry.

    ghxu and ghuu are the payload: with one shock they are a rescaling of ghxx
    and constrain nothing new, but here they carry the cross terms between
    distinct innovations, which no single-shock model has. Dynare's columns are
    Kronecker pairs, so a row-major reshape splits them.
    """
    solved, compiled = solved_multishock, solved_multishock.compiled
    pol, dr = solved.policy, golden.dr
    rows, ri, si, ei = _ms_axes(compiled, dr)
    gi = _dr_rows(dr, rows)
    ns, ne = len(si), len(ei)

    for label, tensor, ix, expected, shape in (
        ("ghxx", _stack(pol.hxx, pol.gxx), (ri, si, si), dr.ghxx, (ns, ns)),
        ("ghxu", _stack(pol.hxu, pol.gxu), (ri, si, ei), dr.ghxu, (ns, ne)),
        ("ghuu", _stack(pol.huu, pol.guu), (ri, ei, ei), dr.ghuu, (ne, ne)),
    ):
        got = tensor[np.ix_(*ix)]
        want = expected[gi].reshape(len(rows), *shape)
        for r, name in enumerate(rows):
            np.testing.assert_allclose(
                got[r], want[r], rtol=1e-10, atol=1e-11, err_msg=f"{label} {name}"
            )


def test_multishock_risk_correction_matches_dynare(solved_multishock, golden):
    """ghs2 against a full covariance rather than one variance. This is the only
    assertion in the file that the shock correlations reach the solution at all,
    since the covariance enters nothing else."""
    solved, compiled = solved_multishock, solved_multishock.compiled
    dr = golden.dr
    rows, ri, _, _ = _ms_axes(compiled, dr)
    sdsge = _stack(solved.policy.hss, solved.policy.gss)[ri]

    np.testing.assert_allclose(
        sdsge, dr.ghs2[_dr_rows(dr, rows)], rtol=1e-10, atol=1e-13
    )


def test_multishock_Q_reproduces_the_calibrated_covariance(
    solved_multishock,
):
    """The stds scale it and the correlations fill it."""
    compiled = solved_multishock.compiled
    Q = shock_covariance(solved_multishock.config)

    assert Q.shape == (compiled.n_exog, compiled.n_exog)
    np.testing.assert_allclose(
        Q, _ms_covariance(solved_multishock), rtol=1e-13, atol=0.0
    )


def test_multishock_risk_correction_reads_the_off_diagonals(
    solved_multishock,
):
    """The correlations have to reach g_ss. Zeroing the off-diagonals moves it,
    so the covariance is not being read as a diagonal."""
    solved, compiled = solved_multishock, solved_multishock.compiled
    a, b, f_xx = _ms_preproc(solved)
    n_state = compiled.n_state
    pol = solved.policy
    bu = np.real(pol.B)

    cov = _ms_covariance(solved)
    gss = second_order(a, b, f_xx, pol.f, pol.p, bu, cov, n_state)[6]
    gss_diag = second_order(
        a, b, f_xx, pol.f, pol.p, bu, np.diag(np.diag(cov)), n_state
    )[6]

    np.testing.assert_allclose(gss, pol.gss, rtol=1e-10, atol=1e-15)
    assert not np.allclose(gss, gss_diag, rtol=1e-3, atol=1e-12)


def test_multishock_second_order_structural_invariants(solved_multishock):
    """The same layout facts the single-shock fixture pins, once per process.

    Every exogenous process and its lag is linear, so their second-order rows are
    flat and take no risk correction. The tensors are symmetric in the pair they
    weigh.
    """
    solved, compiled = solved_multishock, solved_multishock.compiled
    pol = solved.policy

    # Symmetry falls out of the chain rule rather than being imposed by a
    # symmetry-reduced system, so it holds to roundoff and not bitwise.
    for block in (pol.gxx, pol.hxx, pol.guu, pol.huu):
        np.testing.assert_allclose(
            block, block.transpose(0, 2, 1), rtol=1e-12, atol=1e-14
        )

    for name in _MS_LINEAR_STATES:
        i = compiled.idx[name]
        np.testing.assert_allclose(pol.hxx[i], 0.0, atol=1e-12)
        np.testing.assert_allclose(pol.hxu[i], 0.0, atol=1e-12)
        np.testing.assert_allclose(pol.huu[i], 0.0, atol=1e-12)
        np.testing.assert_allclose(pol.hss[i], 0.0, atol=1e-12)


# --- three correlated shocks, simulation and IRF -----------------------------
# The decision-rule tests above verify ghxu and ghuu as arrays. They do not
# verify that the simulator contracts them: with one innovation the cross terms
# are a rescaling of terms the pruned recursion already touches, so a bug in the
# cross-shock contraction passes everything in the file. These three drive the
# order-2 recursion with all three innovations live at once.
#
# The goldens are simult_ paths without their y0 column: row r is Dynare's
# period r + 1, driven by shock row r.


def _ms_x0(solved, sim) -> dict[str, float]:
    """Dynare's y0 as sdsge's x0: its state values, by name."""
    y0 = dict(zip(_sdsge(sim.endo_names), sim.y0))
    return {n: float(y0[n]) for n in solved.compiled.layout.state_names}


def _columns(solved, sim) -> tuple[list[int], list[int]]:
    """(sdsge column, golden column) for every variable both carry."""
    golden_names = _sdsge(sim.endo_names)
    names = [n for n in golden_names if n in solved.compiled.idx]
    return (
        [solved.compiled.idx[n] for n in names],
        [golden_names.index(n) for n in names],
    )


def _shock_map(ex: np.ndarray, sim) -> dict[str, np.ndarray]:
    return {name: ex[:, j] for j, name in enumerate(sim.exo_names)}


def test_multishock_second_order_deterministic_sim_matches_dynare(
    solved_multishock, golden
):
    """No innovations, so this is hxx/gxx on the five-state model plus the
    correlated risk correction, which the pruned recursion applies every period
    whether or not a shock lands."""
    solved, sim = solved_multishock, golden.sim
    sdsge, dyn = _columns(solved, sim)

    out = solved.sim(len(sim.det), x0=_ms_x0(solved, sim)).X

    np.testing.assert_allclose(out[:, sdsge], sim.det[:, dyn], rtol=1e-10, atol=1e-12)


def test_multishock_second_order_stochastic_sim_matches_dynare(
    solved_multishock, golden
):
    """Every period carries at least two nonzero innovations, so the ghuu
    off-diagonals contribute to every state update. Dynare's ex_ is in levels
    and our B is a plain selector, so the same innovations go into both sides."""
    solved, sim = solved_multishock, golden.sim
    sdsge, dyn = _columns(solved, sim)

    out = solved.sim(
        len(sim.ex_stoch),
        x0=_ms_x0(solved, sim),
        shocks=_shock_map(sim.ex_stoch, sim),
    ).X

    np.testing.assert_allclose(out[:, sdsge], sim.stoch[:, dyn], rtol=1e-10, atol=1e-12)


def test_multishock_second_order_irf_matches_dynare(solved_multishock, golden):
    """All three shocks impulsed together. A one-shock IRF would leave the ghuu
    off-diagonals at zero and reduce to the single-shock fixture. Both sides
    impulse the first period they simulate, by each shock's own sigma."""
    solved, sim = solved_multishock, golden.sim
    sdsge, dyn = _columns(solved, sim)

    out = solved.irf(list(_MS_SHOCKS), T=len(sim.irf)).X

    np.testing.assert_allclose(out[:, sdsge], sim.irf[:, dyn], rtol=1e-10, atol=1e-12)
