# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Theoretical moment and variance decomposition kernels."""
from libc.stdint cimport int64_t
from scipy.linalg.cython_lapack cimport dgees

import numpy as np

cdef extern from "../_common/sdsge_common.h":
    double SDSGE_CLASSIFICATION_TOL
    int SDSGE_NOT_PD
    ctypedef struct arena_size:
        int64_t n_float
        int64_t n_int

cdef extern from "lyapunov.h" nogil:
    int64_t SDSGE_LYAPUNOV_SCHUR_FAIL
    int64_t SDSGE_LYAPUNOV_SINGULAR
    int64_t SDSGE_LYAPUNOV_UNIT_ROOT
    ctypedef int (*sdsge_dselect2_fn)(double *wr, double *wi) noexcept nogil
    ctypedef void (*sdsge_dgees_fn)(char *jobvs, char *sort,
                                    sdsge_dselect2_fn select, int *n,
                                    double *a, int *lda, int *sdim, double *wr,
                                    double *wi, double *vs, int *ldvs, double *work,
                                    int *lwork, int *bwork, int *info) noexcept nogil
    cdef arena_size sdsge_lyapunov_arena_size(int64_t n)
    cdef int64_t sdsge_lyapunov(sdsge_dgees_fn dgees, double *A, double *W,
                                int64_t n, double *X, double *u, int64_t *n_unit,
                                double *arena, int64_t *iarena) nogil

    cdef arena_size sdsge_lyapunov3_arena_size(int64_t n)
    cdef int64_t sdsge_lyapunov3(sdsge_dgees_fn dgees, double *A, double *R,
                                 int64_t n, double *X, double *arena,
                                 int64_t *iarena) nogil


cdef extern from "moments.h" nogil:
    ctypedef struct sdsge_moments_spec:
        const double *p
        const double *Bs
        const double *Q
        const double *H
        const double *J
        const double *R
        int64_t n_s
        int64_t n_e
        int64_t n_o
        int64_t n_r

    ctypedef struct sdsge_moments_so_spec:
        const double *hx
        const double *hu
        const double *hxx
        const double *hxu
        const double *huu
        const double *hss
        const double *Q
        const double *G
        const double *Gu
        const double *Gxx
        const double *Gxu
        const double *Guu
        const double *Gss
        const double *R
        int64_t n_s
        int64_t n_e
        int64_t n_o
        int64_t n_r

    # First-order
    arena_size sdsge_moments_nonstationary_arena_size(int64_t n_s)
    int64_t sdsge_moments_nonstationary(sdsge_dgees_fn dgees, const double *p,
                                        const double *H, int64_t n_s, int64_t n_o,
                                        int64_t *nonstat, double *arena,
                                        int64_t *iarena)
    arena_size sdsge_moments_cov_arena_size(int64_t n_s, int64_t n_e, int64_t n_o)
    int64_t sdsge_moments_cov(sdsge_dgees_fn dgees,
                              const sdsge_moments_spec *spec, int normalize,
                              double *out, double *arena, int64_t *iarena)
    arena_size sdsge_moments_autocov_arena_size(int64_t n_s, int64_t n_e,
                                                int64_t n_o)
    int64_t sdsge_moments_autocov(sdsge_dgees_fn dgees,
                                  const sdsge_moments_spec *spec, int64_t n_lags,
                                  double *out, double *arena, int64_t *iarena)
    arena_size sdsge_moments_autocorr_arena_size(int64_t n_s, int64_t n_e,
                                                 int64_t n_o)
    int64_t sdsge_moments_autocorr(sdsge_dgees_fn dgees,
                                   const sdsge_moments_spec *spec, int64_t n_lags,
                                   double *out, double *arena, int64_t *iarena)
    arena_size sdsge_moments_vardec_arena_size(int64_t n_s, int64_t n_e, int64_t n_o)
    int64_t sdsge_moments_vardec(sdsge_dgees_fn dgees,
                                 const sdsge_moments_spec *spec, double *out,
                                 double *arena, int64_t *iarena)
    arena_size sdsge_moments_cond_vardec_arena_size(int64_t n_s, int64_t n_e,
                                                    int64_t n_o)
    int64_t sdsge_moments_cond_vardec(const sdsge_moments_spec *spec,
                                      const int64_t *horizons, int64_t n_h,
                                      double *out, double *arena, int64_t *iarena)

    # Second-order
    arena_size sdsge_moments_so_mean_arena_size(int64_t n_s, int64_t n_e)
    int64_t sdsge_moments_so_mean(sdsge_dgees_fn dgees,
                                  const sdsge_moments_so_spec *spec, double *out,
                                  double *arena, int64_t *iarena)
    arena_size sdsge_moments_so_cov_arena_size(int64_t n_s, int64_t n_e,
                                               int64_t n_o)
    int64_t sdsge_moments_so_cov(sdsge_dgees_fn dgees,
                                 const sdsge_moments_so_spec *spec, int normalize,
                                 double *out, double *arena, int64_t *iarena)
    arena_size sdsge_moments_so_autocov_arena_size(int64_t n_s, int64_t n_e,
                                                   int64_t n_o)
    int64_t sdsge_moments_so_autocov(sdsge_dgees_fn dgees,
                                     const sdsge_moments_so_spec *spec,
                                     int64_t n_lags, double *out, double *arena,
                                     int64_t *iarena)
    arena_size sdsge_moments_so_autocorr_arena_size(int64_t n_s, int64_t n_e,
                                                    int64_t n_o)
    int64_t sdsge_moments_so_autocorr(sdsge_dgees_fn dgees,
                                      const sdsge_moments_so_spec *spec,
                                      int64_t n_lags, double *out, double *arena,
                                      int64_t *iarena)

cdef sdsge_dgees_fn _dgees = <sdsge_dgees_fn>dgees
CLASSIFICATION_TOL = SDSGE_CLASSIFICATION_TOL


def lyapunov(A, W):
    """Solve ``X = A X A.T + W`` on the stable subspace of ``A``.

    Returns ``(status, X, U1)``. ``U1`` (n, n_unit) holds the Schur vectors
    spanning the unit-root subspace; entries of ``X`` for variables loading on
    it are not covariances.
    """
    cdef double[:, ::1] Av = np.ascontiguousarray(A, dtype=np.float64)
    cdef double[:, ::1] Wv = np.ascontiguousarray(W, dtype=np.float64)
    cdef int64_t n = Av.shape[0]
    if Av.shape[1] != n:
        raise ValueError("A must be square.")
    if Wv.shape[0] != n or Wv.shape[1] != n:
        raise ValueError("W must match the shape of A.")

    X = np.empty((n, n), dtype=np.float64)
    u = np.empty((n, n), dtype=np.float64)
    cdef double[:, ::1] Xv = X
    cdef double[:, ::1] uv = u

    cdef arena_size sz = sdsge_lyapunov_arena_size(n)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena

    cdef int64_t n_unit = 0
    cdef int64_t status
    with nogil:
        status = sdsge_lyapunov(
            _dgees, &Av[0, 0], &Wv[0, 0], n, &Xv[0, 0], &uv[0, 0], &n_unit,
            &arv[0], &iarv[0])
    return status, X, u[:, :n_unit]


def lyapunov3(A, R):
    cdef int64_t n = A.shape[0]
    if A.shape[1] != n:
        raise ValueError("A must be square.")
    if R.shape != (n, n, n):
        raise ValueError(f"R must be 3D with shape (n, n, n) where n = {n}.")
    if not np.array_equal(R, R.transpose(0, 2, 1)):
        raise ValueError("R must be symmetric in its last two indices.")

    cdef double[:, ::1] Av = np.ascontiguousarray(A, dtype=np.float64)
    cdef double[:, :, ::1] Rv = np.ascontiguousarray(R, dtype=np.float64)

    X = np.empty((n, n, n), dtype=np.float64)
    cdef double[:, :, ::1] Xv = X

    cdef arena_size sz = sdsge_lyapunov3_arena_size(n)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena

    cdef int64_t status
    with nogil:
        status = sdsge_lyapunov3(
            _dgees, &Av[0, 0], &Rv[0, 0, 0], n, &Xv[0, 0, 0], &arv[0], &iarv[0]
        )
    return status, X


cdef tuple _fill_spec(sdsge_moments_spec *spec, p, Bs, Q, H, J, R):
    """Point ``spec`` at C-contiguous copies of the inputs. The returned tuple
    owns them and must outlive every kernel call reading ``spec``."""
    pa = np.ascontiguousarray(p, dtype=np.float64)
    Ba = np.ascontiguousarray(Bs, dtype=np.float64)
    Qa = np.ascontiguousarray(Q, dtype=np.float64)
    Ha = np.ascontiguousarray(H, dtype=np.float64)
    Ja = np.ascontiguousarray(J, dtype=np.float64)
    if pa.ndim != 2 or pa.shape[0] != pa.shape[1] or pa.shape[0] == 0:
        raise ValueError("p must be square with at least one state.")
    cdef int64_t n_s = pa.shape[0]
    if Ba.ndim != 2 or Ba.shape[0] != n_s:
        raise ValueError("Bs must have one row per state.")
    cdef int64_t n_e = Ba.shape[1]
    if Qa.ndim != 2 or Qa.shape[0] != n_e or Qa.shape[1] != n_e:
        raise ValueError("Q must be square with one row per shock.")
    if Ha.ndim != 2 or Ha.shape[1] != n_s or Ha.shape[0] == 0:
        raise ValueError("H must have one column per state and at least one row.")
    cdef int64_t n_o = Ha.shape[0]
    if Ja.ndim != 2 or Ja.shape[0] != n_o or Ja.shape[1] != n_e:
        raise ValueError("J must have one row per output and one column per shock.")

    cdef double[:, ::1] pv = pa
    cdef double[:, ::1] Bv = Ba
    cdef double[:, ::1] Qv = Qa
    cdef double[:, ::1] Hv = Ha
    cdef double[:, ::1] Jv = Ja
    cdef double[:, ::1] Rv
    spec.p = &pv[0, 0]
    spec.Bs = &Bv[0, 0]
    spec.Q = &Qv[0, 0]
    spec.H = &Hv[0, 0]
    spec.J = &Jv[0, 0]
    spec.n_s = n_s
    spec.n_e = n_e
    spec.n_o = n_o
    spec.R = NULL
    spec.n_r = 0
    Ra = None
    if R is not None:
        Ra = np.ascontiguousarray(R, dtype=np.float64)
        if Ra.ndim != 2 or Ra.shape[0] != Ra.shape[1] or Ra.shape[0] > n_o:
            raise ValueError("R must be square with at most one row per output.")
        Rv = Ra
        spec.R = &Rv[0, 0]
        spec.n_r = Ra.shape[0]
    return (pa, Ba, Qa, Ha, Ja, Ra)


cdef _check(int64_t status):
    if status == 0:
        return
    if status == SDSGE_LYAPUNOV_SCHUR_FAIL:
        raise RuntimeError("Schur decomposition of the state transition failed.")
    if status == SDSGE_LYAPUNOV_SINGULAR:
        raise RuntimeError("The stationary covariance system is singular.")
    if status == SDSGE_LYAPUNOV_UNIT_ROOT:
        raise ValueError(
            "The state transition has a unit root; second-order moments "
            "require a stationary model."
        )
    if status == SDSGE_NOT_PD:
        raise ValueError(
            "The shock covariance is not positive definite over its "
            "nonzero-variance shocks."
        )
    raise RuntimeError(f"Moment kernel failed with status {status}.")


def fo_nonstationary(p, H):
    """Boolean mask over the rows of ``H``: True where the output loads on a
    unit root of ``p``."""
    cdef double[:, ::1] pv = np.ascontiguousarray(p, dtype=np.float64)
    cdef double[:, ::1] Hv = np.ascontiguousarray(H, dtype=np.float64)
    cdef int64_t n_s = pv.shape[0]
    if pv.shape[1] != n_s or n_s == 0:
        raise ValueError("p must be square with at least one state.")
    if Hv.shape[1] != n_s or Hv.shape[0] == 0:
        raise ValueError("H must have one column per state and at least one row.")
    cdef int64_t n_o = Hv.shape[0]
    out = np.empty(n_o, dtype=np.int64)
    cdef arena_size sz = sdsge_moments_nonstationary_arena_size(n_s)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef int64_t[::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_nonstationary(
            _dgees, &pv[0, 0], &Hv[0, 0], n_s, n_o, &ov[0], &arv[0], &iarv[0])
    _check(status)
    return out.astype(np.bool_)


def fo_cov(p, Bs, Q, H, J, R, bint normalize):
    """``Cov(y_t)`` of the outputs ``y_t = H s_{t-1} + J e_t``, noise included,
    or their correlation with ``normalize``. Nonstationary outputs are NaN."""
    cdef sdsge_moments_spec spec
    _ = _fill_spec(&spec, p, Bs, Q, H, J, R)
    out = np.empty((spec.n_o, spec.n_o), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_cov_arena_size(
        spec.n_s, spec.n_e, spec.n_o
    )
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[:, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_cov(
            _dgees, &spec, normalize, &ov[0, 0], &arv[0], &iarv[0])
    _check(status)
    return out


def fo_autocov(p, Bs, Q, H, J, int64_t n_lags):
    """``Cov(y_t, y_{t-k})`` for ``k = 1..n_lags``, shaped ``(n_lags, n_o, n_o)``.
    Nonstationary outputs are NaN."""
    if n_lags < 1:
        raise ValueError("n_lags must be at least 1.")
    cdef sdsge_moments_spec spec
    _ = _fill_spec(&spec, p, Bs, Q, H, J, None)
    out = np.empty((n_lags, spec.n_o, spec.n_o), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_autocov_arena_size(
        spec.n_s, spec.n_e, spec.n_o
    )
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[:, :, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_autocov(
            _dgees, &spec, n_lags, &ov[0, 0, 0], &arv[0], &iarv[0])
    _check(status)
    return out


def fo_autocorr(p, Bs, Q, H, J, R, int64_t n_lags):
    """``Corr(y_t, y_{t-k})`` of each output with itself, ``k = 1..n_lags``."""
    if n_lags < 1:
        raise ValueError("n_lags must be at least 1.")
    cdef sdsge_moments_spec spec
    _ = _fill_spec(&spec, p, Bs, Q, H, J, R)
    out = np.empty((spec.n_o, n_lags), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_autocorr_arena_size(
        spec.n_s, spec.n_e, spec.n_o
    )
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[:, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_autocorr(
            _dgees, &spec, n_lags, &ov[0, 0], &arv[0], &iarv[0])
    _check(status)
    return out


def fo_variance_decomposition(p, Bs, Q, H, J, R):
    """Unconditional variance shares by orthogonalized shock, with a trailing
    noise column when ``R`` is given."""
    cdef sdsge_moments_spec spec
    _ = _fill_spec(&spec, p, Bs, Q, H, J, R)
    cdef int64_t n_c = spec.n_e + (R is not None)
    out = np.empty((spec.n_o, n_c), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_vardec_arena_size(
        spec.n_s, spec.n_e, spec.n_o
    )
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[:, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_vardec(
            _dgees, &spec, &ov[0, 0], &arv[0], &iarv[0])
    _check(status)
    return out


def fo_conditional_variance_decomposition(p, Bs, Q, H, J, R, horizons):
    """Shares of the h-step forecast error variance at each of ``horizons``,
    shaped ``(n_h, n_o, n_e [+ 1])``."""
    h = np.ascontiguousarray(horizons, dtype=np.int64)
    if h.ndim != 1 or h.shape[0] == 0:
        raise ValueError("horizons must be a non-empty sequence.")
    if h[0] < 1 or np.any(np.diff(h) <= 0):
        raise ValueError("horizons must be positive and strictly increasing.")
    cdef sdsge_moments_spec spec
    _ = _fill_spec(&spec, p, Bs, Q, H, J, R)
    cdef int64_t n_h = h.shape[0]
    cdef int64_t n_c = spec.n_e + (R is not None)
    out = np.empty((n_h, spec.n_o, n_c), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_cond_vardec_arena_size(
        spec.n_s, spec.n_e, spec.n_o)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef int64_t[::1] hv = h
    cdef double[:, :, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_cond_vardec(
            &spec, &hv[0], n_h, &ov[0, 0, 0], &arv[0], &iarv[0])
    _check(status)
    return out


cdef _expect(a, name, tuple shape):
    if a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {a.shape}.")


cdef tuple _fill_so_spec(sdsge_moments_so_spec *spec, hx, hu, hxx, hxu, huu,
                         hss, Q, G, Gu, Gxx, Gxu, Guu, Gss, R):
    """Point ``spec`` at C-contiguous copies of the inputs. The returned tuple
    owns them and must outlive every kernel call reading ``spec``."""
    a = [np.ascontiguousarray(x, dtype=np.float64)
         for x in (hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu, Guu, Gss)]
    if a[0].ndim != 2 or a[0].shape[0] == 0:
        raise ValueError("hx must be square with at least one state.")
    if a[1].ndim != 2:
        raise ValueError("hu must be 2D.")
    if a[7].ndim != 2 or a[7].shape[0] == 0:
        raise ValueError("G must be 2D with at least one output.")
    cdef int64_t n_s = a[0].shape[0]
    cdef int64_t n_e = a[1].shape[1]
    cdef int64_t n_o = a[7].shape[0]
    shapes = (
        ("hx", (n_s, n_s)), ("hu", (n_s, n_e)), ("hxx", (n_s, n_s, n_s)),
        ("hxu", (n_s, n_s, n_e)), ("huu", (n_s, n_e, n_e)), ("hss", (n_s,)),
        ("Q", (n_e, n_e)), ("G", (n_o, n_s)), ("Gu", (n_o, n_e)),
        ("Gxx", (n_o, n_s, n_s)), ("Gxu", (n_o, n_s, n_e)),
        ("Guu", (n_o, n_e, n_e)), ("Gss", (n_o,)),
    )
    for x, (name, shape) in zip(a, shapes):
        _expect(x, name, shape)

    cdef double[:, ::1] hxv = a[0]
    cdef double[:, ::1] huv = a[1]
    cdef double[:, :, ::1] hxxv = a[2]
    cdef double[:, :, ::1] hxuv = a[3]
    cdef double[:, :, ::1] huuv = a[4]
    cdef double[::1] hssv = a[5]
    cdef double[:, ::1] Qv = a[6]
    cdef double[:, ::1] Gv = a[7]
    cdef double[:, ::1] Guv = a[8]
    cdef double[:, :, ::1] Gxxv = a[9]
    cdef double[:, :, ::1] Gxuv = a[10]
    cdef double[:, :, ::1] Guuv = a[11]
    cdef double[::1] Gssv = a[12]
    cdef double[:, ::1] Rv
    spec.hx = &hxv[0, 0]
    spec.hu = &huv[0, 0]
    spec.hxx = &hxxv[0, 0, 0]
    spec.hxu = &hxuv[0, 0, 0]
    spec.huu = &huuv[0, 0, 0]
    spec.hss = &hssv[0]
    spec.Q = &Qv[0, 0]
    spec.G = &Gv[0, 0]
    spec.Gu = &Guv[0, 0]
    spec.Gxx = &Gxxv[0, 0, 0]
    spec.Gxu = &Gxuv[0, 0, 0]
    spec.Guu = &Guuv[0, 0, 0]
    spec.Gss = &Gssv[0]
    spec.n_s = n_s
    spec.n_e = n_e
    spec.n_o = n_o
    spec.R = NULL
    spec.n_r = 0
    Ra = None
    if R is not None:
        Ra = np.ascontiguousarray(R, dtype=np.float64)
        if Ra.ndim != 2 or Ra.shape[0] != Ra.shape[1] or Ra.shape[0] > n_o:
            raise ValueError("R must be square with at most one row per output.")
        Rv = Ra
        spec.R = &Rv[0, 0]
        spec.n_r = Ra.shape[0]
    return (a, Ra)


def so_mean(hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu, Guu, Gss):
    """``E[y_t]`` of the pruned second-order outputs, as a deviation from the
    steady state."""
    cdef sdsge_moments_so_spec spec
    _ = _fill_so_spec(&spec, hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu,
                      Guu, Gss, None)
    out = np.empty(spec.n_o, dtype=np.float64)
    cdef arena_size sz = sdsge_moments_so_mean_arena_size(spec.n_s, spec.n_e)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_so_mean(_dgees, &spec, &ov[0], &arv[0], &iarv[0])
    _check(status)
    return out


def so_cov(hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu, Guu, Gss, R,
           bint normalize):
    """``Cov(y_t)`` of the pruned second-order outputs, noise included, or
    their correlation with ``normalize``."""
    cdef sdsge_moments_so_spec spec
    _ = _fill_so_spec(&spec, hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu,
                      Guu, Gss, R)
    out = np.empty((spec.n_o, spec.n_o), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_so_cov_arena_size(
        spec.n_s, spec.n_e, spec.n_o)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[:, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_so_cov(
            _dgees, &spec, normalize, &ov[0, 0], &arv[0], &iarv[0])
    _check(status)
    return out


def so_autocov(hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu, Guu, Gss,
               int64_t n_lags):
    """``Cov(y_t, y_{t-k})`` of the pruned second-order outputs for
    ``k = 1..n_lags``, shaped ``(n_lags, n_o, n_o)``."""
    if n_lags < 1:
        raise ValueError("n_lags must be at least 1.")
    cdef sdsge_moments_so_spec spec
    _ = _fill_so_spec(&spec, hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu,
                      Guu, Gss, None)
    out = np.empty((n_lags, spec.n_o, spec.n_o), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_so_autocov_arena_size(
        spec.n_s, spec.n_e, spec.n_o)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[:, :, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_so_autocov(
            _dgees, &spec, n_lags, &ov[0, 0, 0], &arv[0], &iarv[0])
    _check(status)
    return out


def so_autocorr(hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu, Guu, Gss, R,
                int64_t n_lags):
    """``Corr(y_t, y_{t-k})`` of each pruned second-order output with itself,
    ``k = 1..n_lags``."""
    if n_lags < 1:
        raise ValueError("n_lags must be at least 1.")
    cdef sdsge_moments_so_spec spec
    _ = _fill_so_spec(&spec, hx, hu, hxx, hxu, huu, hss, Q, G, Gu, Gxx, Gxu,
                      Guu, Gss, R)
    out = np.empty((spec.n_o, n_lags), dtype=np.float64)
    cdef arena_size sz = sdsge_moments_so_autocorr_arena_size(
        spec.n_s, spec.n_e, spec.n_o)
    arena = np.empty(sz.n_float, dtype=np.float64)
    iarena = np.empty(sz.n_int, dtype=np.int64)
    cdef double[:, ::1] ov = out
    cdef double[::1] arv = arena
    cdef int64_t[::1] iarv = iarena
    cdef int64_t status
    with nogil:
        status = sdsge_moments_so_autocorr(
            _dgees, &spec, n_lags, &ov[0, 0], &arv[0], &iarv[0])
    _check(status)
    return out
