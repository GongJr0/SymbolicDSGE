# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cython surface for the native optimizer module.

Exposes the L-BFGS-B driver over synthetic benchmark objectives (Rosenbrock,
ill-conditioned quadratic, separable double well). The vendored scipy L-BFGS-B
kernel runs over self-contained BLAS shims (no external BLAS). This is the entry
point for the scipy parity tests; the estimation objective wires in separately
(issue #330).
"""

from libc.math cimport INFINITY
from libc.stdint cimport int64_t

import numpy as np

cdef extern from "../_common/sdsge_common.h":
    ctypedef struct arena_size:
        int64_t n_float
        int64_t n_int

cdef extern from "optim.h":
    ctypedef double (*sdsge_objective_fn)(const double *x, void *ctx) noexcept nogil

    ctypedef struct sdsge_optim_options:
        int64_t m
        int64_t maxiter
        int64_t maxfun
        int64_t maxls
        double factr
        double pgtol
        double fd_step
        double xatol
        double fatol

    ctypedef struct sdsge_optim_result:
        int64_t status
        int64_t nfev
        int64_t nit
        double fun

cdef extern from "lbfgsb.h":
    arena_size sdsge_lbfgsb_arena_size(int64_t n, int64_t m) nogil
    int64_t sdsge_lbfgsb(sdsge_objective_fn obj, void *obj_ctx, int64_t n,
                         double *x, const double *lo, const double *hi,
                         const int64_t *nbd, const sdsge_optim_options *opt,
                         double *work, int64_t *iwork,
                         sdsge_optim_result *out) nogil


cdef extern from "nelder_mead.h":
    arena_size sdsge_neldermead_arena_size(int64_t n) nogil
    int64_t sdsge_neldermead(sdsge_objective_fn obj, void *obj_ctx, int64_t n,
                             double *x, const double *lo, const double *hi,
                             const int64_t *nbd,
                             const sdsge_optim_options *opt, double *work,
                             sdsge_optim_result *out) nogil


# --- Benchmark objectives (match sdsge_objective_fn) --------------------------
cdef struct ObjCtx:
    int64_t n
    const double *p   # problem params (may be NULL)


cdef double _obj_rosenbrock(const double *x, void *ctx) noexcept nogil:
    cdef ObjCtx *c = <ObjCtx *>ctx
    cdef int64_t n = c.n, i
    cdef double s = 0.0, t1, t2
    for i in range(n - 1):
        t1 = x[i + 1] - x[i] * x[i]
        t2 = 1.0 - x[i]
        s += 100.0 * t1 * t1 + t2 * t2
    return s


cdef double _obj_quad(const double *x, void *ctx) noexcept nogil:
    # p = [d_0..d_{n-1}, xstar_0..xstar_{n-1}]; f = 0.5 * sum d_i (x_i - xstar_i)^2
    cdef ObjCtx *c = <ObjCtx *>ctx
    cdef int64_t n = c.n, i
    cdef const double *d = c.p
    cdef const double *xs = c.p + n
    cdef double s = 0.0, e
    for i in range(n):
        e = x[i] - xs[i]
        s += 0.5 * d[i] * e * e
    return s


cdef double _obj_double_well(const double *x, void *ctx) noexcept nogil:
    # separable double well; minima at x_i = +/-1 in each coordinate
    cdef ObjCtx *c = <ObjCtx *>ctx
    cdef int64_t n = c.n, i
    cdef double s = 0.0, t
    for i in range(n):
        t = x[i] * x[i] - 1.0
        s += t * t
    return s


cdef double _obj_rosen_halfplane(const double *x, void *ctx) noexcept nogil:
    # Rosenbrock restricted to the feasible half-plane x[0] >= 0; +inf outside.
    # Models a BK-violation boundary: the optimizer must tolerate +inf returns
    # and keep searching from the feasible vertices. The minimum (all-ones) is
    # feasible.
    if x[0] < 0.0:
        return INFINITY
    return _obj_rosenbrock(x, ctx)


cdef sdsge_objective_fn _objective(str name) except NULL:
    if name == "rosenbrock":
        return _obj_rosenbrock
    if name == "quad":
        return _obj_quad
    if name == "double_well":
        return _obj_double_well
    if name == "rosen_halfplane":
        return _obj_rosen_halfplane
    raise ValueError(f"unknown objective {name!r}")


def run_lbfgsb(
    str objective,
    double[::1] x0,
    bounds=None,
    object params=None,
    int m=10,
    int maxiter=15000,
    int maxfun=15000,
    int maxls=20,
    double factr=1e7,
    double pgtol=1e-5,
    double fd_step=0.0,
):
    """Minimize a benchmark objective with native L-BFGS-B. ``bounds`` is None
    (unbounded) or a length-n list of (lo, hi) with None for a missing side.
    ``params`` feeds the parametrized objectives (``quad``). Returns a result
    dict mirroring the lean native struct."""
    cdef int64_t n = x0.shape[0]
    if n < 1:
        raise ValueError("x0 must have at least one element.")
    if m < 1:
        raise ValueError("m must be >= 1.")
    if factr < 0.0:
        raise ValueError("factr must be non-negative.")
    x = np.array(x0, dtype=np.float64, copy=True)
    cdef double[::1] xv = x

    cdef double[::1] pv
    cdef ObjCtx ctx
    ctx.n = n
    ctx.p = NULL
    if params is not None:
        pv = np.ascontiguousarray(params, dtype=np.float64)
        ctx.p = &pv[0]

    # Bounds -> lo/hi/nbd (scipy map: none=0, lower=1, both=2, upper=3).
    cdef double[::1] lo = np.zeros(n, dtype=np.float64)
    cdef double[::1] hi = np.zeros(n, dtype=np.float64)
    cdef int64_t[::1] nbd = np.zeros(n, dtype=np.int64)
    cdef int has_bounds = bounds is not None
    cdef int i
    if has_bounds:
        for i in range(n):
            lb, ub = bounds[i]
            has_lo = lb is not None
            has_hi = ub is not None
            if has_lo:
                lo[i] = lb
            if has_hi:
                hi[i] = ub
            if has_lo and has_hi and lo[i] > hi[i]:
                raise ValueError(f"bounds[{i}] is reversed.")
            nbd[i] = (2 if has_hi else 1) if has_lo else (3 if has_hi else 0)

    cdef arena_size wsz = sdsge_lbfgsb_arena_size(n, m)
    cdef double[::1] work = np.empty(wsz.n_float, dtype=np.float64)
    cdef int64_t[::1] iwork = np.empty(wsz.n_int, dtype=np.int64)
    cdef sdsge_objective_fn obj = _objective(objective)

    cdef sdsge_optim_options opt
    opt.m = m
    opt.maxiter = maxiter
    opt.maxfun = maxfun
    opt.maxls = maxls
    opt.factr = factr
    opt.pgtol = pgtol
    opt.fd_step = fd_step

    cdef sdsge_optim_result res
    cdef const int64_t *nbd_ptr = &nbd[0] if has_bounds else NULL

    with nogil:
        sdsge_lbfgsb(obj, <void *>&ctx, n, &xv[0], &lo[0], &hi[0], nbd_ptr,
                     &opt, &work[0], &iwork[0], &res)

    return {
        "x": x,
        "fun": res.fun,
        "nfev": int(res.nfev),
        "nit": int(res.nit),
        "status": int(res.status),
    }


def run_neldermead(
    str objective,
    double[::1] x0,
    bounds=None,
    object params=None,
    int maxiter=0,
    int maxfun=0,
    double xatol=1e-4,
    double fatol=1e-4,
):
    """Minimize a benchmark objective with native Nelder-Mead. ``bounds`` is None
    (unbounded) or a length-n list of (lo, hi) with None for a missing side.
    ``params`` feeds the parametrized objectives (``quad``). ``maxiter``/``maxfun``
    of 0 default to ``N*200`` (scipy's rule). Returns a result dict mirroring the
    lean native struct."""
    cdef int64_t n = x0.shape[0]
    if n < 1:
        raise ValueError("x0 must have at least one element.")
    x = np.array(x0, dtype=np.float64, copy=True)
    cdef double[::1] xv = x

    cdef double[::1] pv
    cdef ObjCtx ctx
    ctx.n = n
    ctx.p = NULL
    if params is not None:
        pv = np.ascontiguousarray(params, dtype=np.float64)
        ctx.p = &pv[0]

    # Bounds -> lo/hi/nbd (scipy map: none=0, lower=1, both=2, upper=3).
    cdef double[::1] lo = np.zeros(n, dtype=np.float64)
    cdef double[::1] hi = np.zeros(n, dtype=np.float64)
    cdef int64_t[::1] nbd = np.zeros(n, dtype=np.int64)
    cdef int has_bounds = bounds is not None
    cdef int i
    if has_bounds:
        for i in range(n):
            lb, ub = bounds[i]
            has_lo = lb is not None
            has_hi = ub is not None
            if has_lo:
                lo[i] = lb
            if has_hi:
                hi[i] = ub
            if has_lo and has_hi and lo[i] > hi[i]:
                raise ValueError(f"bounds[{i}] is reversed.")

            nbd[i] = (2 if has_hi else 1) if has_lo else (3 if has_hi else 0)

    cdef arena_size wsz = sdsge_neldermead_arena_size(n)
    cdef double[::1] work = np.empty(wsz.n_float, dtype=np.float64)

    cdef sdsge_objective_fn obj = _objective(objective)

    cdef sdsge_optim_options opt
    opt.maxiter = maxiter
    opt.maxfun = maxfun
    opt.xatol = xatol
    opt.fatol = fatol

    cdef sdsge_optim_result res
    cdef const int64_t *nbd_ptr = &nbd[0] if has_bounds else NULL

    with nogil:
        sdsge_neldermead(obj, <void *>&ctx, n, &xv[0], &lo[0], &hi[0], nbd_ptr,
                         &opt, &work[0], &res)

    return {
        "x": x,
        "fun": res.fun,
        "nfev": int(res.nfev),
        "nit": int(res.nit),
        "status": int(res.status),
    }
