# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True

from libc.math cimport isfinite
from libc.stdint cimport int64_t
import numpy as np
import os

cdef extern from "sdsge_common.h":
    ctypedef struct arena_size:
        int64_t n_float
        int64_t n_int

cdef extern from "ess.h":
    int c_SDSGE_ESS_OK "SDSGE_ESS_OK"
    int c_SDSGE_ESS_EBADSHAPE "SDSGE_ESS_EBADSHAPE"
    int c_SDSGE_ESS_EUDEFVARIANCE "SDSGE_ESS_EUDEFVARIANCE"
    int c_SDSGE_ESS_ENODECAY "SDSGE_ESS_ENODECAY"
    int c_SDSGE_ESS_ENONPOSTAU "SDSGE_ESS_ENONPOSTAU"

    arena_size sdsge_ess_rhat_arena_size(const int64_t N,
                                         const int64_t n_chains,
                                         const int64_t n_workers) nogil
    void sdsge_ess_rhat(const double *x, const int64_t N,
                        const int64_t n_par, const int64_t n_chains,
                        const int64_t n_workers, double *arena, double *ess,
                        double *rhat, int *status) nogil

    arena_size sdsge_ess_quantile_arena_size(const int64_t N, const int64_t n_chains,
                                             const int64_t n_workers) nogil
    void sdsge_ess_quantile(double *x, const int64_t N, const int64_t n_par,
                            const int64_t n_chains, const int64_t n_workers,
                            const double q, double *arena, double *ess,
                            int *status) nogil

cdef extern from "order_stats.h":
    void sdsge_hpd_intervals(double *pooled, const double alpha, const int64_t S,
                             const int64_t n_par, const int64_t n_workers,
                             double *lo, double *hi) nogil

cdef extern from "rhat.h":
    arena_size sdsge_rank_normalized_rhat_arena_size(const int64_t N,
                                                     const int64_t n_chains,
                                                     const int64_t n_workers) nogil
    void sdsge_rank_normalized_rhat(double *x, const int64_t N, const int64_t n_par,
                                    const int64_t n_chains, const int64_t n_workers,
                                    double *arena, int64_t *iarena, double *folded_rhat,
                                    double *bulk_rhat, double *bulk_ess) nogil

cdef extern from "mcse.h":
    arena_size sdsge_mcse_quantile_arena_size(const int64_t N,
                                              const int64_t n_chains,
                                              const int64_t n_workers) nogil
    void sdsge_mcse_quantile(double *x, const int64_t N, const int64_t n_par,
                             const int64_t n_chains, const int64_t n_workers,
                             const double q, double *mcse, double *arena) nogil

cdef extern from "kde.h":
    void sdsge_marginal_kde(const double *x, const int64_t N, const int64_t n_par,
                            int64_t n_chains, const int64_t m, const int64_t n_workers,
                            const double factor, double *grid, double *density) nogil

SDSGE_ESS_OK = c_SDSGE_ESS_OK
SDSGE_ESS_EBADSHAPE = c_SDSGE_ESS_EBADSHAPE
SDSGE_ESS_EUDEFVARIANCE = c_SDSGE_ESS_EUDEFVARIANCE
SDSGE_ESS_ENODECAY = c_SDSGE_ESS_ENODECAY
SDSGE_ESS_ENONPOSTAU = c_SDSGE_ESS_ENONPOSTAU


def worker_count(object n_items):
    cpu_count = (
        os.process_cpu_count()
        if hasattr(os, "process_cpu_count")
        else os.cpu_count() or 1
    )
    if n_items is None:
        return cpu_count
    return min(n_items, cpu_count)


def flat_parmajor(object x):
    return np.array(
        x.transpose(2, 0, 1), dtype=np.float64,
        order="C", copy=True
        ).reshape(-1)


def ess_rhat(x):
    # Shape checks come as status!=0 from the kernel
    # dims<3 is a raise before the kernel, give it a proper message.
    if x.ndim != 3:
        raise ValueError("Input must be a 3D array")

    cdef int64_t n_chains = x.shape[0]
    cdef int64_t N = x.shape[1]
    cdef int64_t n_par = x.shape[2]
    cdef int64_t n_workers = worker_count(n_par)

    cdef int64_t asz = sdsge_ess_rhat_arena_size(N, n_chains, n_workers).n_float
    cdef double[::1] arena = np.empty(asz, dtype=np.float64)

    cdef double[::1] essv, rhatv
    cdef int[::1] statusv

    ess = np.empty(n_par, dtype=np.float64)
    rhat = np.empty(n_par, dtype=np.float64)
    status = np.empty(n_par, dtype=np.intc)

    essv = ess
    statusv = status
    rhatv = rhat

    cdef double[::1] xv = flat_parmajor(x)
    with nogil:
        sdsge_ess_rhat(
            &xv[0], N, n_par, n_chains, n_workers, &arena[0],
            &essv[0], &rhatv[0], &statusv[0],
        )
    return ess, rhat, status.astype(np.int64)


def bulk_ess_rn_rhat(x):
    if x.ndim != 3:
        raise ValueError("Input must be a 3D array")

    cdef int64_t n_chains = x.shape[0]
    cdef int64_t N = x.shape[1]
    cdef int64_t n_par = x.shape[2]
    cdef int64_t n_workers = worker_count(n_par)

    cdef arena_size asz = sdsge_rank_normalized_rhat_arena_size(N, n_chains, n_workers)
    cdef double[::1] arena = np.empty(asz.n_float, dtype=np.float64)
    cdef int64_t[::1] iarena = np.empty(asz.n_int, dtype=np.int64)

    cdef double[::1] folded_rhatv, bulk_rhatv, bulk_essv
    cdef double[::1] xv = flat_parmajor(x)

    folded_rhat = np.empty(n_par, dtype=np.float64)
    bulk_rhat = np.empty(n_par, dtype=np.float64)
    bulk_ess = np.empty(n_par, dtype=np.float64)

    folded_rhatv = folded_rhat
    bulk_rhatv = bulk_rhat
    bulk_essv = bulk_ess
    with nogil:
        sdsge_rank_normalized_rhat(
            &xv[0], N, n_par, n_chains, n_workers,
            &arena[0], &iarena[0],
            &folded_rhatv[0], &bulk_rhatv[0], &bulk_essv[0]
        )
    return folded_rhat, bulk_rhat, bulk_ess


def ess_quantile(x, double q):
    if x.ndim != 3:
        raise ValueError("Input must be a 3D array")
    if not (0 < q < 1):
        raise ValueError("`q` must be in the interval (0, 1).")

    cdef int64_t n_chains = x.shape[0]
    cdef int64_t N = x.shape[1]
    cdef int64_t n_par = x.shape[2]
    cdef int64_t n_workers = worker_count(n_par)

    cdef int64_t asz = sdsge_ess_quantile_arena_size(N, n_chains, n_workers).n_float
    cdef double[::1] arena = np.empty(asz, dtype=np.float64)

    cdef double[::1] essv
    # status discarded here, ess is nan on error
    cdef int[::1] statusv = np.empty(n_par, dtype=np.intc)

    ess = np.empty(n_par, dtype=np.float64)
    essv = ess

    cdef double[::1] xv = flat_parmajor(x)
    with nogil:
        sdsge_ess_quantile(
            &xv[0], N, n_par, n_chains, n_workers, q,
            &arena[0], &essv[0], &statusv[0]
        )
    return ess


def hpd_intervals(x, double alpha):
    if x.ndim != 3:
        raise ValueError("Input must be a 3D array")
    if not (0 <= alpha < 1):
        raise ValueError("`alpha` must be in the interval [0, 1).")

    cdef int64_t n_par = x.shape[2]
    cdef int64_t S = x.shape[0] * x.shape[1]

    if S < 1 or n_par == 0:
        raise ValueError(
            "Input samples must have at least one element and "
            "at least one parameter being sampled."
        )

    cdef int64_t n_workers = worker_count(n_par)
    cdef double[::1] xv, lov, hiv

    xv = flat_parmajor(x)
    lo = np.empty(n_par, dtype=np.float64)
    hi = np.empty(n_par, dtype=np.float64)
    lov = lo
    hiv = hi

    with nogil:
        sdsge_hpd_intervals(&xv[0], alpha, S, n_par, n_workers, &lov[0], &hiv[0])

    return lo, hi


def mcse_quantile(x, double q):
    if x.ndim != 3:
        raise ValueError("Input must be a 3D array")
    cdef int64_t n_chains = x.shape[0]
    cdef int64_t N = x.shape[1]
    cdef int64_t n_par = x.shape[2]

    if n_chains < 1:
        raise ValueError("Input must have at least one chain.")
    if N < 1:
        raise ValueError("Input must have at least one sample.")
    if n_par < 1:
        raise ValueError("Input must have at least one parameter.")
    if not (0 < q < 1):
        raise ValueError("Quantile must be in the interval (0, 1).")

    cdef int64_t n_workers = worker_count(n_par)
    cdef int64_t asz = sdsge_mcse_quantile_arena_size(N, n_chains, n_workers).n_float
    cdef double[::1] arena = np.empty(asz, dtype=np.float64)

    cdef double[::1] xv = flat_parmajor(x)
    cdef double[::1] mcsev
    mcse = np.empty(n_par, dtype=np.float64)
    mcsev = mcse

    with nogil:
        sdsge_mcse_quantile(
            &xv[0], N, n_par, n_chains, n_workers, q, &mcsev[0], &arena[0]
        )
    return mcse


cdef double _kde_factor(object bandwidth, int64_t n) except? -1.0:
    cdef double factor
    if isinstance(bandwidth, str):
        if bandwidth == "scott":
            return (<double>n) ** -0.2
        if bandwidth == "silverman":
            return (0.75 * n) ** -0.2
        raise ValueError(
            f"Unknown bandwidth rule {bandwidth!r}; expected 'scott', "
            "'silverman', or a positive factor."
        )
    factor = bandwidth
    if not (factor > 0.0 and isfinite(factor)):
        raise ValueError(f"Bandwidth factor must be positive and finite, got {factor}.")
    return factor


def marginal_kde(x, int64_t grid_points, object bandwidth="scott"):
    if x.ndim != 3:
        raise ValueError("Input must be a 3D array")
    cdef int64_t n_chains = x.shape[0]
    cdef int64_t N = x.shape[1]
    cdef int64_t n_par = x.shape[2]
    S = n_chains * N
    if S < 2:
        raise ValueError("Input must have at least two samples.")
    if n_par < 1:
        raise ValueError("Input must have at least one parameter.")
    if grid_points < 2:
        raise ValueError("`grid_points` must be at least 2.")

    cdef double factor = _kde_factor(bandwidth, S)
    cdef int64_t n_workers = worker_count(n_par)

    cdef double[::1] xv = flat_parmajor(x)
    cdef double[:, ::1] gridv, densityv
    grid = np.empty((n_par, grid_points), dtype=np.float64)
    density = np.empty((n_par, grid_points), dtype=np.float64)
    gridv = grid
    densityv = density

    with nogil:
        sdsge_marginal_kde(
            &xv[0], N, n_par, n_chains, grid_points, n_workers, factor,
            &gridv[0, 0], &densityv[0, 0],
        )
    return tuple(zip(grid, density))
