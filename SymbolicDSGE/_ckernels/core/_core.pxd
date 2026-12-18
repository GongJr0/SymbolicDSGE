# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Native declarations of core's Klein solve, shared by every extension that
drives it.

One ``cdef extern`` block per header, each typedef under the header that
declares it. Same stem as ``_core.pyx``, so these are visible there with no
cimport; ``_occbin`` and ``_estimation`` cimport them by name.
"""

from libc.stdint cimport int64_t

cdef extern from "sdsge_common.h":
    ctypedef struct arena_size:
        int64_t n_float
        int64_t n_int

cdef extern from "sdsge_complex.h":
    ctypedef struct c128:
        double re
        double im

cdef extern from "sdsge_bicomplex.h":
    ctypedef struct bc256:
        c128 a
        c128 b

cdef extern from "klein_preproc.h" nogil:
    ctypedef void (*sdsge_residual_fn)(
        c128 *fwd, c128 *cur, c128 *prev, c128 *eps, c128 *par, c128 *out)

cdef extern from "bicomplex_hessian.h" nogil:
    ctypedef void (*bc_residual_fn)(
        const bc256 *fwd, const bc256 *cur, const bc256 *prev, const bc256 *eps,
        const bc256 *par, bc256 *out)

cdef extern from "pencil.h" nogil:
    int SDSGE_INC_LAG
    int SDSGE_INC_CUR
    int SDSGE_INC_LEAD
    int64_t sdsge_pencil_dim(const signed char *incidence, int64_t n_var)

cdef extern from "klein_solve.h" nogil:
    int SDSGE_KLEIN_STAB_UNSET
    ctypedef struct klein_spec:
        sdsge_residual_fn residual
        const double *ss_seed
        const double *params
        const signed char *incidence
        int64_t n_var
        int64_t n_state
        int64_t n_ctrl
        int64_t n_exog
        int64_t n_par
        int reorder

    ctypedef struct sdsge_solve1:
        double *ss
        double *a_real
        double *b_real
        double *c_real
        double *d_real
        c128 *s
        c128 *t
        c128 *z
        double *f
        double *p
        c128 *eig
        int64_t stab
        double *A
        double *B
        int64_t *order
        int64_t n_static
        int64_t n_pred
        int64_t n_both
        int64_t n_fwd

    ctypedef struct sgu_klein_spec:
        klein_spec first
        bc_residual_fn bc_residual
        const double *Q

    ctypedef struct sdsge_solve2:
        double *f_xx
        double *bx
        double *gxx
        double *hxx
        double *gxu
        double *hxu
        double *guu
        double *huu
        double *gss
        double *hss

    arena_size sdsge_klein_solve1_arena_size(
        int64_t n_var, int64_t n_state, int64_t n_ctrl, int64_t n_par,
        int64_t n_exog, int64_t nd)
    int64_t sdsge_klein_solve1(const klein_spec *spec, sdsge_solve1 *out,
                               double *arena, int64_t *iarena)
    int SDSGE_KLEIN_SOLVE_OK
    int SDSGE_KLEIN_SOLVE_QZ
    int SDSGE_KLEIN_SOLVE_SHOCK_SINGULAR
    int SDSGE_KLEIN_SOLVE_NO_STATES
    int SDSGE_KLEIN_SOLVE_ABSENT_VAR
    int SDSGE_KLEIN_SOLVE_QR
    int SDSGE_KLEIN_SOLVE_STATIC_SINGULAR

    arena_size sdsge_sgu_klein_solve2_arena_size(
        int64_t n_var, int64_t n_state, int64_t n_ctrl, int64_t n_par,
        int64_t n_exog, int64_t nd)
    int64_t sdsge_sgu_klein_solve2(const sgu_klein_spec *spec,
                                   sdsge_solve1 *out1, sdsge_solve2 *out2,
                                   double *arena, int64_t *iarena)
