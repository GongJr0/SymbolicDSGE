/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_LINALG_H
#define SDSGE_LINALG_H

#include "sdsge_common.h"

/* Dense linear-algebra primitives shared across the native subsystems. Plain C
 * on C-contiguous, row-major f64 buffers; no CPython or NumPy. Problems past
 * the thresholds in sdsge_linalg.c go to BLAS or LAPACK. Buffers are
 * caller-allocated and never alias unless a function documents otherwise. */

/* out(r,c) := 0 */
void sdsge_zero_mat(f64 *out, i64 r, i64 c);

/* P(n,n) := (P + P^T) / 2, in place */
void sdsge_sym_inplace(f64 *P, i64 n);

/* out(n,m) := A(n,p) @ B(p,m) */
void sdsge_matmul(const f64 *A, const f64 *B, f64 *out, i64 n, i64 p, i64 m);

/* out(n,m) := A(n,p) @ B(p,m) + C(n,m) */
void sdsge_matmul_plus_c(const f64 *A, const f64 *B, const f64 *C, f64 *out,
                         i64 n, i64 p, i64 m);

/* out(p,m) := A(n,p)^T @ B(n,m). `out` must not alias A or B; A and B may
 * overlap each other (e.g. lagged views of one buffer). */
void sdsge_matmul_atb(const f64 *A, const f64 *B, f64 *out, i64 n, i64 p,
                      i64 m);

/* out(n,m) := A(n,p) @ B(m,p)^T */
void sdsge_matmul_abt(const f64 *A, const f64 *B, f64 *out, i64 n, i64 p,
                      i64 m);

/* out(n,m) := A(n,p) @ B(m,p)^T + C(n,m) */
void sdsge_matmul_abt_plus_c(const f64 *A, const f64 *B, const f64 *C, f64 *out,
                             i64 n, i64 p, i64 m);

/* out(n,m) += alpha * A(n,p) @ B(m,p)^T */
void sdsge_matmul_abt_acc(const f64 *A, const f64 *B, f64 alpha, f64 *out,
                          i64 n, i64 p, i64 m);

/* out(n) := A(n,m) @ x(m) */
void sdsge_matvec(const f64 *A, const f64 *x, f64 *out, i64 n, i64 m);

/* out(n) := A(n,m) @ x(m) + b(n) */
void sdsge_matvec_plus_vec(const f64 *A, const f64 *x, const f64 *b, f64 *out,
                           i64 n, i64 m);

/* out(p) := A(n,p)^T @ x(n) */
void sdsge_matvec_atb(const f64 *A, const f64 *x, f64 *out, i64 n, i64 m);

/* out(p) := A(n,p)^T @ x(n) + b(p) */
void sdsge_matvec_atb_plus_vec(const f64 *A, const f64 *x, const f64 *b,
                               f64 *out, i64 n, i64 m);

/* x(n) := alpha * L(n,n) @ x(n) for lower-triangular L, in place. */
void sdsge_trmv_lower_inplace(const f64 *L, f64 *x, f64 alpha, i64 n);

/* X(n,m) := alpha * L(n,n) @ X(n,m) for lower-triangular L, in place. */
void sdsge_trmm_lower_inplace(const f64 *L, f64 *X, f64 alpha, i64 n, i64 m);

/* out(n) := a(n) - b(n).  out may alias a or b. */
void sdsge_vsub(const f64 *a, const f64 *b, f64 *out, i64 n);

/* dot product of a(n) and b(n) */
f64 sdsge_dot(const f64 *a, const f64 *b, i64 n);

/* 2 * sum(log(diag(L))) for lower-triangular L(n,n) */
f64 sdsge_logdet_from_chol(const f64 *L, i64 n);

/* Lower Cholesky L(n,n) and Upper Cholesky U(n,n) of S(n,n) (+ jitter on the
 * diagonal). Returns SDSGE_OK, or SDSGE_NOT_PD if S is not positive definite.
 * Pass jitter == 0 for a plain factorization. */
int sdsge_chol(const f64 *S, f64 jitter, f64 *L, i64 n);
int sdsge_chol_upper(const f64 *S, f64 jitter, f64 *U, i64 n);

/* Solve L(n,n) x = b(n) for lower-triangular L; writes x into out(n). out
 * may alias b. */
void sdsge_forward_subst(const f64 *L, const f64 *b, f64 *out, i64 n);

/* Solve L^T x = b using lower-triangular L(n,n); writes x into out(n). out may
 * alias b. */
void sdsge_backward_subst_chol_t(const f64 *L, const f64 *b, f64 *out, i64 n);

/* out(n,m) := B(n,m) @ L(m,m)^-T for lower-triangular L. out may alias B. */
void sdsge_trsm_right_lower_t(const f64 *L, const f64 *B, f64 *out, i64 n,
                              i64 m);

/* out(n,m) := B(n,m) @ L(m,m)^-1 for lower-triangular L. out may alias B. */
void sdsge_trsm_right_lower(const f64 *L, const f64 *B, f64 *out, i64 n, i64 m);

/* out(m,n) := L(m,m)^-1 @ B(m,n) for lower-triangular L. out may alias B. */
void sdsge_trsm_left_lower(const f64 *L, const f64 *B, f64 *out, i64 m, i64 n);

/* out(n,n) := P(n,n) - W(n,m) @ W(n,m)^T, computed on the lower triangle and
 * mirrored. out must not alias P or W. */
void sdsge_syrk_downdate(const f64 *P, const f64 *W, f64 *out, i64 n, i64 m);

/* ---- Gram-matrix / normal-equation helpers (regression, diagnostics) ---- */

/* G(p,p) := X(n,p)^T X(n,p). Lower triangle accumulated row-by-row (matching
 * the numba xtx_xty summation order), then mirrored to full symmetric. */
void sdsge_gram(const f64 *X, f64 *G, i64 n, i64 p);

/* g(p) := X(n,p)^T y(n) */
void sdsge_gram_rhs(const f64 *X, const f64 *y, f64 *g, i64 n, i64 p);

/* Solve the SPD system G(p,p) coef = g(p) via Cholesky. coef(p) is the output
 * (may alias g); scratch_L(p,p) holds the factor. Returns SDSGE_OK or
 * SDSGE_NOT_PD. */
int sdsge_chol_solve(const f64 *G, const f64 *g, f64 *coef, f64 *scratch_L,
                     i64 p);

/* SPD inverse: Pinv(p,p) := G(p,p)^-1 via Cholesky. scratch_L(p,p) holds the
 * factor. Returns SDSGE_OK or SDSGE_NOT_PD. */
int sdsge_chol_inv(const f64 *G, f64 *Pinv, f64 *scratch_L, i64 p);

/* ---- small statistical reductions (diagnostics) ---- */

/* Sort n doubles ascending, in place (libc qsort). */
void sdsge_sort_f64(f64 *arr, i64 n);

/* Median of n doubles; sorts arr IN PLACE (destroys order). Even n averages the
 * two central order statistics (matches numpy.median). Returns NaN for n <= 0.
 */
f64 sdsge_median_f64(f64 *arr, i64 n);

/* LU Functions */
i64 sdsge_lu_factor_inplace(f64 *SDSGE_RESTRICT A, i64 *SDSGE_RESTRICT pivot,
                            const i64 n);

void sdsge_lu_solve(const f64 *SDSGE_RESTRICT LU, const i64 *SDSGE_RESTRICT piv,
                    const f64 *SDSGE_RESTRICT B, f64 *SDSGE_RESTRICT X,
                    const i64 n, const i64 m);

/* Status codes are SDSGE_LU_* and SDSGE_NOT_PD from sdsge_common.h, shared with
 * the complex factorization. */

#endif /* SDSGE_LINALG_H */
