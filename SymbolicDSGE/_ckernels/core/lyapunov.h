/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_LYAPUNOV_H
#define SDSGE_LYAPUNOV_H
#include "../_common/sdsge_common.h"

#define SDSGE_LYAPUNOV_OK 0
#define SDSGE_LYAPUNOV_SCHUR_FAIL -1901 /* dgees info != 0 */
#define SDSGE_LYAPUNOV_SINGULAR -1902   /* a stable block system is singular */
#define SDSGE_LYAPUNOV_UNIT_ROOT -1903  /* unexpected unit root */
#define SDSGE_LYAPUNOV_LWORK_PER_N 64

/* LOGICAL FUNCTION SELECT(WR, WI): one eigenvalue's real and imaginary parts,
 * by reference, returning a Fortran LOGICAL (int). */
typedef int (*sdsge_dselect2_fn)(const f64 *wr, const f64 *wi);

/* LAPACK dgees through its scipy cython_lapack capsule address. INTEGER
 * arguments are 32-bit `int`; `bwork` is a Fortran LOGICAL array. */
typedef void (*sdsge_dgees_fn)(const char *jobvs, const char *sort,
                               sdsge_dselect2_fn select, const int *n, f64 *a,
                               const int *lda, int *sdim, f64 *wr, f64 *wi,
                               f64 *vs, const int *ldvs, f64 *work,
                               const int *lwork, int *bwork, int *info);

/* Real Schur of A (n, n, row-major), unit roots ordered first.
 *   t      : OUT stable block T22 (m, m), row-major, m = n - n_unit
 *   u      : OUT Schur vectors (n, n), row-major; columns 0..n_unit-1 span the
 *            unit-root subspace
 *   n_unit : OUT count of roots with |lambda| >= 1 - SDSGE_CLASSIFICATION_TOL
 */
arena_size sdsge_lyapunov_schur_arena_size(i64 n);
i64 sdsge_lyapunov_schur(sdsge_dgees_fn dgees, const f64 *A, i64 n, f64 *t,
                         f64 *u, i64 *n_unit, f64 *arena, i64 *iarena);

/* X = A X A^T + W on the stable subspace of a factored A: X = U2 Y U2^T. W and
 * X are (n, n) row-major. Entries of variables loading on the unit-root
 * columns of u are not covariances; the caller masks them. */
arena_size sdsge_lyapunov_solve_arena_size(i64 n);
i64 sdsge_lyapunov_solve(const f64 *t, const f64 *u, i64 n, i64 n_unit,
                         const f64 *W, f64 *X, f64 *arena);

/* Factor and solve in one call: X = A X A^T + W on the stable subspace of A.
 * u and n_unit are as in sdsge_lyapunov_schur; the arena holds the stable
 * block ahead of the shared stage scratch. */
arena_size sdsge_lyapunov_arena_size(i64 n);
i64 sdsge_lyapunov(sdsge_dgees_fn dgees, const f64 *A, const f64 *W, i64 n,
                   f64 *X, f64 *u, i64 *n_unit, f64 *arena, i64 *iarena);

/* X = X x1 A x2 A x3 A + R for a stable A, given its real Schur factors (t, u)
 * from sdsge_lyapunov_schur with n_unit == 0. R and X are (n, n, n) row-major,
 * X[a, b, c] at (a * n + b) * n + c. R must be symmetric in its last two
 * indices; X then is too. */
arena_size sdsge_lyapunov3_solve_arena_size(i64 n);
i64 sdsge_lyapunov3_solve(const f64 *t, const f64 *u, i64 n, const f64 *R,
                          f64 *X, f64 *arena, i64 *iarena);

/* Factor and solve in one call: X = X x1 A x2 A x3 A + R for a stable A. */
arena_size sdsge_lyapunov3_arena_size(const i64 n);
i64 sdsge_lyapunov3(sdsge_dgees_fn dgees, const f64 *A, const f64 *R, i64 n,
                    f64 *X, f64 *arena, i64 *iarena);
#endif // !SDSGE_LYAPUNOV_H
