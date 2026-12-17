/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_STEADY_STATE_H
#define SDSGE_STEADY_STATE_H

#include "../_common/sdsge_common.h"
#include "klein_preproc.h" /* sdsge_residual_fn */

#define SDSGE_SS_MAX_ITER 50
#define SDSGE_SS_POLISH_ITER 30 /* newton polish after trust-region */
#define SDSGE_TR_MAX_ITER 16    /* trust-region iterations, non-configurable */
#define SDSGE_SS_TOL 1e-12
#define SDSGE_TR_CONVERGENCE 6e-6

/* Solve of the deterministic steady state: F(ss, ss, ss) = 0 at a zero
 * innovation. Seeded at `seed`.
 *
 * All three dates hold the same vector there, so the exact Jacobian is
 * dF/dfwd + dF/dcur + dF/dprev, which under klein_preproc's signs is a - b - c.
 * Each iteration takes it straight from klein_preproc.
 *
 * Writes the converged point into `ss` (n_var). Returns one of the
 * SDSGE_SS_* codes. */
arena_size sdsge_steady_state_solve_arena_size(i64 n_var, i64 n_par,
                                               i64 n_exog);

i64 sdsge_steady_state_solve(sdsge_residual_fn residual,
                             const f64 *SDSGE_RESTRICT seed,
                             const f64 *SDSGE_RESTRICT par, const i64 n_var,
                             const i64 n_par, const i64 n_exog,
                             const i64 max_iter, const f64 tol,
                             f64 *SDSGE_RESTRICT ss, f64 *SDSGE_RESTRICT arena,
                             i64 *SDSGE_RESTRICT iarena);

/* ERROR CODES */
#define SDSGE_SS_OK 0
#define SDSGE_SS_SINGULAR -901 /* Jacobian a - b - c singular */
#define SDSGE_SS_NO_CONVERGE                                                   \
  -902 /* tol not met within max_iter (or non-finite) */
#define SDSGE_SS_INFEASIBLE_SEED                                               \
  -903 /* seed doesn't produce a finite residual */

#endif /* SDSGE_STEADY_STATE_H */
