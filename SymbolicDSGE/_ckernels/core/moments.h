#ifndef SDSGE_MOMENTS_H
#define SDSGE_MOMENTS_H

#include "../_common/sdsge_common.h"
#include "lyapunov.h"

/* Dynare's schur_vec_tol: an output loading on a unit-root Schur vector at or
 * above this is nonstationary, and its moments are NaN. */
#define SDSGE_MOMENTS_SCHUR_VEC_TOL 1e-11

/* First-order solution:
 *   s_t = p s_{t-1} + Bs e_t,   y_t = H s_{t-1} + J e_t.
 * R is the measurement noise of the last n_r outputs; NULL leaves noise out. */
typedef struct {
  const f64 *p;  /* (n_s, n_s) */
  const f64 *Bs; /* (n_s, n_e) */
  const f64 *Q;  /* (n_e, n_e) */
  const f64 *H;  /* (n_o, n_s) */
  const f64 *J;  /* (n_o, n_e) */
  const f64 *R;  /* (n_r, n_r) or NULL */
  i64 n_s;
  i64 n_e;
  i64 n_o;
  i64 n_r;
} sdsge_moments_fo_spec;

/* nonstat (n_o): 1 where output o of y_t = H s_{t-1} + ... loads on a unit
 * root of p, else 0. */
arena_size sdsge_moments_fo_nonstationary_arena_size(i64 n_s);
i64 sdsge_moments_fo_nonstationary(sdsge_dgees_fn dgees, const f64 *p,
                                   const f64 *H, i64 n_s, i64 n_o, i64 *nonstat,
                                   f64 *arena, i64 *iarena);

/* out (n_o, n_o): Cov(y_t), noise included. With normalize, the correlation
 * matrix; correlations of a zero-variance output are NaN. Rows and columns of
 * nonstationary outputs are NaN. */
arena_size sdsge_moments_fo_cov_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_fo_cov(sdsge_dgees_fn dgees,
                         const sdsge_moments_fo_spec *spec, int normalize,
                         f64 *out, f64 *arena, i64 *iarena);

/* out (n_lags, n_o, n_o): slice k - 1 is Cov(y_t, y_{t-k}), k = 1..n_lags.
 * Noise is iid and absent at every lag; R is not read. Rows and columns of
 * nonstationary outputs are NaN. */
arena_size sdsge_moments_fo_autocov_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_fo_autocov(sdsge_dgees_fn dgees,
                             const sdsge_moments_fo_spec *spec, i64 n_lags,
                             f64 *out, f64 *arena, i64 *iarena);

/* out (n_o, n_lags): Corr(y_t, y_{t-k}) of each output with itself,
 * k = 1..n_lags. */
arena_size sdsge_moments_fo_autocorr_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_fo_autocorr(sdsge_dgees_fn dgees,
                              const sdsge_moments_fo_spec *spec, i64 n_lags,
                              f64 *out, f64 *arena, i64 *iarena);

/* Shocks are orthogonalized by the lower Cholesky factor of Q in declaration
 * order over its nonzero-variance shocks; a zero-variance shock gets a zero
 * share. With R, a trailing column holds the noise share (0 for outputs
 * without noise). Shares of a zero-variance output are NaN.
 *
 * out (n_o, n_e [+ 1]): unconditional shares; nonstationary rows are NaN. */
arena_size sdsge_moments_fo_vardec_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_fo_vardec(sdsge_dgees_fn dgees,
                            const sdsge_moments_fo_spec *spec, f64 *out,
                            f64 *arena, i64 *iarena);

/* out (n_h, n_o, n_e [+ 1]): shares of the h-step forecast error variance at
 * each of `horizons`, which are positive and strictly increasing. */
arena_size sdsge_moments_fo_cond_vardec_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_fo_cond_vardec(const sdsge_moments_fo_spec *spec,
                                 const i64 *horizons, i64 n_h, f64 *out,
                                 f64 *arena, i64 *iarena);

#endif // !SDSGE_MOMENTS_H
