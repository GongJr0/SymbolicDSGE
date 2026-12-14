#ifndef SDSGE_MOMENTS_H
#define SDSGE_MOMENTS_H

#include "../_common/sdsge_common.h"
#include "lyapunov.h"

/* Dynare's schur_vec_tol: an output loading on a unit-root Schur vector at or
 * above this is nonstationary, and its moments are NaN. */
#define SDSGE_MOMENTS_SCHUR_VEC_TOL 1e-11

/* First-order state block s_{t+1} = p s_t + Bs e_{t+1} with outputs
 * x_t = G s_t, all row-major. R is the measurement noise of the last n_r
 * outputs; NULL leaves noise out. */
typedef struct {
  const f64 *p;  /* (n_s, n_s) */
  const f64 *Bs; /* (n_s, n_e) */
  const f64 *Q;  /* (n_e, n_e) */
  const f64 *G;  /* (n_o, n_s) */
  const f64 *R;  /* (n_r, n_r) or NULL */
  i64 n_s;
  i64 n_e;
  i64 n_o;
  i64 n_r;
} sdsge_moments_spec;

/* out (n_o, n_o): Cov(x_t, x_{t-lag}), noise at lag 0 only. With normalize,
 * divided by the lag-0 standard deviations (noise included). Rows and columns
 * of nonstationary outputs are NaN, as are correlations of a zero-variance
 * output. */
arena_size sdsge_moments_autocov_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_autocov(sdsge_dgees_fn dgees, const sdsge_moments_spec *spec,
                          i64 lag, int normalize, f64 *out, f64 *arena,
                          i64 *iarena);

/* out (n_o, n_lags): Corr(x_t, x_{t-k}) of each output with itself,
 * k = 1..n_lags. */
arena_size sdsge_moments_autocorr_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_autocorr(sdsge_dgees_fn dgees,
                           const sdsge_moments_spec *spec, i64 n_lags,
                           f64 *out, f64 *arena, i64 *iarena);

/* Shocks are orthogonalized by the lower Cholesky factor of Q in declaration
 * order over its nonzero-variance shocks; a zero-variance shock gets a zero
 * share. With R, a trailing column holds the noise share (0 for outputs
 * without noise). Shares of a zero-variance output are NaN.
 *
 * out (n_o, n_e [+ 1]): unconditional shares; nonstationary rows are NaN. */
arena_size sdsge_moments_vardec_arena_size(i64 n_s, i64 n_e, i64 n_o);
i64 sdsge_moments_vardec(sdsge_dgees_fn dgees, const sdsge_moments_spec *spec,
                         f64 *out, f64 *arena, i64 *iarena);

/* out (n_o, n_h, n_e [+ 1]): shares of the h-step forecast error variance at
 * each of `horizons`, which are positive and strictly increasing. */
arena_size sdsge_moments_cond_vardec_arena_size(i64 n_s, i64 n_e);
i64 sdsge_moments_cond_vardec(const sdsge_moments_spec *spec,
                              const i64 *horizons, i64 n_h, f64 *out,
                              f64 *arena, i64 *iarena);

#endif // !SDSGE_MOMENTS_H
