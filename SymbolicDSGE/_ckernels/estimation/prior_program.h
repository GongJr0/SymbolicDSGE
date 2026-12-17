/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_PRIOR_PROGRAM_H
#define SDSGE_PRIOR_PROGRAM_H

#include "../_common/sdsge_common.h"
#include "../_common/sdsge_linalg.h"

/* Integer dispatch codes for the packed log-prior kernel. These MUST stay in
 * lockstep with the DistCode / TransformCode IntEnums in prior_program.py (same
 * names, same values), which is what the Python side packs its int64 code
 * arrays with. */

typedef enum {
  SDSGE_DIST_NO_DENSITY = 0,
  SDSGE_DIST_NORMAL = 1,
  SDSGE_DIST_LOG_NORMAL = 2,
  SDSGE_DIST_HALF_NORMAL = 3,
  SDSGE_DIST_TRUNC_NORMAL = 4,
  SDSGE_DIST_HALF_CAUCHY = 5,
  SDSGE_DIST_BETA = 6,
  SDSGE_DIST_GAMMA = 7,
  SDSGE_DIST_INV_GAMMA = 8,
  SDSGE_DIST_UNIFORM = 9,
  SDSGE_DIST_LKJ = 10
} SdsgeDistCode;

typedef enum {
  SDSGE_TRANSFORM_IDENTITY = 0,
  SDSGE_TRANSFORM_LOG = 1,
  SDSGE_TRANSFORM_SOFTPLUS = 2,
  SDSGE_TRANSFORM_LOGIT = 3,
  SDSGE_TRANSFORM_PROBIT = 4,
  SDSGE_TRANSFORM_AFFINE_LOGIT = 5,
  SDSGE_TRANSFORM_AFFINE_PROBIT = 6,
  SDSGE_TRANSFORM_LOWER_BOUNDED = 7,
  SDSGE_TRANSFORM_UPPER_BOUNDED = 8,
  SDSGE_TRANSFORM_TANH = 9,
  SDSGE_TRANSFORM_CHOLESKY_CORR = 10
} SdsgeTransformCode;

/* Packed-row strides (mirror N_DIST_PARAMS / N_TRANSFORM_PARAMS). */
#define SDSGE_N_DIST_PARAMS 5
#define SDSGE_N_TRANSFORM_PARAMS 3

typedef struct {
  int has_prior;
  const i64 *dist_codes;       /* n_theta */
  const i64 *transform_codes;  /* n_theta */
  const f64 *dist_params;      /* n_theta*5 */
  const f64 *transform_params; /* n_theta*3 */
  i64 n_theta;
  /* Which density the prior evaluates to; see sdsge_logprior_program. Set per
   * entry point: the sampler walks theta and takes it, a maximizer reporting a
   * parameter value does not, because the jacobian moves the mode. */
  int include_logjac;
} sdsge_prior_tables;

/* Length of the CPC run a block slot heads, or 0 when the slot is a scalar.
 * Every reader walking n_theta must branch on this and advance past a run it
 * enters: the run's row repeats across all of its slots, and the CPC map is not
 * element-wise, so the scalar leaf has no case for it. The transform half marks
 * the run on both legs; the dist half only behind has_prior. */
static inline i64 sdsge_block_run_len(const sdsge_prior_tables *pr, i64 i) {
  if (pr->transform_codes[i] != SDSGE_TRANSFORM_CHOLESKY_CORR) {
    return 0;
  }
  const i64 K = (i64)pr->transform_params[i * SDSGE_N_TRANSFORM_PARAMS];
  return K * (K - 1) / 2;
}

/* Scalar helpers (exposed so the parity tests can hit them directly). */
f64 sdsge_softplus_scalar(f64 x);
f64 sdsge_log_sigmoid_scalar(f64 x);
f64 sdsge_sigmoid_scalar(f64 x);
f64 sdsge_std_norm_cdf(f64 x);
f64 sdsge_std_norm_logpdf(f64 x);

/* Leaf dispatchers. `code` is an i64 (the value arrives from an int64 array);
 * it is matched against the Sdsge*Code enum constants. Out-of-support / unknown
 * codes write NaN, the agreed "fall back to the Python path" sentinel. */
void sdsge_transform_inverse_and_logjac(i64 code,
                                        const f64 *SDSGE_RESTRICT params, f64 z,
                                        f64 *SDSGE_RESTRICT out_x,
                                        f64 *SDSGE_RESTRICT out_logjac);
void sdsge_dist_logpdf(i64 code, f64 *SDSGE_RESTRICT params, f64 x,
                       f64 *SDSGE_RESTRICT out_logpdf);

/* Sign of the transform's jacobian, constant per code since all transforms are
 * monotone. */
f64 sdsge_transform_jac_sgn(i64 code);

/* LKJ-Cholesky log-jacobian (out-param and returning variants) and
 * log-density over the `len` packed lower-triangle entries of a `dim`x`dim`
 * block. */
void sdsge_lkj_chol_logjac(f64 *SDSGE_RESTRICT z, i64 dim, i64 len,
                           f64 *SDSGE_RESTRICT out_logjac);
f64 sdsge_lkj_chol_logjac_return(f64 *SDSGE_RESTRICT z, i64 dim, i64 len);
void sdsge_lkj_chol_logpdf_from_z(f64 *SDSGE_RESTRICT z, i64 dim, i64 len,
                                  f64 eta, f64 log_const,
                                  f64 *SDSGE_RESTRICT out_logpdf);

/* Full packed log-prior (per-replication hot path). scalar_*_params are
 * row-major n_scalar x stride; each block's z is the contiguous theta run
 * theta[matrix_offsets[b] .. +matrix_lengths[b]). Returns the scalar
 * logprior, or NaN if any term is NaN.
 *
 * `include_logjac` chooses which density this is. With it, the result is the
 * prior over theta, the change-of-variables density the sampler walks.
 * Without it, the result is the prior over the parameters themselves,
 * evaluated at the theta that maps to them. The two have different modes: a
 * maximizer reporting a parameter value wants the second, a sampler drawing
 * theta wants the first.
 */
f64 sdsge_logprior_program(f64 *SDSGE_RESTRICT theta,
                           const sdsge_prior_tables *pr);

/* Unconstrained (z, std) -> full covariance via the correlation Cholesky
 * factor. scratch_M is K*K workspace for L; out receives the K*K covariance
 * (row-major). */
void sdsge_cov_from_unconstrained(const f64 *SDSGE_RESTRICT z,
                                  const f64 *SDSGE_RESTRICT std, const i64 K,
                                  f64 *SDSGE_RESTRICT scratch_M,
                                  f64 *SDSGE_RESTRICT out);

/* Unconstrained -> the block's K(K-1)/2 packed correlation entries (the same
 * Cholesky recursion at std == 1) and, from the same sweep, the LKJ
 * log-jacobian sdsge_lkj_chol_logjac_return returns. scratch_M is K*K
 * workspace for L; out receives the entries in (row, col) order. */
void sdsge_corr_entries_from_unconstrained(const f64 *SDSGE_RESTRICT z,
                                           const i64 K,
                                           f64 *SDSGE_RESTRICT scratch_M,
                                           f64 *SDSGE_RESTRICT out,
                                           f64 *SDSGE_RESTRICT out_logjac);

/* Inverse of the Cholesky stage: correlation Cholesky factor L (K*K, row-major)
 * -> unconstrained CPC values out_z (length K(K-1)/2), via the stick-breaking
 * remainder and atanh. */
void sdsge_unconstrained_from_corr_chol(const f64 *SDSGE_RESTRICT L,
                                        const i64 K, f64 *SDSGE_RESTRICT out_z);

#endif /* SDSGE_PRIOR_PROGRAM_H */
