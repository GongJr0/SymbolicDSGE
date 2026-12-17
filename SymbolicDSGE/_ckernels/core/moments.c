/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "moments.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_linalg.h"
#include "lyapunov.h"
#include <math.h>
#include <stddef.h>

static f64 moments_quad(const f64 *SDSGE_RESTRICT g,
                        const f64 *SDSGE_RESTRICT S, const i64 n) {
  f64 s = 0.0;
  for (i64 l = 0; l < n; ++l) {
    f64 r = 0.0;
    for (i64 m = 0; m < n; ++m) {
      r += S[l * n + m] * g[m];
    }
    s += g[l] * r;
  }
  return s;
}

/* Noise variance of output o: R's diagonal on the last n_r outputs, else 0. */
static f64 moments_noise_var(const f64 *SDSGE_RESTRICT R, const i64 n_r,
                             const i64 n_o, const i64 o) {
  const i64 r = o - (n_o - n_r);
  return (R != NULL && r >= 0) ? R[r * n_r + r] : 0.0;
}

static void moments_mask(const f64 *SDSGE_RESTRICT H, const i64 ns,
                         const i64 no, const f64 *SDSGE_RESTRICT u,
                         const i64 n_unit, i64 *SDSGE_RESTRICT nonstat) {
  for (i64 o = 0; o < no; ++o) {
    const f64 *h = H + o * ns;
    nonstat[o] = 0;
    for (i64 j = 0; j < n_unit && !nonstat[o]; ++j) {
      f64 s = 0.0;
      for (i64 l = 0; l < ns; ++l) {
        s += h[l] * u[l * ns + j];
      }
      nonstat[o] = fabs(s) >= SDSGE_MOMENTS_SCHUR_VEC_TOL;
    }
  }
}

/* Lower Cholesky factor of Q in declaration order over the nonzero-variance
 * shocks, scattered back into L (n_e, n_e) with zero rows and columns for the
 * rest. */
static i64 moments_shock_factor(const f64 *SDSGE_RESTRICT Q, const i64 ne,
                                f64 *SDSGE_RESTRICT L, f64 *SDSGE_RESTRICT Qsub,
                                f64 *SDSGE_RESTRICT Lsub,
                                i64 *SDSGE_RESTRICT idx) {
  i64 nz = 0;
  for (i64 i = 0; i < ne; ++i) {
    if (Q[i * ne + i] != 0.0) {
      idx[nz++] = i;
    }
  }
  for (i64 a = 0; a < nz; ++a) {
    for (i64 b = 0; b < nz; ++b) {
      Qsub[a * nz + b] = Q[idx[a] * ne + idx[b]];
    }
  }
  sdsge_zero_mat(L, ne, ne);
  if (nz == 0) {
    return SDSGE_OK;
  }
  if (sdsge_chol(Qsub, 0.0, Lsub, nz) != SDSGE_OK) {
    return SDSGE_NOT_PD;
  }
  for (i64 a = 0; a < nz; ++a) {
    for (i64 b = 0; b <= a; ++b) {
      L[idx[a] * ne + idx[b]] = Lsub[a * nz + b];
    }
  }
  return SDSGE_OK;
}

/* Column i of the orthogonalized loadings: bs = Bs L_:i (n_s), j = J L_:i
 * (n_o). */
static void moments_shock_column(const sdsge_moments_spec *spec,
                                 const f64 *SDSGE_RESTRICT L, const i64 i,
                                 f64 *SDSGE_RESTRICT bs,
                                 f64 *SDSGE_RESTRICT j) {
  const i64 ne = spec->n_e;
  for (i64 l = 0; l < spec->n_s; ++l) {
    f64 s = 0.0;
    for (i64 k = 0; k < ne; ++k) {
      s += spec->Bs[l * ne + k] * L[k * ne + i];
    }
    bs[l] = s;
  }
  for (i64 o = 0; o < spec->n_o; ++o) {
    f64 s = 0.0;
    for (i64 k = 0; k < ne; ++k) {
      s += spec->J[o * ne + k] * L[k * ne + i];
    }
    j[o] = s;
  }
}

/* Shares in place over one row: the shock columns, then the noise column when
 * spec->R is set. */
static void moments_shares(const sdsge_moments_spec *spec, const i64 o,
                           f64 *SDSGE_RESTRICT row) {
  const i64 ne = spec->n_e;
  const f64 noise = moments_noise_var(spec->R, spec->n_r, spec->n_o, o);
  f64 total = noise;
  for (i64 i = 0; i < ne; ++i) {
    total += row[i];
  }
  if (spec->R != NULL) {
    row[ne] = noise;
  }
  const i64 nc = ne + (spec->R != NULL);
  for (i64 i = 0; i < nc; ++i) {
    row[i] = (total != 0.0) ? row[i] / total : NAN;
  }
}

static arena_size moments_state_cov_arena_size(const i64 ns, const i64 ne) {
  return add_arena(make_sizer(ns * ns + ns * ne, 0),
                   sdsge_lyapunov_arena_size(ns));
}

/* gamma = stationary covariance of s_t; u and n_unit as from the Schur. */
static i64 moments_state_cov(sdsge_dgees_fn dgees,
                             const sdsge_moments_spec *spec,
                             f64 *SDSGE_RESTRICT gamma, f64 *SDSGE_RESTRICT u,
                             i64 *SDSGE_RESTRICT n_unit,
                             f64 *SDSGE_RESTRICT arena,
                             i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  f64 *W = arena;
  f64 *BQ = W + ns * ns;
  f64 *scratch = BQ + ns * ne;
  sdsge_matmul(spec->Bs, spec->Q, BQ, ns, ne, ne);
  sdsge_matmul_abt(BQ, spec->Bs, W, ns, ne, ns);
  sdsge_sym_inplace(W, ns);
  return sdsge_lyapunov(dgees, spec->p, W, ns, gamma, u, n_unit, scratch,
                        iarena);
}

/* HS = H gamma (n_o, n_s), JQ = J Q (n_o, n_e), and the lag-0 standard
 * deviations, noise included. */
static void moments_lag0(const sdsge_moments_spec *spec,
                         const f64 *SDSGE_RESTRICT gamma,
                         f64 *SDSGE_RESTRICT HS, f64 *SDSGE_RESTRICT JQ,
                         f64 *SDSGE_RESTRICT sd) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  sdsge_matmul(spec->H, gamma, HS, spec->n_o, ns, ns);
  sdsge_matmul(spec->J, spec->Q, JQ, spec->n_o, ne, ne);
  for (i64 o = 0; o < spec->n_o; ++o) {
    f64 v = moments_noise_var(spec->R, spec->n_r, spec->n_o, o);
    for (i64 l = 0; l < ns; ++l) {
      v += HS[o * ns + l] * spec->H[o * ns + l];
    }
    for (i64 k = 0; k < ne; ++k) {
      v += JQ[o * ne + k] * spec->J[o * ne + k];
    }
    sd[o] = sqrt(fmax(v, 0.0));
  }
}

/* V = p gamma H^T + Bs Q J^T (n_s, n_o): Cov(s_t, y_t), the lag-1 seed.
 * Gamma(k) = H p^(k-1) V. PS (n_s, n_s) and BQ (n_s, n_e) are scratch. */
static void moments_lag1_seed(const sdsge_moments_spec *spec,
                              const f64 *SDSGE_RESTRICT gamma,
                              f64 *SDSGE_RESTRICT PS, f64 *SDSGE_RESTRICT BQ,
                              f64 *SDSGE_RESTRICT V) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  sdsge_matmul(spec->p, gamma, PS, ns, ns, ns);
  sdsge_matmul(spec->Bs, spec->Q, BQ, ns, ne, ne);
  for (i64 l = 0; l < ns; ++l) {
    for (i64 o = 0; o < no; ++o) {
      f64 s = 0.0;
      for (i64 m = 0; m < ns; ++m) {
        s += PS[l * ns + m] * spec->H[o * ns + m];
      }
      for (i64 k = 0; k < ne; ++k) {
        s += BQ[l * ne + k] * spec->J[o * ne + k];
      }
      V[l * no + o] = s;
    }
  }
}

arena_size sdsge_moments_nonstationary_arena_size(const i64 n_s) {
  return add_arena(make_sizer(2 * n_s * n_s, 0),
                   sdsge_lyapunov_schur_arena_size(n_s));
}

i64 sdsge_moments_nonstationary(sdsge_dgees_fn dgees,
                                const f64 *SDSGE_RESTRICT p,
                                const f64 *SDSGE_RESTRICT H, const i64 n_s,
                                const i64 n_o, i64 *SDSGE_RESTRICT nonstat,
                                f64 *SDSGE_RESTRICT arena,
                                i64 *SDSGE_RESTRICT iarena) {
  f64 *t = arena;
  f64 *u = t + n_s * n_s;
  f64 *scratch = u + n_s * n_s;
  i64 n_unit = 0;
  const i64 status =
      sdsge_lyapunov_schur(dgees, p, n_s, t, u, &n_unit, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }
  moments_mask(H, n_s, n_o, u, n_unit, nonstat);
  return SDSGE_OK;
}

arena_size sdsge_moments_cov_arena_size(const i64 n_s, const i64 n_e,
                                        const i64 n_o) {
  return add_arena(make_sizer(2 * n_s * n_s + n_o * n_s + n_o * n_e + n_o, n_o),
                   moments_state_cov_arena_size(n_s, n_e));
}

i64 sdsge_moments_cov(sdsge_dgees_fn dgees, const sdsge_moments_spec *spec,
                      const int normalize, f64 *SDSGE_RESTRICT out,
                      f64 *SDSGE_RESTRICT arena, i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  f64 *gamma = arena;
  f64 *u = gamma + ns * ns;
  f64 *HS = u + ns * ns;
  f64 *JQ = HS + no * ns;
  f64 *sd = JQ + no * ne;
  f64 *scratch = sd + no;
  i64 *nonstat = iarena;
  i64 *iscratch = iarena + no;

  i64 n_unit = 0;
  const i64 status =
      moments_state_cov(dgees, spec, gamma, u, &n_unit, scratch, iscratch);
  if (status != SDSGE_OK) {
    return status;
  }
  moments_mask(spec->H, ns, no, u, n_unit, nonstat);
  moments_lag0(spec, gamma, HS, JQ, sd);

  const i64 r0 = no - spec->n_r;
  for (i64 i = 0; i < no; ++i) {
    for (i64 j = 0; j < no; ++j) {
      f64 v = 0.0;
      for (i64 l = 0; l < ns; ++l) {
        v += HS[i * ns + l] * spec->H[j * ns + l];
      }
      for (i64 k = 0; k < ne; ++k) {
        v += JQ[i * ne + k] * spec->J[j * ne + k];
      }
      if (spec->R != NULL && i >= r0 && j >= r0) {
        v += spec->R[(i - r0) * spec->n_r + (j - r0)];
      }
      if (i == j && v < 0.0) {
        v = 0.0;
      }
      if (normalize) {
        const f64 s = sd[i] * sd[j];
        v = (s != 0.0) ? v / s : NAN;
      }
      out[i * no + j] = (nonstat[i] || nonstat[j]) ? NAN : v;
    }
  }
  return SDSGE_OK;
}

arena_size sdsge_moments_autocov_arena_size(const i64 n_s, const i64 n_e,
                                            const i64 n_o) {
  return add_arena(make_sizer(3 * n_s * n_s + n_s * n_e + 2 * n_s * n_o, n_o),
                   moments_state_cov_arena_size(n_s, n_e));
}

i64 sdsge_moments_autocov(sdsge_dgees_fn dgees, const sdsge_moments_spec *spec,
                          const i64 n_lags, f64 *SDSGE_RESTRICT out,
                          f64 *SDSGE_RESTRICT arena,
                          i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  f64 *gamma = arena;
  f64 *u = gamma + ns * ns;
  f64 *PS = u + ns * ns;
  f64 *BQ = PS + ns * ns;
  f64 *V = BQ + ns * ne;
  f64 *Vtmp = V + ns * no;
  f64 *scratch = Vtmp + ns * no;
  i64 *nonstat = iarena;
  i64 *iscratch = iarena + no;

  i64 n_unit = 0;
  const i64 status =
      moments_state_cov(dgees, spec, gamma, u, &n_unit, scratch, iscratch);
  if (status != SDSGE_OK) {
    return status;
  }
  moments_mask(spec->H, ns, no, u, n_unit, nonstat);
  moments_lag1_seed(spec, gamma, PS, BQ, V);

  f64 *cur = V;
  f64 *nxt = Vtmp;
  for (i64 k = 0; k < n_lags; ++k) {
    if (k > 0) {
      sdsge_matmul(spec->p, cur, nxt, ns, ns, no);
      f64 *swap = cur;
      cur = nxt;
      nxt = swap;
    }
    f64 *slice = out + k * no * no;
    sdsge_matmul(spec->H, cur, slice, no, ns, no);
    for (i64 i = 0; i < no; ++i) {
      for (i64 j = 0; j < no; ++j) {
        if (nonstat[i] || nonstat[j]) {
          slice[i * no + j] = NAN;
        }
      }
    }
  }
  return SDSGE_OK;
}

arena_size sdsge_moments_autocorr_arena_size(const i64 n_s, const i64 n_e,
                                             const i64 n_o) {
  return add_arena(make_sizer(3 * n_s * n_s + n_s * n_e + 2 * n_s * n_o +
                                  n_o * n_s + n_o * n_e + n_o,
                              n_o),
                   moments_state_cov_arena_size(n_s, n_e));
}

i64 sdsge_moments_autocorr(sdsge_dgees_fn dgees, const sdsge_moments_spec *spec,
                           const i64 n_lags, f64 *SDSGE_RESTRICT out,
                           f64 *SDSGE_RESTRICT arena,
                           i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  f64 *gamma = arena;
  f64 *u = gamma + ns * ns;
  f64 *PS = u + ns * ns;
  f64 *BQ = PS + ns * ns;
  f64 *V = BQ + ns * ne;
  f64 *Vtmp = V + ns * no;
  f64 *HS = Vtmp + ns * no;
  f64 *JQ = HS + no * ns;
  f64 *sd = JQ + no * ne;
  f64 *scratch = sd + no;
  i64 *nonstat = iarena;
  i64 *iscratch = iarena + no;

  i64 n_unit = 0;
  const i64 status =
      moments_state_cov(dgees, spec, gamma, u, &n_unit, scratch, iscratch);
  if (status != SDSGE_OK) {
    return status;
  }
  moments_mask(spec->H, ns, no, u, n_unit, nonstat);
  moments_lag0(spec, gamma, HS, JQ, sd);
  moments_lag1_seed(spec, gamma, PS, BQ, V);

  f64 *cur = V;
  f64 *nxt = Vtmp;
  for (i64 k = 0; k < n_lags; ++k) {
    if (k > 0) {
      sdsge_matmul(spec->p, cur, nxt, ns, ns, no);
      f64 *swap = cur;
      cur = nxt;
      nxt = swap;
    }
    for (i64 o = 0; o < no; ++o) {
      f64 v = 0.0;
      for (i64 l = 0; l < ns; ++l) {
        v += spec->H[o * ns + l] * cur[l * no + o];
      }
      const f64 s = sd[o] * sd[o];
      out[o * n_lags + k] = (nonstat[o] || s == 0.0) ? NAN : v / s;
    }
  }
  return SDSGE_OK;
}

arena_size sdsge_moments_vardec_arena_size(const i64 n_s, const i64 n_e,
                                           const i64 n_o) {
  const arena_size stages =
      sdsge_max_arena(sdsge_lyapunov_schur_arena_size(n_s),
                      sdsge_lyapunov_solve_arena_size(n_s));
  return add_arena(
      make_sizer(4 * n_s * n_s + n_s + n_o + 3 * n_e * n_e, n_o + n_e), stages);
}

i64 sdsge_moments_vardec(sdsge_dgees_fn dgees, const sdsge_moments_spec *spec,
                         f64 *SDSGE_RESTRICT out, f64 *SDSGE_RESTRICT arena,
                         i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 nc = ne + (spec->R != NULL);
  f64 *t = arena;
  f64 *u = t + ns * ns;
  f64 *W = u + ns * ns;
  f64 *gamma = W + ns * ns;
  f64 *bs = gamma + ns * ns;
  f64 *j = bs + ns;
  f64 *L = j + no;
  f64 *Qsub = L + ne * ne;
  f64 *Lsub = Qsub + ne * ne;
  f64 *scratch = Lsub + ne * ne;
  i64 *nonstat = iarena;
  i64 *idx = nonstat + no;
  i64 *iscratch = idx + ne;

  i64 status = moments_shock_factor(spec->Q, ne, L, Qsub, Lsub, idx);
  if (status != SDSGE_OK) {
    return status;
  }
  i64 n_unit = 0;
  status = sdsge_lyapunov_schur(dgees, spec->p, ns, t, u, &n_unit, scratch,
                                iscratch);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }
  moments_mask(spec->H, ns, no, u, n_unit, nonstat);

  for (i64 i = 0; i < ne; ++i) {
    if (spec->Q[i * ne + i] == 0.0) {
      for (i64 o = 0; o < no; ++o) {
        out[o * nc + i] = 0.0;
      }
      continue;
    }
    moments_shock_column(spec, L, i, bs, j);
    for (i64 l = 0; l < ns; ++l) {
      for (i64 m = 0; m < ns; ++m) {
        W[l * ns + m] = bs[l] * bs[m];
      }
    }
    status = sdsge_lyapunov_solve(t, u, ns, n_unit, W, gamma, scratch);
    if (status != SDSGE_LYAPUNOV_OK) {
      return status;
    }
    for (i64 o = 0; o < no; ++o) {
      const f64 v = moments_quad(spec->H + o * ns, gamma, ns) + j[o] * j[o];
      out[o * nc + i] = v < 0.0 ? 0.0 : v;
    }
  }

  for (i64 o = 0; o < no; ++o) {
    if (nonstat[o]) {
      for (i64 i = 0; i < nc; ++i) {
        out[o * nc + i] = NAN;
      }
      continue;
    }
    moments_shares(spec, o, out + o * nc);
  }
  return SDSGE_OK;
}

arena_size sdsge_moments_cond_vardec_arena_size(const i64 n_s, const i64 n_e,
                                                const i64 n_o) {
  return make_sizer(2 * n_s * n_s + n_s + n_o + 3 * n_e * n_e, n_e);
}

i64 sdsge_moments_cond_vardec(const sdsge_moments_spec *spec,
                              const i64 *SDSGE_RESTRICT horizons, const i64 n_h,
                              f64 *SDSGE_RESTRICT out,
                              f64 *SDSGE_RESTRICT arena,
                              i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 nc = ne + (spec->R != NULL);
  f64 *W = arena;
  f64 *tmp = W + ns * ns;
  f64 *bs = tmp + ns * ns;
  f64 *j = bs + ns;
  f64 *L = j + no;
  f64 *Qsub = L + ne * ne;
  f64 *Lsub = Qsub + ne * ne;
  i64 *idx = iarena;

  const i64 status = moments_shock_factor(spec->Q, ne, L, Qsub, Lsub, idx);
  if (status != SDSGE_OK) {
    return status;
  }

  /* The h-step error of y is J e_{t+h} + H times the (h-1)-step error of s,
   * whose variance W_{h-1} = p W_{h-2} p^T + bs bs^T starts from W_0 = 0. */
  for (i64 i = 0; i < ne; ++i) {
    if (spec->Q[i * ne + i] == 0.0) {
      for (i64 o = 0; o < no; ++o) {
        for (i64 m = 0; m < n_h; ++m) {
          out[(m * no + o) * nc + i] = 0.0;
        }
      }
      continue;
    }
    moments_shock_column(spec, L, i, bs, j);
    sdsge_zero_mat(W, ns, ns);
    i64 m = 0;
    for (i64 h = 1; m < n_h; ++h) {
      if (h == horizons[m]) {
        for (i64 o = 0; o < no; ++o) {
          const f64 v = moments_quad(spec->H + o * ns, W, ns) + j[o] * j[o];
          out[(m * no + o) * nc + i] = v < 0.0 ? 0.0 : v;
        }
        ++m;
      }
      sdsge_matmul(spec->p, W, tmp, ns, ns, ns);
      sdsge_matmul_abt(tmp, spec->p, W, ns, ns, ns);
      for (i64 l = 0; l < ns; ++l) {
        for (i64 r = 0; r < ns; ++r) {
          W[l * ns + r] += bs[l] * bs[r];
        }
      }
    }
  }

  for (i64 o = 0; o < no; ++o) {
    for (i64 m = 0; m < n_h; ++m) {
      moments_shares(spec, o, out + (m * no + o) * nc);
    }
  }
  return SDSGE_OK;
}

/* Second order. xf (x) xf stays implicit: its covariance is the Gaussian closed
 * form (I + K)(Sx (x) Sx), and its transition hx (x) hx is applied per n_s x
 * n_s slice. */

enum { SO_WRITE, SO_ADD, SO_ADD_SYM };

/* Y (rows, n1, n2) is Y[r, b, c] = sum_{l,m} X[r, l, m] A[b, l] B[c, m]. SO_ADD
 * adds it to Y and SO_ADD_SYM adds it plus its transpose (n1 == n2). tmp is p *
 * n2, prod is n1 * n2. */
static void so_pair(const f64 *SDSGE_RESTRICT X, const i64 rows, const i64 p,
                    const i64 q, const f64 *SDSGE_RESTRICT A, const i64 n1,
                    const f64 *SDSGE_RESTRICT B, const i64 n2, const int mode,
                    f64 *SDSGE_RESTRICT Y, f64 *SDSGE_RESTRICT tmp,
                    f64 *SDSGE_RESTRICT prod) {
  for (i64 r = 0; r < rows; ++r) {
    f64 *Yr = Y + r * n1 * n2;
    sdsge_matmul_abt(X + r * p * q, B, tmp, p, q, n2);
    if (mode == SO_WRITE) {
      sdsge_matmul(A, tmp, Yr, n1, p, n2);
      continue;
    }
    sdsge_matmul(A, tmp, prod, n1, p, n2);
    for (i64 b = 0; b < n1; ++b) {
      for (i64 c = 0; c < n2; ++c) {
        Yr[b * n2 + c] += (mode == SO_ADD)
                              ? prod[b * n2 + c]
                              : prod[b * n2 + c] + prod[c * n2 + b];
      }
    }
  }
}

/* out (r, s) += alpha X Y^T over a shared inner length k; E is r * s. */
static void so_add_abt(const f64 *SDSGE_RESTRICT X, const f64 *SDSGE_RESTRICT Y,
                       const i64 r, const i64 k, const i64 s, const f64 alpha,
                       f64 *SDSGE_RESTRICT out, f64 *SDSGE_RESTRICT E) {
  sdsge_matmul_abt(X, Y, E, r, k, s);
  for (i64 e = 0; e < r * s; ++e) {
    out[e] += alpha * E[e];
  }
}

/* The state block every second-order kernel but the mean shares, laid out at
 * the head of the arena in this order. */
static i64 so_block_size(const i64 ns, const i64 ne) {
  return 5 * ns * ns + ns * ne + 2 * ns * ns * ns + ns * ns * ne + ns * ne * ne;
}

static arena_size so_sx_arena_size(const i64 ns) {
  return add_arena(make_sizer(ns * ns, 0),
                   sdsge_max_arena(sdsge_lyapunov_schur_arena_size(ns),
                                   sdsge_lyapunov_solve_arena_size(ns)));
}

/* Schur factors (t, u) of hx, Pu = hu Q, and Sx = Var(xf). */
static i64 so_sx(sdsge_dgees_fn dgees, const sdsge_moments_so_spec *spec,
                 f64 *SDSGE_RESTRICT t, f64 *SDSGE_RESTRICT u,
                 f64 *SDSGE_RESTRICT Pu, f64 *SDSGE_RESTRICT Sx,
                 f64 *SDSGE_RESTRICT arena, i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  f64 *W = arena;
  f64 *scratch = W + ns * ns;
  i64 n_unit = 0;
  const i64 status =
      sdsge_lyapunov_schur(dgees, spec->hx, ns, t, u, &n_unit, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }
  if (n_unit > 0) {
    return SDSGE_LYAPUNOV_UNIT_ROOT;
  }
  sdsge_matmul(spec->hu, spec->Q, Pu, ns, ne, ne);
  sdsge_matmul_abt(Pu, spec->hu, W, ns, ne, ns);
  sdsge_sym_inplace(W, ns);
  return sdsge_lyapunov_solve(t, u, ns, 0, W, Sx, scratch);
}

static arena_size so_state_arena_size(const i64 ns, const i64 ne) {
  const i64 mx = max_i64(ns, ne);
  const arena_size stage =
      add_arena(make_sizer(3 * ns * ns + 2 * mx * mx, 0),
                sdsge_max_arena(sdsge_lyapunov_solve_arena_size(ns),
                                sdsge_lyapunov3_solve_arena_size(ns)));
  return sdsge_max_arena(so_sx_arena_size(ns), stage);
}

/* The state block: t, u, Sx, P = hx Sx, V11 = Var(xs), Pu, V12 =
 * Cov(xs, xf (x) xf) (n_s, n_s, n_s), and the contractions the outputs reuse,
 * D = hxx x2 Sx x3 Sx, Dx = hxu x2 Sx x3 Q, Du = huu x2 Q x3 Q. D holds V12's
 * right-hand side until the solve consumes it. */
static i64 so_state(sdsge_dgees_fn dgees, const sdsge_moments_so_spec *spec,
                    f64 *SDSGE_RESTRICT block, f64 *SDSGE_RESTRICT arena,
                    i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 n2 = ns * ns;
  const i64 mx = max_i64(ns, ne);
  f64 *t = block;
  f64 *u = t + n2;
  f64 *Sx = u + n2;
  f64 *P = Sx + n2;
  f64 *V11 = P + n2;
  f64 *Pu = V11 + n2;
  f64 *V12 = Pu + ns * ne;
  f64 *D = V12 + n2 * ns;
  f64 *Dx = D + n2 * ns;
  f64 *Du = Dx + n2 * ne;

  i64 status = so_sx(dgees, spec, t, u, Pu, Sx, arena, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }

  f64 *W = arena;
  f64 *E = W + n2;
  f64 *N = E + n2;
  f64 *tmp = N + n2;
  f64 *prod = tmp + mx * mx;
  f64 *scratch = prod + mx * mx;
  sdsge_matmul(spec->hx, Sx, P, ns, ns, ns);

  so_pair(spec->hxx, ns, ns, ns, P, ns, P, ns, SO_WRITE, D, tmp, prod);
  so_pair(spec->huu, ns, ne, ne, Pu, ns, Pu, ns, SO_ADD, D, tmp, prod);
  so_pair(spec->hxu, ns, ns, ne, P, ns, Pu, ns, SO_ADD_SYM, D, tmp, prod);
  status = sdsge_lyapunov3_solve(t, u, ns, D, V12, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }

  so_pair(spec->hxx, ns, ns, ns, Sx, ns, Sx, ns, SO_WRITE, D, tmp, prod);
  so_pair(spec->hxu, ns, ns, ne, Sx, ns, spec->Q, ne, SO_WRITE, Dx, tmp, prod);
  so_pair(spec->huu, ns, ne, ne, spec->Q, ne, spec->Q, ne, SO_WRITE, Du, tmp,
          prod);

  /* Var(xs) = hx Var(xs) hx^T + 1/2 (hx V12 hxx^T + its transpose)
   *           + 1/2 D hxx^T + Dx hxu^T + 1/2 Du huu^T */
  sdsge_matmul_abt(V12, spec->hxx, E, ns, n2, ns);
  sdsge_matmul(spec->hx, E, N, ns, ns, ns);
  for (i64 i = 0; i < ns; ++i) {
    for (i64 j = 0; j < ns; ++j) {
      W[i * ns + j] = 0.5 * (N[i * ns + j] + N[j * ns + i]);
    }
  }
  so_add_abt(D, spec->hxx, ns, n2, ns, 0.5, W, E);
  so_add_abt(Dx, spec->hxu, ns, ns * ne, ns, 1.0, W, E);
  so_add_abt(Du, spec->huu, ns, ne * ne, ns, 0.5, W, E);
  sdsge_sym_inplace(W, ns);
  return sdsge_lyapunov_solve(t, u, ns, 0, W, V11, scratch);
}

/* Var(y) without noise into out (n_o, n_o), leaving GV = G V12
 * (n_o, n_s * n_s) for the lag seed. F is n_o * max(n_s, n_e)^2, E n_o * n_o.
 */
static void so_var_y(const sdsge_moments_so_spec *spec,
                     const f64 *SDSGE_RESTRICT block, f64 *SDSGE_RESTRICT out,
                     f64 *SDSGE_RESTRICT GV, f64 *SDSGE_RESTRICT S,
                     f64 *SDSGE_RESTRICT GS, f64 *SDSGE_RESTRICT F,
                     f64 *SDSGE_RESTRICT E, f64 *SDSGE_RESTRICT tmp,
                     f64 *SDSGE_RESTRICT prod) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 n2 = ns * ns;
  const f64 *Sx = block + 2 * n2;
  const f64 *V11 = block + 4 * n2;
  const f64 *V12 = block + 5 * n2 + ns * ne;

  for (i64 e = 0; e < n2; ++e) {
    S[e] = Sx[e] + V11[e];
  }
  sdsge_matmul(spec->G, S, GS, no, ns, ns);
  sdsge_matmul_abt(GS, spec->G, out, no, ns, no);

  sdsge_matmul(spec->G, V12, GV, no, ns, n2);
  sdsge_matmul_abt(GV, spec->Gxx, E, no, n2, no);
  for (i64 i = 0; i < no; ++i) {
    for (i64 j = 0; j < no; ++j) {
      out[i * no + j] += 0.5 * (E[i * no + j] + E[j * no + i]);
    }
  }

  so_pair(spec->Gxx, no, ns, ns, Sx, ns, Sx, ns, SO_WRITE, F, tmp, prod);
  so_add_abt(F, spec->Gxx, no, n2, no, 0.5, out, E);
  so_pair(spec->Gxu, no, ns, ne, Sx, ns, spec->Q, ne, SO_WRITE, F, tmp, prod);
  so_add_abt(F, spec->Gxu, no, ns * ne, no, 1.0, out, E);
  so_pair(spec->Guu, no, ne, ne, spec->Q, ne, spec->Q, ne, SO_WRITE, F, tmp,
          prod);
  so_add_abt(F, spec->Guu, no, ne * ne, no, 0.5, out, E);
  sdsge_matmul(spec->Gu, spec->Q, F, no, ne, ne);
  so_add_abt(F, spec->Gu, no, ne, no, 1.0, out, E);
  sdsge_sym_inplace(out, no);
}

/* The lag-1 seed: m1 (n_s, n_o) = Cov(xf_t + xs_t, y_t) and mv (n_o, n_s, n_s),
 * mv[o] = Cov(xf_t (x) xf_t, y_{o,t}). Gamma(1) = G m1 + 1/2 Gxx . mv, and
 * so_advance moves both one lag. HV is n_s * n_s, T1 n_s * n_o, E
 * n_s * n_o. */
static void so_seed(const sdsge_moments_so_spec *spec,
                    const f64 *SDSGE_RESTRICT block,
                    const f64 *SDSGE_RESTRICT GV, f64 *SDSGE_RESTRICT m1,
                    f64 *SDSGE_RESTRICT mv, f64 *SDSGE_RESTRICT HV,
                    f64 *SDSGE_RESTRICT T1, f64 *SDSGE_RESTRICT E,
                    f64 *SDSGE_RESTRICT tmp, f64 *SDSGE_RESTRICT prod) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 n2 = ns * ns;
  const f64 *P = block + 3 * n2;
  const f64 *V11 = block + 4 * n2;
  const f64 *Pu = block + 5 * n2;
  const f64 *V12 = Pu + ns * ne;
  const f64 *D = V12 + n2 * ns;
  const f64 *Dx = D + n2 * ns;
  const f64 *Du = Dx + n2 * ne;

  sdsge_matmul_abt(P, spec->G, m1, ns, ns, no);
  so_add_abt(Pu, spec->Gu, ns, ne, no, 1.0, m1, E);
  sdsge_matmul(spec->hx, V11, HV, ns, ns, ns);
  so_add_abt(HV, spec->G, ns, ns, no, 1.0, m1, E);
  sdsge_matmul_abt(V12, spec->Gxx, T1, ns, n2, no);
  sdsge_matmul(spec->hx, T1, E, ns, ns, no);
  for (i64 e = 0; e < ns * no; ++e) {
    m1[e] += 0.5 * E[e];
  }
  so_add_abt(spec->hxx, GV, ns, n2, no, 0.5, m1, E);
  so_add_abt(D, spec->Gxx, ns, n2, no, 0.5, m1, E);
  so_add_abt(Dx, spec->Gxu, ns, ns * ne, no, 1.0, m1, E);
  so_add_abt(Du, spec->Guu, ns, ne * ne, no, 0.5, m1, E);

  so_pair(GV, no, ns, ns, spec->hx, ns, spec->hx, ns, SO_WRITE, mv, tmp, prod);
  so_pair(spec->Gxx, no, ns, ns, P, ns, P, ns, SO_ADD, mv, tmp, prod);
  so_pair(spec->Guu, no, ne, ne, Pu, ns, Pu, ns, SO_ADD, mv, tmp, prod);
  so_pair(spec->Gxu, no, ns, ne, P, ns, Pu, ns, SO_ADD_SYM, mv, tmp, prod);
}

/* One lag: m1 <- hx m1 + 1/2 hxx . mv and mv[o] <- hx mv[o] hx^T. */
static void so_advance(const sdsge_moments_so_spec *spec,
                       const f64 *SDSGE_RESTRICT m1,
                       const f64 *SDSGE_RESTRICT mv, f64 *SDSGE_RESTRICT m1n,
                       f64 *SDSGE_RESTRICT mvn, f64 *SDSGE_RESTRICT E,
                       f64 *SDSGE_RESTRICT tmp, f64 *SDSGE_RESTRICT prod) {
  const i64 ns = spec->n_s;
  const i64 no = spec->n_o;
  sdsge_matmul(spec->hx, m1, m1n, ns, ns, no);
  so_add_abt(spec->hxx, mv, ns, ns * ns, no, 0.5, m1n, E);
  so_pair(mv, no, ns, ns, spec->hx, ns, spec->hx, ns, SO_WRITE, mvn, tmp, prod);
}

arena_size sdsge_moments_so_mean_arena_size(const i64 n_s, const i64 n_e) {
  return add_arena(make_sizer(4 * n_s * n_s + n_s * n_e + 2 * n_s, 0),
                   sdsge_max_arena(so_sx_arena_size(n_s), make_sizer(0, n_s)));
}

i64 sdsge_moments_so_mean(sdsge_dgees_fn dgees,
                          const sdsge_moments_so_spec *spec,
                          f64 *SDSGE_RESTRICT out, f64 *SDSGE_RESTRICT arena,
                          i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 n2 = ns * ns;
  f64 *t = arena;
  f64 *u = t + n2;
  f64 *Sx = u + n2;
  f64 *LU = Sx + n2;
  f64 *Pu = LU + n2;
  f64 *b = Pu + ns * ne;
  f64 *x = b + ns;
  f64 *scratch = x + ns;
  i64 *piv = iarena;

  i64 status = so_sx(dgees, spec, t, u, Pu, Sx, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }

  /* E[xs] = (I - hx)^-1 (1/2 hxx vec Sx + 1/2 huu vec Q + 1/2 hss) */
  for (i64 a = 0; a < ns; ++a) {
    f64 s = spec->hss[a] + sdsge_dot(spec->hxx + a * n2, Sx, n2) +
            sdsge_dot(spec->huu + a * ne * ne, spec->Q, ne * ne);
    b[a] = 0.5 * s;
    for (i64 j = 0; j < ns; ++j) {
      LU[a * ns + j] = (a == j ? 1.0 : 0.0) - spec->hx[a * ns + j];
    }
  }
  if (sdsge_lu_factor_inplace(LU, piv, ns) != SDSGE_LU_SUCCESS) {
    return SDSGE_LYAPUNOV_SINGULAR;
  }
  sdsge_lu_solve(LU, piv, b, x, ns, 1);

  for (i64 o = 0; o < no; ++o) {
    out[o] = sdsge_dot(spec->G + o * ns, x, ns) +
             0.5 * (spec->Gss[o] + sdsge_dot(spec->Gxx + o * n2, Sx, n2) +
                    sdsge_dot(spec->Guu + o * ne * ne, spec->Q, ne * ne));
  }
  return SDSGE_OK;
}

/* so_var_y's buffers: GV, S, GS, F, E, tmp, prod. */
static i64 so_var_y_size(const i64 ns, const i64 ne, const i64 no) {
  const i64 mx = max_i64(ns, ne);
  return no * ns * ns + ns * ns + no * ns + no * mx * mx + no * no +
         2 * mx * mx;
}

arena_size sdsge_moments_so_cov_arena_size(const i64 n_s, const i64 n_e,
                                           const i64 n_o) {
  return add_arena(
      make_sizer(so_block_size(n_s, n_e) + so_var_y_size(n_s, n_e, n_o) + n_o,
                 0),
      so_state_arena_size(n_s, n_e));
}

i64 sdsge_moments_so_cov(sdsge_dgees_fn dgees,
                         const sdsge_moments_so_spec *spec, const int normalize,
                         f64 *SDSGE_RESTRICT out, f64 *SDSGE_RESTRICT arena,
                         i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 mx = max_i64(ns, ne);
  f64 *block = arena;
  f64 *GV = block + so_block_size(ns, ne);
  f64 *S = GV + no * ns * ns;
  f64 *GS = S + ns * ns;
  f64 *F = GS + no * ns;
  f64 *E = F + no * mx * mx;
  f64 *tmp = E + no * no;
  f64 *prod = tmp + mx * mx;
  f64 *sd = prod + mx * mx;
  f64 *scratch = sd + no;

  const i64 status = so_state(dgees, spec, block, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }
  so_var_y(spec, block, out, GV, S, GS, F, E, tmp, prod);

  const i64 r0 = no - spec->n_r;
  for (i64 i = 0; i < no; ++i) {
    for (i64 j = 0; j < no; ++j) {
      if (spec->R != NULL && i >= r0 && j >= r0) {
        out[i * no + j] += spec->R[(i - r0) * spec->n_r + (j - r0)];
      }
      if (i == j && out[i * no + i] < 0.0) {
        out[i * no + i] = 0.0;
      }
    }
  }
  if (normalize) {
    for (i64 o = 0; o < no; ++o) {
      sd[o] = sqrt(out[o * no + o]);
    }
    for (i64 i = 0; i < no; ++i) {
      for (i64 j = 0; j < no; ++j) {
        const f64 s = sd[i] * sd[j];
        out[i * no + j] = (s != 0.0) ? out[i * no + j] / s : NAN;
      }
    }
  }
  return SDSGE_OK;
}

/* The lag recursion's buffers: GV, m1 x 2, mv x 2, HV, T1, E, tmp, prod. */
static i64 so_lags_size(const i64 ns, const i64 ne, const i64 no) {
  const i64 mx = max_i64(ns, ne);
  return no * ns * ns + 2 * ns * no + 2 * no * ns * ns + ns * ns + ns * no +
         no * max_i64(ns, no) + 2 * mx * mx;
}

arena_size sdsge_moments_so_autocov_arena_size(const i64 n_s, const i64 n_e,
                                               const i64 n_o) {
  return add_arena(
      make_sizer(so_block_size(n_s, n_e) + so_lags_size(n_s, n_e, n_o), 0),
      so_state_arena_size(n_s, n_e));
}

i64 sdsge_moments_so_autocov(sdsge_dgees_fn dgees,
                             const sdsge_moments_so_spec *spec,
                             const i64 n_lags, f64 *SDSGE_RESTRICT out,
                             f64 *SDSGE_RESTRICT arena,
                             i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 n2 = ns * ns;
  const i64 mx = max_i64(ns, ne);
  f64 *block = arena;
  f64 *GV = block + so_block_size(ns, ne);
  f64 *m1 = GV + no * n2;
  f64 *m1n = m1 + ns * no;
  f64 *mv = m1n + ns * no;
  f64 *mvn = mv + no * n2;
  f64 *HV = mvn + no * n2;
  f64 *T1 = HV + n2;
  f64 *E = T1 + ns * no;
  f64 *tmp = E + no * max_i64(ns, no);
  f64 *prod = tmp + mx * mx;
  f64 *scratch = prod + mx * mx;

  const i64 status = so_state(dgees, spec, block, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }
  sdsge_matmul(spec->G, block + 5 * n2 + ns * ne, GV, no, ns, n2);
  so_seed(spec, block, GV, m1, mv, HV, T1, E, tmp, prod);

  for (i64 k = 0; k < n_lags; ++k) {
    if (k > 0) {
      so_advance(spec, m1, mv, m1n, mvn, E, tmp, prod);
      f64 *swap = m1;
      m1 = m1n;
      m1n = swap;
      swap = mv;
      mv = mvn;
      mvn = swap;
    }
    f64 *slice = out + k * no * no;
    sdsge_matmul(spec->G, m1, slice, no, ns, no);
    so_add_abt(spec->Gxx, mv, no, n2, no, 0.5, slice, E);
  }
  return SDSGE_OK;
}

arena_size sdsge_moments_so_autocorr_arena_size(const i64 n_s, const i64 n_e,
                                                const i64 n_o) {
  const i64 mx = max_i64(n_s, n_e);
  return add_arena(make_sizer(so_block_size(n_s, n_e) +
                                  so_lags_size(n_s, n_e, n_o) + n_o * n_o +
                                  n_s * n_s + n_o * n_s + n_o * mx * mx,
                              0),
                   so_state_arena_size(n_s, n_e));
}

i64 sdsge_moments_so_autocorr(sdsge_dgees_fn dgees,
                              const sdsge_moments_so_spec *spec,
                              const i64 n_lags, f64 *SDSGE_RESTRICT out,
                              f64 *SDSGE_RESTRICT arena,
                              i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  const i64 no = spec->n_o;
  const i64 n2 = ns * ns;
  const i64 mx = max_i64(ns, ne);
  f64 *block = arena;
  f64 *GV = block + so_block_size(ns, ne);
  f64 *m1 = GV + no * n2;
  f64 *m1n = m1 + ns * no;
  f64 *mv = m1n + ns * no;
  f64 *mvn = mv + no * n2;
  f64 *HV = mvn + no * n2;
  f64 *T1 = HV + n2;
  f64 *E = T1 + ns * no;
  f64 *tmp = E + no * max_i64(ns, no);
  f64 *prod = tmp + mx * mx;
  f64 *vy = prod + mx * mx;
  f64 *S = vy + no * no;
  f64 *GS = S + n2;
  f64 *F = GS + no * ns;
  f64 *scratch = F + no * mx * mx;

  const i64 status = so_state(dgees, spec, block, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }
  so_var_y(spec, block, vy, GV, S, GS, F, E, tmp, prod);
  so_seed(spec, block, GV, m1, mv, HV, T1, E, tmp, prod);

  for (i64 k = 0; k < n_lags; ++k) {
    if (k > 0) {
      so_advance(spec, m1, mv, m1n, mvn, E, tmp, prod);
      f64 *swap = m1;
      m1 = m1n;
      m1n = swap;
      swap = mv;
      mv = mvn;
      mvn = swap;
    }
    for (i64 o = 0; o < no; ++o) {
      f64 v = 0.5 * sdsge_dot(spec->Gxx + o * n2, mv + o * n2, n2);
      for (i64 a = 0; a < ns; ++a) {
        v += spec->G[o * ns + a] * m1[a * no + o];
      }
      const f64 s =
          vy[o * no + o] + moments_noise_var(spec->R, spec->n_r, no, o);
      out[o * n_lags + k] = (s > 0.0) ? v / s : NAN;
    }
  }
  return SDSGE_OK;
}
