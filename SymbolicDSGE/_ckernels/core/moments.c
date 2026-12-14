#include "moments.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_linalg.h"
#include "lyapunov.h"
#include <math.h>

static f64 moments_quad(const f64 *SDSGE_RESTRICT g, const f64 *SDSGE_RESTRICT S,
                        const i64 n) {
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
static f64 moments_noise_var(const sdsge_moments_fo_spec *spec, const i64 o) {
  const i64 r = o - (spec->n_o - spec->n_r);
  return (spec->R != NULL && r >= 0) ? spec->R[r * spec->n_r + r] : 0.0;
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
static void moments_shock_column(const sdsge_moments_fo_spec *spec,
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
static void moments_shares(const sdsge_moments_fo_spec *spec, const i64 o,
                           f64 *SDSGE_RESTRICT row) {
  const i64 ne = spec->n_e;
  const f64 noise = moments_noise_var(spec, o);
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
                             const sdsge_moments_fo_spec *spec,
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
static void moments_lag0(const sdsge_moments_fo_spec *spec,
                         const f64 *SDSGE_RESTRICT gamma,
                         f64 *SDSGE_RESTRICT HS, f64 *SDSGE_RESTRICT JQ,
                         f64 *SDSGE_RESTRICT sd) {
  const i64 ns = spec->n_s;
  const i64 ne = spec->n_e;
  sdsge_matmul(spec->H, gamma, HS, spec->n_o, ns, ns);
  sdsge_matmul(spec->J, spec->Q, JQ, spec->n_o, ne, ne);
  for (i64 o = 0; o < spec->n_o; ++o) {
    f64 v = moments_noise_var(spec, o);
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
static void moments_lag1_seed(const sdsge_moments_fo_spec *spec,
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

arena_size sdsge_moments_fo_nonstationary_arena_size(const i64 n_s) {
  return add_arena(make_sizer(2 * n_s * n_s, 0),
                   sdsge_lyapunov_schur_arena_size(n_s));
}

i64 sdsge_moments_fo_nonstationary(sdsge_dgees_fn dgees,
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

arena_size sdsge_moments_fo_cov_arena_size(const i64 n_s, const i64 n_e,
                                           const i64 n_o) {
  return add_arena(make_sizer(2 * n_s * n_s + n_o * n_s + n_o * n_e + n_o, n_o),
                   moments_state_cov_arena_size(n_s, n_e));
}

i64 sdsge_moments_fo_cov(sdsge_dgees_fn dgees,
                         const sdsge_moments_fo_spec *spec, const int normalize,
                         f64 *SDSGE_RESTRICT out, f64 *SDSGE_RESTRICT arena,
                         i64 *SDSGE_RESTRICT iarena) {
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
      if (normalize) {
        const f64 s = sd[i] * sd[j];
        v = (s != 0.0) ? v / s : NAN;
      }
      out[i * no + j] = (nonstat[i] || nonstat[j]) ? NAN : v;
    }
  }
  return SDSGE_OK;
}

arena_size sdsge_moments_fo_autocov_arena_size(const i64 n_s, const i64 n_e,
                                               const i64 n_o) {
  return add_arena(make_sizer(3 * n_s * n_s + n_s * n_e + 2 * n_s * n_o, n_o),
                   moments_state_cov_arena_size(n_s, n_e));
}

i64 sdsge_moments_fo_autocov(sdsge_dgees_fn dgees,
                             const sdsge_moments_fo_spec *spec,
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

arena_size sdsge_moments_fo_autocorr_arena_size(const i64 n_s, const i64 n_e,
                                                const i64 n_o) {
  return add_arena(make_sizer(3 * n_s * n_s + n_s * n_e + 2 * n_s * n_o +
                                  n_o * n_s + n_o * n_e + n_o,
                              n_o),
                   moments_state_cov_arena_size(n_s, n_e));
}

i64 sdsge_moments_fo_autocorr(sdsge_dgees_fn dgees,
                              const sdsge_moments_fo_spec *spec,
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

arena_size sdsge_moments_fo_vardec_arena_size(const i64 n_s, const i64 n_e,
                                              const i64 n_o) {
  const arena_size stages =
      sdsge_max_arena(sdsge_lyapunov_schur_arena_size(n_s),
                      sdsge_lyapunov_solve_arena_size(n_s));
  return add_arena(
      make_sizer(4 * n_s * n_s + n_s + n_o + 3 * n_e * n_e, n_o + n_e),
      stages);
}

i64 sdsge_moments_fo_vardec(sdsge_dgees_fn dgees,
                            const sdsge_moments_fo_spec *spec,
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
      out[o * nc + i] = moments_quad(spec->H + o * ns, gamma, ns) + j[o] * j[o];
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

arena_size sdsge_moments_fo_cond_vardec_arena_size(const i64 n_s,
                                                   const i64 n_e,
                                                   const i64 n_o) {
  return make_sizer(2 * n_s * n_s + n_s + n_o + 3 * n_e * n_e, n_e);
}

i64 sdsge_moments_fo_cond_vardec(const sdsge_moments_fo_spec *spec,
                                 const i64 *SDSGE_RESTRICT horizons,
                                 const i64 n_h, f64 *SDSGE_RESTRICT out,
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
          out[(o * n_h + m) * nc + i] = 0.0;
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
          out[(o * n_h + m) * nc + i] =
              moments_quad(spec->H + o * ns, W, ns) + j[o] * j[o];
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
      moments_shares(spec, o, out + (o * n_h + m) * nc);
    }
  }
  return SDSGE_OK;
}
