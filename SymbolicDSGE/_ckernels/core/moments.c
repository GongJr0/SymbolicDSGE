#include "moments.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_linalg.h"
#include "lyapunov.h"
#include <math.h>
#include <string.h>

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
static f64 moments_noise_var(const sdsge_moments_spec *spec, const i64 o) {
  const i64 r = o - (spec->n_o - spec->n_r);
  return (spec->R != NULL && r >= 0) ? spec->R[r * spec->n_r + r] : 0.0;
}

static void moments_mask(const sdsge_moments_spec *spec,
                         const f64 *SDSGE_RESTRICT u, const i64 n_unit,
                         i64 *SDSGE_RESTRICT nonstat) {
  const i64 ns = spec->n_s;
  for (i64 o = 0; o < spec->n_o; ++o) {
    const f64 *g = spec->G + o * ns;
    nonstat[o] = 0;
    for (i64 j = 0; j < n_unit && !nonstat[o]; ++j) {
      f64 s = 0.0;
      for (i64 l = 0; l < ns; ++l) {
        s += g[l] * u[l * ns + j];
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

/* Shares in place over rows of width nc: the shock columns, then the noise
 * column when spec->R is set. */
static void moments_shares(const sdsge_moments_spec *spec, const i64 o,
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

/* gamma = stationary covariance of s_t, u and n_unit as from the Schur. */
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

/* Lag-0 standard deviations of every output, noise included. GS is (n_o, n_s)
 * scratch. */
static void moments_sd(const sdsge_moments_spec *spec,
                       const f64 *SDSGE_RESTRICT gamma, f64 *SDSGE_RESTRICT GS,
                       f64 *SDSGE_RESTRICT sd) {
  const i64 ns = spec->n_s;
  sdsge_matmul(spec->G, gamma, GS, spec->n_o, ns, ns);
  for (i64 o = 0; o < spec->n_o; ++o) {
    f64 v = moments_noise_var(spec, o);
    for (i64 l = 0; l < ns; ++l) {
      v += GS[o * ns + l] * spec->G[o * ns + l];
    }
    sd[o] = sqrt(fmax(v, 0.0));
  }
}

arena_size sdsge_moments_autocov_arena_size(const i64 n_s, const i64 n_e,
                                            const i64 n_o) {
  return add_arena(make_sizer(4 * n_s * n_s + n_o * n_s + n_o, n_o),
                   moments_state_cov_arena_size(n_s, n_e));
}

i64 sdsge_moments_autocov(sdsge_dgees_fn dgees, const sdsge_moments_spec *spec,
                          const i64 lag, const int normalize,
                          f64 *SDSGE_RESTRICT out, f64 *SDSGE_RESTRICT arena,
                          i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 no = spec->n_o;
  f64 *gamma = arena;
  f64 *u = gamma + ns * ns;
  f64 *M = u + ns * ns;
  f64 *tmp = M + ns * ns;
  f64 *GM = tmp + ns * ns;
  f64 *sd = GM + no * ns;
  f64 *scratch = sd + no;
  i64 *nonstat = iarena;
  i64 *iscratch = iarena + no;

  i64 n_unit = 0;
  const i64 status =
      moments_state_cov(dgees, spec, gamma, u, &n_unit, scratch, iscratch);
  if (status != SDSGE_OK) {
    return status;
  }
  moments_mask(spec, u, n_unit, nonstat);
  if (normalize) {
    moments_sd(spec, gamma, GM, sd);
  }

  memcpy(M, gamma, (size_t)(ns * ns) * sizeof(f64));
  for (i64 k = 0; k < lag; ++k) {
    sdsge_matmul(spec->p, M, tmp, ns, ns, ns);
    memcpy(M, tmp, (size_t)(ns * ns) * sizeof(f64));
  }
  sdsge_matmul(spec->G, M, GM, no, ns, ns);
  sdsge_matmul_abt(GM, spec->G, out, no, ns, no);

  const i64 r0 = no - spec->n_r;
  const int add_noise = lag == 0 && spec->R != NULL;
  for (i64 i = 0; i < no; ++i) {
    for (i64 j = 0; j < no; ++j) {
      f64 v = out[i * no + j];
      if (add_noise && i >= r0 && j >= r0) {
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

arena_size sdsge_moments_autocorr_arena_size(const i64 n_s, const i64 n_e,
                                             const i64 n_o) {
  return sdsge_moments_autocov_arena_size(n_s, n_e, n_o);
}

i64 sdsge_moments_autocorr(sdsge_dgees_fn dgees,
                           const sdsge_moments_spec *spec, const i64 n_lags,
                           f64 *SDSGE_RESTRICT out, f64 *SDSGE_RESTRICT arena,
                           i64 *SDSGE_RESTRICT iarena) {
  const i64 ns = spec->n_s;
  const i64 no = spec->n_o;
  f64 *gamma = arena;
  f64 *u = gamma + ns * ns;
  f64 *M = u + ns * ns;
  f64 *tmp = M + ns * ns;
  f64 *GM = tmp + ns * ns;
  f64 *sd = GM + no * ns;
  f64 *scratch = sd + no;
  i64 *nonstat = iarena;
  i64 *iscratch = iarena + no;

  i64 n_unit = 0;
  const i64 status =
      moments_state_cov(dgees, spec, gamma, u, &n_unit, scratch, iscratch);
  if (status != SDSGE_OK) {
    return status;
  }
  moments_mask(spec, u, n_unit, nonstat);
  moments_sd(spec, gamma, GM, sd);

  memcpy(M, gamma, (size_t)(ns * ns) * sizeof(f64));
  for (i64 k = 0; k < n_lags; ++k) {
    sdsge_matmul(spec->p, M, tmp, ns, ns, ns);
    memcpy(M, tmp, (size_t)(ns * ns) * sizeof(f64));
    sdsge_matmul(spec->G, M, GM, no, ns, ns);
    for (i64 o = 0; o < no; ++o) {
      f64 v = 0.0;
      for (i64 l = 0; l < ns; ++l) {
        v += GM[o * ns + l] * spec->G[o * ns + l];
      }
      const f64 s = sd[o] * sd[o];
      out[o * n_lags + k] = (nonstat[o] || s == 0.0) ? NAN : v / s;
    }
  }
  return SDSGE_OK;
}

arena_size sdsge_moments_vardec_arena_size(const i64 n_s, const i64 n_e,
                                           const i64 n_o) {
  const arena_size stages = sdsge_max_arena(
      sdsge_lyapunov_schur_arena_size(n_s), sdsge_lyapunov_solve_arena_size(n_s));
  return add_arena(make_sizer(4 * n_s * n_s + n_s + 3 * n_e * n_e, n_o + n_e),
                   stages);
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
  f64 *b = gamma + ns * ns;
  f64 *L = b + ns;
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
  moments_mask(spec, u, n_unit, nonstat);

  for (i64 i = 0; i < ne; ++i) {
    if (spec->Q[i * ne + i] == 0.0) {
      for (i64 o = 0; o < no; ++o) {
        out[o * nc + i] = 0.0;
      }
      continue;
    }
    for (i64 l = 0; l < ns; ++l) {
      f64 s = 0.0;
      for (i64 j = 0; j < ne; ++j) {
        s += spec->Bs[l * ne + j] * L[j * ne + i];
      }
      b[l] = s;
    }
    for (i64 l = 0; l < ns; ++l) {
      for (i64 m = 0; m < ns; ++m) {
        W[l * ns + m] = b[l] * b[m];
      }
    }
    status = sdsge_lyapunov_solve(t, u, ns, n_unit, W, gamma, scratch);
    if (status != SDSGE_LYAPUNOV_OK) {
      return status;
    }
    for (i64 o = 0; o < no; ++o) {
      out[o * nc + i] = moments_quad(spec->G + o * ns, gamma, ns);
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

arena_size sdsge_moments_cond_vardec_arena_size(const i64 n_s, const i64 n_e) {
  return make_sizer(2 * n_s * n_s + n_s + 3 * n_e * n_e, n_e);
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
  f64 *V = arena;
  f64 *tmp = V + ns * ns;
  f64 *b = tmp + ns * ns;
  f64 *L = b + ns;
  f64 *Qsub = L + ne * ne;
  f64 *Lsub = Qsub + ne * ne;
  i64 *idx = iarena;

  const i64 status = moments_shock_factor(spec->Q, ne, L, Qsub, Lsub, idx);
  if (status != SDSGE_OK) {
    return status;
  }

  for (i64 i = 0; i < ne; ++i) {
    if (spec->Q[i * ne + i] == 0.0) {
      for (i64 o = 0; o < no; ++o) {
        for (i64 m = 0; m < n_h; ++m) {
          out[(o * n_h + m) * nc + i] = 0.0;
        }
      }
      continue;
    }
    for (i64 l = 0; l < ns; ++l) {
      f64 s = 0.0;
      for (i64 j = 0; j < ne; ++j) {
        s += spec->Bs[l * ne + j] * L[j * ne + i];
      }
      b[l] = s;
    }
    sdsge_zero_mat(V, ns, ns);
    i64 m = 0;
    for (i64 h = 1; m < n_h; ++h) {
      sdsge_matmul(spec->p, V, tmp, ns, ns, ns);
      sdsge_matmul_abt(tmp, spec->p, V, ns, ns, ns);
      for (i64 l = 0; l < ns; ++l) {
        for (i64 r = 0; r < ns; ++r) {
          V[l * ns + r] += b[l] * b[r];
        }
      }
      if (h == horizons[m]) {
        for (i64 o = 0; o < no; ++o) {
          out[(o * n_h + m) * nc + i] = moments_quad(spec->G + o * ns, V, ns);
        }
        ++m;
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
