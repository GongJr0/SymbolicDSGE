#include "steady_state.h"
#include "../_common/sdsge_complex.h" /* c128_from_real, c128_real */
#include "../_common/sdsge_linalg.h"
#include "klein_preproc.h"
#include <float.h> /* DBL_EPSILON */
#include <math.h>
#include <string.h> /* memcpy */

arena_size sdsge_steady_state_solve_arena_size(const i64 n_var, const i64 n_par,
                                               const i64 n_exog) {
  const i64 own =
      2 * (2 * n_var + n_par + n_exog) /* x_c, par_c, out_c, eps_c */
      + 6 * n_var                      /* r, r1, xx, dx, dk, cn */
      + 3 * n_var * n_var              /* a, b, c */
      + n_var * n_exog;                /* d */
  const arena_size pre = klein_preproc_arena_size(n_var, n_par, n_exog, n_var);
  return make_sizer(own + pre.n_float, n_var /* LU pivot */);
}

/* Dogleg step p for the radius delta, scaled by dk. j is J and lu, piv its
 * factorization, fnorm = ||r||; s and w are scratch. */
static void ss_dogleg(const f64 *SDSGE_RESTRICT j, const f64 *SDSGE_RESTRICT lu,
                      const i64 *SDSGE_RESTRICT piv,
                      const f64 *SDSGE_RESTRICT r, const f64 *SDSGE_RESTRICT dk,
                      const i64 n, const f64 fnorm, const f64 delta,
                      f64 *SDSGE_RESTRICT p, f64 *SDSGE_RESTRICT s,
                      f64 *SDSGE_RESTRICT w) {
  sdsge_lu_solve(lu, piv, r, p, n, 1);
  f64 qnorm = 0.0;
  for (i64 k = 0; k < n; ++k) {
    qnorm += (dk[k] * p[k]) * (dk[k] * p[k]);
  }
  qnorm = sqrt(qnorm);
  if (qnorm <= delta) {
    return;
  }

  sdsge_matvec_atb(j, r, s, n, n);
  f64 gnorm = 0.0;
  for (i64 k = 0; k < n; ++k) {
    s[k] /= dk[k];
    gnorm += s[k] * s[k];
  }
  gnorm = sqrt(gnorm);

  f64 alpha = 0.0;
  f64 sgnorm = 0.0;
  if (gnorm > 0.0) {
    const f64 ign = 1.0 / gnorm;
    for (i64 k = 0; k < n; ++k) {
      s[k] = s[k] / dk[k] * ign;
    }
    sdsge_matvec(j, s, w, n, n);
    f64 js_sq = 0.0;
    for (i64 k = 0; k < n; ++k) {
      js_sq += w[k] * w[k];
    }
    sgnorm = gnorm / js_sq;
    if (sgnorm < delta) {
      const f64 t1 = delta / qnorm;
      const f64 t2 = sgnorm / delta;
      f64 t0 = fnorm * fnorm * t2 / (gnorm * qnorm);
      t0 = t0 - t1 * t2 * t2 +
           sqrt((t0 - t1) * (t0 - t1) + (1.0 - t1 * t1) * (1.0 - t2 * t2));
      alpha = t1 * (1.0 - t2 * t2) / t0;
    }
  } else {
    alpha = delta / qnorm;
  }

  const f64 beta = fmin(sgnorm, delta);
  if (alpha > 0.0) {
    for (i64 k = 0; k < n; ++k) {
      p[k] = alpha * p[k] + (1.0 - alpha) * beta * s[k];
    }
  } else {
    for (i64 k = 0; k < n; ++k) {
      p[k] = beta * s[k];
    }
  }
}

/* r = Re F(x, x, x) and sumsq = ||r||^2. Returns max |r|, NaN if any r is
 * non-finite. */
static f64 ss_residual(sdsge_residual_fn residual, const f64 *SDSGE_RESTRICT x,
                       c128 *SDSGE_RESTRICT x_c,
                       const c128 *SDSGE_RESTRICT par_c,
                       const c128 *SDSGE_RESTRICT eps_c,
                       c128 *SDSGE_RESTRICT out_c, const i64 n,
                       f64 *SDSGE_RESTRICT r, f64 *SDSGE_RESTRICT sumsq) {
  for (i64 i = 0; i < n; ++i) {
    x_c[i] = c128_from_real(x[i]);
  }
  residual(x_c, x_c, x_c, eps_c, par_c, out_c);

  f64 nrm = 0.0;
  f64 sq = 0.0;
  f64 poison = 0.0;
  for (i64 k = 0; k < n; ++k) {
    r[k] = c128_real(out_c[k]);
    nrm = fmax(nrm, fabs(r[k]));
    sq += r[k] * r[k];
    poison += r[k] * 0.0;
  }
  *sumsq = sq;
  return nrm + poison;
}

/* Factored J(x) = a - b - c in b: dF/dfwd + dF/dcur + dF/dprev. With cn, a
 * keeps J unfactored and cn gets its column norms. c is free until the next
 * call. */
static i64 ss_jacobian(sdsge_residual_fn residual, const f64 *SDSGE_RESTRICT x,
                       const f64 *SDSGE_RESTRICT par, const i64 n,
                       const i64 n_par, const i64 n_exog, f64 *SDSGE_RESTRICT a,
                       f64 *SDSGE_RESTRICT b, f64 *SDSGE_RESTRICT c,
                       f64 *SDSGE_RESTRICT d, f64 *SDSGE_RESTRICT cn,
                       i64 *SDSGE_RESTRICT piv, f64 *SDSGE_RESTRICT sweep) {
  const i64 nn = n * n;
  klein_preproc(residual, x, par, n, n_par, n_exog, n, a, b, c, d, sweep);

  if (cn) {
    for (i64 j = 0; j < n; ++j) {
      cn[j] = 0.0;
    }
    for (i64 i = 0; i < n; ++i) {
      for (i64 j = 0; j < n; ++j) {
        const i64 ij = i * n + j;
        const f64 v = a[ij] - b[ij] - c[ij];
        a[ij] = v;
        b[ij] = v;
        cn[j] += v * v;
      }
    }
    for (i64 j = 0; j < n; ++j) {
      cn[j] = sqrt(cn[j]);
    }
  } else {
    sdsge_vsub(a, b, b, nn);
    sdsge_vsub(b, c, b, nn);
  }
  return sdsge_lu_factor_inplace(b, piv, n);
}

/* Trust region from x (trust_region.m): dogleg steps in a radius scaled by
 * J's column norms. On entry r = F(x) and fnorm = ||r||. Returns OK when x
 * converged, SINGULAR when J is singular at x, else NO_CONVERGE with r and the
 * factored J in b valid at x. *moved is set once x accepts a step. */
static i64 ss_trust_region(
    sdsge_residual_fn residual, const f64 *SDSGE_RESTRICT par, const i64 n,
    const i64 n_par, const i64 n_exog, c128 *SDSGE_RESTRICT x_c,
    const c128 *SDSGE_RESTRICT par_c, const c128 *SDSGE_RESTRICT eps_c,
    c128 *SDSGE_RESTRICT out_c, const f64 tol, f64 fnorm, f64 *SDSGE_RESTRICT x,
    f64 *SDSGE_RESTRICT r, f64 *SDSGE_RESTRICT xx, f64 *SDSGE_RESTRICT r1,
    f64 *SDSGE_RESTRICT p, f64 *SDSGE_RESTRICT dk, f64 *SDSGE_RESTRICT cn,
    f64 *SDSGE_RESTRICT a, f64 *SDSGE_RESTRICT b, f64 *SDSGE_RESTRICT c,
    f64 *SDSGE_RESTRICT d, i64 *SDSGE_RESTRICT piv, f64 *SDSGE_RESTRICT sweep,
    i64 *SDSGE_RESTRICT moved) {
  const f64 tolx = 3.6668528625010356e-11; /* eps^(2/3) */

  *moved = 0;
  if (ss_jacobian(residual, x, par, n, n_par, n_exog, a, b, c, d, cn, piv,
                  sweep) != SDSGE_LU_SUCCESS) {
    return SDSGE_SS_SINGULAR;
  }

  /* Current point xk, rk and trial point xt, rt; an accepted step swaps them.
   */
  f64 *xk = x;
  f64 *rk = r;
  f64 *xt = xx;
  f64 *rt = r1;
  f64 *tmp;

  f64 xnorm = 0.0;
  for (i64 k = 0; k < n; ++k) {
    dk[k] = cn[k] < DBL_EPSILON ? 1.0 : cn[k];
    xnorm += (dk[k] * xk[k]) * (dk[k] * xk[k]);
  }
  xnorm = sqrt(xnorm);
  f64 delta = xnorm > 0.0 ? xnorm : 1.0;

  i64 status = SDSGE_SS_NO_CONVERGE;
  i64 ncsucc = 0;
  for (i64 it = 0; it < SDSGE_TR_MAX_ITER; ++it) {
    if (it > 0) {
      xnorm = 0.0;
      for (i64 k = 0; k < n; ++k) {
        dk[k] = fmax(0.1 * dk[k], cn[k]);
        xnorm += (dk[k] * xk[k]) * (dk[k] * xk[k]);
      }
      xnorm = sqrt(xnorm);
    }

    /* xt is dead until the step lands in it, c until the next Jacobian. */
    ss_dogleg(a, b, piv, rk, dk, n, fnorm, delta, p, xt, c);
    f64 pnorm = 0.0;
    for (i64 k = 0; k < n; ++k) {
      xt[k] = xk[k] - p[k];
      pnorm += (dk[k] * p[k]) * (dk[k] * p[k]);
    }
    pnorm = sqrt(pnorm);

    f64 sq1;
    const f64 v1 =
        ss_residual(residual, xt, x_c, par_c, eps_c, out_c, n, rt, &sq1);
    if (!isfinite(v1)) {
      delta *= 0.5;
      continue;
    }
    if (v1 < SDSGE_TR_CONVERGENCE) {
      tmp = xk, xk = xt, xt = tmp;
      tmp = rk, rk = rt, rt = tmp;
      *moved = 1;
      if (v1 < tol) {
        status = SDSGE_SS_OK;
      } else if (ss_jacobian(residual, xk, par, n, n_par, n_exog, a, b, c, d,
                             NULL, piv, sweep) != SDSGE_LU_SUCCESS) {
        status = SDSGE_SS_SINGULAR;
      }
      break;
    }

    /* Actual over predicted reduction of ||F||^2; the prediction is linear. */
    const f64 fn1 = sqrt(sq1);
    const f64 actual = fn1 < fnorm ? 1.0 - (fn1 / fnorm) * (fn1 / fnorm) : -1.0;
    sdsge_matvec(a, p, c, n, n);
    f64 tt = 0.0;
    for (i64 k = 0; k < n; ++k) {
      tt += (rk[k] - c[k]) * (rk[k] - c[k]);
    }
    tt = sqrt(tt);
    const f64 predicted = tt < fnorm ? 1.0 - (tt / fnorm) * (tt / fnorm) : 0.0;
    const f64 ratio = predicted > 0.0 ? actual / predicted : 0.0;

    if (it == 0) {
      delta = fmin(delta, pnorm);
    }
    if (ratio < 0.1) {
      ncsucc = 0;
      delta *= 0.5;
    } else {
      ++ncsucc;
      if (fabs(ratio - 1.0) < 0.1) {
        delta = 2.0 * pnorm;
      } else if (ratio >= 0.5 || ncsucc > 1) {
        delta = fmax(delta, 2.0 * pnorm);
      }
    }

    if (ratio > 1e-4) {
      tmp = xk, xk = xt, xt = tmp;
      tmp = rk, rk = rt, rt = tmp;
      fnorm = fn1;
      *moved = 1;
      xnorm = 0.0;
      for (i64 k = 0; k < n; ++k) {
        xnorm += (dk[k] * xk[k]) * (dk[k] * xk[k]);
      }
      xnorm = sqrt(xnorm);
      if (ss_jacobian(residual, xk, par, n, n_par, n_exog, a, b, c, d, cn, piv,
                      sweep) != SDSGE_LU_SUCCESS) {
        status = SDSGE_SS_SINGULAR;
        break;
      }
    }
    if (delta < tolx * xnorm) {
      break;
    }
  }

  if (xk != x) {
    memcpy(x, xk, (size_t)n * sizeof(f64));
    memcpy(r, rk, (size_t)n * sizeof(f64));
  }
  return status;
}

/* Newton from x, at most max_iter steps. With handover, r and the factored J
 * in b are already valid at x and the first step uses them. */
static i64 ss_newton(sdsge_residual_fn residual, const f64 *SDSGE_RESTRICT par,
                     const i64 n, const i64 n_par, const i64 n_exog,
                     c128 *SDSGE_RESTRICT x_c, const c128 *SDSGE_RESTRICT par_c,
                     const c128 *SDSGE_RESTRICT eps_c,
                     c128 *SDSGE_RESTRICT out_c, const i64 max_iter,
                     const f64 tol, i64 handover, f64 *SDSGE_RESTRICT x,
                     f64 *SDSGE_RESTRICT r, f64 *SDSGE_RESTRICT dx,
                     f64 *SDSGE_RESTRICT a, f64 *SDSGE_RESTRICT b,
                     f64 *SDSGE_RESTRICT c, f64 *SDSGE_RESTRICT d,
                     i64 *SDSGE_RESTRICT piv, f64 *SDSGE_RESTRICT sweep) {
  for (i64 it = 0; it < max_iter; ++it, handover = 0) {
    if (!handover) {
      f64 sq;
      const f64 nrm =
          ss_residual(residual, x, x_c, par_c, eps_c, out_c, n, r, &sq);
      if (!isfinite(nrm)) {
        return SDSGE_SS_NO_CONVERGE;
      }
      if (nrm < tol) {
        return SDSGE_SS_OK;
      }
      if (ss_jacobian(residual, x, par, n, n_par, n_exog, a, b, c, d, NULL, piv,
                      sweep) != SDSGE_LU_SUCCESS) {
        return SDSGE_SS_SINGULAR;
      }
    }
    sdsge_lu_solve(b, piv, r, dx, n, 1);
    sdsge_vsub(x, dx, x, n);
  }
  return SDSGE_SS_NO_CONVERGE;
}

i64 sdsge_steady_state_solve(sdsge_residual_fn residual,
                             const f64 *SDSGE_RESTRICT seed,
                             const f64 *SDSGE_RESTRICT par, const i64 n_var,
                             const i64 n_par, const i64 n_exog,
                             const i64 max_iter, const f64 tol,
                             f64 *SDSGE_RESTRICT ss, f64 *SDSGE_RESTRICT arena,
                             i64 *SDSGE_RESTRICT iarena) {
  const i64 n = n_var;
  const i64 nn = n * n;

  /* n_eq == n_var: the steady-state system is square. */
  c128 *cp = (c128 *)arena;
  c128 *x_c = cp;
  cp += n;
  c128 *par_c = cp;
  cp += n_par;
  c128 *out_c = cp;
  cp += n;
  c128 *eps_c = cp;
  cp += n_exog;

  f64 *p = (f64 *)cp;
  f64 *r = p;
  p += n;
  f64 *r1 = p;
  p += n;
  f64 *xx = p;
  p += n;
  f64 *dx = p;
  p += n;
  f64 *dk = p;
  p += n;
  f64 *cn = p;
  p += n;
  f64 *a = p;
  p += nn;
  f64 *b = p;
  p += nn;
  f64 *c = p;
  p += nn;
  f64 *d = p;
  p += n * n_exog;
  f64 *sweep = p;

  memcpy(ss, seed, (size_t)n * sizeof(f64));
  for (i64 j = 0; j < n_par; ++j) {
    par_c[j] = c128_from_real(par[j]);
  }
  /* The deterministic steady state holds at a zero innovation. */
  for (i64 j = 0; j < n_exog; ++j) {
    eps_c[j] = c128_from_real(0.0);
  }

  f64 sq;
  const f64 nrm =
      ss_residual(residual, ss, x_c, par_c, eps_c, out_c, n, r, &sq);
  if (!isfinite(nrm)) {
    return SDSGE_SS_INFEASIBLE_SEED;
  }
  if (nrm < tol) {
    return SDSGE_SS_OK;
  }

  i64 moved;
  const i64 status = ss_trust_region(
      residual, par, n, n_par, n_exog, x_c, par_c, eps_c, out_c, tol, sqrt(sq),
      ss, r, xx, r1, dx, dk, cn, a, b, c, d, iarena, sweep, &moved);
  if (status == SDSGE_SS_OK) {
    return SDSGE_SS_OK;
  }
  /* Unmoved, ss is still the seed: one Newton from it is the fresh run. */
  if (!moved) {
    return status == SDSGE_SS_SINGULAR
               ? SDSGE_SS_SINGULAR
               : ss_newton(residual, par, n, n_par, n_exog, x_c, par_c, eps_c,
                           out_c, max_iter, tol, 1, ss, r, dx, a, b, c, d,
                           iarena, sweep);
  }
  if (status == SDSGE_SS_NO_CONVERGE &&
      ss_newton(residual, par, n, n_par, n_exog, x_c, par_c, eps_c, out_c,
                max_iter, tol, 1, ss, r, dx, a, b, c, d, iarena,
                sweep) == SDSGE_SS_OK) {
    return SDSGE_SS_OK;
  }
  memcpy(ss, seed, (size_t)n * sizeof(f64));
  return ss_newton(residual, par, n, n_par, n_exog, x_c, par_c, eps_c, out_c,
                   max_iter, tol, 0, ss, r, dx, a, b, c, d, iarena, sweep);
}
