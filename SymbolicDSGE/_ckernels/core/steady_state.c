/* The trust region (ss_dogleg, ss_trust_region) is derived from MINPACK's
 * dogleg and hybrj, Copyright (1999) University of Chicago, Operator of Argonne
 * National Laboratory, under the MINPACK license. Within those two functions,
 * unmarked code follows MINPACK; departures are marked "Octave contribution"
 * (ideas from GNU Octave's fsolve.m, which Dynare's trust_region.m carries),
 * "Dynare contribution" (ideas from Dynare's trust_region.m), or "SymbolicDSGE
 * contribution" (deviations from or additions to MINPACK's source introduced by
 * SymbolicDSGE). */

#include "steady_state.h"
#include "../_common/sdsge_complex.h" /* c128_from_real, c128_real */
#include "../_common/sdsge_linalg.h"
#include "klein_preproc.h"
#include <math.h>
#include <string.h> /* memcpy */

arena_size sdsge_steady_state_solve_arena_size(const i64 n_var, const i64 n_par,
                                               const i64 n_exog) {
  const i64 own =
      2 * (2 * n_var + n_par + n_exog) /* x_c, par_c, out_c, eps_c */
      + 6 * n_var                      /* r, r1, xx, dx, diag, cn */
      + 3 * n_var * n_var              /* a, b, c */
      + n_var * n_exog;                /* d */
  const arena_size pre = klein_preproc_arena_size(n_var, n_par, n_exog, n_var);
  return make_sizer(own + pre.n_float, n_var /* LU pivot */);
}

/* MINPACK dogleg: the step x within the radius delta, scaled by diag. j is J
 * and lu, piv its LU factors; bnorm = ||r||; wa1 and wa2 are scratch. */
static void ss_dogleg(const f64 *SDSGE_RESTRICT j, const f64 *SDSGE_RESTRICT lu,
                      const i64 *SDSGE_RESTRICT piv,
                      const f64 *SDSGE_RESTRICT r,
                      const f64 *SDSGE_RESTRICT diag, const i64 n,
                      const f64 bnorm, const f64 delta, f64 *SDSGE_RESTRICT x,
                      f64 *SDSGE_RESTRICT wa1, f64 *SDSGE_RESTRICT wa2) {
  /* Octave contribution: J stands in for MINPACK's QR factors, which give the
   * same products; here through its LU factors. */

  /* Gauss-Newton direction, accepted when it fits the radius. */
  sdsge_lu_solve(lu, piv, r, x, n, 1);
  f64 qnorm = 0.0;
  for (i64 k = 0; k < n; ++k) {
    qnorm += (diag[k] * x[k]) * (diag[k] * x[k]);
  }
  qnorm = sqrt(qnorm);
  if (qnorm <= delta) {
    return;
  }

  /* Scaled gradient direction. */
  sdsge_matvec_atb(j, r, wa1, n, n);
  f64 gnorm = 0.0;
  for (i64 k = 0; k < n; ++k) {
    wa1[k] = wa1[k] / diag[k];
    gnorm += wa1[k] * wa1[k];
  }
  gnorm = sqrt(gnorm);

  /* Point along the gradient direction that minimizes the linear model. */
  f64 sgnorm = 0.0;
  f64 alpha = delta / qnorm;
  if (gnorm != 0.0) {
    for (i64 k = 0; k < n; ++k) {
      wa1[k] = (wa1[k] / gnorm) / diag[k];
    }
    sdsge_matvec(j, wa1, wa2, n, n);
    f64 temp = 0.0;
    for (i64 k = 0; k < n; ++k) {
      temp += wa2[k] * wa2[k];
    }
    temp = sqrt(temp);
    sgnorm = (gnorm / temp) / temp;

    /* Convex combination of both directions with scaled length delta. */
    alpha = 0.0;
    if (sgnorm < delta) {
      temp = (bnorm / gnorm) * (bnorm / qnorm) * (sgnorm / delta);
      temp = temp - (delta / qnorm) * (sgnorm / delta) * (sgnorm / delta) +
             sqrt((temp - delta / qnorm) * (temp - delta / qnorm) +
                  (1.0 - (delta / qnorm) * (delta / qnorm)) *
                      (1.0 - (sgnorm / delta) * (sgnorm / delta)));
      alpha = ((delta / qnorm) * (1.0 - (sgnorm / delta) * (sgnorm / delta))) /
              temp;
    }
  }

  /* Dynare contribution: at alpha == 0 the Gauss-Newton term is dropped instead
   * of scaled, as it may be infinite. */
  const f64 temp = (1.0 - alpha) * fmin(sgnorm, delta);
  if (alpha > 0.0) {
    for (i64 k = 0; k < n; ++k) {
      x[k] = temp * wa1[k] + alpha * x[k];
    }
  } else {
    for (i64 k = 0; k < n; ++k) {
      x[k] = temp * wa1[k];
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

/* MINPACK hybrj from x: dogleg steps within a radius scaled by J's column
 * norms. On entry r = F(x) and fnorm = ||r||. Returns OK when x converged,
 * SINGULAR when J is singular at x, else NO_CONVERGE with r and the factored J
 * in b valid at x. *moved is set once x takes a step. */
static i64 ss_trust_region(
    sdsge_residual_fn residual, const f64 *SDSGE_RESTRICT par, const i64 n,
    const i64 n_par, const i64 n_exog, c128 *SDSGE_RESTRICT x_c,
    const c128 *SDSGE_RESTRICT par_c, const c128 *SDSGE_RESTRICT eps_c,
    c128 *SDSGE_RESTRICT out_c, const f64 tol, f64 fnorm, f64 *SDSGE_RESTRICT x,
    f64 *SDSGE_RESTRICT r, f64 *SDSGE_RESTRICT xx, f64 *SDSGE_RESTRICT r1,
    f64 *SDSGE_RESTRICT p, f64 *SDSGE_RESTRICT diag, f64 *SDSGE_RESTRICT cn,
    f64 *SDSGE_RESTRICT a, f64 *SDSGE_RESTRICT b, f64 *SDSGE_RESTRICT c,
    f64 *SDSGE_RESTRICT d, i64 *SDSGE_RESTRICT piv, f64 *SDSGE_RESTRICT sweep,
    i64 *SDSGE_RESTRICT moved) {
  const f64 factor = 1.0;
  const f64 xtol = 3.6668528625010356e-11; /* eps^(2/3) */

  /* SymbolicDSGE contribution: a singular J ends the trust region, at x and
   * after every successful step. */
  *moved = 0;
  if (ss_jacobian(residual, x, par, n, n_par, n_exog, a, b, c, d, cn, piv,
                  sweep) != SDSGE_LU_SUCCESS) {
    return SDSGE_SS_SINGULAR;
  }

  /* Current point xk, rk and trial point xt, rt; a successful step swaps
   * them. */
  f64 *xk = x;
  f64 *rk = r;
  f64 *xt = xx;
  f64 *rt = r1;
  f64 *tmp;

  /* Scale by the column norms of J, a zero norm by 1. */
  f64 xnorm = 0.0;
  for (i64 k = 0; k < n; ++k) {
    diag[k] = cn[k] == 0.0 ? 1.0 : cn[k];
    xnorm += (diag[k] * xk[k]) * (diag[k] * xk[k]);
  }
  xnorm = sqrt(xnorm);
  f64 delta = factor * xnorm;
  if (delta == 0.0) {
    delta = factor;
  }

  i64 status = SDSGE_SS_NO_CONVERGE;
  i64 ncsuc = 0;
  for (i64 it = 0; it < SDSGE_TR_MAX_ITER; ++it) {
    /* Octave contribution: rescale every iteration and let a scale fall by up
     * to a factor of 10 toward the column norms; hybrj rescales on a new J and
     * only upward. */
    if (it > 0) {
      xnorm = 0.0;
      for (i64 k = 0; k < n; ++k) {
        diag[k] = fmax(0.1 * diag[k], cn[k]);
        xnorm += (diag[k] * xk[k]) * (diag[k] * xk[k]);
      }
      xnorm = sqrt(xnorm);
    }

    /* xt is dead until the step lands in it, c until the next Jacobian. */
    ss_dogleg(a, b, piv, rk, diag, n, fnorm, delta, p, xt, c);
    f64 pnorm = 0.0;
    for (i64 k = 0; k < n; ++k) {
      xt[k] = xk[k] - p[k];
      pnorm += (diag[k] * p[k]) * (diag[k] * p[k]);
    }
    pnorm = sqrt(pnorm);
    if (!*moved) {
      delta = fmin(delta, pnorm);
    }

    f64 sq1;
    const f64 v1 =
        ss_residual(residual, xt, x_c, par_c, eps_c, out_c, n, rt, &sq1);
    /* Dynare contribution: a non-finite trial halves the radius and retries. */
    if (!isfinite(v1)) {
      delta = 0.5 * delta;
      continue;
    }
    /* SymbolicDSGE contribution: below SDSGE_TR_CONVERGENCE the point goes to
     * the Newton polish, with J factored there for its first step. */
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

    /* Ratio of the actual to the predicted reduction of ||F||^2. */
    const f64 fnorm1 = sqrt(sq1);
    f64 actred = -1.0;
    if (fnorm1 < fnorm) {
      actred = 1.0 - (fnorm1 / fnorm) * (fnorm1 / fnorm);
    }
    sdsge_matvec(a, p, c, n, n);
    f64 temp = 0.0;
    for (i64 k = 0; k < n; ++k) {
      temp += (rk[k] - c[k]) * (rk[k] - c[k]);
    }
    temp = sqrt(temp);
    f64 prered = 0.0;
    if (temp < fnorm) {
      prered = 1.0 - (temp / fnorm) * (temp / fnorm);
    }
    f64 ratio = 0.0;
    if (prered > 0.0) {
      ratio = actred / prered;
    }

    /* Update the radius; ncsuc counts consecutive successes. */
    if (ratio < 0.1) {
      ncsuc = 0;
      delta = 0.5 * delta;
    } else {
      ++ncsuc;
      if (ratio >= 0.5 || ncsuc > 1) {
        delta = fmax(delta, pnorm / 0.5);
      }
      if (fabs(ratio - 1.0) <= 0.1) {
        delta = pnorm / 0.5;
      }
    }

    /* Successful iteration. */
    if (ratio >= 1e-4) {
      tmp = xk, xk = xt, xt = tmp;
      tmp = rk, rk = rt, rt = tmp;
      fnorm = fnorm1;
      *moved = 1;
      xnorm = 0.0;
      for (i64 k = 0; k < n; ++k) {
        xnorm += (diag[k] * xk[k]) * (diag[k] * xk[k]);
      }
      xnorm = sqrt(xnorm);
      /* SymbolicDSGE contribution: J is evaluated exactly after each successful
       * step and kept after a failed one. hybrj updates it by Broyden's rank
       * one formula; Dynare re-evaluates it every iteration. */
      if (ss_jacobian(residual, xk, par, n, n_par, n_exog, a, b, c, d, cn, piv,
                      sweep) != SDSGE_LU_SUCCESS) {
        status = SDSGE_SS_SINGULAR;
        break;
      }
    }
    if (delta <= xtol * xnorm) {
      break;
    }
  }

  if (xk != x) {
    memcpy(x, xk, (size_t)n * sizeof(f64));
    memcpy(r, rk, (size_t)n * sizeof(f64));
  }
  return status;
}

/* Newton from x, at most max_iter steps. On entry r and the factored J in b
 * are valid at x, and the first step uses them. */
static i64 ss_newton(sdsge_residual_fn residual, const f64 *SDSGE_RESTRICT par,
                     const i64 n, const i64 n_par, const i64 n_exog,
                     c128 *SDSGE_RESTRICT x_c, const c128 *SDSGE_RESTRICT par_c,
                     const c128 *SDSGE_RESTRICT eps_c,
                     c128 *SDSGE_RESTRICT out_c, const i64 max_iter,
                     const f64 tol, f64 *SDSGE_RESTRICT x,
                     f64 *SDSGE_RESTRICT r, f64 *SDSGE_RESTRICT dx,
                     f64 *SDSGE_RESTRICT a, f64 *SDSGE_RESTRICT b,
                     f64 *SDSGE_RESTRICT c, f64 *SDSGE_RESTRICT d,
                     i64 *SDSGE_RESTRICT piv, f64 *SDSGE_RESTRICT sweep) {
  for (i64 it = 0; it < max_iter; ++it) {
    if (it > 0) {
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
  f64 *diag = p;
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
      ss, r, xx, r1, dx, diag, cn, a, b, c, d, iarena, sweep, &moved);
  if (status == SDSGE_SS_OK || status == SDSGE_SS_SINGULAR) {
    return status;
  }
  /* Moved: a capped polish from the trust region's point. Unmoved: ss is still
   * the seed and this is a plain Newton from it. */
  return ss_newton(residual, par, n, n_par, n_exog, x_c, par_c, eps_c, out_c,
                   moved ? SDSGE_SS_POLISH_ITER : max_iter, tol, ss, r, dx, a,
                   b, c, d, iarena, sweep);
}
