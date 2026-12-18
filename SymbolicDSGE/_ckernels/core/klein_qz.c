/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "klein_qz.h"
#include "../_common/sdsge_blas.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_complex.h"

/* Klein 'ouc' selection: selects the stable roots, |beta/alpha| < 1 + tol, as
 * the leading block; sdim counts them. Division-safe squared compare
 * (c^2 |alpha|^2 > |beta|^2, c = 1 + tol); beta == 0 (a zero root) selects
 * true, alpha == 0 (an infinite root) false. Fortran LOGICAL return. */
static int klein_ouc(const c128 *alpha, const c128 *beta) {
  const f64 aa = c128_abs2(*alpha);
  const f64 bb = c128_abs2(*beta);
  const f64 c = 1 + SDSGE_CLASSIFICATION_TOL;
  return c * c * aa > bb; // tolerance mapped to squared magnitude.
}

arena_size klein_qz_arena_size(const i64 n) {
  return make_sizer(2 * n + 2 * n                       /* alpha, beta */
                        + 8 * n                         /* rwork */
                        + 2 * KLEIN_QZ_LWORK_PER_N * n, /* work */
                    (n + 1) / 2 /* bwork, n Fortran LOGICALs */);
}

i64 klein_qz(i64 n, c128 *SDSGE_RESTRICT s, c128 *SDSGE_RESTRICT t,
             c128 *SDSGE_RESTRICT z, i64 *SDSGE_RESTRICT sdim,
             f64 *SDSGE_RESTRICT arena, i64 *SDSGE_RESTRICT iarena) {
  if (n == 0) {
    *sdim = 0;
    return KLEIN_QZ_OK;
  }

  const int n32 = (int)n;

  /* jobvsl = "N": VSL (left Schur vectors) is not needed downstream; skipping
   * it leaves S/T/Z identical to the jobvsl="V" path. jobvsr = "V" computes Z;
   * sort = "S" applies the ouc ordering via the selctg callback. */
  const char jobvsl = 'N';
  const char jobvsr = 'V';
  const char sort = 'S';
  int info = 0;
  int ldvsl = 1;
  c128 vsl_dummy = c128_make(0.0, 0.0); /* not referenced when jobvsl = 'N' */

  c128 *cp = (c128 *)arena;
  c128 *alpha = cp;
  cp += n;
  c128 *beta = cp;
  cp += n;
  f64 *rwork = (f64 *)cp;
  c128 *work = (c128 *)(rwork + 8 * n);
  int *bwork = (int *)iarena;
  int sdim32 = 0;
  const int lwork = (int)(KLEIN_QZ_LWORK_PER_N * n);

  sdsgeob_LAPACK_zgges(&jobvsl, &jobvsr, &sort, &klein_ouc, &n32, s, &n32, t,
                       &n32, &sdim32, alpha, beta, &vsl_dummy, &ldvsl, z, &n32,
                       work, &lwork, rwork, bwork, &info);
  *sdim = (i64)sdim32;
  return (info != 0) ? KLEIN_QZ_LAPACK_FAIL : KLEIN_QZ_OK;
}
