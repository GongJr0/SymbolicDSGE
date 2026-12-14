#include "lyapunov.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_linalg.h"

/* dgees leading-block selection: the unit roots, |lambda| >= 1 - tol, which is
 * exactly what sdsge_states_stationary rejects. Fortran LOGICAL return. */
static int lyap_unit_root(const f64 *wr, const f64 *wi) {
  const f64 r = 1.0 - SDSGE_CLASSIFICATION_TOL;
  return (*wr) * (*wr) + (*wi) * (*wi) >= r * r;
}

arena_size sdsge_lyapunov_schur_arena_size(const i64 n) {
  return make_sizer(2 * n * n + 2 * n + SDSGE_LYAPUNOV_LWORK_PER_N * n,
                    (n + 1) / 2 /* bwork, n Fortran LOGICALs */);
}

i64 sdsge_lyapunov_schur(sdsge_dgees_fn dgees, const f64 *SDSGE_RESTRICT A,
                         const i64 n, f64 *SDSGE_RESTRICT t,
                         f64 *SDSGE_RESTRICT u, i64 *SDSGE_RESTRICT n_unit,
                         f64 *SDSGE_RESTRICT arena,
                         i64 *SDSGE_RESTRICT iarena) {
  *n_unit = 0;
  if (n == 0) {
    return SDSGE_LYAPUNOV_OK;
  }

  f64 *a = arena;
  f64 *vs = a + n * n;
  f64 *wr = vs + n * n;
  f64 *wi = wr + n;
  f64 *work = wi + n;
  int *bwork = (int *)iarena;

  /* Transposed copy: dgees reads column-major, and the mask needs the right
   * Schur vectors of A, not of A^T. */
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < n; ++j) {
      a[i + j * n] = A[i * n + j];
    }
  }

  const char jobvs = 'V';
  const char sort = 'S';
  const int n32 = (int)n;
  const int lwork = (int)(SDSGE_LYAPUNOV_LWORK_PER_N * n);
  int sdim = 0;
  int info = 0;
  dgees(&jobvs, &sort, &lyap_unit_root, &n32, a, &n32, &sdim, wr, wi, vs, &n32,
        work, &lwork, bwork, &info);
  if (info != 0) {
    return SDSGE_LYAPUNOV_SCHUR_FAIL;
  }

  const i64 k = (i64)sdim;
  const i64 m = n - k;
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < n; ++j) {
      u[i * n + j] = vs[i + j * n];
      if (i >= k && j >= k) {
        t[(i - k) * m + (j - k)] = a[i + j * n];
      }
    }
  }
  *n_unit = k;
  return SDSGE_LYAPUNOV_OK;
}

/* Z - T Z S^T = R for one block pair. T (rb, rb) and S (cb, cb) are 1x1 or
 * 2x2; Z and R are (rb, cb); all four have row stride 2. For cb == 2,
 * Cayley-Hamilton on K = S^T (K^2 = tau K - delta I) reduces the 4x4 Kronecker
 * system to
 *   (I - tau T + delta T^2) Z = R - T R adj(K),
 * so every system left is a scalar or 2x2, solved by adjugate. */
static i64 lyap_block(const f64 *SDSGE_RESTRICT T, const f64 *SDSGE_RESTRICT S,
                      const i64 rb, const i64 cb, const f64 *SDSGE_RESTRICT R,
                      f64 *SDSGE_RESTRICT Z) {
  f64 P[4];
  f64 B[4];
  if (cb == 1) {
    for (i64 r = 0; r < rb; ++r) {
      for (i64 q = 0; q < rb; ++q) {
        P[r * 2 + q] = (r == q ? 1.0 : 0.0) - S[0] * T[r * 2 + q];
      }
      B[r * 2] = R[r * 2];
    }
  } else {
    const f64 tau = S[0] + S[3];
    const f64 delta = S[0] * S[3] - S[1] * S[2];
    const f64 adj_k[4] = {S[3], -S[2], -S[1], S[0]};
    f64 RG[4];
    for (i64 r = 0; r < rb; ++r) {
      for (i64 c = 0; c < 2; ++c) {
        RG[r * 2 + c] = R[r * 2] * adj_k[c] + R[r * 2 + 1] * adj_k[2 + c];
      }
    }
    for (i64 r = 0; r < rb; ++r) {
      for (i64 q = 0; q < rb; ++q) {
        f64 t2 = 0.0;
        for (i64 p = 0; p < rb; ++p) {
          t2 += T[r * 2 + p] * T[p * 2 + q];
        }
        P[r * 2 + q] = (r == q ? 1.0 : 0.0) - tau * T[r * 2 + q] + delta * t2;
      }
      for (i64 c = 0; c < 2; ++c) {
        f64 s = R[r * 2 + c];
        for (i64 q = 0; q < rb; ++q) {
          s -= T[r * 2 + q] * RG[q * 2 + c];
        }
        B[r * 2 + c] = s;
      }
    }
  }

  if (rb == 1) {
    if (P[0] == 0.0) {
      return SDSGE_LYAPUNOV_SINGULAR;
    }
    for (i64 c = 0; c < cb; ++c) {
      Z[c] = B[c] / P[0];
    }
    return SDSGE_LYAPUNOV_OK;
  }
  const f64 det = P[0] * P[3] - P[1] * P[2];
  if (det == 0.0) {
    return SDSGE_LYAPUNOV_SINGULAR;
  }
  for (i64 c = 0; c < cb; ++c) {
    Z[c] = (P[3] * B[c] - P[1] * B[2 + c]) / det;
    Z[2 + c] = (P[0] * B[2 + c] - P[2] * B[c]) / det;
  }
  return SDSGE_LYAPUNOV_OK;
}

/* Y = T Y T^T + C for quasi upper triangular T (m, m), by Bartels-Stewart.
 * Column blocks J run right to left, row blocks I bottom to top within rows
 * 0..max(J); every block is 1x1 or the 2x2 of a complex pair. Each step solves
 *   Y_IJ - T_II Y_IJ S^T = C_IJ + sum_P T_IP v_PJ + sum_{P>I} T_IP Y_PJ S^T
 * with S = T_JJ and v = sum_{L>J} Y_:L T_JL^T. Rows below J are known through
 * the symmetric mirror written after each column block. */
static i64 lyap_quasi_triangular(const f64 *SDSGE_RESTRICT T,
                                 const f64 *SDSGE_RESTRICT C,
                                 f64 *SDSGE_RESTRICT Y, f64 *SDSGE_RESTRICT v,
                                 f64 *SDSGE_RESTRICT rhs,
                                 f64 *SDSGE_RESTRICT ws, const i64 m) {
  for (i64 j1 = m - 1; j1 >= 0;) {
    const i64 cb = (j1 > 0 && T[j1 * m + j1 - 1] != 0.0) ? 2 : 1;
    const i64 j0 = j1 - cb + 1;
    f64 S[4] = {0.0, 0.0, 0.0, 0.0};
    for (i64 c = 0; c < cb; ++c) {
      for (i64 d = 0; d < cb; ++d) {
        S[c * 2 + d] = T[(j0 + c) * m + j0 + d];
      }
    }

    /* v(p, c) over every row; ws(p, c) = Y_pJ S^T for the known rows p > j1. */
    for (i64 p = 0; p < m; ++p) {
      for (i64 c = 0; c < cb; ++c) {
        f64 s = 0.0;
        for (i64 l = j1 + 1; l < m; ++l) {
          s += Y[p * m + l] * T[(j0 + c) * m + l];
        }
        v[p * 2 + c] = s;
        if (p > j1) {
          f64 w = 0.0;
          for (i64 d = 0; d < cb; ++d) {
            w += Y[p * m + j0 + d] * S[c * 2 + d];
          }
          ws[p * 2 + c] = w;
        }
      }
    }

    /* T is zero below its subdiagonal, so row r of T v starts at p = r - 1. */
    for (i64 r = 0; r <= j1; ++r) {
      for (i64 c = 0; c < cb; ++c) {
        f64 s = C[r * m + j0 + c];
        for (i64 p = (r > 0 ? r - 1 : 0); p < m; ++p) {
          s += T[r * m + p] * v[p * 2 + c];
        }
        rhs[r * 2 + c] = s;
      }
    }

    for (i64 i1 = j1; i1 >= 0;) {
      const i64 rb = (i1 > 0 && T[i1 * m + i1 - 1] != 0.0) ? 2 : 1;
      const i64 i0 = i1 - rb + 1;
      f64 Tb[4] = {0.0, 0.0, 0.0, 0.0};
      f64 R[4] = {0.0, 0.0, 0.0, 0.0};
      f64 Z[4];
      for (i64 r = 0; r < rb; ++r) {
        for (i64 q = 0; q < rb; ++q) {
          Tb[r * 2 + q] = T[(i0 + r) * m + i0 + q];
        }
        for (i64 c = 0; c < cb; ++c) {
          f64 s = rhs[(i0 + r) * 2 + c];
          for (i64 p = i1 + 1; p < m; ++p) {
            s += T[(i0 + r) * m + p] * ws[p * 2 + c];
          }
          R[r * 2 + c] = s;
        }
      }
      if (lyap_block(Tb, S, rb, cb, R, Z) != SDSGE_LYAPUNOV_OK) {
        return SDSGE_LYAPUNOV_SINGULAR;
      }

      for (i64 r = 0; r < rb; ++r) {
        for (i64 c = 0; c < cb; ++c) {
          Y[(i0 + r) * m + j0 + c] = Z[r * 2 + c];
          f64 w = 0.0;
          for (i64 d = 0; d < cb; ++d) {
            w += Z[r * 2 + d] * S[c * 2 + d];
          }
          ws[(i0 + r) * 2 + c] = w;
        }
      }
      i1 = i0 - 1;
    }

    for (i64 r = 0; r < j0; ++r) {
      for (i64 c = 0; c < cb; ++c) {
        Y[(j0 + c) * m + r] = Y[r * m + j0 + c];
      }
    }
    j1 = j0 - 1;
  }
  return SDSGE_LYAPUNOV_OK;
}

arena_size sdsge_lyapunov_solve_arena_size(const i64 n) {
  return make_sizer(4 * n * n + 6 * n, 0);
}

i64 sdsge_lyapunov_solve(const f64 *SDSGE_RESTRICT t,
                         const f64 *SDSGE_RESTRICT u, const i64 n,
                         const i64 n_unit, const f64 *SDSGE_RESTRICT W,
                         f64 *SDSGE_RESTRICT X, f64 *SDSGE_RESTRICT arena) {
  const i64 m = n - n_unit;
  if (m == 0) {
    sdsge_zero_mat(X, n, n);
    return SDSGE_LYAPUNOV_OK;
  }

  f64 *U2 = arena;
  f64 *tmp = U2 + n * m;
  f64 *C = tmp + n * m;
  f64 *Y = C + m * m;
  f64 *v = Y + m * m;
  f64 *rhs = v + 2 * m;
  f64 *ws = rhs + 2 * m;

  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < m; ++j) {
      U2[i * m + j] = u[i * n + n_unit + j];
    }
  }

  sdsge_matmul(W, U2, tmp, n, n, m);
  sdsge_matmul_atb(U2, tmp, C, n, m, m);

  const i64 status = lyap_quasi_triangular(t, C, Y, v, rhs, ws, m);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }

  sdsge_matmul(U2, Y, tmp, n, m, m);
  sdsge_matmul_abt(tmp, U2, X, n, m, n);
  sdsge_sym_inplace(X, n);
  return SDSGE_LYAPUNOV_OK;
}

arena_size sdsge_lyapunov_arena_size(const i64 n) {
  return add_arena(make_sizer(n * n, 0),
                   sdsge_max_arena(sdsge_lyapunov_schur_arena_size(n),
                                   sdsge_lyapunov_solve_arena_size(n)));
}

i64 sdsge_lyapunov(sdsge_dgees_fn dgees, const f64 *SDSGE_RESTRICT A,
                   const f64 *SDSGE_RESTRICT W, const i64 n,
                   f64 *SDSGE_RESTRICT X, f64 *SDSGE_RESTRICT u,
                   i64 *SDSGE_RESTRICT n_unit, f64 *SDSGE_RESTRICT arena,
                   i64 *SDSGE_RESTRICT iarena) {
  f64 *t = arena;
  f64 *scratch = t + n * n;
  const i64 status =
      sdsge_lyapunov_schur(dgees, A, n, t, u, n_unit, scratch, iarena);
  if (status != SDSGE_LYAPUNOV_OK) {
    return status;
  }
  return sdsge_lyapunov_solve(t, u, n, *n_unit, W, X, scratch);
}
