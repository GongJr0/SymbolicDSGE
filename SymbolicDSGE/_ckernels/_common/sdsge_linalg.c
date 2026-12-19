/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "sdsge_linalg.h"
#include "sdsge_blas.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Smallest problem handed to BLAS or LAPACK: the product of the operand
 * dimensions for matrix products and triangular solves, the order for
 * Cholesky. Values are measured on x86-64 and ARM64; off x86 the matvec loops
 * beat BLAS at every size measured. The left triangular solve keeps every
 * right-hand side in its inner loop, so it holds out longer than the right
 * forms, which solve one row at a time. benchmarks/linalg overrides each one
 * at compile time to time both paths. */
#ifndef SDSGE_BLAS_GEMM_NN_WORK
#define SDSGE_BLAS_GEMM_NN_WORK 216
#endif
#ifndef SDSGE_BLAS_GEMM_TRANS_WORK
#if defined(__x86_64__) || defined(_M_X64)
#define SDSGE_BLAS_GEMM_TRANS_WORK 512
#else
#define SDSGE_BLAS_GEMM_TRANS_WORK 216
#endif
#endif
#ifndef SDSGE_BLAS_GEMV_N_WORK
#if defined(__x86_64__) || defined(_M_X64)
#define SDSGE_BLAS_GEMV_N_WORK 576
#else
#define SDSGE_BLAS_GEMV_N_WORK INT64_MAX
#endif
#endif
#ifndef SDSGE_BLAS_GEMV_T_WORK
#if defined(__x86_64__) || defined(_M_X64)
#define SDSGE_BLAS_GEMV_T_WORK 256
#else
#define SDSGE_BLAS_GEMV_T_WORK INT64_MAX
#endif
#endif
#ifndef SDSGE_BLAS_TRSM_RIGHT_WORK
#define SDSGE_BLAS_TRSM_RIGHT_WORK 512
#endif
#ifndef SDSGE_BLAS_TRSM_LEFT_WORK
#if defined(__x86_64__) || defined(_M_X64)
#define SDSGE_BLAS_TRSM_LEFT_WORK 4096
#else
#define SDSGE_BLAS_TRSM_LEFT_WORK 32768
#endif
#endif
#ifndef SDSGE_BLAS_SYRK_WORK
#if defined(__x86_64__) || defined(_M_X64)
#define SDSGE_BLAS_SYRK_WORK 13824
#else
#define SDSGE_BLAS_SYRK_WORK 32768
#endif
#endif
#ifndef SDSGE_LAPACK_CHOL_ORDER
#if defined(__x86_64__) || defined(_M_X64)
#define SDSGE_LAPACK_CHOL_ORDER 25
#else
#define SDSGE_LAPACK_CHOL_ORDER 13
#endif
#endif

void sdsge_zero_mat(f64 *SDSGE_RESTRICT out, i64 r, i64 c) {
  const i64 total = r * c;
  for (i64 i = 0; i < total; ++i)
    out[i] = 0.0;
}

void sdsge_sym_inplace(f64 *SDSGE_RESTRICT P, i64 n) {
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = i + 1; j < n; ++j) {
      f64 avg = 0.5 * (P[i * n + j] + P[j * n + i]);
      P[i * n + j] = avg;
      P[j * n + i] = avg;
    }
  }
}

void sdsge_matmul(const f64 *SDSGE_RESTRICT A, const f64 *SDSGE_RESTRICT B,
                  f64 *SDSGE_RESTRICT out, i64 n, i64 p, i64 m) {
  if (n * p * m >= SDSGE_BLAS_GEMM_NN_WORK) {
    /* Zeroed out with beta = 1 rather than beta = 0: the same result, and
     * OpenBLAS's beta = 0 path measured up to 1.9x slower on ARM (neoversen1
     * kernels on Apple M2), with no difference on x86. Likewise below. */
    memset(out, 0, (size_t)(n * m) * sizeof(f64));
    sdsgeob_cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (blasint)n,
                        (blasint)m, (blasint)p, 1.0, A, (blasint)p, B,
                        (blasint)m, 1.0, out, (blasint)m);
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < m; ++j) {
      f64 s = 0.0;
      for (i64 k = 0; k < p; ++k)
        s += A[i * p + k] * B[k * m + j];
      out[i * m + j] = s;
    }
  }
}

void sdsge_matmul_plus_c(const f64 *SDSGE_RESTRICT A,
                         const f64 *SDSGE_RESTRICT B,
                         const f64 *SDSGE_RESTRICT C, f64 *SDSGE_RESTRICT out,
                         i64 n, i64 p, i64 m) {
  if (n * p * m >= SDSGE_BLAS_GEMM_NN_WORK) {
    memcpy(out, C, (size_t)(n * m) * sizeof(f64));
    sdsgeob_cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (blasint)n,
                        (blasint)m, (blasint)p, 1.0, A, (blasint)p, B,
                        (blasint)m, 1.0, out, (blasint)m);
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < m; ++j) {
      f64 s = 0.0;
      for (i64 k = 0; k < p; ++k)
        s += A[i * p + k] * B[k * m + j];
      out[i * m + j] = s + C[i * m + j];
    }
  }
}

void sdsge_matmul_atb(const f64 *SDSGE_RESTRICT A, const f64 *SDSGE_RESTRICT B,
                      f64 *SDSGE_RESTRICT out, i64 n, i64 p, i64 m) {
  if (n * p * m >= SDSGE_BLAS_GEMM_TRANS_WORK) {
    memset(out, 0, (size_t)(p * m) * sizeof(f64));
    sdsgeob_cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (blasint)p,
                        (blasint)m, (blasint)n, 1.0, A, (blasint)p, B,
                        (blasint)m, 1.0, out, (blasint)m);
    return;
  }
  /* Row-contraction accumulated row-by-row (matches sdsge_gram's order, and is
   * cache-optimal: A row and B row stream contiguously, out stays hot). */
  sdsge_zero_mat(out, p, m);
  for (i64 i = 0; i < n; ++i) {
    const f64 *Ai = A + i * p;
    const f64 *Bi = B + i * m;
    for (i64 k = 0; k < p; ++k) {
      f64 aik = Ai[k];
      for (i64 l = 0; l < m; ++l)
        out[k * m + l] += aik * Bi[l];
    }
  }
}

void sdsge_matmul_abt(const f64 *SDSGE_RESTRICT A, const f64 *SDSGE_RESTRICT B,
                      f64 *SDSGE_RESTRICT out, i64 n, i64 p, i64 m) {
  if (n * p * m >= SDSGE_BLAS_GEMM_TRANS_WORK) {
    memset(out, 0, (size_t)(n * m) * sizeof(f64));
    sdsgeob_cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (blasint)n,
                        (blasint)m, (blasint)p, 1.0, A, (blasint)p, B,
                        (blasint)p, 1.0, out, (blasint)m);
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < m; ++j) {
      f64 s = 0.0;
      for (i64 k = 0; k < p; ++k)
        s += A[i * p + k] * B[j * p + k];
      out[i * m + j] = s;
    }
  }
}

void sdsge_matmul_abt_plus_c(const f64 *SDSGE_RESTRICT A,
                             const f64 *SDSGE_RESTRICT B,
                             const f64 *SDSGE_RESTRICT C,
                             f64 *SDSGE_RESTRICT out, i64 n, i64 p, i64 m) {
  if (n * p * m >= SDSGE_BLAS_GEMM_TRANS_WORK) {
    memcpy(out, C, (size_t)(n * m) * sizeof(f64));
    sdsgeob_cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (blasint)n,
                        (blasint)m, (blasint)p, 1.0, A, (blasint)p, B,
                        (blasint)p, 1.0, out, (blasint)m);
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < m; ++j) {
      f64 s = 0.0;
      for (i64 k = 0; k < p; ++k)
        s += A[i * p + k] * B[j * p + k];
      out[i * m + j] = s + C[i * m + j];
    }
  }
}

void sdsge_matmul_abt_acc(const f64 *SDSGE_RESTRICT A,
                          const f64 *SDSGE_RESTRICT B, f64 alpha,
                          f64 *SDSGE_RESTRICT out, i64 n, i64 p, i64 m) {
  if (n * p * m >= SDSGE_BLAS_GEMM_TRANS_WORK) {
    sdsgeob_cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (blasint)n,
                        (blasint)m, (blasint)p, alpha, A, (blasint)p, B,
                        (blasint)p, 1.0, out, (blasint)m);
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    const f64 *Ai = A + i * p;
    for (i64 j = 0; j < m; ++j) {
      const f64 *Bj = B + j * p;
      f64 s = 0.0;
      for (i64 k = 0; k < p; ++k)
        s += Ai[k] * Bj[k];
      out[i * m + j] += alpha * s;
    }
  }
}

void sdsge_matvec(const f64 *SDSGE_RESTRICT A, const f64 *SDSGE_RESTRICT x,
                  f64 *SDSGE_RESTRICT out, i64 n, i64 m) {
  if (n * m >= SDSGE_BLAS_GEMV_N_WORK) {
    sdsgeob_cblas_dgemv(CblasRowMajor, CblasNoTrans, (blasint)n, (blasint)m,
                        1.0, A, (blasint)m, x, 1, 0.0, out, 1);
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    f64 s = 0.0;
    for (i64 j = 0; j < m; ++j)
      s += A[i * m + j] * x[j];
    out[i] = s;
  }
}

void sdsge_matvec_plus_vec(const f64 *SDSGE_RESTRICT A,
                           const f64 *SDSGE_RESTRICT x,
                           const f64 *SDSGE_RESTRICT b, f64 *SDSGE_RESTRICT out,
                           i64 n, i64 m) {
  if (n * m >= SDSGE_BLAS_GEMV_N_WORK) {
    memcpy(out, b, (size_t)n * sizeof(f64));
    sdsgeob_cblas_dgemv(CblasRowMajor, CblasNoTrans, (blasint)n, (blasint)m,
                        1.0, A, (blasint)m, x, 1, 1.0, out, 1);
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    f64 s = b[i];
    for (i64 j = 0; j < m; ++j)
      s += A[i * m + j] * x[j];
    out[i] = s;
  }
}

void sdsge_matvec_atb(const f64 *A, const f64 *x, f64 *out, i64 n, i64 m) {
  if (n * m >= SDSGE_BLAS_GEMV_T_WORK) {
    sdsgeob_cblas_dgemv(CblasRowMajor, CblasTrans, (blasint)n, (blasint)m, 1.0,
                        A, (blasint)m, x, 1, 0.0, out, 1);
    return;
  }
  sdsge_zero_mat(out, m, 1);
  for (i64 i = 0; i < n; ++i) {
    const f64 *Ai = A + i * m;
    const f64 xi = x[i];
    for (i64 k = 0; k < m; ++k)
      out[k] += Ai[k] * xi;
  }
}

void sdsge_matvec_atb_plus_vec(const f64 *A, const f64 *x, const f64 *b,
                               f64 *out, i64 n, i64 m) {
  if (n * m >= SDSGE_BLAS_GEMV_T_WORK) {
    if (out != b)
      memcpy(out, b, (size_t)m * sizeof(f64));
    sdsgeob_cblas_dgemv(CblasRowMajor, CblasTrans, (blasint)n, (blasint)m, 1.0,
                        A, (blasint)m, x, 1, 1.0, out, 1);
    return;
  }
  for (i64 k = 0; k < m; ++k)
    out[k] = b[k];
  for (i64 i = 0; i < n; ++i) {
    const f64 *Ai = A + i * m;
    const f64 xi = x[i];
    for (i64 k = 0; k < m; ++k)
      out[k] += Ai[k] * xi;
  }
}

void sdsge_trmv_lower_inplace(const f64 *SDSGE_RESTRICT L,
                              f64 *SDSGE_RESTRICT x, f64 alpha, i64 n) {
  for (i64 i = n - 1; i >= 0; --i) {
    const f64 *Li = L + i * n;
    f64 s = 0.0;
    for (i64 j = 0; j <= i; ++j)
      s += Li[j] * x[j];
    x[i] = alpha * s;
  }
}

void sdsge_trmm_lower_inplace(const f64 *SDSGE_RESTRICT L,
                              f64 *SDSGE_RESTRICT X, f64 alpha, i64 n, i64 m) {
  for (i64 i = n - 1; i >= 0; --i) {
    f64 *Xi = X + i * m;
    const f64 *Li = L + i * n;
    const f64 d = Li[i];
    for (i64 c = 0; c < m; ++c)
      Xi[c] *= d;
    for (i64 j = 0; j < i; ++j) {
      const f64 l = Li[j];
      const f64 *Xj = X + j * m;
      for (i64 c = 0; c < m; ++c)
        Xi[c] += l * Xj[c];
    }
    for (i64 c = 0; c < m; ++c)
      Xi[c] *= alpha;
  }
}

void sdsge_vsub(const f64 *a, const f64 *b, f64 *out, i64 n) {
  for (i64 i = 0; i < n; ++i)
    out[i] = a[i] - b[i];
}

f64 sdsge_dot(const f64 *SDSGE_RESTRICT a, const f64 *SDSGE_RESTRICT b, i64 n) {
  f64 s = 0.0;
  for (i64 i = 0; i < n; ++i)
    s += a[i] * b[i];
  return s;
}

f64 sdsge_logdet_from_chol(const f64 *SDSGE_RESTRICT L, i64 n) {
  f64 s = 0.0;
  for (i64 i = 0; i < n; ++i)
    s += log(L[i * n + i]);
  return 2.0 * s;
}

/* Row-major lower L is column-major upper, hence uplo 'U'. dpotrf leaves the
 * opposite triangle holding S; each row's part of it is zeroed once its pivot
 * passes. */
static int sdsge_chol_lapack(const f64 *SDSGE_RESTRICT S, f64 jitter,
                             f64 pivot_tol, f64 *SDSGE_RESTRICT L, i64 n) {
  const char uplo = 'U';
  const lapack_int n32 = (lapack_int)n;
  lapack_int info;
  memcpy(L, S, (size_t)(n * n) * sizeof(f64));
  if (jitter > 0.0)
    for (i64 i = 0; i < n; ++i)
      L[i * n + i] += jitter;
  sdsgeob_dpotrf_(&uplo, &n32, L, &n32, &info, 1);
  if (info != 0)
    return SDSGE_NOT_PD;
  for (i64 i = 0; i < n; ++i) {
    const f64 d = L[i * n + i];
    if (d * d <= pivot_tol)
      return SDSGE_NOT_PD;
    for (i64 j = i + 1; j < n; ++j)
      L[i * n + j] = 0.0;
  }
  return SDSGE_OK;
}

int sdsge_chol(const f64 *SDSGE_RESTRICT S, f64 jitter, f64 *SDSGE_RESTRICT L,
               i64 n) {
  /* Scale reference for a relative positive-definiteness threshold: the
   * largest (jittered) diagonal entry. A genuinely rank-deficient matrix
   * has an exact-arithmetic pivot of zero, but in floating point that pivot
   * rounds to a tiny value of either sign that depends on the compiler/BLAS
   * build. Testing the pivot against 0.0 therefore detects rank deficiency
   * nondeterministically across builds. Comparing against scale * n * eps
   * makes the decision deterministic while never rejecting a pivot of a
   * truly positive-definite matrix (those sit far above this floor). */
  f64 scale = 0.0;
  for (i64 i = 0; i < n; ++i) {
    f64 d = S[i * n + i];
    if (jitter > 0.0)
      d += jitter;
    if (d > scale)
      scale = d;
  }
  const f64 pivot_tol = scale * (f64)n * DBL_EPSILON;
  if (n >= SDSGE_LAPACK_CHOL_ORDER)
    return sdsge_chol_lapack(S, jitter, pivot_tol, L, n);
  sdsge_zero_mat(L, n, n);
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j <= i; ++j) {
      f64 s = S[i * n + j];
      if (i == j && jitter > 0.0)
        s += jitter;
      for (i64 k = 0; k < j; ++k)
        s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (s <= pivot_tol)
          return SDSGE_NOT_PD;
        L[i * n + j] = sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  }
  return SDSGE_OK;
}

int sdsge_chol_upper(const f64 *SDSGE_RESTRICT S, f64 jitter,
                     f64 *SDSGE_RESTRICT U, i64 n) {
  sdsge_zero_mat(U, n, n);
  f64 scale = 0.0;
  for (i64 i = 0; i < n; ++i) {
    f64 d = S[i * n + i];
    if (jitter > 0.0)
      d += jitter;
    if (d > scale)
      scale = d;
  }
  const f64 pivot_tol = scale * (f64)n * DBL_EPSILON;
  for (i64 i = n - 1; i >= 0; --i) {
    for (i64 j = n - 1; j >= i; --j) {
      f64 s = S[i * n + j];
      if (i == j && jitter > 0.0)
        s += jitter;
      for (i64 k = j + 1; k < n; ++k)
        s -= U[i * n + k] * U[j * n + k];
      if (i == j) {
        if (s <= pivot_tol)
          return SDSGE_NOT_PD;
        U[i * n + j] = sqrt(s);
      } else {
        U[i * n + j] = s / U[j * n + j];
      }
    }
  }
  return SDSGE_OK;
}

/* out may alias b: out[i] is written only after reading b[i], and the loop
 * reads out[j] for j < i, which were already written this call. */
void sdsge_forward_subst(const f64 *SDSGE_RESTRICT L, const f64 *b, f64 *out,
                         i64 n) {
  for (i64 i = 0; i < n; ++i) {
    f64 s = 0.0;
    for (i64 j = 0; j < i; ++j)
      s += L[i * n + j] * out[j];
    out[i] = (b[i] - s) / L[i * n + i];
  }
}

/* Column sweep: once x[i] is known, row i of L (contiguous) updates every
 * x[j < i]. Reading L^T by columns would stride L by n. */
void sdsge_backward_subst_chol_t(const f64 *SDSGE_RESTRICT L, const f64 *b,
                                 f64 *out, i64 n) {
  if (out != b)
    memcpy(out, b, (size_t)n * sizeof(f64));
  for (i64 i = n - 1; i >= 0; --i) {
    const f64 *Li = L + i * n;
    const f64 xi = out[i] / Li[i];
    out[i] = xi;
    for (i64 j = 0; j < i; ++j)
      out[j] -= Li[j] * xi;
  }
}

void sdsge_trsm_right_lower_t(const f64 *SDSGE_RESTRICT L, const f64 *B,
                              f64 *out, i64 n, i64 m) {
  if (n * m * m >= SDSGE_BLAS_TRSM_RIGHT_WORK) {
    if (out != B)
      memcpy(out, B, (size_t)(n * m) * sizeof(f64));
    sdsgeob_cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans,
                        CblasNonUnit, (blasint)n, (blasint)m, 1.0, L,
                        (blasint)m, out, (blasint)m);
    return;
  }
  for (i64 i = 0; i < n; ++i)
    sdsge_forward_subst(L, B + i * m, out + i * m, m);
}

void sdsge_trsm_right_lower(const f64 *SDSGE_RESTRICT L, const f64 *B, f64 *out,
                            i64 n, i64 m) {
  if (n * m * m >= SDSGE_BLAS_TRSM_RIGHT_WORK) {
    if (out != B)
      memcpy(out, B, (size_t)(n * m) * sizeof(f64));
    sdsgeob_cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasNoTrans,
                        CblasNonUnit, (blasint)n, (blasint)m, 1.0, L,
                        (blasint)m, out, (blasint)m);
    return;
  }
  for (i64 i = 0; i < n; ++i)
    sdsge_backward_subst_chol_t(L, B + i * m, out + i * m, m);
}

/* out may alias B: row i of B is read before row i of out is written, and the
 * update reads only rows j < i of out, which are final. */
void sdsge_trsm_left_lower(const f64 *SDSGE_RESTRICT L, const f64 *B, f64 *out,
                           i64 m, i64 n) {
  if (m * m * n >= SDSGE_BLAS_TRSM_LEFT_WORK) {
    if (out != B)
      memcpy(out, B, (size_t)(m * n) * sizeof(f64));
    sdsgeob_cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                        CblasNonUnit, (blasint)m, (blasint)n, 1.0, L,
                        (blasint)m, out, (blasint)n);
    return;
  }
  for (i64 i = 0; i < m; ++i) {
    f64 *Xi = out + i * n;
    const f64 *Bi = B + i * n;
    for (i64 c = 0; c < n; ++c)
      Xi[c] = Bi[c];
    for (i64 j = 0; j < i; ++j) {
      const f64 l = L[i * m + j];
      const f64 *Xj = out + j * n;
      for (i64 c = 0; c < n; ++c)
        Xi[c] -= l * Xj[c];
    }
    const f64 d = L[i * m + i];
    for (i64 c = 0; c < n; ++c)
      Xi[c] /= d;
  }
}

void sdsge_syrk_downdate(const f64 *SDSGE_RESTRICT P,
                         const f64 *SDSGE_RESTRICT W, f64 *SDSGE_RESTRICT out,
                         i64 n, i64 m) {
  if (n * n * m >= SDSGE_BLAS_SYRK_WORK) {
    /* beta = 0 leaves out unread, so P enters in the mirror pass. */
    sdsgeob_cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, (blasint)n,
                        (blasint)m, -1.0, W, (blasint)m, 0.0, out, (blasint)n);
    for (i64 i = 0; i < n; ++i) {
      for (i64 j = 0; j <= i; ++j) {
        const f64 v = P[i * n + j] + out[i * n + j];
        out[i * n + j] = v;
        out[j * n + i] = v;
      }
    }
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    const f64 *Wi = W + i * m;
    for (i64 j = 0; j <= i; ++j) {
      const f64 *Wj = W + j * m;
      f64 s = 0.0;
      for (i64 k = 0; k < m; ++k)
        s += Wi[k] * Wj[k];
      const f64 v = P[i * n + j] - s;
      out[i * n + j] = v;
      out[j * n + i] = v;
    }
  }
}

void sdsge_gram(const f64 *SDSGE_RESTRICT X, f64 *SDSGE_RESTRICT G, i64 n,
                i64 p) {
  sdsge_zero_mat(G, p, p);
  /* Lower triangle, accumulated row-by-row to match the numba xtx_xty
   * order. */
  for (i64 r = 0; r < n; ++r) {
    const f64 *Xr = X + r * p;
    for (i64 a = 0; a < p; ++a) {
      f64 xra = Xr[a];
      for (i64 b = 0; b <= a; ++b)
        G[a * p + b] += xra * Xr[b];
    }
  }
  /* Mirror to full symmetric. */
  for (i64 a = 0; a < p; ++a)
    for (i64 b = 0; b < a; ++b)
      G[b * p + a] = G[a * p + b];
}

void sdsge_gram_rhs(const f64 *SDSGE_RESTRICT X, const f64 *SDSGE_RESTRICT y,
                    f64 *SDSGE_RESTRICT g, i64 n, i64 p) {
  for (i64 a = 0; a < p; ++a)
    g[a] = 0.0;
  for (i64 r = 0; r < n; ++r) {
    const f64 *Xr = X + r * p;
    f64 yr = y[r];
    for (i64 a = 0; a < p; ++a)
      g[a] += Xr[a] * yr;
  }
}

int sdsge_chol_solve(const f64 *SDSGE_RESTRICT G, const f64 *SDSGE_RESTRICT g,
                     f64 *SDSGE_RESTRICT coef, f64 *SDSGE_RESTRICT scratch_L,
                     i64 p) {
  int status = sdsge_chol(G, 0.0, scratch_L, p);
  if (status != SDSGE_OK)
    return status;
  /* coef holds z := L^-1 g, then is overwritten with L^-T z in place. */
  sdsge_forward_subst(scratch_L, g, coef, p);
  sdsge_backward_subst_chol_t(scratch_L, coef, coef, p);
  return SDSGE_OK;
}

int sdsge_chol_inv(const f64 *SDSGE_RESTRICT G, f64 *SDSGE_RESTRICT Pinv,
                   f64 *SDSGE_RESTRICT scratch_L, i64 p) {
  int status = sdsge_chol(G, 0.0, scratch_L, p);
  if (status != SDSGE_OK)
    return status;
  /* Solve (L L^T) x = e_j for each unit column j; column j of Pinv stores
   * the forward-substitution result z, then is overwritten in place with x.
   */
  for (i64 j = 0; j < p; ++j) {
    for (i64 i = 0; i < p; ++i) {
      f64 s = 0.0;
      for (i64 t = 0; t < i; ++t)
        s += scratch_L[i * p + t] * Pinv[t * p + j];
      f64 rhs = (i == j) ? 1.0 : 0.0;
      Pinv[i * p + j] = (rhs - s) / scratch_L[i * p + i];
    }
    for (i64 i = p - 1; i >= 0; --i) {
      f64 s = 0.0;
      for (i64 t = i + 1; t < p; ++t)
        s += scratch_L[t * p + i] * Pinv[t * p + j];
      Pinv[i * p + j] = (Pinv[i * p + j] - s) / scratch_L[i * p + i];
    }
  }
  return SDSGE_OK;
}

static int sdsge_cmp_f64(const void *a, const void *b) {
  f64 fa = *(const f64 *)a;
  f64 fb = *(const f64 *)b;
  return (fa > fb) - (fa < fb);
}

void sdsge_sort_f64(f64 *SDSGE_RESTRICT arr, i64 n) {
  if (n > 1)
    qsort(arr, (size_t)n, sizeof(f64), sdsge_cmp_f64);
}

f64 sdsge_median_f64(f64 *SDSGE_RESTRICT arr, i64 n) {
  if (n <= 0)
    return NAN;
  sdsge_sort_f64(arr, n);
  if (n % 2 == 0)
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
  return arr[n / 2];
}

i64 sdsge_lu_factor_inplace(f64 *SDSGE_RESTRICT A, i64 *SDSGE_RESTRICT pivot,
                            const i64 n) {
  if (!A || !pivot || n <= 0) {
    return SDSGE_LU_BADARG;
  }

  for (i64 k = 0; k < n; ++k) {
    i64 piv = k;
    f64 best = fabs(A[k * n + k]);

    for (i64 i = k + 1; i < n; ++i) {
      f64 v = fabs(A[i * n + k]);
      if (v > best) {
        best = v;
        piv = i;
      }
    }
    pivot[k] = piv;
    if (best == 0.0) {
      return SDSGE_LU_SINGULAR;
    }

    if (piv != k) {
      for (i64 j = 0; j < n; ++j) {
        f64 tmp = A[k * n + j];
        A[k * n + j] = A[piv * n + j];
        A[piv * n + j] = tmp;
      }
    }

    f64 inv_Akk = 1.0 / A[k * n + k];

    for (i64 i = k + 1; i < n; ++i) {
      A[i * n + k] *= inv_Akk;

      f64 Lik = A[i * n + k];
      for (i64 j = k + 1; j < n; ++j) {
        A[i * n + j] -= Lik * A[k * n + j];
      }
    }
  }
  return SDSGE_LU_SUCCESS;
}

void sdsge_lu_solve(const f64 *SDSGE_RESTRICT LU, const i64 *SDSGE_RESTRICT piv,
                    const f64 *SDSGE_RESTRICT B, f64 *SDSGE_RESTRICT X,
                    const i64 n, const i64 m) {
  memcpy(X, B, sizeof(f64) * n * m);
  for (i64 k = 0; k < n; ++k) {
    i64 pk = piv[k];
    if (pk != k) {
      for (i64 j = 0; j < m; ++j) {
        f64 tmp = X[k * m + j];
        X[k * m + j] = X[pk * m + j];
        X[pk * m + j] = tmp;
      }
    }
  }

  for (i64 i = 0; i < n; ++i) {
    for (i64 k = 0; k < i; ++k) {
      f64 Lik = LU[i * n + k];
      for (i64 j = 0; j < m; ++j) {
        X[i * m + j] -= Lik * X[k * m + j];
      }
    }
  }

  for (i64 i = n - 1; i >= 0; --i) {
    for (i64 k = i + 1; k < n; ++k) {
      f64 Uik = LU[i * n + k];
      for (i64 j = 0; j < m; ++j) {
        X[i * m + j] -= Uik * X[k * m + j];
      }
    }
    f64 inv_Uii = 1.0 / LU[i * n + i];
    for (i64 j = 0; j < m; ++j) {
      X[i * m + j] *= inv_Uii;
    }
  }
}
