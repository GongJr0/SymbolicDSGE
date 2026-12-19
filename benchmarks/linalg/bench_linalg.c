/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

/* sdsge_linalg kernels at square sizes, single thread. build_linalg.py builds
 * this three ways: shipped thresholds (baseline), every threshold forced to
 * the hand-written loops (sdsge), and every threshold forced to BLAS (blas).
 * Candidate kernels do not dispatch yet; the blas build calls BLAS or LAPACK
 * for them directly, conversions included.
 *
 * Usage: bench_linalg [--batches N] [--target-ns T] [--sizes n,n,...]
 *                     [kernel ...]
 * Each data line is: kernel, n, work, output checksum, then the per-call time
 * in ns of each batch. A batch repeats the call for at least T ns. --sizes
 * replaces the default sweep. */

#include "sdsge_blas.h"
#include "sdsge_common.h"
#include "sdsge_linalg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
static double now_ns(void) {
  static LARGE_INTEGER freq;
  LARGE_INTEGER t;
  if (!freq.QuadPart)
    QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&t);
  return (double)t.QuadPart * 1e9 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

#define MAX_BATCHES 256

static int g_batches = 5;
static double g_target_ns = 2e6;

#define TIME_IT(t, ...)                                                        \
  do {                                                                         \
    long reps_ = 1;                                                            \
    for (;;) {                                                                 \
      double t0_ = now_ns();                                                   \
      for (long r_ = 0; r_ < reps_; ++r_) {                                    \
        __VA_ARGS__;                                                           \
      }                                                                        \
      if (now_ns() - t0_ >= g_target_ns)                                       \
        break;                                                                 \
      reps_ *= 2;                                                              \
    }                                                                          \
    for (int k_ = 0; k_ < g_batches; ++k_) {                                   \
      double t0_ = now_ns();                                                   \
      for (long r_ = 0; r_ < reps_; ++r_) {                                    \
        __VA_ARGS__;                                                           \
      }                                                                        \
      (t)[k_] = (now_ns() - t0_) / (double)reps_;                              \
    }                                                                          \
  } while (0)

typedef struct {
  i64 n;
  lapack_int n32;
  f64 *A, *B, *C, *S, *L, *x, *y; /* S = A A^T + n I is SPD, L its factor */
  f64 *w, *v;                     /* n*n and n outputs */
  i64 *piv64;
  lapack_int *piv32;
} bench;

static u64 rng_state;

static f64 uniform(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (f64)(rng_state >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

/* S and L come from BLAS and LAPACK called directly, not through the
 * threshold-dispatched kernels: every build links the same library and sees
 * the same bits. */
static void bench_init(bench *b, i64 n) {
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  const size_t nv = (size_t)n * sizeof(f64);
  rng_state = 0x9E3779B97F4A7C15ull;
  b->n = n;
  b->n32 = (lapack_int)n;
  b->A = malloc(nn);
  b->B = malloc(nn);
  b->C = malloc(nn);
  b->S = malloc(nn);
  b->L = malloc(nn);
  b->w = malloc(nn);
  b->x = malloc(nv);
  b->y = malloc(nv);
  b->v = malloc(nv);
  b->piv64 = malloc((size_t)n * sizeof(i64));
  b->piv32 = malloc((size_t)n * sizeof(lapack_int));
  for (i64 i = 0; i < n * n; ++i) {
    b->A[i] = uniform();
    b->B[i] = uniform();
    b->C[i] = uniform();
  }
  for (i64 i = 0; i < n; ++i) {
    b->x[i] = uniform();
    b->y[i] = uniform();
  }
  sdsgeob_cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, b->n32, b->n32,
                      1.0, b->A, b->n32, 0.0, b->S, b->n32);
  for (i64 i = 0; i < n; ++i) {
    b->S[i * n + i] += (f64)n;
    for (i64 j = 0; j < i; ++j)
      b->S[j * n + i] = b->S[i * n + j];
  }
  /* Row-major lower is column-major upper: LAPACK runs with uplo 'U'. */
  const char uplo = 'U';
  lapack_int info;
  memcpy(b->L, b->S, nn);
  sdsgeob_dpotrf_(&uplo, &b->n32, b->L, &b->n32, &info, 1);
  for (i64 i = 0; i < n; ++i)
    for (i64 j = i + 1; j < n; ++j)
      b->L[i * n + j] = 0.0;
}

static void bench_free(bench *b) {
  free(b->A);
  free(b->B);
  free(b->C);
  free(b->S);
  free(b->L);
  free(b->w);
  free(b->x);
  free(b->y);
  free(b->v);
  free(b->piv64);
  free(b->piv32);
}

static f64 checksum(const f64 *a, i64 len) {
  f64 s = 0.0;
  for (i64 i = 0; i < len; ++i)
    s += a[i] * (1.0 + (f64)(i % 7) / 7.0);
  return s;
}

static f64 k_matmul(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul(b->A, b->B, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_plus_c(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_plus_c(b->A, b->B, b->C, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_atb(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_atb(b->A, b->B, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_abt(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_abt(b->A, b->B, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_abt_plus_c(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_abt_plus_c(b->A, b->B, b->C, b->w, n, n, n));
  return checksum(b->w, n * n);
}

/* The accumulating and in-place kernels restore their operand each call, so
 * every rep and every build computes the same thing. */
static f64 k_matmul_abt_acc(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->C, nn);
          sdsge_matmul_abt_acc(b->A, b->B, -1.0, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trsm_right_lower_t(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->C, nn);
          sdsge_trsm_right_lower_t(b->L, b->w, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trsm_right_lower(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_trsm_right_lower(b->L, b->C, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trsm_left_lower(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_trsm_left_lower(b->L, b->C, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_syrk_downdate(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_syrk_downdate(b->S, b->A, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matvec(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec(b->A, b->x, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_matvec_plus_vec(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec_plus_vec(b->A, b->x, b->y, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_matvec_atb(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec_atb(b->A, b->x, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_matvec_atb_plus_vec(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec_atb_plus_vec(b->A, b->x, b->y, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_chol(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_chol(b->S, 0.0, b->w, n));
  return checksum(b->w, n * n);
}

static f64 k_dot(bench *b, f64 *t) {
  volatile f64 sink = 0.0;
#ifdef SDSGE_BENCH_BLAS
  TIME_IT(t, sink = sdsgeob_cblas_ddot(b->n32, b->x, 1, b->y, 1));
#else
  TIME_IT(t, sink = sdsge_dot(b->x, b->y, b->n));
#endif
  return sink;
}

static f64 k_forward_subst(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nv = (size_t)n * sizeof(f64);
#ifdef SDSGE_BENCH_BLAS
  TIME_IT(t, memcpy(b->v, b->y, nv);
          sdsgeob_cblas_dtrsv(CblasRowMajor, CblasLower, CblasNoTrans,
                              CblasNonUnit, b->n32, b->L, b->n32, b->v, 1));
#else
  TIME_IT(t, memcpy(b->v, b->y, nv); sdsge_forward_subst(b->L, b->v, b->v, n));
#endif
  return checksum(b->v, n);
}

/* Row-major lower L is column-major upper: LAPACK runs with uplo 'U'. */
static f64 k_chol_solve(bench *b, f64 *t) {
  const i64 n = b->n;
#ifdef SDSGE_BENCH_BLAS
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  const size_t nv = (size_t)n * sizeof(f64);
  const char uplo = 'U';
  const lapack_int one = 1;
  lapack_int info;
  TIME_IT(t, memcpy(b->w, b->S, nn); memcpy(b->v, b->y, nv);
          sdsgeob_dpotrf_(&uplo, &b->n32, b->w, &b->n32, &info, 1);
          sdsgeob_dpotrs_(&uplo, &b->n32, &one, b->w, &b->n32, b->v, &b->n32,
                          &info, 1));
#else
  TIME_IT(t, sdsge_chol_solve(b->S, b->y, b->v, b->w, n));
#endif
  return checksum(b->v, n);
}

/* LAPACK factors the column-major view A^T; trans 'T' solves A x = y. */
static f64 k_lu_solve(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
#ifdef SDSGE_BENCH_BLAS
  const size_t nv = (size_t)n * sizeof(f64);
  const char trans = 'T';
  const lapack_int one = 1;
  lapack_int info;
  TIME_IT(t, memcpy(b->w, b->A, nn); memcpy(b->v, b->y, nv);
          sdsgeob_dgetrf_(&b->n32, &b->n32, b->w, &b->n32, b->piv32, &info);
          sdsgeob_dgetrs_(&trans, &b->n32, &one, b->w, &b->n32, b->piv32, b->v,
                          &b->n32, &info, 1));
#else
  TIME_IT(t, memcpy(b->w, b->A, nn); sdsge_lu_factor_inplace(b->w, b->piv64, n);
          sdsge_lu_solve(b->w, b->piv64, b->y, b->v, n, 1));
#endif
  return checksum(b->v, n);
}

/* work = n^order: the quantity the kernel's threshold compares against.
 * threshold names the sdsge_linalg.c macro; NULL marks a candidate. */
typedef struct {
  const char *name;
  int order;
  const char *threshold;
  f64 (*run)(bench *, f64 *);
} kernel;

static const kernel KERNELS[] = {
    {"matmul", 3, "SDSGE_BLAS_GEMM_NN_WORK", k_matmul},
    {"matmul_plus_c", 3, "SDSGE_BLAS_GEMM_NN_WORK", k_matmul_plus_c},
    {"matmul_atb", 3, "SDSGE_BLAS_GEMM_TRANS_WORK", k_matmul_atb},
    {"matmul_abt", 3, "SDSGE_BLAS_GEMM_TRANS_WORK", k_matmul_abt},
    {"matmul_abt_plus_c", 3, "SDSGE_BLAS_GEMM_TRANS_WORK", k_matmul_abt_plus_c},
    {"matmul_abt_acc", 3, "SDSGE_BLAS_GEMM_TRANS_WORK", k_matmul_abt_acc},
    {"trsm_right_lower_t", 3, "SDSGE_BLAS_TRSM_RIGHT_WORK", k_trsm_right_lower_t},
    {"trsm_right_lower", 3, "SDSGE_BLAS_TRSM_RIGHT_WORK", k_trsm_right_lower},
    {"trsm_left_lower", 3, "SDSGE_BLAS_TRSM_LEFT_WORK", k_trsm_left_lower},
    {"syrk_downdate", 3, "SDSGE_BLAS_SYRK_WORK", k_syrk_downdate},
    {"matvec", 2, "SDSGE_BLAS_GEMV_N_WORK", k_matvec},
    {"matvec_plus_vec", 2, "SDSGE_BLAS_GEMV_N_WORK", k_matvec_plus_vec},
    {"matvec_atb", 2, "SDSGE_BLAS_GEMV_T_WORK", k_matvec_atb},
    {"matvec_atb_plus_vec", 2, "SDSGE_BLAS_GEMV_T_WORK", k_matvec_atb_plus_vec},
    {"chol", 1, "SDSGE_LAPACK_CHOL_ORDER", k_chol},
    {"dot", 1, NULL, k_dot},
    {"forward_subst", 2, NULL, k_forward_subst},
    {"chol_solve", 1, NULL, k_chol_solve},
    {"lu_solve", 1, NULL, k_lu_solve},
};

#define N_KERNELS (sizeof(KERNELS) / sizeof(KERNELS[0]))

/* Every integer through 10, then about 1.25x: order-3 work steps stay near 2x
 * and odd sizes sample the remainder handling that powers of two skip. */
static const i64 SIZES[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 13,
                            16, 20, 25, 32, 40, 50, 64, 80, 100, 128};

#define MAX_SIZES 64

int main(int argc, char **argv) {
  int picked[N_KERNELS] = {0};
  int any = 0;
  i64 sizes[MAX_SIZES];
  size_t n_sizes = sizeof(SIZES) / sizeof(SIZES[0]);
  memcpy(sizes, SIZES, sizeof(SIZES));
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--batches") == 0 && i + 1 < argc) {
      g_batches = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--target-ns") == 0 && i + 1 < argc) {
      g_target_ns = atof(argv[++i]);
    } else if (strcmp(argv[i], "--sizes") == 0 && i + 1 < argc) {
      const char *p = argv[++i];
      char *end;
      n_sizes = 0;
      while (*p && n_sizes < MAX_SIZES) {
        sizes[n_sizes] = strtoll(p, &end, 10);
        if (end == p || sizes[n_sizes] < 1) {
          fprintf(stderr, "sizes must be positive integers: %s\n", argv[i]);
          return 2;
        }
        ++n_sizes;
        p = *end == ',' ? end + 1 : end;
      }
      if (*p) {
        fprintf(stderr, "at most %d sizes\n", MAX_SIZES);
        return 2;
      }
    } else {
      size_t k = 0;
      while (k < N_KERNELS && strcmp(argv[i], KERNELS[k].name) != 0)
        ++k;
      if (k == N_KERNELS) {
        fprintf(stderr, "unknown argument: %s\n", argv[i]);
        return 2;
      }
      picked[k] = any = 1;
    }
  }
  if (g_batches < 1 || g_batches > MAX_BATCHES || g_target_ns <= 0.0) {
    fprintf(stderr, "batches must be in [1, %d], target-ns positive\n",
            MAX_BATCHES);
    return 2;
  }

  printf("# config %s\n# core %s\n", sdsgeob_openblas_get_config(),
         sdsgeob_openblas_get_corename());
  for (size_t k = 0; k < N_KERNELS; ++k)
    if (!any || picked[k])
      printf("# kernel %s %s\n", KERNELS[k].name,
             KERNELS[k].threshold ? KERNELS[k].threshold : "-");

  f64 t[MAX_BATCHES];
  for (size_t k = 0; k < N_KERNELS; ++k) {
    if (any && !picked[k])
      continue;
    for (size_t s = 0; s < n_sizes; ++s) {
      const i64 n = sizes[s];
      i64 work = 1;
      for (int o = 0; o < KERNELS[k].order; ++o)
        work *= n;
      bench b;
      bench_init(&b, n);
      const f64 check = KERNELS[k].run(&b, t);
      printf("%s\t%lld\t%lld\t%.17g", KERNELS[k].name, (long long)n,
             (long long)work, check);
      for (int i = 0; i < g_batches; ++i)
        printf("\t%.6g", t[i]);
      printf("\n");
      fflush(stdout);
      bench_free(&b);
    }
  }
  return 0;
}
