/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "shocks.h"
#include "../_common/sdsge_linalg.h"
#include "../rng/philox.h"
#include <stddef.h>

/* --- shared pieces -------------------------------------------------------- */

/* A replication's stream is selected purely by (entry, rep_idx, stream), never
 * by accumulated state, so the draw is identical under any worker schedule. */
static inline void sdsge_shock_seed(sdsge_philox_state *st,
                                    const sdsge_shock_entry *entry,
                                    const i64 rep_idx, const u64 stream) {

  /* entry->columns is the sorted canonical indices of each shock variable in
   * the group. A variable cannot appear in more than one group, therefore
   * entry->columns[0] is a unique identifier for the group. */
  sdsge_philox_seed(st, entry->key, (u64)entry->columns[0], (u64)rep_idx,
                    stream);
}

/* loc + factor @ v, scattered into the entry's columns, for any family whose
 * variate arrives standardized. Past width 1 the product is one panel gemm
 * into `arena` (T, width), since the columns need not be contiguous in `out`;
 * width 1 needs no stage and may pass NULL. */
static void sdsge_shock_apply_affine(const sdsge_shock_plan *plan,
                                     const sdsge_shock_entry *entry,
                                     const f64 *SDSGE_RESTRICT v,
                                     f64 *SDSGE_RESTRICT arena,
                                     f64 *SDSGE_RESTRICT out) {
  const i64 width = entry->width;
  const i64 n_exog = plan->n_exog;
  const i64 T = plan->T;
  const f64 shock_scale = plan->shock_scale;

  if (width == 1) {
    const f64 f = entry->factor[0];
    const f64 loc = (entry->loc == NULL) ? 0.0 : entry->loc[0];
    const i64 column = entry->columns[0];
    for (i64 t = 0; t < T; ++t)
      out[t * n_exog + column] = shock_scale * (loc + f * v[t]);
    return;
  }

  sdsge_matmul_abt(v, entry->factor, arena, T, width, width);
  for (i64 t = 0; t < T; ++t) {
    const f64 *SDSGE_RESTRICT stage_t = arena + t * width;
    f64 *SDSGE_RESTRICT out_t = out + t * n_exog;
    for (i64 i = 0; i < width; ++i) {
      const f64 loc = (entry->loc == NULL) ? 0.0 : entry->loc[i];
      out_t[entry->columns[i]] = shock_scale * (loc + stage_t[i]);
    }
  }
}

/* --- families ------------------------------------------------------------- */

static void sdsge_shock_draw_normal(const sdsge_shock_plan *plan,
                                    const sdsge_shock_entry *entry,
                                    const i64 rep_idx,
                                    f64 *SDSGE_RESTRICT scratch,
                                    f64 *SDSGE_RESTRICT out) {
  sdsge_philox_state st;

  sdsge_shock_seed(&st, entry, rep_idx, 0);
  sdsge_philox_standard_normal_fill(&st, plan->T * entry->width, scratch);
  sdsge_shock_apply_affine(plan, entry, scratch,
                           scratch + plan->T * entry->width, out);
}

/* Uniform is univariate by construction, and its standardization is a special
 * case relative to multivariate-supporting distributions. Inlined here.
 *
 * Each draw is transformed on its own, so it goes straight to its strided
 * destination and the family stages nothing. */
static void sdsge_shock_draw_uniform(const sdsge_shock_plan *plan,
                                     const sdsge_shock_entry *entry,
                                     const i64 rep_idx,
                                     f64 *SDSGE_RESTRICT scratch,
                                     f64 *SDSGE_RESTRICT out) {
  const i64 n_exog = plan->n_exog;
  const i64 T = plan->T;
  const i64 column = entry->columns[0];
  const f64 shock_scale = plan->shock_scale;
  const f64 sqrt3 = sqrt(3.0);
  const f64 loc = (entry->loc == NULL) ? 0.0 : entry->loc[0];
  const f64 lo = loc - sqrt3 * entry->factor[0];
  const f64 sc = 2.0 * sqrt3 * entry->factor[0];
  sdsge_philox_state st;

  (void)scratch;
  sdsge_shock_seed(&st, entry, rep_idx, 0);
  for (i64 t = 0; t < T; ++t) {
    out[t * n_exog + column] =
        shock_scale * (lo + sc * sdsge_philox_next_double(&st));
  }
}

static void sdsge_shock_draw_student_t(const sdsge_shock_plan *plan,
                                       const sdsge_shock_entry *entry,
                                       const i64 rep_idx,
                                       f64 *SDSGE_RESTRICT scratch,
                                       f64 *SDSGE_RESTRICT out) {
  const i64 width = entry->width;
  const i64 T = plan->T;
  const f64 df = entry->params.df;
  f64 *SDSGE_RESTRICT v = scratch;
  f64 *SDSGE_RESTRICT g = scratch + T * width;
  sdsge_philox_state st;

  sdsge_shock_seed(&st, entry, rep_idx, 0);
  sdsge_philox_standard_normal_fill(&st, T * width, v);
  sdsge_shock_seed(&st, entry, rep_idx, 1);
  sdsge_philox_chi2_fill(&st, T, g, entry->params);

  for (i64 t = 0; t < T; ++t) {
    const f64 s = sqrt((df - 2.0) / g[t]);
    f64 *SDSGE_RESTRICT v_t = v + t * width;
    for (i64 i = 0; i < width; ++i) {
      v_t[i] *= s;
    }
  }
  sdsge_shock_apply_affine(plan, entry, v, g + T, out);
}

static void sdsge_shock_draw_exponential(const sdsge_shock_plan *plan,
                                         const sdsge_shock_entry *entry,
                                         const i64 rep_idx,
                                         f64 *SDSGE_RESTRICT scratch,
                                         f64 *SDSGE_RESTRICT out) {
  f64 *SDSGE_RESTRICT v = scratch;
  sdsge_philox_state st;

  sdsge_shock_seed(&st, entry, rep_idx, 0);
  sdsge_philox_standard_exponential_fill(&st, plan->T, v);
  for (i64 t = 0; t < plan->T; ++t) {
    v[t] -= 1.0; /* center at zero */
  }
  sdsge_shock_apply_affine(plan, entry, v, NULL, out);
}

static void sdsge_shock_draw_gamma(const sdsge_shock_plan *plan,
                                   const sdsge_shock_entry *entry,
                                   const i64 rep_idx,
                                   f64 *SDSGE_RESTRICT scratch,
                                   f64 *SDSGE_RESTRICT out) {
  f64 *SDSGE_RESTRICT v = scratch;
  sdsge_philox_state st;

  sdsge_shock_seed(&st, entry, rep_idx, 0);
  sdsge_philox_standard_gamma_fill(&st, plan->T, v, entry->params);
  const f64 a = entry->params.a;
  const f64 invsq_a = 1.0 / sqrt(a);
  for (i64 t = 0; t < plan->T; ++t) {
    v[t] = (v[t] - a) * invsq_a; /* center at zero, scale to var 1 */
  }
  sdsge_shock_apply_affine(plan, entry, v, NULL, out);
}

static void sdsge_shock_draw_beta(const sdsge_shock_plan *plan,
                                  const sdsge_shock_entry *entry,
                                  const i64 rep_idx,
                                  f64 *SDSGE_RESTRICT scratch,
                                  f64 *SDSGE_RESTRICT out) {
  f64 *SDSGE_RESTRICT v = scratch;
  sdsge_philox_state st;

  const f64 a = entry->params.beta.a;
  const f64 b = entry->params.beta.b;
  const f64 s = (a + b);
  const f64 mean = a / s;
  const f64 invstd = 1.0 / sqrt(mean * (b / s) / (s + 1.0));

  sdsge_shock_seed(&st, entry, rep_idx, 0);
  sdsge_philox_beta_fill(&st, plan->T, v, entry->params);
  for (i64 t = 0; t < plan->T; ++t) {
    v[t] = (v[t] - mean) * invstd; /* center at zero, scale to var 1 */
  }
  sdsge_shock_apply_affine(plan, entry, v, NULL, out);
}

/* Knots are uniform in `z`, so the cell is arithmetic and `q` is never
 * searched. `z` is clamped before the position is formed, not after: clamping
 * the index instead leaves the interpolation weight negative past the first
 * knot, extrapolating where it should saturate.
 *
 * `inv_dz` is formed as the knot count over the span, matching
 * `DistributionTable.inv_dz` expression for expression. Dividing by a spacing
 * instead rounds differently, and the disagreement lands on a cell boundary,
 * where a discrete read moves by a whole step. */
static inline f64 sdsge_shock_table_inv_dz(const sdsge_shock_table *t) {
  return (f64)(t->n_knots - 1) / (2.0 * t->zmax);
}

static inline f64 sdsge_shock_table_pos(const sdsge_shock_table *t, const f64 z,
                                        const f64 inv_dz) {
  const f64 clamped = (z < -t->zmax) ? -t->zmax : ((z > t->zmax) ? t->zmax : z);
  return (clamped + t->zmax) * inv_dz;
}

/* The knot a staircase read selects: the nearest one, which centers an error
 * that taking the left knot accumulates downward. */
static inline f64 sdsge_shock_table_lookup(const sdsge_shock_table *t,
                                           const f64 z, const f64 inv_dz) {
  const f64 pos = sdsge_shock_table_pos(t, z, inv_dz);
  /* pos is non-negative after the clamp, so the cast floors. */
  i64 i = (i64)(pos + 0.5);
  if (i > t->n_knots - 1) {
    i = t->n_knots - 1;
  }
  return t->q[i];
}

/* The value a continuous read selects, interpolated between the two knots the
 * draw falls between. The index stops one short, since it reads `i + 1`. */
static inline f64
sdsge_shock_table_lookup_interpolate(const sdsge_shock_table *t, const f64 z,
                                     const f64 inv_dz) {
  const f64 pos = sdsge_shock_table_pos(t, z, inv_dz);
  i64 i = (i64)pos;
  if (i > t->n_knots - 2) {
    i = t->n_knots - 2;
  }
  const f64 lo = t->q[i];
  return lo + (pos - (f64)i) * (t->q[i + 1] - lo);
}

static void sdsge_shock_draw_table_continuous(const sdsge_shock_plan *plan,
                                              const sdsge_shock_entry *entry,
                                              const i64 rep_idx,
                                              f64 *SDSGE_RESTRICT scratch,
                                              f64 *SDSGE_RESTRICT out) {
  const sdsge_shock_table *t = &entry->table;
  const f64 inv_dz = sdsge_shock_table_inv_dz(t);
  const i64 n = plan->T * entry->width;
  f64 *SDSGE_RESTRICT v = scratch;
  sdsge_philox_state st;

  sdsge_shock_seed(&st, entry, rep_idx, 0);
  sdsge_philox_standard_normal_fill(&st, n, v);
  /* Elementwise: each standardized component goes through the shared marginal
   * on its own, and `factor` is what correlates them afterwards. */
  for (i64 i = 0; i < n; ++i) {
    v[i] = sdsge_shock_table_lookup_interpolate(t, v[i], inv_dz);
  }
  sdsge_shock_apply_affine(plan, entry, v, v + n, out);
}

static void sdsge_shock_draw_table_discrete(const sdsge_shock_plan *plan,
                                            const sdsge_shock_entry *entry,
                                            const i64 rep_idx,
                                            f64 *SDSGE_RESTRICT scratch,
                                            f64 *SDSGE_RESTRICT out) {
  const sdsge_shock_table *t = &entry->table;
  const f64 inv_dz = sdsge_shock_table_inv_dz(t);
  const i64 n = plan->T * entry->width;
  f64 *SDSGE_RESTRICT v = scratch;
  sdsge_philox_state st;

  sdsge_shock_seed(&st, entry, rep_idx, 0);
  sdsge_philox_standard_normal_fill(&st, n, v);
  for (i64 i = 0; i < n; ++i) {
    v[i] = sdsge_shock_table_lookup(t, v[i], inv_dz);
  }
  sdsge_shock_apply_affine(plan, entry, v, v + n, out);
}

/* Indexed by `native_shock`, in enum order. Draws only: what a family spends is
 * stated in `sdsge_shock_entry_arena_size`, which no caller of this table reads
 * and which runs once per entry at plan time rather than per replication. */
static const sdsge_shock_draw_fn SDSGE_SHOCK_DRAW[] = {
    [SDSGE_SHOCK_NORMAL] = sdsge_shock_draw_normal,
    [SDSGE_SHOCK_UNIFORM] = sdsge_shock_draw_uniform,
    [SDSGE_SHOCK_STUDENT_T] = sdsge_shock_draw_student_t,
    [SDSGE_SHOCK_EXPONENTIAL] = sdsge_shock_draw_exponential,
    [SDSGE_SHOCK_GAMMA] = sdsge_shock_draw_gamma,
    [SDSGE_SHOCK_BETA] = sdsge_shock_draw_beta,
    [SDSGE_SHOCK_TABLE_CONTINUOUS] = sdsge_shock_draw_table_continuous,
    [SDSGE_SHOCK_TABLE_DISCRETE] = sdsge_shock_draw_table_discrete,
};

static void sdsge_shock_apply_path(const sdsge_shock_plan *plan,
                                   const sdsge_shock_entry *entry,
                                   f64 *SDSGE_RESTRICT out) {
  const i64 n_exog = plan->n_exog;
  const i64 width = entry->width;
  const f64 shock_scale = plan->shock_scale;

  for (i64 t = 0; t < plan->T; ++t) {
    for (i64 j = 0; j < width; ++j) {
      out[t * n_exog + entry->columns[j]] =
          shock_scale * entry->path[t * width + j];
    }
  }
}

/* --- entry points --------------------------------------------------------- */

arena_size sdsge_shock_entry_arena_size(const native_shock family,
                                        const i64 width, const i64 T) {
  /* The affine stage, used only past width 1. */
  const i64 arena = width > 1 ? T * width : 0;
  switch (family) {
  case SDSGE_SHOCK_PATH:
    /* A path is read from `path` and needs no scratch. */
    return make_sizer(0, 0);
  case SDSGE_SHOCK_NORMAL:
  /* Tables go through the Gaussion core, scratch reserved as needed for it */
  case SDSGE_SHOCK_TABLE_CONTINUOUS:
  case SDSGE_SHOCK_TABLE_DISCRETE:
    return make_sizer(T * width + arena, 0);
  case SDSGE_SHOCK_UNIFORM:
    /* Transformed one draw at a time into `out`, staging nothing. */
    return make_sizer(0, 0);
  case SDSGE_SHOCK_STUDENT_T:
    /* The Gaussian core, plus the chi-square it is divided by. */
    return make_sizer(T * (width + 1) + arena, 0);

  case SDSGE_SHOCK_EXPONENTIAL:
  case SDSGE_SHOCK_GAMMA:
  case SDSGE_SHOCK_BETA:
    return make_sizer(T, 0);
  }
}

arena_size sdsge_shock_plan_arena_size(const sdsge_shock_plan *plan) {
  arena_size total = make_sizer(0, 0);

  for (i64 i = 0; i < plan->n_entries; ++i) {
    const sdsge_shock_entry *entry = &plan->entries[i];
    total = sdsge_max_arena(total, sdsge_shock_entry_arena_size(
                                       entry->family, entry->width, plan->T));
  }
  return total;
}

void sdsge_shock_draw(const sdsge_shock_plan *plan, const i64 rep_idx,
                      f64 *SDSGE_RESTRICT scratch, f64 *SDSGE_RESTRICT out) {
  for (i64 i = 0; i < plan->n_entries; ++i) {
    const sdsge_shock_entry *entry = &plan->entries[i];

    if (entry->family == SDSGE_SHOCK_PATH) {
      sdsge_shock_apply_path(plan, entry, out);
      continue;
    }
    SDSGE_SHOCK_DRAW[entry->family](plan, entry, rep_idx, scratch, out);
  }
}
