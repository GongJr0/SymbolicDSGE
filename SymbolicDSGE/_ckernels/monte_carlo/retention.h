/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_MC_RETENTION_H
#define SDSGE_MC_RETENTION_H

#include "../_common/sdsge_common.h"

/* A step retaining ``n_retain`` of ``n_rep`` replications keeps the evenly
 * spaced ``r_k = floor(k * (n_rep - 1) / (n_retain - 1))`` for
 * ``k < n_retain``, and replication 0 alone when ``n_retain`` is 1.
 * ``n_retain`` is resolved: ``0 <= n_retain <= n_rep``. */
static inline i64 sdsge_mc_retained_rep(const i64 k, const i64 n_retain,
                                        const i64 n_rep) {
  if (n_retain == 1) {
    return 0;
  }
  return k * (n_rep - 1) / (n_retain - 1);
}

/* Number of retained replications below ``rep_idx``, which is the index of
 * the first one at or after it. */
static inline i64 sdsge_mc_retained_below(const i64 rep_idx, const i64 n_retain,
                                          const i64 n_rep) {
  if (n_retain == 0) {
    return 0;
  }
  if (n_retain == 1) {
    return rep_idx > 0 ? 1 : 0;
  }
  return min_i64(n_retain,
                 (rep_idx * (n_retain - 1) + n_rep - 2) / (n_rep - 1));
}

#endif
