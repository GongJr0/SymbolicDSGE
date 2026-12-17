/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_MC_ESTIM_STEP_H
#define SDSGE_MC_ESTIM_STEP_H

#include "../_common/sdsge_common.h"
#include "../estimation/estimation.h"

typedef struct {
  sdsge_obj_ctx tmpl;
  sdsge_estimation_options opt;
  const f64 *theta0;
  i64 ny;
  i64 n_par;
} sdsge_mc_estim_step_ctx;

int sdsge_mc_estim_runner(const i64 rep_idx, f64 *SDSGE_RESTRICT float_in_work,
                          f64 *SDSGE_RESTRICT float_out,
                          i64 *SDSGE_RESTRICT int_work,
                          i64 *SDSGE_RESTRICT int_out, const void *ctx_ptr);

#endif // !SDSGE_MC_ESTIM_STEP_H
