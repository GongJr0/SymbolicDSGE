/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "estimation.h"
#include "../_common/sdsge_common.h"
#include "../estimation/ctx_bind.h"
#include "../estimation/estimation.h"
#include "layout.h"
#include <string.h>

static void sdsge_mc_estim_bind_y(sdsge_obj_ctx *c, sdsge_filter_mode mode,
                                  const f64 *y) {
  switch (mode) {
  case FILTER_LINEAR:
    c->linear.kf_ctx.y = y;
    break;
  case FILTER_EXTENDED:
    c->extended.ekf_ctx.y = y;
    break;
  case FILTER_UNSCENTED:
    c->unscented.ukf_ctx.obs = y;
    break;
  }
}

int sdsge_mc_estim_runner(const i64 rep_idx, f64 *SDSGE_RESTRICT float_in_work,
                          f64 *SDSGE_RESTRICT float_out,
                          i64 *SDSGE_RESTRICT int_work,
                          i64 *SDSGE_RESTRICT int_out, const void *ctx_ptr) {
  const sdsge_mc_estim_step_ctx *ctx = ctx_ptr;
  const sdsge_estimation_options *opt = &ctx->opt;
  (void)rep_idx;

  sdsge_obj_ctx c = ctx->tmpl;
  sdsge_obj_common *b = (sdsge_obj_common *)&c;
  const i64 n_theta = b->pmap.n_theta;
  const arena_offset ooff = sdsge_mc_estim_step_output_arena_offset(n_theta);

  sdsge_obj_ctx_bind(&c, opt->filter_mode, opt,
                     float_in_work + ctx->ny + n_theta, int_work);
  sdsge_mc_estim_bind_y(&c, opt->filter_mode, float_in_work);
  sdsge_init_params(b->params, b->pmap.base_params, ctx->n_par);

  f64 *theta = float_in_work + ctx->ny;
  memcpy(theta, ctx->theta0, (size_t)n_theta * sizeof(f64));

  sdsge_estimation_result res;
  res.params = float_out;
  res.vcov = float_out + ooff.foffset[0];
  sdsge_run_estimation(&c, n_theta, theta, opt, &res);

  int_out[0] = res.base.nfev;
  int_out[ooff.ioffset[0]] = res.base.nit;
  int_out[ooff.ioffset[1]] = res.cov_status;
  int_out[ooff.ioffset[2]] = b->bk_violations;

  float_out[ooff.foffset[1]] = -res.base.fun;
  float_out[ooff.foffset[2]] =
      opt->has_priors ? sdsge_logprior_at(b, theta) : 0.0;
  return res.base.status;
}
