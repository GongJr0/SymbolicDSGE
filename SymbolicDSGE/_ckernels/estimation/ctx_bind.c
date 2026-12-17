/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "ctx_bind.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_complex.h"
#include "../core/klein_solve.h"
#include "../core/pencil.h"
#include "../kalman/extended.h"
#include "../kalman/linear.h"
#include "../kalman/unscented.h"
#include "estimation.h"
#include <stddef.h>

static inline const f64 *sdsge_cov_ptr(const sdsge_cov_build *cb) {
  return cb->spec.is_constant ? cb->spec.constant : cb->out;
}

/* The K a build reserves for: 0 when the spec is constant. */
static inline i64 sdsge_cov_build_k(const sdsge_cov_spec *sp) {
  return sp->is_constant ? 0 : sp->K;
}

/* Covariance build: out(K*K), corr(K*K), std(K). */
static arena_size sdsge_cov_build_size(i64 K) {
  return make_sizer(2 * K * K + K, 0);
}
static void sdsge_bind_cov_build(sdsge_cov_build *cb, f64 *f) {
  if (cb->spec.is_constant) {
    cb->out = NULL;
    cb->corr = NULL;
    cb->std = NULL;
    return;
  }
  const i64 K = cb->spec.K;
  cb->out = f;
  cb->corr = f + K * K;
  cb->std = f + 2 * K * K;
}

/* Base: params(n_par) and the Q and R builds. The bind places the objective
 * arena and the optimizer work behind them. */
static arena_size sdsge_obj_base_size(i64 n_par, i64 kq, i64 kr) {
  return add_arena(make_sizer(n_par, 0), add_arena(sdsge_cov_build_size(kq),
                                                   sdsge_cov_build_size(kr)));
}
static void sdsge_bind_obj_base(sdsge_obj_common *b, i64 n_par, arena_size obj,
                                arena_size work, f64 *f, i64 *i) {
  b->params = f;
  f += n_par;
  sdsge_bind_cov_build(&b->q, f);
  f += sdsge_cov_build_size(sdsge_cov_build_k(&b->q.spec)).n_float;
  sdsge_bind_cov_build(&b->r, f);
  f += sdsge_cov_build_size(sdsge_cov_build_k(&b->r.spec)).n_float;
  b->arena = f;
  b->iarena = i;

  b->work = work.n_float ? f + obj.n_float : NULL;
  b->iwork = work.n_int ? i + obj.n_int : NULL;
}

static arena_size sdsge_solve1_outputs_size(i64 nv, i64 ns, i64 nc, i64 ne,
                                            i64 nd) {
  return make_sizer(6 * nd * nd + 2 * nd + nv + 4 * nv * nv + 2 * nv * ne +
                        nc * ns + ns * ns,
                    nv);
}
static void sdsge_bind_solve1_outputs(sdsge_solve1 *o, const klein_spec *sp,
                                      i64 nd, f64 *f, i64 *i) {
  const i64 nv = sp->n_var, ns = sp->n_state, nc = sp->n_ctrl, ne = sp->n_exog;
  o->s = (c128 *)f;
  f += 2 * nd * nd;
  o->t = (c128 *)f;
  f += 2 * nd * nd;
  o->z = (c128 *)f;
  f += 2 * nd * nd;
  o->eig = (c128 *)f;
  f += 2 * nd;
  o->ss = f;
  f += nv;
  o->a_real = f;
  f += nv * nv;
  o->b_real = f;
  f += nv * nv;
  o->c_real = f;
  f += nv * nv;
  o->d_real = f;
  f += nv * ne;
  o->f = nc ? f : NULL;
  f += nc * ns;
  o->p = f;
  f += ns * ns;
  o->A = f;
  f += nv * nv;
  o->B = f;
  o->order = i;
}

static arena_size sdsge_solve2_outputs_size(i64 nv, i64 ns, i64 nc, i64 ne) {
  const i64 n2 = 3 * nv + ne;
  return make_sizer(nv * n2 * n2 + ns * ne + nc * ns * ns + ns * ns * ns +
                        nc * ns * ne + ns * ns * ne + nc * ne * ne +
                        ns * ne * ne + nc + ns,
                    0);
}
static void sdsge_bind_solve2_outputs(sdsge_solve2 *o, const klein_spec *sp,
                                      f64 *f) {
  const i64 nv = sp->n_var, ns = sp->n_state, nc = sp->n_ctrl, ne = sp->n_exog;
  const i64 n2 = 3 * nv + ne;
  o->f_xx = f;
  f += nv * n2 * n2;
  o->bx = f;
  f += ns * ne;
  o->gxx = f;
  f += nc * ns * ns;
  o->hxx = f;
  f += ns * ns * ns;
  o->gxu = f;
  f += nc * ns * ne;
  o->hxu = f;
  f += ns * ns * ne;
  o->guu = f;
  f += nc * ne * ne;
  o->huu = f;
  f += ns * ne * ne;
  o->gss = f;
  f += nc;
  o->hss = f;
}

/* Linear mode: solve1, then C(n_obs*n_var), d(n_obs), x0(n_var), and a derived
 * P0(n_var*n_var). */
static arena_size sdsge_linear_ctx_size(i64 nv, i64 ns, i64 nc, i64 ne, i64 no,
                                        i64 nd, int derive_P0) {
  const i64 p0 = derive_P0 ? nv * nv : 0;
  return add_arena(sdsge_solve1_outputs_size(nv, ns, nc, ne, nd),
                   make_sizer(no * nv + no + nv + p0, 0));
}
static void sdsge_bind_linear_ctx(sdsge_linear_ctx *c, i64 nd, f64 *f, i64 *i) {
  sdsge_obj_common *b = &c->base;
  sdsge_solve1 *o = &c->solve_out;
  const klein_spec *sp = &c->solve_ctx;
  kf_inputs *in = &c->kf_ctx;
  const i64 n = in->n, m = in->m;

  sdsge_bind_solve1_outputs(o, sp, nd, f, i);
  f += sdsge_solve1_outputs_size(sp->n_var, sp->n_state, sp->n_ctrl, sp->n_exog,
                                 nd)
           .n_float;
  in->C = f;
  f += m * n;
  in->d = f;
  f += m;
  in->x0 = f;
  if (b->derive_P0) {
    in->P0 = f + n;
  }

  c->solve_ctx.params = b->params;
  in->A = o->A;
  in->B = o->B;
  in->steady_state = o->ss;
  in->Q = sdsge_cov_ptr(&b->q);
  in->R = sdsge_cov_ptr(&b->r);
}

/* Extended mode: solve1, then x0(n_var) and a derived P0(n_var*n_var). */
static arena_size sdsge_extended_ctx_size(i64 nv, i64 ns, i64 nc, i64 ne,
                                          i64 nd, int derive_P0) {
  const i64 p0 = derive_P0 ? nv * nv : 0;
  return add_arena(sdsge_solve1_outputs_size(nv, ns, nc, ne, nd),
                   make_sizer(nv + p0, 0));
}
static void sdsge_bind_extended_ctx(sdsge_extended_ctx *c, i64 nd, f64 *f,
                                    i64 *i) {
  sdsge_obj_common *b = &c->base;
  sdsge_solve1 *o = &c->solve_out;
  const klein_spec *sp = &c->solve_ctx;
  ekf_inputs *in = &c->ekf_ctx;
  const i64 n = in->n;

  sdsge_bind_solve1_outputs(o, sp, nd, f, i);
  f += sdsge_solve1_outputs_size(sp->n_var, sp->n_state, sp->n_ctrl, sp->n_exog,
                                 nd)
           .n_float;
  in->x0 = f;
  if (b->derive_P0) {
    in->P0 = f + n;
  }

  c->solve_ctx.params = b->params;
  in->A = o->A;
  in->B = o->B;
  in->calib_params = b->params;
  in->steady_state = o->ss;
  in->Q = sdsge_cov_ptr(&b->q);
  in->R = sdsge_cov_ptr(&b->r);
}

/* Unscented mode: solve1, solve2, then z0(2*n_state) and a derived
 * P0(2*n_state squared). */
static arena_size sdsge_unscented_ctx_size(i64 nv, i64 ns, i64 nc, i64 ne,
                                           i64 nd, int derive_P0) {
  const i64 nz = 2 * ns;
  const i64 p0 = derive_P0 ? nz * nz : 0;
  return add_arena(add_arena(sdsge_solve1_outputs_size(nv, ns, nc, ne, nd),
                             sdsge_solve2_outputs_size(nv, ns, nc, ne)),
                   make_sizer(nz + p0, 0));
}
static void sdsge_bind_unscented_ctx(sdsge_unscented_ctx *c, i64 nd, f64 *f,
                                     i64 *i) {
  sdsge_obj_common *b = &c->base;
  sdsge_solve1 *o1 = &c->solve1_out;
  sdsge_solve2 *o2 = &c->solve2_out;
  ukf_inputs *in = &c->ukf_ctx;
  const klein_spec *sp = &c->solve_ctx.first;
  const i64 nz = 2 * in->n_state;

  sdsge_bind_solve1_outputs(o1, sp, nd, f, i);
  f += sdsge_solve1_outputs_size(sp->n_var, sp->n_state, sp->n_ctrl, sp->n_exog,
                                 nd)
           .n_float;
  sdsge_bind_solve2_outputs(o2, sp, f);
  f += sdsge_solve2_outputs_size(sp->n_var, sp->n_state, sp->n_ctrl, sp->n_exog)
           .n_float;
  in->z0 = f;
  if (b->derive_P0) {
    in->P0 = f + nz;
  }

  c->solve_ctx.first.params = b->params;
  c->solve_ctx.Q = sdsge_cov_ptr(&b->q);
  in->hx = o1->p;
  in->gx = o1->f;
  in->bu = o1->B;
  in->hxx = o2->hxx;
  in->gxx = o2->gxx;
  in->hxu = o2->hxu;
  in->gxu = o2->gxu;
  in->huu = o2->huu;
  in->guu = o2->guu;
  in->hss = o2->hss;
  in->gss = o2->gss;
  in->steady_state = o1->ss;
  in->params = b->params;
  in->Q = sdsge_cov_ptr(&b->q);
  in->R = sdsge_cov_ptr(&b->r);
}

static arena_size sdsge_obj_mode_arena_size(sdsge_filter_mode mode, i64 nv,
                                            i64 ns, i64 nc, i64 npar, i64 ne,
                                            i64 no, i64 nd) {
  switch (mode) {
  case FILTER_LINEAR:
    return sdsge_linear_obj_arena_size(nv, ns, nc, npar, ne, no, nd);
  case FILTER_EXTENDED:
    return sdsge_extended_obj_arena_size(nv, ns, nc, npar, ne, no, nd);
  case FILTER_UNSCENTED:
    return sdsge_unscented_obj_arena_size(nv, ns, nc, npar, ne, no, nd);
  }
}

static arena_size sdsge_obj_mode_ctx_size(sdsge_filter_mode mode, i64 nv,
                                          i64 ns, i64 nc, i64 ne, i64 no,
                                          i64 nd, int derive_P0) {
  switch (mode) {
  case FILTER_LINEAR:
    return sdsge_linear_ctx_size(nv, ns, nc, ne, no, nd, derive_P0);
  case FILTER_EXTENDED:
    return sdsge_extended_ctx_size(nv, ns, nc, ne, nd, derive_P0);
  case FILTER_UNSCENTED:
    return sdsge_unscented_ctx_size(nv, ns, nc, ne, nd, derive_P0);
  }
}

arena_size sdsge_obj_block_size(sdsge_filter_mode mode, i64 n_var, i64 n_state,
                                i64 n_ctrl, i64 n_exog, i64 n_par, i64 n_obs,
                                i64 nd, int q_constant, int r_constant,
                                int derive_P0) {
  const arena_size base = sdsge_obj_base_size(n_par, q_constant ? 0 : n_exog,
                                              r_constant ? 0 : n_obs);
  const arena_size obj = sdsge_obj_mode_arena_size(mode, n_var, n_state, n_ctrl,
                                                   n_par, n_exog, n_obs, nd);
  const arena_size tail = sdsge_obj_mode_ctx_size(mode, n_var, n_state, n_ctrl,
                                                  n_exog, n_obs, nd, derive_P0);
  return add_arena(add_arena(base, obj), tail);
}

static const klein_spec *sdsge_obj_klein(const sdsge_obj_ctx *ctx,
                                         sdsge_filter_mode mode) {
  switch (mode) {
  case FILTER_LINEAR:
    return &ctx->linear.solve_ctx;
  case FILTER_EXTENDED:
    return &ctx->extended.solve_ctx;
  case FILTER_UNSCENTED:
    return &ctx->unscented.solve_ctx.first;
  }
}

void sdsge_obj_ctx_bind(sdsge_obj_ctx *ctx, sdsge_filter_mode mode,
                        const sdsge_estimation_options *opt,
                        f64 *SDSGE_RESTRICT fblock,
                        i64 *SDSGE_RESTRICT iblock) {
  sdsge_obj_common *b = (sdsge_obj_common *)ctx;
  const klein_spec *sp = sdsge_obj_klein(ctx, mode);
  const i64 npar = sp->n_par;
  const i64 nd = sdsge_pencil_dim(sp->incidence, sp->n_var);

  const arena_size obj =
      sdsge_obj_mode_arena_size(mode, sp->n_var, sp->n_state, sp->n_ctrl, npar,
                                sp->n_exog, b->r.spec.K, nd);
  arena_size work = make_sizer(0, 0);
  if (opt) {
    i64 lmax, kmax;
    sdsge_lk_max_dims(&b->q.spec, &b->r.spec, &lmax, &kmax);
    work = sdsge_run_estimation_work_size(opt->method, opt->optim.m,
                                          opt->compute_cov, b->pmap.n_theta,
                                          lmax, kmax);
  }

  sdsge_bind_obj_base(b, npar, obj, work, fblock, iblock);
  const arena_size base = add_arena(
      add_arena(sdsge_obj_base_size(npar, sdsge_cov_build_k(&b->q.spec),
                                    sdsge_cov_build_k(&b->r.spec)),
                obj),
      work);
  fblock += base.n_float;
  iblock += base.n_int;

  switch (mode) {
  case FILTER_LINEAR:
    sdsge_bind_linear_ctx(&ctx->linear, nd, fblock, iblock);
    break;
  case FILTER_EXTENDED:
    sdsge_bind_extended_ctx(&ctx->extended, nd, fblock, iblock);
    break;
  case FILTER_UNSCENTED:
    sdsge_bind_unscented_ctx(&ctx->unscented, nd, fblock, iblock);
    break;
  }
}
