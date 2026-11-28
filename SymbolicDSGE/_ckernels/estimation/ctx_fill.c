#include "ctx_fill.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_complex.h"
#include "../core/klein_solve.h"
#include "../core/pencil.h"
#include "../kalman/extended.h"
#include "../kalman/linear.h"
#include "../kalman/unscented.h"
#include "estimation.h"

static inline const f64 *sdsge_cov_ptr(const sdsge_cov_build *cb) {
  return cb->spec.is_constant ? cb->spec.constant : cb->out;
}

/* Covariance build: out(K*K), corr(K*K), std(K). A constant spec builds
 * nothing. */
static arena_size sdsge_cov_build_size(const sdsge_cov_build *cb) {
  const i64 K = cb->spec.is_constant ? 0 : cb->spec.K;
  return make_sizer(2 * K * K + K, 0);
}
static void sdsge_fill_cov_build(sdsge_cov_build *cb, f64 *f) {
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

/* Base: params(n_par), the Q and R builds, the objective arena, then the
 * optimizer work. `obj` and `work` are sized by the caller */
static arena_size sdsge_obj_base_size(const sdsge_obj_common *b, i64 n_par,
                                      arena_size obj, arena_size work) {
  const arena_size covs =
      add_arena(sdsge_cov_build_size(&b->q), sdsge_cov_build_size(&b->r));
  return add_arena(add_arena(make_sizer(n_par, 0), covs), add_arena(obj, work));
}
static void sdsge_fill_obj_base(sdsge_obj_common *b, i64 n_par, arena_size obj,
                                arena_size work, f64 *f, i64 *i) {
  b->params = f;
  sdsge_init_params(b->params, b->pmap.base_params, n_par);
  f += n_par;
  sdsge_fill_cov_build(&b->q, f);
  f += sdsge_cov_build_size(&b->q).n_float;
  sdsge_fill_cov_build(&b->r, f);
  f += sdsge_cov_build_size(&b->r).n_float;
  b->arena = f;
  b->iarena = i;

  b->work = work.n_float ? f + obj.n_float : NULL;
  b->iwork = work.n_int ? i + obj.n_int : NULL;
  b->bk_violations = 0;
}

static arena_size sdsge_solve1_outputs_size(const klein_spec *sp, i64 nd) {
  const i64 nv = sp->n_var, ns = sp->n_state, nc = sp->n_ctrl, ne = sp->n_exog;
  return make_sizer(6 * nd * nd + 2 * nd + nv + 4 * nv * nv + 2 * nv * ne +
                        nc * ns + ns * ns,
                    nv);
}
static void sdsge_fill_solve1_outputs(sdsge_solve1 *o, const klein_spec *sp,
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

static arena_size sdsge_solve2_outputs_size(const klein_spec *sp) {
  const i64 nv = sp->n_var, ns = sp->n_state, nc = sp->n_ctrl, ne = sp->n_exog;
  const i64 n2 = 3 * nv + ne;
  return make_sizer(nv * n2 * n2 + ns * ne + nc * ns * ns + ns * ns * ns +
                        nc * ns * ne + ns * ns * ne + nc * ne * ne +
                        ns * ne * ne + nc + ns,
                    0);
}
static void sdsge_fill_solve2_outputs(sdsge_solve2 *o, const klein_spec *sp,
                                      f64 *f) {
  const i64 nv = sp->n_var, ns = sp->n_state, nc = sp->n_ctrl, ne = sp->n_exog;
  const i64 n2 = 3 * nv + ne;
  o->f_xx = f;
  f += nv * n2 * n2;
  o->bx = f + nv * n2 * n2;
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

/* Linear mode: solve1, then C(m*n), d(m), x0(n), and a derived P0(n*n). */
static arena_size sdsge_linear_ctx_size(const sdsge_linear_ctx *c, i64 nd) {
  const i64 n = c->kf_ctx.n, m = c->kf_ctx.m;
  const i64 p0 = c->base.derive_P0 ? n * n : 0;
  return add_arena(sdsge_solve1_outputs_size(&c->solve_ctx, nd),
                   make_sizer(m * n + m + n + p0, 0));
}
static void sdsge_fill_linear_ctx(sdsge_linear_ctx *c, i64 nd, f64 *f, i64 *i,
                                  const f64 *y) {
  sdsge_obj_common *b = &c->base;
  sdsge_solve1 *o = &c->solve_out;
  kf_inputs *in = &c->kf_ctx;
  const i64 n = in->n, m = in->m;

  sdsge_fill_solve1_outputs(o, &c->solve_ctx, nd, f, i);
  f += sdsge_solve1_outputs_size(&c->solve_ctx, nd).n_float;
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
  in->y = y;
}

/* Extended mode: solve1, then x0(n) and a derived P0(n*n). */
static arena_size sdsge_extended_ctx_size(const sdsge_extended_ctx *c, i64 nd) {
  const i64 n = c->ekf_ctx.n;
  const i64 p0 = c->base.derive_P0 ? n * n : 0;
  return add_arena(sdsge_solve1_outputs_size(&c->solve_ctx, nd),
                   make_sizer(n + p0, 0));
}
static void sdsge_fill_extended_ctx(sdsge_extended_ctx *c, i64 nd, f64 *f,
                                    i64 *i, const f64 *y) {
  sdsge_obj_common *b = &c->base;
  sdsge_solve1 *o = &c->solve_out;
  ekf_inputs *in = &c->ekf_ctx;
  const i64 n = in->n;

  sdsge_fill_solve1_outputs(o, &c->solve_ctx, nd, f, i);
  f += sdsge_solve1_outputs_size(&c->solve_ctx, nd).n_float;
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
  in->y = y;
}

/* Unscented mode: solve1, solve2, then z0(2*n_state) and a derived
 * P0(2*n_state squared). */
static arena_size sdsge_unscented_ctx_size(const sdsge_unscented_ctx *c,
                                           i64 nd) {
  const klein_spec *sp = &c->solve_ctx.first;
  const i64 nz = 2 * c->ukf_ctx.n_state;
  const i64 p0 = c->base.derive_P0 ? nz * nz : 0;
  return add_arena(add_arena(sdsge_solve1_outputs_size(sp, nd),
                             sdsge_solve2_outputs_size(sp)),
                   make_sizer(nz + p0, 0));
}
static void sdsge_fill_unscented_ctx(sdsge_unscented_ctx *c, i64 nd, f64 *f,
                                     i64 *i, const f64 *y) {
  sdsge_obj_common *b = &c->base;
  sdsge_solve1 *o1 = &c->solve1_out;
  sdsge_solve2 *o2 = &c->solve2_out;
  ukf_inputs *in = &c->ukf_ctx;
  const klein_spec *sp = &c->solve_ctx.first;
  const i64 nz = 2 * in->n_state;

  sdsge_fill_solve1_outputs(o1, sp, nd, f, i);
  f += sdsge_solve1_outputs_size(sp, nd).n_float;
  sdsge_fill_solve2_outputs(o2, sp, f);
  f += sdsge_solve2_outputs_size(sp).n_float;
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
  in->obs = y;
}

/* What the master needs before it can size or fill the base. */
typedef struct {
  i64 n_par;
  i64 nd;
  arena_size obj;
  arena_size work;
  arena_size mode;
} sdsge_obj_extents;

static sdsge_obj_extents sdsge_extents_of(const sdsge_obj_ctx *ctx,
                                          sdsge_filter_mode mode,
                                          const sdsge_estimation_options *opt) {
  sdsge_obj_extents e = {.n_par = 0};
  switch (mode) {
  case FILTER_LINEAR: {
    const sdsge_linear_ctx *c = &ctx->linear;
    const klein_spec *sp = &c->solve_ctx;
    e.n_par = sp->n_par;
    e.nd = sdsge_pencil_dim(sp->incidence, sp->n_var);
    e.obj =
        sdsge_linear_obj_arena_size(sp->n_var, sp->n_state, sp->n_ctrl,
                                    sp->n_par, sp->n_exog, c->kf_ctx.m, e.nd);
    e.mode = sdsge_linear_ctx_size(c, e.nd);
    break;
  }
  case FILTER_EXTENDED: {
    const sdsge_extended_ctx *c = &ctx->extended;
    const klein_spec *sp = &c->solve_ctx;
    e.n_par = sp->n_par;
    e.nd = sdsge_pencil_dim(sp->incidence, sp->n_var);
    e.obj = sdsge_extended_obj_arena_size(sp->n_var, sp->n_state, sp->n_ctrl,
                                          sp->n_par, sp->n_exog, c->ekf_ctx.m,
                                          e.nd);
    e.mode = sdsge_extended_ctx_size(c, e.nd);
    break;
  }
  case FILTER_UNSCENTED: {
    const sdsge_unscented_ctx *c = &ctx->unscented;
    const klein_spec *sp = &c->solve_ctx.first;
    e.n_par = sp->n_par;
    e.nd = sdsge_pencil_dim(sp->incidence, sp->n_var);
    e.obj = sdsge_unscented_obj_arena_size(sp->n_var, sp->n_state, sp->n_ctrl,
                                           sp->n_par, sp->n_exog,
                                           c->ukf_ctx.n_obs, e.nd);
    e.mode = sdsge_unscented_ctx_size(c, e.nd);
    break;
  }
  }

  if (opt) {
    const sdsge_obj_common *b = (const sdsge_obj_common *)ctx;
    i64 lmax, kmax;
    sdsge_lk_max_dims(&b->q.spec, &b->r.spec, &lmax, &kmax);
    e.work = sdsge_run_estimation_work_size(opt, b->pmap.n_theta, lmax, kmax);
  }
  return e;
}

arena_size sdsge_obj_ctx_block_size(const sdsge_obj_ctx *ctx,
                                    sdsge_filter_mode mode,
                                    const sdsge_estimation_options *opt) {
  const sdsge_obj_extents e = sdsge_extents_of(ctx, mode, opt);
  return add_arena(sdsge_obj_base_size((const sdsge_obj_common *)ctx, e.n_par,
                                       e.obj, e.work),
                   e.mode);
}

void sdsge_obj_ctx_fill(sdsge_obj_ctx *ctx, sdsge_filter_mode mode,
                        const sdsge_estimation_options *opt,
                        f64 *SDSGE_RESTRICT fblock, i64 *SDSGE_RESTRICT iblock,
                        const f64 *y) {
  const sdsge_obj_extents e = sdsge_extents_of(ctx, mode, opt);
  sdsge_obj_common *b = (sdsge_obj_common *)ctx;
  sdsge_fill_obj_base(b, e.n_par, e.obj, e.work, fblock, iblock);
  const arena_size bs = sdsge_obj_base_size(b, e.n_par, e.obj, e.work);
  fblock += bs.n_float;
  iblock += bs.n_int;

  switch (mode) {
  case FILTER_LINEAR:
    sdsge_fill_linear_ctx(&ctx->linear, e.nd, fblock, iblock, y);
    break;
  case FILTER_EXTENDED:
    sdsge_fill_extended_ctx(&ctx->extended, e.nd, fblock, iblock, y);
    break;
  case FILTER_UNSCENTED:
    sdsge_fill_unscented_ctx(&ctx->unscented, e.nd, fblock, iblock, y);
    break;
  }
}
