/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_MC_LAYOUT_H
#define SDSGE_MC_LAYOUT_H

#include "../_common/sdsge_common.h"
#include "../estimation/estimation.h"

/* from core_steps.h */
/* Source passthrough. ``input`` is the bound (n, p) source span in the input
 * arena, copied straight to the output so one field of a producer can be
 * retained on its own rather than the producer's whole output block. */
arena_size sdsge_passthrough_arena_size(i64 n, i64 p);
arena_offset sdsge_passthrough_arena_offset(i64 n, i64 p);
/* Raw model-data materialization. ``*_batched`` selects input[rep_idx] from
 * a leading replication axis; otherwise the same input span is copied each
 * time. Either input/output pair may be NULL when its element count is
 * zero. */
arena_size sdsge_raw_model_data_output_arena_size(i64 n_states, i64 n_shocks,
                                                  i64 n_observables);
arena_offset sdsge_raw_model_data_output_arena_offset(i64 n_states,
                                                      i64 n_shocks,
                                                      i64 n_observables);
/* ``input`` is [A(n,n), B(n,k), x0(n), shock(T,k), params(n_par)]. ``simout``
 * is [states(T,n), shocks(T,k), observables(T,m)], and ``m`` is zero when the
 * step was built without observables, which drops the trailing block. */
arena_size sdsge_simulate_order1_arena_size(i64 n, i64 k, i64 T, i64 n_par);
arena_offset sdsge_simulate_order1_arena_offset(i64 n, i64 k, i64 T, i64 n_par);
arena_size sdsge_simulate_order1_output_arena_size(i64 n, i64 k, i64 T, i64 m);
arena_offset sdsge_simulate_order1_output_arena_offset(i64 n, i64 k, i64 T,
                                                       i64 m);
/* ``input`` is [hx(nx,nx), gx(ny,nx), bu(nx+ny,n_exog), hxx(nx,nx,nx),
 * gxx(ny,nx,nx), hxu(nx,nx,n_exog), gxu(ny,nx,n_exog), huu(nx,n_exog,n_exog),
 * guu(ny,n_exog,n_exog), hss(nx), gss(ny), steady_state(nx+ny), x0(nx),
 * shock(T,n_exog), params(n_par), scratch]. ``simout`` matches the first-order
 * layout above, over ``nx+ny`` variables.
 *
 * ``bu`` spans every variable, not just the states: a control responds to an
 * innovation contemporaneously, which is why the first-order layout above it
 * carries the whole loading too. */
arena_size sdsge_simulate_order2_arena_size(i64 n_state, i64 n_var, i64 n_exog,
                                            i64 T, i64 n_par);
arena_offset sdsge_simulate_order2_arena_offset(i64 n_state, i64 n_var,
                                                i64 n_exog, i64 T, i64 n_par);
arena_size sdsge_simulate_order2_output_arena_size(i64 n_var, i64 n_exog, i64 T,
                                                   i64 m);
arena_offset sdsge_simulate_order2_output_arena_offset(i64 n_var, i64 n_exog,
                                                       i64 T, i64 m);
/* Linear filter input is [A(n,n), B(n,k), C(m,n), d(m), Q(k,k), R(m,m),
 * y(T,m), x0(n), P0(n,n)]. Output follows FilterRawResult field order:
 * [x_pred, x_filt, P_pred, P_filt, y_pred, y_filt, innov, std_innov, S,
 * eps_hat, loglik]. */
arena_size sdsge_filter_linear_input_arena_size(i64 n, i64 m, i64 k, i64 T);
arena_offset sdsge_filter_linear_input_arena_offset(i64 n, i64 m, i64 k, i64 T);
arena_size sdsge_filter_linear_output_arena_size(i64 n, i64 m, i64 k, i64 T);
arena_offset sdsge_filter_linear_output_arena_offset(i64 n, i64 m, i64 k,
                                                     i64 T);
arena_size sdsge_smoother_linear_input_arena_size(i64 n, i64 m, i64 k, i64 T);
arena_offset sdsge_smoother_linear_input_arena_offset(i64 n, i64 m, i64 k,
                                                      i64 T);
arena_size sdsge_smoother_linear_output_arena_size(i64 n, i64 m, i64 k, i64 T);
arena_offset sdsge_smoother_linear_output_arena_offset(i64 n, i64 m, i64 k,
                                                       i64 T);
/* Extended filter input is [A(n,n), B(n,k), params(n_par), Q(k,k), R(m,m),
 * y(T,m), x0(n), P0(n,n)]. Output has the linear filter layout. */
arena_size sdsge_filter_extended_input_arena_size(i64 n, i64 m, i64 k, i64 T,
                                                  i64 n_par);
arena_offset sdsge_filter_extended_input_arena_offset(i64 n, i64 m, i64 k,
                                                      i64 T, i64 n_par);
arena_size sdsge_filter_extended_output_arena_size(i64 n, i64 m, i64 k, i64 T);
arena_offset sdsge_filter_extended_output_arena_offset(i64 n, i64 m, i64 k,
                                                       i64 T);
arena_size sdsge_smoother_extended_input_arena_size(i64 n, i64 m, i64 k, i64 T,
                                                    i64 n_par);
arena_offset sdsge_smoother_extended_input_arena_offset(i64 n, i64 m, i64 k,
                                                        i64 T, i64 n_par);
arena_size sdsge_smoother_extended_output_arena_size(i64 n, i64 m, i64 k,
                                                     i64 T);
arena_offset sdsge_smoother_extended_output_arena_offset(i64 n, i64 m, i64 k,
                                                         i64 T);

/* Unscented input is [hx(ns,ns), gx(nc,ns), bu(ns+nc,ne), hxx(ns,ns,ns),
 * gxx(nc,ns,ns), hxu(ns,ns,ne), gxu(nc,ns,ne), huu(ns,ne,ne), guu(nc,ne,ne),
 * hss(ns), gss(nc), steady_state(ns+nc), params(n_par), Q(ne,ne), R(no,no),
 * obs(T,no), z0(2*ns), P0(2*ns,2*ns)]. As in the second-order simulate, ``bu``
 * spans every variable rather than the states alone. Output follows the
 * one-shot UKF result layout in kalman/unscented.h. */
arena_size sdsge_filter_unscented_input_arena_size(i64 n_state, i64 n_ctrl,
                                                   i64 n_exog, i64 n_obs, i64 T,
                                                   i64 n_par);
arena_offset sdsge_filter_unscented_input_arena_offset(i64 n_state, i64 n_ctrl,
                                                       i64 n_exog, i64 n_obs,
                                                       i64 T, i64 n_par);
arena_size sdsge_filter_unscented_output_arena_size(i64 n_state, i64 n_ctrl,
                                                    i64 n_exog, i64 n_obs,
                                                    i64 T);
arena_offset sdsge_filter_unscented_output_arena_offset(i64 n_state, i64 n_ctrl,
                                                        i64 n_exog, i64 n_obs,
                                                        i64 T);
arena_size sdsge_smoother_unscented_input_arena_size(i64 n_state, i64 n_ctrl,
                                                     i64 n_exog, i64 n_obs,
                                                     i64 T, i64 n_par);
arena_offset sdsge_smoother_unscented_input_arena_offset(i64 n_state,
                                                         i64 n_ctrl, i64 n_exog,
                                                         i64 n_obs, i64 T,
                                                         i64 n_par);
arena_size sdsge_smoother_unscented_output_arena_size(i64 n_state, i64 n_ctrl,
                                                      i64 n_exog, i64 n_obs,
                                                      i64 T);
arena_offset sdsge_smoother_unscented_output_arena_offset(i64 n_state,
                                                          i64 n_ctrl,
                                                          i64 n_exog, i64 n_obs,
                                                          i64 T);

/* from tests.h */
/* A diagnostic stages its data, then hands the `diag` kernels one work block.
 * Integer input lanes stay empty unless needed as part of work. */

/* [data(n,q), work]. The wald kinds over an (n,q) sample, and ljung_box and
 * jarque_bera over an (n,1) series whose work may be empty. */
arena_offset sdsge_mc_diag_sample_arena_offset(i64 n, i64 q, arena_size work);
arena_size sdsge_mc_diag_sample_arena_size(i64 n, i64 q, arena_size work);

/* Diagnostics only write the test statictic into the float lane. */
arena_offset sdsge_mc_diag_output_arena_offset(void);
arena_size sdsge_mc_diag_output_arena_size(void);

/* [y(n), X(n,m), work]. breusch_godfrey, chow, cusum and cusumsq, over the
 * design width each of them names differently. */
arena_offset sdsge_mc_diag_design_arena_offset(i64 n, i64 m, arena_size work);
arena_size sdsge_mc_diag_design_arena_size(i64 n, i64 m, arena_size work);

/* [eps(n), X(n,k), X_aug(n,k+1), work]. breusch_pagan alone, which builds the
 * augmented design in the arena rather than receiving it staged. */
arena_offset sdsge_mc_diag_augmented_arena_offset(i64 n, i64 k,
                                                  arena_size work);
arena_size sdsge_mc_diag_augmented_arena_size(i64 n, i64 k, arena_size work);

/* from regression.h */
/* Regression kinds, as the arena sees them. Data, not a status: the value
 * selects how much scratch a kind asks for and whether it reports a standard
 * error. */
typedef enum {
  SDSGE_MC_REGRESSION_OLS = 0,
  SDSGE_MC_REGRESSION_RIDGE,
  SDSGE_MC_REGRESSION_RIDGE_GS,
  SDSGE_MC_REGRESSION_LASSO,
  SDSGE_MC_REGRESSION_LASSO_GS,
  SDSGE_MC_REGRESSION_ELASTIC_NET,
  SDSGE_MC_REGRESSION_ELASTIC_NET_GS,
} sdsge_mc_regression_kind;

/* Every regression arena is [X(n,p), y(n), scratch] and an int lane the fit
 * takes whole. ``p`` is the design width after optional intercept
 * augmentation. ``intercept``, ``n_alpha`` and ``max_iter`` are read by the
 * kinds that need them and ignored by the rest. */
arena_offset sdsge_mc_regression_arena_offset(i64 kind, i64 n, i64 p,
                                              int intercept, i64 n_alpha,
                                              i64 max_iter);
arena_size sdsge_mc_regression_arena_size(i64 kind, i64 n, i64 p, int intercept,
                                          i64 n_alpha, i64 max_iter);

/* Output is [coef(p), ssr, sst, se(p)]. ``se`` is empty for all non-OLS kinds.
 */
arena_offset sdsge_mc_regression_output_arena_offset(i64 kind, i64 p);
arena_size sdsge_mc_regression_output_arena_size(i64 kind, i64 p);

/* from transforms.h */
/* Transform kinds, as the arena sees them. Data, not a status: the value only
 * selects how much scratch a kind asks for. */
typedef enum {
  SDSGE_MC_TRANSFORM_STANDARDIZE = 0,
  SDSGE_MC_TRANSFORM_LOG,
  SDSGE_MC_TRANSFORM_LOG_DIFF,
  SDSGE_MC_TRANSFORM_DIFF,
  SDSGE_MC_TRANSFORM_ROLLING_MEAN,
  SDSGE_MC_TRANSFORM_ROLLING_VAR,
  SDSGE_MC_TRANSFORM_ROLLING_STD,
} sdsge_mc_transform_kind;

/* Every transform arena is [input(n,p), scratch], and the output is written to
 * a lane of its own. One layout serves them all because only the scratch width
 * varies, and that width is named nowhere but `layout.c`.
 *
 * Scratch by kind: standardize 2p, log none, log_diff p, diff order*p,
 * rolling_mean p, rolling_var 2p, rolling_std 2p. */
arena_offset sdsge_mc_transform_arena_offset(i64 kind, i64 n, i64 p, i64 order,
                                             i64 window);
arena_size sdsge_mc_transform_arena_size(i64 kind, i64 n, i64 p, i64 order,
                                         i64 window);

/* The rows a transform writes from an n-row input.
 *
 * Rows by kind: standardize n, log n, log_diff n-1, diff n-order, rolling_mean,
 * rolling_var and rolling_std n-window+1. */
i64 sdsge_mc_transform_output_rows(i64 kind, i64 n, i64 order, i64 window);

/* Every transform output is [payload(rows, p)] on the float lane. A kind's
 * rows are rresolved through `sdsge_mc_transform_output_rows` above.
 * `passthrough` carries its source's, and a custom transform declares its own.
 */
arena_offset sdsge_mc_transform_output_arena_offset(i64 rows, i64 p);

/* estimation.c */
arena_offset sdsge_mc_estim_step_input_arena_offset(
    sdsge_filter_mode mode, i64 n_var, i64 n_state, i64 n_ctrl, i64 n_exog,
    i64 n_par, i64 n_obs, i64 nd, i64 n_theta, i64 T, i64 L, i64 K,
    int q_constant, int r_constant, int derive_P0,
    sdsge_estimation_method method, i64 m);
arena_size sdsge_mc_estim_step_input_arena_size(
    sdsge_filter_mode mode, i64 n_var, i64 n_state, i64 n_ctrl, i64 n_exog,
    i64 n_par, i64 n_obs, i64 nd, i64 n_theta, i64 T, i64 L, i64 K,
    int q_constant, int r_constant, int derive_P0,
    sdsge_estimation_method method, i64 m);
arena_offset sdsge_mc_estim_step_output_arena_offset(i64 n_theta);
arena_size sdsge_mc_estim_step_output_arena_size(i64 n_theta);

#endif // !SDSGE_MC_LAYOUT_H
