# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

from libc.stdint cimport int64_t
from ..core._shocks cimport sdsge_shock_plan
from ..estimation._estimation cimport (
        sdsge_obj_ctx,
        sdsge_estimation_options,
        _get_obj_ctx,
        _fill_estimation_options,
    )

cdef extern from "sdsge_common.h":
    ctypedef struct arena_size:
        int64_t n_float
        int64_t n_int


cdef extern from "runner.h":
    ctypedef int (*sdsge_mc_step_fn)(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    ctypedef struct sdsge_mc_float_input_binding:
        int64_t source_step_idx
        int64_t source_offset
        int64_t source_row_stride
        int64_t row_start
        int64_t n_rows
        const int64_t *columns
        int64_t n_columns
        int64_t target_offset
        int64_t target_row_stride
        double fill_value
        const double *static_source
        int64_t static_rep_stride
        int static_batched

    ctypedef struct sdsge_mc_step_desc:
        sdsge_mc_step_fn fn
        double *float_in_work
        int64_t *int_in_work
        double *float_live_out
        int64_t *int_live_out
        double *float_retained
        int64_t *int_retained
        int64_t n_retain
        int64_t float_in_work_worker_stride
        int64_t int_in_work_worker_stride
        int64_t float_live_out_worker_stride
        int64_t int_live_out_worker_stride
        int64_t float_retained_stride
        int64_t int_retained_stride
        const void *ctx
        const sdsge_mc_float_input_binding *float_input_bindings
        int64_t n_float_input_bindings

    ctypedef struct sdsge_mc_failure:
        int64_t rep_idx
        int64_t step_idx
        int status

    ctypedef struct sdsge_mc_runner_ctx:
        const sdsge_mc_step_desc *steps
        int64_t n_steps
        int64_t n_rep
        int64_t n_workers
        int fail_fast
        int64_t halt
        sdsge_mc_failure halt_failure
        int64_t *step_status_by_rep
        int64_t *retained_next_row_by_worker
        int profile_steps
        double *step_elapsed_s_by_worker
        int64_t *step_counts_by_worker

    int sdsge_mc_run(sdsge_mc_runner_ctx *runner) noexcept nogil
    int SDSGE_MC_RUN_OK
    int SDSGE_MC_RUN_BAD_ARG

cdef extern from "retention.h":
    int64_t sdsge_mc_retained_rep(
        int64_t k, int64_t n_retain, int64_t n_rep
    ) noexcept nogil
    int64_t sdsge_mc_retained_below(
        int64_t rep_idx, int64_t n_retain, int64_t n_rep
    ) noexcept nogil

cdef extern from "layout.h":
    arena_size sdsge_simulate_order1_arena_size(
        int64_t n,
        int64_t k,
        int64_t T,
        int64_t n_par,
    ) noexcept nogil

    arena_size sdsge_simulate_order2_arena_size(
        int64_t n_state,
        int64_t n_var,
        int64_t n_exog,
        int64_t T,
        int64_t n_par,
    ) noexcept nogil


cdef extern from "core_steps.h":
    ctypedef void (*sdsge_measurement_fn)(
        double *vars,
        double *par,
        double *out,
    ) noexcept nogil

    ctypedef void (*meas_fn)(
        const double *vars,
        const double *par,
        double *out,
    ) noexcept nogil

    ctypedef struct sdsge_mc_payload_step_ctx:
        const double *input
        int64_t n
        int input_batched

    int sdsge_mc_payload_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    ctypedef struct sdsge_mc_passthrough_step_ctx:
        int64_t n
        int64_t p

    int sdsge_mc_passthrough_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    ctypedef struct sdsge_mc_raw_model_data_step_ctx:
        const double *states_input
        const double *shocks_input
        const double *observables_input
        int states_batched
        int shocks_batched
        int observables_batched
        int64_t n_states
        int64_t n_shocks
        int64_t n_observables

    int sdsge_mc_raw_model_data_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    ctypedef struct sdsge_mc_simulate_order1_step_ctx:
        sdsge_measurement_fn measurement
        int64_t T
        int64_t n
        int64_t k
        int64_t n_par
        int64_t m
        const sdsge_shock_plan *shocks
        int64_t shock_scratch_offset

    ctypedef struct sdsge_mc_simulate_order2_step_ctx:
        sdsge_measurement_fn measurement
        int64_t T
        int64_t n_state
        int64_t n_ctrl
        int64_t n_exog
        int64_t n_par
        int64_t m
        const sdsge_shock_plan *shocks
        int64_t shock_scratch_offset

    int sdsge_mc_simulate_order1_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_simulate_order2_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    ctypedef struct sdsge_mc_filter_linear_step_ctx:
        int64_t T
        int64_t n
        int64_t m
        int64_t k
        int symmetrize
        int joseph_cov
        double jitter
    ctypedef sdsge_mc_filter_linear_step_ctx \
        sdsge_mc_smoother_linear_step_ctx

    ctypedef struct sdsge_mc_filter_extended_step_ctx:
        meas_fn measurement
        meas_fn jacobian
        int64_t T
        int64_t n
        int64_t m
        int64_t k
        int64_t n_par
        int symmetrize
        int joseph_cov
        double jitter
    ctypedef sdsge_mc_filter_extended_step_ctx \
        sdsge_mc_smoother_extended_step_ctx

    ctypedef struct sdsge_mc_filter_unscented_step_ctx:
        meas_fn measurement
        int64_t T
        int64_t n_state
        int64_t n_ctrl
        int64_t n_exog
        int64_t n_obs
        int64_t n_par
        double alpha
        double beta
        double kappa
        int symmetrize
        double jitter
    ctypedef sdsge_mc_filter_unscented_step_ctx \
        sdsge_mc_smoother_unscented_step_ctx

    int sdsge_mc_filter_linear_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_filter_extended_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_filter_unscented_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_smoother_linear_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_smoother_extended_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_smoother_unscented_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil


cdef extern from "transforms.h":
    ctypedef struct sdsge_mc_standardize_step_ctx:
        int64_t n
        int64_t p
        int64_t ddof

    ctypedef struct sdsge_mc_log_step_ctx:
        int64_t n
        int64_t p
        double offset

    ctypedef struct sdsge_mc_log_diff_step_ctx:
        int64_t n
        int64_t p
        double offset

    ctypedef struct sdsge_mc_diff_step_ctx:
        int64_t n
        int64_t p
        int64_t order

    ctypedef struct sdsge_mc_rolling_mean_step_ctx:
        int64_t n
        int64_t p
        int64_t window

    ctypedef struct sdsge_mc_rolling_var_step_ctx:
        int64_t n
        int64_t p
        int64_t window
        int64_t ddof

    ctypedef sdsge_mc_rolling_var_step_ctx sdsge_mc_rolling_std_step_ctx

    ctypedef int64_t (*user_transform_fn)(
            double *inp,
            double *out,
            int64_t n_in, int64_t p_in,
            int64_t n_out, int64_t p_out,
            )

    ctypedef struct sdsge_mc_user_transform_step_ctx:
        user_transform_fn fn
        int64_t n_in
        int64_t p_in
        int64_t n_out
        int64_t p_out

    int sdsge_mc_standardize_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil
    int sdsge_mc_log_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil
    int sdsge_mc_log_diff_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil
    int sdsge_mc_diff_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil
    int sdsge_mc_rolling_mean_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil
    int sdsge_mc_rolling_var_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil
    int sdsge_mc_rolling_std_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil
    int sdsge_mc_user_transform_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

cdef extern from "../regression/regression.h":
    ctypedef enum RegressionCriterion:
        REGRESSION_CRIT_AIC
        REGRESSION_CRIT_BIC
        REGRESSION_CRIT_LOSS


cdef extern from "regression.h":
    ctypedef struct sdsge_mc_ols_step_ctx:
        int64_t n
        int64_t p
        int intercept

    ctypedef struct sdsge_mc_ridge_step_ctx:
        int64_t n
        int64_t p
        int intercept
        double alpha

    ctypedef struct sdsge_mc_ridge_gs_step_ctx:
        const double *alphas
        int64_t n
        int64_t p
        int64_t n_alpha
        int64_t criterion
        int intercept

    ctypedef struct sdsge_mc_lasso_step_ctx:
        int64_t n
        int64_t p
        int intercept
        int64_t max_iter
        double tol
        double alpha

    ctypedef struct sdsge_mc_lasso_gs_step_ctx:
        const double *alphas
        int64_t n
        int64_t p
        int64_t n_alpha
        int intercept
        int64_t max_iter
        double tol

    ctypedef struct sdsge_mc_elastic_net_step_ctx:
        int64_t n
        int64_t p
        int intercept
        int64_t max_iter
        double tol
        double alpha
        double l1_ratio

    ctypedef struct sdsge_mc_elastic_net_gs_step_ctx:
        const double *alphas
        int64_t n
        int64_t p
        int64_t n_alpha
        int64_t criterion
        int intercept
        int64_t max_iter
        double tol
        double l1_ratio

    int sdsge_mc_ols_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_ridge_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_ridge_gs_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_lasso_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_lasso_gs_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_elastic_net_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_elastic_net_gs_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil


cdef extern from "../diag/diag_wald.h":
    ctypedef enum KernelID:
        BARTLETT
        PARZEN
        QS

    ctypedef enum WaldBandwidthMode:
        WALD_BW_MANUAL
        WALD_BW_WOOLDRIDGE
        WALD_BW_ANDREWS
        WALD_BW_AUTO


cdef extern from "tests.h":
    ctypedef enum sdsge_mc_wald_kind:
        SDSGE_MC_WALD_MEAN
        SDSGE_MC_WALD_COVARIANCE
        SDSGE_MC_WALD_SECOND_MOMENT

    ctypedef struct sdsge_mc_wald_test_ctx:
        const double *target
        int64_t n
        int64_t q
        int64_t manual_bandwidth
        int kernel_id
        int bandwidth_mode
        int kind

    ctypedef struct sdsge_mc_ljung_box_test_ctx:
        int64_t n
        int64_t lags

    ctypedef struct sdsge_mc_jarque_bera_test_ctx:
        int64_t n

    ctypedef struct sdsge_mc_breusch_pagan_test_ctx:
        int64_t n
        int64_t k
        int robust

    ctypedef struct sdsge_mc_breusch_godfrey_test_ctx:
        int64_t n
        int64_t k
        int64_t lags

    ctypedef struct sdsge_mc_cusum_test_ctx:
        int64_t n
        int64_t p

    ctypedef sdsge_mc_cusum_test_ctx sdsge_mc_cusumsq_test_ctx

    ctypedef struct sdsge_mc_chow_test_ctx:
        int64_t n
        int64_t p
        int64_t t_break

    int sdsge_mc_jarque_bera_test_runner(
        int64_t rep_idx,
        double *float_in_work,
        double *float_out,
        int64_t *int_work,
        int64_t *int_out,
        const void *ctx,
    ) noexcept nogil

    int sdsge_mc_wald_test_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_ljung_box_test_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_breusch_pagan_test_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_breusch_godfrey_test_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_cusum_test_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_cusumsq_test_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil
    int sdsge_mc_chow_test_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil


cdef extern from "estimation.h":
    ctypedef struct sdsge_mc_estim_step_ctx:
        sdsge_obj_ctx tmpl
        sdsge_estimation_options opt
        const double *theta0
        int64_t ny
        int64_t n_par

    int sdsge_mc_estim_runner(
        int64_t, double *, double *, int64_t *, int64_t *, const void *
    ) noexcept nogil


cdef extern from "mc_step_ctx.h":
    ctypedef union sdsge_mc_step_ctx:
        sdsge_mc_payload_step_ctx payload
        sdsge_mc_passthrough_step_ctx passthrough
        sdsge_mc_raw_model_data_step_ctx raw_model_data
        sdsge_mc_simulate_order1_step_ctx simulate_order1
        sdsge_mc_simulate_order2_step_ctx simulate_order2
        sdsge_mc_filter_linear_step_ctx filter_linear
        sdsge_mc_filter_extended_step_ctx filter_extended
        sdsge_mc_filter_unscented_step_ctx filter_unscented
        sdsge_mc_smoother_linear_step_ctx smoother_linear
        sdsge_mc_smoother_extended_step_ctx smoother_extended
        sdsge_mc_smoother_unscented_step_ctx smoother_unscented
        sdsge_mc_ols_step_ctx ols
        sdsge_mc_ridge_step_ctx ridge
        sdsge_mc_ridge_gs_step_ctx ridge_gs
        sdsge_mc_lasso_step_ctx lasso
        sdsge_mc_lasso_gs_step_ctx lasso_gs
        sdsge_mc_elastic_net_step_ctx elastic_net
        sdsge_mc_elastic_net_gs_step_ctx elastic_net_gs
        sdsge_mc_wald_test_ctx wald
        sdsge_mc_ljung_box_test_ctx ljung_box
        sdsge_mc_jarque_bera_test_ctx jarque_bera
        sdsge_mc_breusch_pagan_test_ctx breusch_pagan
        sdsge_mc_breusch_godfrey_test_ctx breusch_godfrey
        sdsge_mc_cusum_test_ctx cusum
        sdsge_mc_cusumsq_test_ctx cusumsq
        sdsge_mc_chow_test_ctx chow
        sdsge_mc_standardize_step_ctx standardize
        sdsge_mc_log_step_ctx log
        sdsge_mc_log_diff_step_ctx log_diff
        sdsge_mc_diff_step_ctx diff
        sdsge_mc_rolling_mean_step_ctx rolling_mean
        sdsge_mc_rolling_var_step_ctx rolling_var
        sdsge_mc_rolling_std_step_ctx rolling_std
        sdsge_mc_user_transform_step_ctx user_transform
        sdsge_mc_estim_step_ctx estim
