/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef SDSGE_ESTIM_CTX_BIND_H
#define SDSGE_ESTIM_CTX_BIND_H

#include "../_common/sdsge_common.h"
#include "estimation.h"

/* The bind points every buffer and alias into the block and writes no element.
 * The f64 block must arrive zeroed. */
arena_size sdsge_obj_block_size(sdsge_filter_mode mode, i64 n_var, i64 n_state,
                                i64 n_ctrl, i64 n_exog, i64 n_par, i64 n_obs,
                                i64 nd, int q_constant, int r_constant,
                                int derive_P0);
void sdsge_obj_ctx_bind(sdsge_obj_ctx *ctx, sdsge_filter_mode mode,
                        const sdsge_estimation_options *opt,
                        f64 *SDSGE_RESTRICT fblock, i64 *SDSGE_RESTRICT iblock);

#endif // !SDSGE_ESTIM_CTX_BIND_H
