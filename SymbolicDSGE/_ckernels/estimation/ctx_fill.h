#ifndef SDSGE_ESTIM_CTX_FILL_H
#define SDSGE_ESTIM_CTX_FILL_H

#include "../_common/sdsge_common.h"
#include "estimation.h"

arena_size sdsge_obj_ctx_block_size(const sdsge_obj_ctx *ctx,
                                    sdsge_filter_mode mode,
                                    const sdsge_estimation_options *opt);
void sdsge_obj_ctx_fill(sdsge_obj_ctx *ctx, sdsge_filter_mode mode,
                        const sdsge_estimation_options *opt,
                        f64 *SDSGE_RESTRICT fblock, i64 *SDSGE_RESTRICT iblock,
                        const f64 *y);

#endif // !SDSGE_ESTIM_CTX_FILL_H
