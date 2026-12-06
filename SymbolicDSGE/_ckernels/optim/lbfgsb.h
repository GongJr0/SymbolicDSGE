/* L-BFGS-B from scipy's BSD-3 C translation of the netlib v3.0 Fortran. The
 * driver evaluates the objective and its forward-difference gradient itself
 * and runs to termination in a single call. */

#ifndef SDSGE_OPTIM_LBFGSB_H
#define SDSGE_OPTIM_LBFGSB_H

#include "../_common/sdsge_common.h"
#include "optim.h"

#define LBFGSB_CONVERGENCE 4
#define LBFGSB_STOP 5
#define LBFGSB_ABNORMAL 8

/* L-BFGS-B on a box-bounded objective. `x` is start -> optimum (length n).
 * Bounds: lo[i]/hi[i] gated by nbd[i] in {0 none, 1 lower, 2 both, 3 upper};
 * nbd == NULL means fully unbounded. Returns the exit status (also in
 * out->status). */
arena_size sdsge_lbfgsb_arena_size(i64 n, i64 m);
i64 sdsge_lbfgsb(sdsge_objective_fn obj, void *obj_ctx, i64 n,
                 f64 *SDSGE_RESTRICT x, const f64 *lo, const f64 *hi,
                 const i64 *nbd, const sdsge_optim_options *opt,
                 f64 *SDSGE_RESTRICT work, i64 *SDSGE_RESTRICT iwork,
                 sdsge_optim_result *out);

#endif /* SDSGE_OPTIM_LBFGSB_H */
