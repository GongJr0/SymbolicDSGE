/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef SDSGE_BLAS_H
#define SDSGE_BLAS_H

#include "sdsge_complex.h"

/* LAPACK_GLOBAL names the library's prefixed Fortran symbols. The complex
 * defines make every complex prototype take c128 and keep <complex.h> out.
 * Call LAPACK as sdsgeob_<routine>_ and pass the Fortran string lengths: the
 * header's sdsgeob_LAPACK_* names differ between platform builds. */
#ifdef LAPACK_GLOBAL
#error "sdsge_blas.h must precede any LAPACK header inclusion"
#endif
#define LAPACK_GLOBAL(lcname, UCNAME) sdsgeob_##lcname##_

#define LAPACK_COMPLEX_CUSTOM
#define lapack_complex_double c128
#define lapack_complex_float struct sdsge_blas_unused_c64
#define FORCE_OPENBLAS_COMPLEX_STRUCT

/* IWYU pragma: begin_exports */
#include <cblas.h>
#include <lapack.h>
/* IWYU pragma: end_exports */

#endif // !SDSGE_BLAS_H
