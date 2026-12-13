/*
 * R package audio.cohere
 *
 * Build information, compiled with the same flags as the C files of cohere-asr
 * and, for the unit tests, the matrix products of the BLAS which the CPU backend uses
 */
#include "cohere-config.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef R_COHERE_CBLAS
#include <cblas.h>
#endif

const char *r_cohere_blas(void) {
    return R_COHERE_BLAS;
}
int r_cohere_openmp(void) {
#ifdef _OPENMP
    return omp_get_num_procs();
#else
    return 0;
#endif
}

/* cblas_sgemm / cblas_sgemv of the BLAS which the CPU backend uses (OpenBLAS, Accelerate or src/blas-fallback),
 * returns 0 if there is no CBLAS (CUDA and Metal backends) */
int r_cohere_sgemm(int rowmajor, int transa, int transb, int m, int n, int k, float alpha, const float *a,
                   int lda, const float *b, int ldb, float beta, float *c, int ldc) {
#ifdef R_COHERE_CBLAS
    cblas_sgemm(rowmajor ? CblasRowMajor : CblasColMajor, transa ? CblasTrans : CblasNoTrans,
                transb ? CblasTrans : CblasNoTrans, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return 1;
#else
    (void)rowmajor, (void)transa, (void)transb, (void)m, (void)n, (void)k, (void)alpha, (void)a, (void)lda;
    (void)b, (void)ldb, (void)beta, (void)c, (void)ldc;
    return 0;
#endif
}
int r_cohere_sgemv(int rowmajor, int trans, int m, int n, float alpha, const float *a, int lda,
                   const float *x, int incx, float beta, float *y, int incy) {
#ifdef R_COHERE_CBLAS
    cblas_sgemv(rowmajor ? CblasRowMajor : CblasColMajor, trans ? CblasTrans : CblasNoTrans, m, n, alpha,
                a, lda, x, incx, beta, y, incy);
    return 1;
#else
    (void)rowmajor, (void)trans, (void)m, (void)n, (void)alpha, (void)a, (void)lda, (void)x, (void)incx;
    (void)beta, (void)y, (void)incy;
    return 0;
#endif
}
