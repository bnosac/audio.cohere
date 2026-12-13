/*
 * R package audio.cohere
 *
 * Fallback for when neither OpenBLAS nor Accelerate is found by configure:
 * the 3 functions of the CBLAS interface which src/cohere-asr/cpu.c uses, implemented in sgemm.c.
 * This directory is only put on the include path in that case, such that #include <cblas.h> finds this file.
 */
#ifndef R_COHERE_FALLBACK_CBLAS_H
#define R_COHERE_FALLBACK_CBLAS_H
#ifdef __cplusplus
extern "C" {
#endif

enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };

void cblas_sgemm(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE transa, enum CBLAS_TRANSPOSE transb,
                 int m, int n, int k, float alpha, const float *a, int lda, const float *b, int ldb,
                 float beta, float *c, int ldc);
void cblas_sgemv(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE trans, int m, int n, float alpha,
                 const float *a, int lda, const float *x, int incx, float beta, float *y, int incy);
void openblas_set_num_threads(int threads);

#ifdef __cplusplus
}
#endif
#endif
