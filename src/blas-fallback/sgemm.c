/*
 * R package audio.cohere
 *
 * Portable single precision matrix products used when configure finds neither OpenBLAS nor Accelerate.
 * Only what src/cohere-asr/cpu.c needs: cblas_sgemm, cblas_sgemv and openblas_set_num_threads.
 * The products are cache blocked and use the vector extensions of GCC/clang (4 floats: SSE on x86-64, NEON on arm64),
 * OpenBLAS or Accelerate are typically faster, certainly with few threads.
 * Multithreading is done by the caller (OpenMP loops in src/cohere-asr/cpu.c).
 */
#include "cblas.h"
#include <stddef.h>
#include <string.h>

void openblas_set_num_threads(int threads) {
    (void)threads;
}

#if defined(__GNUC__) || defined(__clang__)
#define R_COHERE_VECTORS 1
typedef float v4sf __attribute__((vector_size(16)));
static inline v4sf load4(const float *p) {
    v4sf v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline void store4(float *p, v4sf v) {
    memcpy(p, &v, sizeof(v));
}
static inline float sum4(v4sf v) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}
#endif

/* Dot product of 2 contiguous vectors */
static float dot(const float *x, const float *y, int k) {
    int l = 0;
    float s = 0;
#ifdef R_COHERE_VECTORS
    v4sf a = {0, 0, 0, 0}, b = a;
    for (; l + 8 <= k; l += 8) {
        a += load4(x + l) * load4(y + l);
        b += load4(x + l + 4) * load4(y + l + 4);
    }
    s = sum4(a + b);
#endif
    for (; l < k; l++) s += x[l] * y[l];
    return s;
}

static inline void scale_store(float *c, float value, float alpha, float beta) {
    *c = beta == 0 ? alpha * value : alpha * value + beta * *c;
}

/* C[i, j] = alpha * dot(A[i, ], B[j, ]) + beta * C[i, j]: row-major A (m x k) and B (n x k) */
static void gemm_nt(int m, int n, int k, float alpha, const float *a, int lda, const float *b,
                    int ldb, float beta, float *c, int ldc) {
    /* A block of rows of B which fits in the L2 cache is reused for all rows of A */
    int nb = k > 0 ? 65536 / k : n;
    nb = nb < 4 ? 4 : (nb & ~3);
    for (int j0 = 0; j0 < n; j0 += nb) {
        int j1 = j0 + nb < n ? j0 + nb : n;
        int i = 0;
#ifdef R_COHERE_VECTORS
        for (; i + 2 <= m; i += 2) {
            const float *a0 = a + (size_t)i * lda, *a1 = a0 + lda;
            int j = j0;
            for (; j + 4 <= j1; j += 4) {
                const float *b0 = b + (size_t)j * ldb, *b1 = b0 + ldb, *b2 = b1 + ldb, *b3 = b2 + ldb;
                v4sf s00 = {0, 0, 0, 0}, s01 = s00, s02 = s00, s03 = s00;
                v4sf s10 = s00, s11 = s00, s12 = s00, s13 = s00;
                int l = 0;
                for (; l + 4 <= k; l += 4) {
                    v4sf x0 = load4(a0 + l), x1 = load4(a1 + l);
                    v4sf y0 = load4(b0 + l), y1 = load4(b1 + l), y2 = load4(b2 + l), y3 = load4(b3 + l);
                    s00 += x0 * y0;
                    s01 += x0 * y1;
                    s02 += x0 * y2;
                    s03 += x0 * y3;
                    s10 += x1 * y0;
                    s11 += x1 * y1;
                    s12 += x1 * y2;
                    s13 += x1 * y3;
                }
                float r[2][4] = {{sum4(s00), sum4(s01), sum4(s02), sum4(s03)},
                                 {sum4(s10), sum4(s11), sum4(s12), sum4(s13)}};
                for (; l < k; l++) {
                    r[0][0] += a0[l] * b0[l];
                    r[0][1] += a0[l] * b1[l];
                    r[0][2] += a0[l] * b2[l];
                    r[0][3] += a0[l] * b3[l];
                    r[1][0] += a1[l] * b0[l];
                    r[1][1] += a1[l] * b1[l];
                    r[1][2] += a1[l] * b2[l];
                    r[1][3] += a1[l] * b3[l];
                }
                for (int u = 0; u < 4; u++) {
                    scale_store(c + (size_t)i * ldc + j + u, r[0][u], alpha, beta);
                    scale_store(c + (size_t)(i + 1) * ldc + j + u, r[1][u], alpha, beta);
                }
            }
            for (; j < j1; j++) {
                const float *bj = b + (size_t)j * ldb;
                scale_store(c + (size_t)i * ldc + j, dot(a0, bj, k), alpha, beta);
                scale_store(c + (size_t)(i + 1) * ldc + j, dot(a1, bj, k), alpha, beta);
            }
        }
#endif
        for (; i < m; i++) {
            const float *ai = a + (size_t)i * lda;
            for (int j = j0; j < j1; j++)
                scale_store(c + (size_t)i * ldc + j, dot(ai, b + (size_t)j * ldb, k), alpha, beta);
        }
    }
}

/* C[i, ] = alpha * sum_l A[i, l] * B[l, ] + beta * C[i, ]: row-major A (m x k) and B (k x n) */
static void gemm_nn(int m, int n, int k, float alpha, const float *a, int lda, const float *b,
                    int ldb, float beta, float *c, int ldc) {
    for (int i = 0; i < m; i++) {
        float *ci = c + (size_t)i * ldc;
        if (beta == 0)
            memset(ci, 0, (size_t)n * sizeof(float));
        else if (beta != 1)
            for (int j = 0; j < n; j++) ci[j] *= beta;
        const float *ai = a + (size_t)i * lda;
        for (int l = 0; l < k; l++) {
            float s = alpha * ai[l];
            if (s == 0) continue;
            const float *bl = b + (size_t)l * ldb;
            int j = 0;
#ifdef R_COHERE_VECTORS
            v4sf sv = {s, s, s, s};
            for (; j + 4 <= n; j += 4) store4(ci + j, load4(ci + j) + sv * load4(bl + j));
#endif
            for (; j < n; j++) ci[j] += s * bl[j];
        }
    }
}

/* Any other combination of transposes, row-major */
static void gemm_generic(int transa, int transb, int m, int n, int k, float alpha, const float *a,
                         int lda, const float *b, int ldb, float beta, float *c, int ldc) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int l = 0; l < k; l++) {
                float x = transa ? a[(size_t)l * lda + i] : a[(size_t)i * lda + l];
                float y = transb ? b[(size_t)j * ldb + l] : b[(size_t)l * ldb + j];
                s += x * y;
            }
            scale_store(c + (size_t)i * ldc + j, s, alpha, beta);
        }
}

static void gemm_rowmajor(int transa, int transb, int m, int n, int k, float alpha, const float *a,
                          int lda, const float *b, int ldb, float beta, float *c, int ldc) {
    if (m <= 0 || n <= 0) return;
    if (k <= 0 || alpha == 0) {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) scale_store(c + (size_t)i * ldc + j, 0, 0, beta);
        return;
    }
    if (!transa && transb)
        gemm_nt(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    else if (!transa && !transb)
        gemm_nn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    else
        gemm_generic(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void cblas_sgemm(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE transa, enum CBLAS_TRANSPOSE transb,
                 int m, int n, int k, float alpha, const float *a, int lda, const float *b, int ldb,
                 float beta, float *c, int ldc) {
    int ta = transa != CblasNoTrans, tb = transb != CblasNoTrans;
    if (order == CblasRowMajor)
        gemm_rowmajor(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    else
        /* column-major C = op(A) op(B) is row-major t(C) = t(op(B)) t(op(A)) */
        gemm_rowmajor(tb, ta, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc);
}

void cblas_sgemv(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE trans, int m, int n, float alpha,
                 const float *a, int lda, const float *x, int incx, float beta, float *y, int incy) {
    /* column-major A (m x n) is row-major t(A) (n x m) */
    int t = trans != CblasNoTrans;
    if (order == CblasColMajor) {
        int tmp = m;
        m = n;
        n = tmp;
        t = !t;
    }
    /* row-major A is m x n, y = alpha * op(A) x + beta * y */
    int ny = t ? n : m, nx = t ? m : n;
    if (ny <= 0) return;
    float *yy = y;
    if (incy < 0) yy = y + (size_t)(ny - 1) * (-incy);
    const float *xx = x;
    if (incx < 0) xx = x + (size_t)(nx - 1) * (-incx);
    if (!t) {
        for (int i = 0; i < m; i++) {
            const float *ai = a + (size_t)i * lda;
            float s;
            if (incx == 1)
                s = dot(ai, x, n);
            else {
                s = 0;
                for (int j = 0; j < n; j++) s += ai[j] * xx[(ptrdiff_t)j * incx];
            }
            scale_store(yy + (ptrdiff_t)i * incy, s, alpha, beta);
        }
    } else {
        for (int j = 0; j < n; j++) scale_store(yy + (ptrdiff_t)j * incy, 0, 0, beta);
        for (int i = 0; i < m; i++) {
            float s = alpha * xx[(ptrdiff_t)i * incx];
            const float *ai = a + (size_t)i * lda;
            for (int j = 0; j < n; j++) yy[(ptrdiff_t)j * incy] += s * ai[j];
        }
    }
}
