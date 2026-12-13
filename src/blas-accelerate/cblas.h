/*
 * R package audio.cohere
 *
 * macOS: use the CBLAS interface of Apple's Accelerate framework. This directory is only put on the
 * include path if configure selected Accelerate, such that #include <cblas.h> in src/cohere-asr/cpu.c finds this file.
 * Accelerate manages its own threads, openblas_set_num_threads does nothing.
 */
#ifndef R_COHERE_ACCELERATE_CBLAS_H
#define R_COHERE_ACCELERATE_CBLAS_H
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
static inline void openblas_set_num_threads(int threads) {
    (void)threads;
}
#endif
