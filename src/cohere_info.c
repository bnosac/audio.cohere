/*
 * R package audio.cohere
 *
 * Build information, compiled with the same flags as the C files of cohere-asr
 */
#include "cohere-config.h"
#ifdef _OPENMP
#include <omp.h>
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
