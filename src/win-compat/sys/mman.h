/*
 * R package audio.cohere
 *
 * Minimal sys/mman.h for Windows, only on the include path on Windows (see configure).
 * src/cohere-asr/checkpoint.c maps the tokenizer and the safetensors file read-only in memory.
 * mmap/munmap are implemented with CreateFileMapping/MapViewOfFile in
 * src/r-cran-compatibility/r-cran-compatibility.cpp
 */
#ifndef R_COHERE_WIN_COMPAT_SYS_MMAN_H
#define R_COHERE_WIN_COMPAT_SYS_MMAN_H
#include <stddef.h>

#define PROT_READ   1
#define MAP_PRIVATE 2
#define MAP_FAILED  ((void *) -1)

#ifdef __cplusplus
extern "C" {
#endif
void *r_cran_compatibility_mmap(void *addr, size_t length, int prot, int flags, int fd, long long offset);
int   r_cran_compatibility_munmap(void *addr, size_t length);
#ifdef __cplusplus
}
#endif

#define mmap(addr, length, prot, flags, fd, offset) r_cran_compatibility_mmap((addr), (length), (prot), (flags), (fd), (offset))
#define munmap(addr, length)                        r_cran_compatibility_munmap((addr), (length))

#endif
