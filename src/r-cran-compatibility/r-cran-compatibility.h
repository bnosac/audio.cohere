/*
 * R package audio.cohere
 *
 * This header is force-included (-include, see src/Makevars.in) in every C file of src/cohere-asr
 * such that the upstream cohere-asr sources (https://github.com/antirez/cohere-asr.c) can be kept as is.
 *
 * 1. Compiled code in R packages should not write to stdout/stderr nor terminate R
 *    (Writing R Extensions, section 'Writing portable packages'). This header redirects
 *    printf/fprintf/fputs/perror/... on stdout and stderr to the R package, which buffers the text
 *    and shows it on the R console from the main R thread. abort() is replaced by a function which
 *    puts a message in that buffer.
 *    The functions are implemented in src/r-cran-compatibility/r-cran-compatibility.cpp
 *    Writing to other files (FILE *) goes to the C library as usual.
 * 2. On Windows, cohere-asr uses a few POSIX functions which the C library of Rtools (UCRT) does not have.
 *    These are provided here: mmap/munmap (see src/win-compat/sys/mman.h), posix_memalign and the
 *    POSIX 2008 locale functions newlocale/freelocale/towlower_l/iswdigit_l/iswalnum_l.
 */
#ifndef R_CRAN_COMPATIBILITY_H
#define R_CRAN_COMPATIBILITY_H

#if defined(_WIN32) && !defined(__cplusplus) && !defined(_FILE_OFFSET_BITS)
/* 64-bit off_t and struct stat sizes: the safetensors file of the 2B model is larger than 2GB */
#define _FILE_OFFSET_BITS 64
#endif

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The addresses of these 2 variables are used as the FILE * of stdout and stderr */
extern char r_cran_compatibility_stdout_tag;
extern char r_cran_compatibility_stderr_tag;

int    r_cran_compatibility_vfprintf(FILE *stream, const char *format, va_list ap);
int    r_cran_compatibility_fprintf(FILE *stream, const char *format, ...);
int    r_cran_compatibility_vprintf(const char *format, va_list ap);
int    r_cran_compatibility_printf(const char *format, ...);
int    r_cran_compatibility_fputs(const char *s, FILE *stream);
int    r_cran_compatibility_puts(const char *s);
int    r_cran_compatibility_fputc(int c, FILE *stream);
int    r_cran_compatibility_putchar(int c);
size_t r_cran_compatibility_fwrite(const void *ptr, size_t size, size_t n, FILE *stream);
int    r_cran_compatibility_fflush(FILE *stream);
void   r_cran_compatibility_perror(const char *s);
void   r_cran_compatibility_abort(void);

#ifdef _WIN32
void  *r_cran_compatibility_mmap(void *addr, size_t length, int prot, int flags, int fd, long long offset);
int    r_cran_compatibility_munmap(void *addr, size_t length);
int    r_cran_compatibility_posix_memalign(void **ptr, size_t alignment, size_t size);
void  *r_cran_compatibility_newlocale(int mask, const char *name, void *base);
void   r_cran_compatibility_freelocale(void *locale);
unsigned int r_cran_compatibility_towlower_l(unsigned int u, void *locale);
int    r_cran_compatibility_iswdigit_l(unsigned int u, void *locale);
int    r_cran_compatibility_iswalnum_l(unsigned int u, void *locale);
#endif

#ifdef __cplusplus
}
#include <string>
/* Empties the buffer with the output on stdout/stderr and returns its text */
std::string r_cran_compatibility_take();
#endif

#ifndef R_CRAN_COMPATIBILITY_DECLARATIONS_ONLY
#undef stdout
#undef stderr
#define stdout ((FILE *) &r_cran_compatibility_stdout_tag)
#define stderr ((FILE *) &r_cran_compatibility_stderr_tag)

#undef vfprintf
#undef fprintf
#undef vprintf
#undef printf
#undef fputs
#undef puts
#undef fputc
#undef putc
#undef putchar
#undef fwrite
#undef fflush
#undef perror
#undef abort
#define vfprintf(...) r_cran_compatibility_vfprintf(__VA_ARGS__)
#define fprintf(...)  r_cran_compatibility_fprintf(__VA_ARGS__)
#define vprintf(...)  r_cran_compatibility_vprintf(__VA_ARGS__)
#define printf(...)   r_cran_compatibility_printf(__VA_ARGS__)
#define fputs(...)    r_cran_compatibility_fputs(__VA_ARGS__)
#define puts(...)     r_cran_compatibility_puts(__VA_ARGS__)
#define fputc(...)    r_cran_compatibility_fputc(__VA_ARGS__)
#define putc(...)     r_cran_compatibility_fputc(__VA_ARGS__)
#define putchar(...)  r_cran_compatibility_putchar(__VA_ARGS__)
#define fwrite(...)   r_cran_compatibility_fwrite(__VA_ARGS__)
#define fflush(...)   r_cran_compatibility_fflush(__VA_ARGS__)
#define perror(...)   r_cran_compatibility_perror(__VA_ARGS__)
#define abort()       r_cran_compatibility_abort()

#ifdef _WIN32
/* posix_memalign: the CPU backend only needs the alignment for speed (it uses unaligned loads),
 * the memory is released with free() so this uses malloc */
#define posix_memalign(ptr, alignment, size) r_cran_compatibility_posix_memalign((void **)(ptr), (alignment), (size))
/* POSIX 2008 locales used by the word timestamps (src/cohere-asr/timing.c) */
#include <locale.h>
#include <wctype.h>
#undef locale_t
#define locale_t void *
#ifndef LC_CTYPE_MASK
#define LC_CTYPE_MASK 1
#endif
#define newlocale(mask, name, base) r_cran_compatibility_newlocale((mask), (name), (base))
#define freelocale(locale)          r_cran_compatibility_freelocale(locale)
#define towlower_l(u, locale)       r_cran_compatibility_towlower_l((u), (locale))
#define iswdigit_l(u, locale)       r_cran_compatibility_iswdigit_l((u), (locale))
#define iswalnum_l(u, locale)       r_cran_compatibility_iswalnum_l((u), (locale))
#endif

#endif /* R_CRAN_COMPATIBILITY_DECLARATIONS_ONLY */

#endif /* R_CRAN_COMPATIBILITY_H */
