/*
 * R package audio.cohere
 *
 * Implementation of the functions of r-cran-compatibility.h:
 *  - output of the C files of src/cohere-asr on stdout/stderr is buffered instead of written to the C stdout/stderr
 *  - on Windows: mmap/munmap, posix_memalign and the POSIX 2008 locale functions used by src/cohere-asr
 */
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#define R_CRAN_COMPATIBILITY_DECLARATIONS_ONLY
#include "r-cran-compatibility.h"

/*
 * Output of cohere-asr on stdout/stderr (see src/r-cran-compatibility/r-cran-compatibility.h)
 * is put in a buffer. r_cran_compatibility_take empties the buffer and returns its text,
 * src/rcpp_cohere.cpp shows it on the R console from the main R thread.
 * The functions below can be called from any thread, they do not call the R API.
 */
static std::mutex r_cran_compatibility_mutex;
static std::string r_cran_compatibility_buffer;

extern "C" {
char r_cran_compatibility_stdout_tag = 0;
char r_cran_compatibility_stderr_tag = 0;
}

static bool r_cran_compatibility_console(FILE *stream) {
    return stream == (FILE *) &r_cran_compatibility_stdout_tag || stream == (FILE *) &r_cran_compatibility_stderr_tag;
}

static void r_cran_compatibility_console_write(const char *text, size_t n) {
    if (text == NULL || n == 0) return;
    std::lock_guard<std::mutex> lock(r_cran_compatibility_mutex);
    if (r_cran_compatibility_buffer.size() > 100000) return;
    r_cran_compatibility_buffer.append(text, n);
}

extern "C" int r_cran_compatibility_vfprintf(FILE *stream, const char *format, va_list ap) {
    if (!r_cran_compatibility_console(stream)) return std::vfprintf(stream, format, ap);
    va_list ap2;
    va_copy(ap2, ap);
    char buf[1024];
    int n = std::vsnprintf(buf, sizeof(buf), format, ap);
    if (n < 0) {
        va_end(ap2);
        return n;
    }
    if ((size_t) n < sizeof(buf)) {
        r_cran_compatibility_console_write(buf, (size_t) n);
    } else {
        std::vector<char> big((size_t) n + 1);
        std::vsnprintf(big.data(), big.size(), format, ap2);
        r_cran_compatibility_console_write(big.data(), (size_t) n);
    }
    va_end(ap2);
    return n;
}
extern "C" int r_cran_compatibility_fprintf(FILE *stream, const char *format, ...) {
    va_list ap;
    va_start(ap, format);
    int n = r_cran_compatibility_vfprintf(stream, format, ap);
    va_end(ap);
    return n;
}
extern "C" int r_cran_compatibility_vprintf(const char *format, va_list ap) {
    return r_cran_compatibility_vfprintf((FILE *) &r_cran_compatibility_stdout_tag, format, ap);
}
extern "C" int r_cran_compatibility_printf(const char *format, ...) {
    va_list ap;
    va_start(ap, format);
    int n = r_cran_compatibility_vfprintf((FILE *) &r_cran_compatibility_stdout_tag, format, ap);
    va_end(ap);
    return n;
}
extern "C" int r_cran_compatibility_fputs(const char *s, FILE *stream) {
    if (!r_cran_compatibility_console(stream)) return std::fputs(s, stream);
    r_cran_compatibility_console_write(s, std::strlen(s));
    return 1;
}
extern "C" int r_cran_compatibility_puts(const char *s) {
    r_cran_compatibility_console_write(s, std::strlen(s));
    r_cran_compatibility_console_write("\n", 1);
    return 1;
}
extern "C" int r_cran_compatibility_fputc(int c, FILE *stream) {
    if (!r_cran_compatibility_console(stream)) return std::fputc(c, stream);
    char ch = (char) c;
    r_cran_compatibility_console_write(&ch, 1);
    return c;
}
extern "C" int r_cran_compatibility_putchar(int c) {
    return r_cran_compatibility_fputc(c, (FILE *) &r_cran_compatibility_stdout_tag);
}
extern "C" size_t r_cran_compatibility_fwrite(const void *ptr, size_t size, size_t n, FILE *stream) {
    if (!r_cran_compatibility_console(stream)) return std::fwrite(ptr, size, n, stream);
    r_cran_compatibility_console_write((const char *) ptr, size * n);
    return n;
}
extern "C" int r_cran_compatibility_fflush(FILE *stream) {
    if (stream == NULL || r_cran_compatibility_console(stream)) return 0;
    return std::fflush(stream);
}
extern "C" void r_cran_compatibility_perror(const char *s) {
    std::string text;
    if (s != NULL && *s) {
        text.append(s);
        text.append(": ");
    }
    text.append(std::strerror(errno));
    text.append("\n");
    r_cran_compatibility_console_write(text.c_str(), text.size());
}
/* The only abort() in cohere-asr is in the unreachable default branch of the operation switch in src/cohere-asr/cpu.c */
extern "C" void r_cran_compatibility_abort(void) {
    const char *text = "cohere-asr: internal error, unknown operation\n";
    r_cran_compatibility_console_write(text, std::strlen(text));
}

std::string r_cran_compatibility_take() {
    std::lock_guard<std::mutex> lock(r_cran_compatibility_mutex);
    std::string text;
    text.swap(r_cran_compatibility_buffer);
    return text;
}

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <locale.h>
#include <wctype.h>

/* Read-only mapping of a complete file, the view stays valid after the file descriptor is closed */
extern "C" void *r_cran_compatibility_mmap(void *addr, size_t length, int prot, int flags, int fd, long long offset) {
    (void) addr;
    (void) prot;
    (void) flags;
    if (offset != 0 || length == 0) return (void *) -1;
    HANDLE file = (HANDLE) _get_osfhandle(fd);
    if (file == INVALID_HANDLE_VALUE) return (void *) -1;
    HANDLE mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mapping == NULL) return (void *) -1;
    void *p = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, length);
    CloseHandle(mapping);
    return p == NULL ? (void *) -1 : p;
}
extern "C" int r_cran_compatibility_munmap(void *addr, size_t length) {
    (void) length;
    return UnmapViewOfFile(addr) ? 0 : -1;
}
extern "C" int r_cran_compatibility_posix_memalign(void **ptr, size_t alignment, size_t size) {
    (void) alignment;
    *ptr = std::malloc(size == 0 ? 1 : size);
    return *ptr == NULL ? ENOMEM : 0;
}
/* Character classification of the word timestamps: a UTF-8 locale of the C runtime (UCRT).
 * wint_t is 16-bit on Windows: code points outside the Basic Multilingual Plane are not lowercased,
 * CJK ideographs of the supplementary planes count as letters, other supplementary characters (emoji, ...) do not */
extern "C" void *r_cran_compatibility_newlocale(int mask, const char *name, void *base) {
    (void) mask;
    (void) name;
    (void) base;
    _locale_t locale = _create_locale(LC_CTYPE, ".UTF-8");
    if (locale == NULL) locale = _create_locale(LC_CTYPE, "en-US");
    if (locale == NULL) locale = _create_locale(LC_CTYPE, "C");
    return (void *) locale;
}
extern "C" void r_cran_compatibility_freelocale(void *locale) {
    if (locale != NULL) _free_locale((_locale_t) locale);
}
extern "C" unsigned int r_cran_compatibility_towlower_l(unsigned int u, void *locale) {
    if (u > 0xFFFF) return u;
    return (unsigned int) _towlower_l((wint_t) u, (_locale_t) locale);
}
extern "C" int r_cran_compatibility_iswdigit_l(unsigned int u, void *locale) {
    if (u > 0xFFFF) return 0;
    return _iswdigit_l((wint_t) u, (_locale_t) locale) != 0;
}
extern "C" int r_cran_compatibility_iswalnum_l(unsigned int u, void *locale) {
    if (u > 0xFFFF) return u >= 0x20000 && u <= 0x323AF;
    return _iswalnum_l((wint_t) u, (_locale_t) locale) != 0;
}
#endif
