#include <Rcpp.h>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <memory>
#include <string>
#include <vector>
#include "cohere_asr.h"
#define R_CRAN_COMPATIBILITY_DECLARATIONS_ONLY
#include "r-cran-compatibility/r-cran-compatibility.h"

extern "C" {
const char *r_cohere_blas(void);
int r_cohere_openmp(void);
int r_cohere_sgemm(int rowmajor, int transa, int transb, int m, int n, int k, float alpha, const float *a,
                   int lda, const float *b, int ldb, float beta, float *c, int ldc);
int r_cohere_sgemv(int rowmajor, int trans, int m, int n, float alpha, const float *a, int lda,
                   const float *x, int incx, float beta, float *y, int incy);
}

/* Show the buffered cohere-asr output (e.g. why a call failed) on the R console, only call this from the main R thread */
static void cohere_log_flush() {
    std::string text = r_cran_compatibility_take();
    if (!text.empty()) {
        REprintf("%s", text.c_str());
        if (text[text.size() - 1] != '\n') REprintf("\n");
    }
}

/* A loaded model: the cohere-asr context and whether it was loaded with the word timestamp heads */
struct cohere_model {
    cohere_ctx *ctx;
    bool timed;
    int threads;
};
static void cohere_model_finalizer(cohere_model *m) {
    if (m != NULL) {
        if (m->ctx != NULL) cohere_free(m->ctx);
        delete m;
    }
}
typedef Rcpp::XPtr<cohere_model, Rcpp::PreserveStorage, cohere_model_finalizer, true> cohere_model_ptr;

static cohere_model *cohere_get_model(SEXP model) {
    cohere_model_ptr ptr(model);
    cohere_model *m = ptr.get();
    if (m == NULL || m->ctx == NULL) {
        Rcpp::stop("The cohere model is no longer loaded, reload it with cohere()");
    }
    return m;
}

/*
 * Segments: cohere-asr splits audio longer than segment_sec in chunks at a quiet moment and returns the joined text.
 * To return the text of each chunk with its start and end, as audio.whisper returns its segments:
 *  - on the CPU, chunks are decoded one after the other. The audio is given to cohere_transcribe_stream by a reader:
 *    cohere-asr asks the reader for more audio after each chunk, which tells exactly where each chunk ends,
 *    and the text emitted before that request belongs to that chunk. This gives the same transcription as cohere_transcribe.
 *  - with CUDA, chunks of long audio are decoded in parallel by cohere_transcribe and the text of each chunk is
 *    emitted at once, in order. The chunks are computed here as cohere-asr computes them (cohere_quiet_cut is a copy
 *    of quiet_cut in cohere_asr.c) and the emitted texts are matched with the chunks which have sound.
 */
#define COHERE_RATE 16000

struct cohere_collector {
    bool verbose;
    bool failed;
    /* text emitted since the last chunk boundary and the finished segments */
    std::string current;
    std::vector<std::string> emitted;
    std::vector<std::string> seg_text;
    std::vector<double> seg_from;
    std::vector<double> seg_to;
    /* the reader of the stream mode */
    const float *pcm;
    size_t n;
    size_t delivered;
    size_t limit;
    size_t processed;
    /* words */
    std::vector<std::string> words;
    std::vector<double> start;
    std::vector<double> end;
};
static void cohere_emit(const char *utf8, void *userdata) {
    cohere_collector *c = (cohere_collector *) userdata;
    if (utf8 == NULL) return;
    try {
        c->current += utf8;
        c->emitted.push_back(std::string(utf8));
    } catch (...) {
        c->failed = true;
    }
    if (c->verbose) {
        Rprintf("%s", utf8);
        R_FlushConsole();
    }
}
static void cohere_word(const char *word, double start, double end, void *userdata) {
    cohere_collector *c = (cohere_collector *) userdata;
    try {
        c->words.push_back(std::string(word == NULL ? "" : word));
        c->start.push_back(start);
        c->end.push_back(end);
    } catch (...) {
        c->failed = true;
    }
}
static void cohere_close_segment(cohere_collector *c, size_t upto) {
    if (upto <= c->processed) return;
    try {
        c->seg_text.push_back(c->current);
        c->seg_from.push_back((double) c->processed / COHERE_RATE);
        c->seg_to.push_back((double) upto / COHERE_RATE);
    } catch (...) {
        c->failed = true;
    }
    c->current.clear();
    c->processed = upto;
}
/* cohere-asr asks for at most `capacity` samples, the buffer of limit + 1 samples then holds limit + 1 - capacity samples */
static size_t cohere_reader_fn(float *pcm, size_t capacity, void *userdata) {
    cohere_collector *c = (cohere_collector *) userdata;
    size_t buffered = c->limit + 1 >= capacity ? c->limit + 1 - capacity : 0;
    if (c->delivered >= buffered) {
        cohere_close_segment(c, c->delivered - buffered);
    }
    size_t give = c->n - c->delivered;
    if (give > capacity) give = capacity;
    if (give > 0) {
        std::memcpy(pcm, c->pcm + c->delivered, give * sizeof(float));
        c->delivered += give;
    }
    return give;
}
/* Copy of quiet_cut of cohere_asr.c: the start of the quietest 100 ms in the last `window` samples before `end` */
static int cohere_quiet_cut(const float *samples, int end, int window) {
    if (window < 3200) return end;
    int best = end - window;
    double lowest = INFINITY;
    for (int i = best; i + 1600 < end; i += 1600) {
        double energy = 0;
        for (int j = 0; j < 1600; j++) energy += samples[i + j] * samples[i + j];
        if (energy < lowest) {
            lowest = energy;
            best = i;
        }
    }
    return best;
}

static Rcpp::List cohere_run(cohere_model *m, const float *pcm, size_t n,
                             std::string language, bool clean, double segment_sec, double search_sec,
                             bool timestamps, bool verbose) {
    if (n == 0) {
        Rcpp::stop("No audio samples");
    }
    if (cohere_language_id(language.c_str()) < 0) {
        Rcpp::stop("Unsupported language: " + language);
    }
    if (timestamps && !m->timed) {
        Rcpp::stop("Word timestamps require a model loaded with cohere(..., timestamps = TRUE)");
    }
    double seg = segment_sec ? segment_sec : 35;
    double win = search_sec ? search_sec : 5;
    int limit = (int)(seg * COHERE_RATE), window = (int)(std::fmin(win, seg / 2) * COHERE_RATE);
    bool parallel = std::strstr(cohere_backend(), "CUDA") != NULL && n > (size_t) limit;

    cohere_collector collector;
    collector.verbose = verbose;
    collector.failed = false;
    collector.pcm = pcm;
    collector.n = n;
    collector.delivered = 0;
    collector.limit = (size_t) limit;
    collector.processed = 0;
    cohere_options opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.language = language.c_str();
    opts.clean = clean ? 1 : 0;
    opts.segment_sec = segment_sec;
    opts.search_sec = search_sec;
    opts.emit = cohere_emit;
    opts.word = timestamps ? cohere_word : NULL;
    opts.userdata = &collector;
    opts.parallel = 0;
    cohere_stats stats;
    std::memset(&stats, 0, sizeof(stats));
    char *text;
    if (parallel) {
        text = cohere_transcribe(m->ctx, pcm, n, &opts, &stats);
    } else {
        text = cohere_transcribe_stream(m->ctx, cohere_reader_fn, &collector, &opts, &stats);
        cohere_close_segment(&collector, n);
    }
    if (verbose) {
        Rprintf("\n");
    }
    cohere_log_flush();
    if (text == NULL) {
        Rcpp::stop("Transcription failed");
    }
    std::string full(text);
    std::free(text);
    if (collector.failed) {
        Rcpp::stop("Not enough memory to collect the transcription");
    }
    if (parallel) {
        /* the chunks as cohere-asr computes them, chunks with sound get decoded and emit their text at once */
        std::vector<double> from, to;
        for (size_t at = 0; at < n;) {
            size_t left = n - at;
            int count = left > (size_t) limit ? cohere_quiet_cut(pcm + at, limit, window) : (int) left;
            bool sound = false;
            for (int i = 0; i < count && !sound; i++) sound = pcm[at + i] != 0;
            if (sound && count >= 320) {
                from.push_back((double) at / COHERE_RATE);
                to.push_back((double) (at + count) / COHERE_RATE);
            }
            at += count;
        }
        if (collector.emitted.size() == from.size()) {
            collector.seg_text = collector.emitted;
            collector.seg_from = from;
            collector.seg_to = to;
        } else {
            /* a chunk without text: the texts can not be matched with the chunks, return one segment */
            collector.seg_text = std::vector<std::string>(1, full);
            collector.seg_from = std::vector<double>(1, 0);
            collector.seg_to = std::vector<double>(1, (double) n / COHERE_RATE);
        }
    }
    Rcpp::CharacterVector out(1);
    out[0] = Rcpp::String(full, CE_UTF8);
    Rcpp::CharacterVector seg_text(collector.seg_text.size());
    for (size_t i = 0; i < collector.seg_text.size(); i++) {
        seg_text[i] = Rcpp::String(collector.seg_text[i], CE_UTF8);
    }
    Rcpp::List result = Rcpp::List::create(
        Rcpp::Named("text") = out,
        Rcpp::Named("segments") = Rcpp::DataFrame::create(
            Rcpp::Named("text") = seg_text,
            Rcpp::Named("from") = Rcpp::wrap(collector.seg_from),
            Rcpp::Named("to") = Rcpp::wrap(collector.seg_to),
            Rcpp::Named("stringsAsFactors") = false),
        Rcpp::Named("n_samples") = (double) n,
        Rcpp::Named("duration") = stats.audio_sec,
        Rcpp::Named("stats") = Rcpp::List::create(
            Rcpp::Named("encode_ms") = stats.encode_ms,
            Rcpp::Named("decode_ms") = stats.decode_ms,
            Rcpp::Named("tokens") = stats.tokens,
            Rcpp::Named("segments") = stats.segments));
    if (timestamps) {
        Rcpp::CharacterVector words(collector.words.size());
        for (size_t i = 0; i < collector.words.size(); i++) {
            words[i] = Rcpp::String(collector.words[i], CE_UTF8);
        }
        result["words"] = Rcpp::DataFrame::create(
            Rcpp::Named("word") = words,
            Rcpp::Named("start") = Rcpp::wrap(collector.start),
            Rcpp::Named("end") = Rcpp::wrap(collector.end),
            Rcpp::Named("stringsAsFactors") = false);
    }
    return result;
}

// [[Rcpp::export]]
SEXP rcohere_load(std::string path, int threads = 1, bool timestamps = false) {
    if (threads < 1) {
        Rcpp::stop("threads should be at least 1");
    }
    r_cran_compatibility_take();
    cohere_ctx *ctx = timestamps ? cohere_load_timed(path.c_str(), threads) : cohere_load(path.c_str(), threads);
    if (ctx == NULL) {
        cohere_log_flush();
        Rcpp::stop("Failed to load the Cohere Transcribe model from " + path);
    }
    cohere_log_flush();
    cohere_model *m = new cohere_model;
    m->ctx = ctx;
    m->timed = timestamps;
    m->threads = threads;
    cohere_model_ptr ptr(m, true);
    return ptr;
}

// [[Rcpp::export]]
Rcpp::List rcohere_info(SEXP model) {
    cohere_model *m = cohere_get_model(model);
    return Rcpp::List::create(
        Rcpp::Named("variant") = std::string(cohere_variant(m->ctx)),
        Rcpp::Named("threads") = m->threads,
        Rcpp::Named("timestamps") = m->timed,
        Rcpp::Named("blas") = std::string(r_cohere_blas()),
        Rcpp::Named("openmp") = r_cohere_openmp() > 0);
}

// [[Rcpp::export]]
void rcohere_unload(SEXP model) {
    cohere_model_ptr ptr(model);
    cohere_model *m = ptr.get();
    if (m != NULL && m->ctx != NULL) {
        cohere_free(m->ctx);
        m->ctx = NULL;
    }
}

// [[Rcpp::export]]
Rcpp::List rcohere_build() {
    return Rcpp::List::create(
        Rcpp::Named("backend") = std::string(cohere_backend()),
        Rcpp::Named("blas") = std::string(r_cohere_blas()),
        Rcpp::Named("openmp") = r_cohere_openmp() > 0,
        Rcpp::Named("cores") = r_cohere_openmp());
}

// [[Rcpp::export]]
std::string rcohere_languages() {
    return std::string(cohere_languages());
}

// [[Rcpp::export]]
Rcpp::NumericVector rcohere_read_audio(std::string path) {
    size_t n = 0;
    r_cran_compatibility_take();
    float *pcm = cohere_read_audio(path.c_str(), &n);
    if (pcm == NULL) {
        cohere_log_flush();
        Rcpp::stop("Failed to read " + path + ", it should be a PCM16 WAV file. Convert other audio formats, e.g. with av::av_audio_convert(input, output = \"output.wav\", format = \"wav\", sample_rate = 16000)");
    }
    Rcpp::NumericVector out(pcm, pcm + n);
    std::free(pcm);
    return out;
}

// [[Rcpp::export]]
Rcpp::List rcohere_transcribe_file(SEXP model, std::string path,
                                   std::string language = "auto", bool clean = false,
                                   double segment_sec = 35, double search_sec = 5,
                                   bool timestamps = false, bool verbose = false) {
    cohere_model *m = cohere_get_model(model);
    size_t n = 0;
    r_cran_compatibility_take();
    float *pcm = cohere_read_audio(path.c_str(), &n);
    if (pcm == NULL) {
        cohere_log_flush();
        Rcpp::stop("Failed to read " + path + ", it should be a PCM16 WAV file. Convert other audio formats, e.g. with av::av_audio_convert(input, output = \"output.wav\", format = \"wav\", sample_rate = 16000)");
    }
    std::unique_ptr<float, void (*)(void *)> audio(pcm, std::free);
    return cohere_run(m, audio.get(), n, language, clean, segment_sec, search_sec, timestamps, verbose);
}

// [[Rcpp::export]]
Rcpp::List rcohere_transcribe_samples(SEXP model, Rcpp::NumericVector x,
                                      std::string language = "auto", bool clean = false,
                                      double segment_sec = 35, double search_sec = 5,
                                      bool timestamps = false, bool verbose = false) {
    cohere_model *m = cohere_get_model(model);
    std::vector<float> audio(x.begin(), x.end());
    r_cran_compatibility_take();
    return cohere_run(m, audio.data(), audio.size(), language, clean, segment_sec, search_sec, timestamps, verbose);
}

/*
 * Internal functions for the unit tests (inst/tinytest/test_blas.R): cblas_sgemm and cblas_sgemv of the BLAS which the CPU backend uses.
 * Not exported, not meant to be used directly. NULL if the package uses the CUDA or Metal backend (no CBLAS).
 */
/* number of floats needed for a rows x cols matrix with leading dimension ld */
static double cohere_matrix_size(bool rowmajor, int rows, int cols, int ld) {
    if (rows <= 0 || cols <= 0) return 0;
    if (rowmajor) {
        if (ld < cols) Rcpp::stop("the leading dimension is smaller than the number of columns");
        return (double) (rows - 1) * ld + cols;
    }
    if (ld < rows) Rcpp::stop("the leading dimension is smaller than the number of rows");
    return (double) (cols - 1) * ld + rows;
}
static double cohere_vector_size(int n, int inc) {
    if (inc == 0) Rcpp::stop("the increment can not be 0");
    return n <= 0 ? 0 : 1 + (double) (n - 1) * std::abs(inc);
}

// [[Rcpp::export]]
SEXP rcohere_sgemm(bool rowmajor, bool transa, bool transb, int m, int n, int k, double alpha,
                   Rcpp::NumericVector a, int lda, Rcpp::NumericVector b, int ldb,
                   double beta, Rcpp::NumericVector c, int ldc) {
    if (m < 0 || n < 0 || k < 0) Rcpp::stop("m, n and k should be >= 0");
    if (a.size() < cohere_matrix_size(rowmajor, transa ? k : m, transa ? m : k, lda)) Rcpp::stop("a is too small");
    if (b.size() < cohere_matrix_size(rowmajor, transb ? n : k, transb ? k : n, ldb)) Rcpp::stop("b is too small");
    if (c.size() < cohere_matrix_size(rowmajor, m, n, ldc)) Rcpp::stop("c is too small");
    std::vector<float> fa(a.begin(), a.end()), fb(b.begin(), b.end()), fc(c.begin(), c.end());
    if (fa.empty()) fa.push_back(0);
    if (fb.empty()) fb.push_back(0);
    if (fc.empty()) fc.push_back(0);
    if (!r_cohere_sgemm(rowmajor, transa, transb, m, n, k, (float) alpha, fa.data(), lda, fb.data(), ldb,
                        (float) beta, fc.data(), ldc)) {
        return R_NilValue;
    }
    return Rcpp::NumericVector(fc.begin(), fc.begin() + c.size());
}

// [[Rcpp::export]]
SEXP rcohere_sgemv(bool rowmajor, bool trans, int m, int n, double alpha, Rcpp::NumericVector a, int lda,
                   Rcpp::NumericVector x, int incx, double beta, Rcpp::NumericVector y, int incy) {
    if (m < 0 || n < 0) Rcpp::stop("m and n should be >= 0");
    if (a.size() < cohere_matrix_size(rowmajor, m, n, lda)) Rcpp::stop("a is too small");
    if (x.size() < cohere_vector_size(trans ? m : n, incx)) Rcpp::stop("x is too small");
    if (y.size() < cohere_vector_size(trans ? n : m, incy)) Rcpp::stop("y is too small");
    std::vector<float> fa(a.begin(), a.end()), fx(x.begin(), x.end()), fy(y.begin(), y.end());
    if (fa.empty()) fa.push_back(0);
    if (fx.empty()) fx.push_back(0);
    if (fy.empty()) fy.push_back(0);
    if (!r_cohere_sgemv(rowmajor, trans, m, n, (float) alpha, fa.data(), lda, fx.data(), incx,
                        (float) beta, fy.data(), incy)) {
        return R_NilValue;
    }
    return Rcpp::NumericVector(fy.begin(), fy.begin() + y.size());
}
