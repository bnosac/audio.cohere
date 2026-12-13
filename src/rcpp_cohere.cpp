#include <Rcpp.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "cohere_asr.h"
#define R_CRAN_COMPATIBILITY_DECLARATIONS_ONLY
#include "r-cran-compatibility/r-cran-compatibility.h"

extern "C" {
const char *r_cohere_blas(void);
int r_cohere_openmp(void);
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

/* Callbacks of cohere_transcribe, called on the calling (main R) thread while decoding */
struct cohere_collector {
    bool verbose;
    std::vector<std::string> words;
    std::vector<double> start;
    std::vector<double> end;
    bool failed;
};
static void cohere_emit(const char *utf8, void *userdata) {
    cohere_collector *c = (cohere_collector *) userdata;
    if (c->verbose && utf8 != NULL) {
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
    cohere_collector collector;
    collector.verbose = verbose;
    collector.failed = false;
    cohere_options opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.language = language.c_str();
    opts.clean = clean ? 1 : 0;
    opts.segment_sec = segment_sec;
    opts.search_sec = search_sec;
    opts.emit = verbose ? cohere_emit : NULL;
    opts.word = timestamps ? cohere_word : NULL;
    opts.userdata = &collector;
    opts.parallel = 0;
    cohere_stats stats;
    std::memset(&stats, 0, sizeof(stats));
    char *text = cohere_transcribe(m->ctx, pcm, n, &opts, &stats);
    if (verbose) {
        Rprintf("\n");
    }
    cohere_log_flush();
    if (text == NULL) {
        Rcpp::stop("Transcription failed");
    }
    Rcpp::CharacterVector out(1);
    out[0] = Rcpp::String(text, CE_UTF8);
    std::free(text);
    if (collector.failed) {
        Rcpp::stop("Not enough memory to collect the word timestamps");
    }
    Rcpp::List result = Rcpp::List::create(
        Rcpp::Named("text") = out,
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
