# How audio.cohere was created with Claude Code

This file gives an overview of how the R package audio.cohere was built in a Claude Code session on 2026-12-13.
It contains what was shown in the session: the request, the steps taken, the findings and the results.

## Request

> In this folder, make an R package which is similar to https://github.com/bnosac/audio.transcribe, https://github.com/bnosac/audio.tstt,
> https://github.com/bnosac/audio.whisper and makes an R wrapper around https://github.com/antirez/cohere-asr.c.

Later requests during the session:

- *do not use donttest and dontrun blocks, make sure these just run*
- *put an overview of what was done in a file in the inst folder such that it can be reread*
- *make sure all tests do not have failures; long running tests in tinytest, shorter tests covering the main functionality in the examples*,
  later: *put the stopifnot unit tests and the try() examples in tinytest*
- *make sure the setup works on Windows, Linux, Mac and with CUDA*
- *make sure you have enough examples on nl and fr audio*
- *push results to the repository and make sure the CI/CD gives no errors*
- *add a logo, put it in the README and add a note that this R package is vibe-coded*
- *make sure examples are run in R CMD check and tinytest for cohere nano as well as 2.0*

## Steps and findings

### 1. Studying the related packages

The local copies of audio.tstt, audio.whisper and audio.transcribe (next to this folder) were read. audio.tstt is the closest
analog, because it wraps a plain C library. The following parts were reused from it:

- the `r-cran-compatibility` approach: a header force-included (`-include`) in the upstream C files, so that the upstream sources stay
  unmodified while output on stdout/stderr goes to the R console
- `configure` / `configure.win` writing `src/Makevars` from `src/Makevars.in`, `cleanup` / `cleanup.win`
- the R API: a constructor which loads a model by name or path (`tstt()`), `predict()`, `print()` methods, and a `*_download_model()` function
  that returns a 1-row data.frame with `download_failed` / `download_message`
- `TRANSCRIBE_MODEL_DIR` as the default model folder, as well as tinytest tests that only download models `at_home()`
- the samples `jfk.wav` and `fleurs-nl.wav`, the GitHub Actions R-CMD-check workflow

From audio.transcribe the habit of downloading to a `.part` file and checking the file size, and the use of
the default `model_dir` in examples, were taken.

### 2. Studying cohere-asr

cohere-asr (https://github.com/antirez/cohere-asr.c, MIT License, Salvatore Sanfilippo) is native C inference for Cohere Transcribe 2 (2B) and Nano.
The package is based on commit `41d2e04e75ed663a369b477e06eda7d29012f14f` (Thu Dec 10 2026).
These points were relevant to the R wrapper:

- Public API in `cohere_asr.h`: `cohere_load()` / `cohere_load_timed()` (with word-timestamp heads), `cohere_transcribe()`, `cohere_options`
  (language, clean mode, segment/search seconds, `emit` callback for incremental text, `word` callback for word times), `cohere_stats`,
  `cohere_read_audio()` (PCM16 WAV, channels averaged, resampled to 16 kHz), `cohere_languages()`, `cohere_variant()`, `cohere_free()`.
- The model is a folder with the original Hugging Face files: `model.safetensors` (BF16), `tokenizer.json`, `alignment_tokenizer/tokenizer.json`.
  `models.json` pins the Hugging Face revision, sizes and hashes. The repositories are downloadable without a token.
- Only the CPU backend is used (files `cohere_asr.c timing.c checkpoint.c audio.c cpu.c` and headers). The CUDA/ROCm/Metal backends and the CLI `main.c` are not included.
- The CPU backend needs single-precision CBLAS (`cblas_sgemm`, `cblas_sgemv`) plus `openblas_set_num_threads`. R's own BLAS does not provide single precision.
  Rtools45 ships a static OpenBLAS.
- Windows gaps found in the upstream code (upstream targets Linux and macOS): `mmap` / `munmap`, `posix_memalign`, the POSIX 2008 locale functions
  `newlocale` / `freelocale` / `towlower_l` / `iswdigit_l` / `iswalnum_l` (used only for word timestamps), and 32-bit `stat` sizes (a problem for the 4.29 GB 2B model).
- R CMD check issues in the upstream code: writes to stderr (`fprintf(stderr, ...)`, `perror`), one `abort()` in an unreachable switch branch in `cpu.c`.

### 3. Design decisions

- Upstream sources are copied **unmodified** into `src/cohere-asr`. Everything that adapts them lives in separate files:
  - `src/r-cran-compatibility/r-cran-compatibility.h/.cpp` is force-included in the C files. It sends stdout/stderr/`perror` to a buffer that is
    shown on the R console from the main R thread, and replaces `abort()`. On Windows it also provides `posix_memalign` (malloc; alignment is only a
    speed hint because the code uses unaligned loads), the locale functions on top of the UCRT `_create_locale` / `_towlower_l` / ... (a UTF-8 locale;
    `wint_t` is 16-bit on Windows, so code points outside the BMP are not lowercased), `_FILE_OFFSET_BITS=64`, and `mmap` / `munmap` via
    `CreateFileMapping` / `MapViewOfFile`.
  - `src/win-compat/sys/mman.h`: a minimal `sys/mman.h`, only on the include path on Windows.
- BLAS selection in `configure`:
  1. `COHERE_BLAS_CFLAGS` / `COHERE_BLAS_LIBS` if given (your own CBLAS)
  2. macOS: Apple Accelerate (`src/blas-accelerate/cblas.h` wraps `<Accelerate/Accelerate.h>`)
  3. OpenBLAS: `pkg-config openblas`, Homebrew, the OpenBLAS of Rtools (`LOCAL_SOFT/include/openblas`), `-lopenblas` with common include paths
  4. otherwise a built-in portable `cblas_sgemm` / `cblas_sgemv` in `src/blas-fallback` (cache-blocked, GCC/clang vector extensions)

  `COHERE_BLAS=openblas|accelerate|fallback` forces a choice. `COHERE_CFLAGS` adds compile flags, e.g. `-O3 -march=native`.
- OpenMP is used when R's compiler supports it. The C OpenMP flag is filled in by `configure` (read from R's `Makeconf`), and linking uses `$(SHLIB_OPENMP_CXXFLAGS)`.
- The model catalog `inst/models/models.csv` is generated from upstream's `models.json` by `tools/models-to-csv.R`. The upstream test fixtures are left out.
- The R API, in the style of audio.tstt:
  - `cohere(x = "nano", threads = 1, timestamps = FALSE, ...)`: load by name (`"nano"`, `"2b"`; downloaded if needed), by folder, or from a `cohere_download_model()` result.
    The thread count is fixed at load time, as in cohere-asr.
  - `predict(model, newdata, language = "auto", mode = c("verbatim", "clean"), timestamps = FALSE, segment_seconds = 35, search_seconds = 5, verbose = FALSE)`:
    `newdata` is a PCM16 WAV file (any sample rate or channel count) or a numeric 16 kHz mono vector. Returns `text`, `words` (data.frame word/start/end),
    `n_samples`, `duration`, `stats` (encode_ms, decode_ms, tokens, segments) and `timing`. With `verbose = TRUE` the text is printed while it is decoded.
  - `cohere_download_model(x = c("nano", "2b"), model_dir, overwrite)`: downloads the pinned files into `model_dir/cohere-transcribe-2.0-nano`
    (or `cohere-transcribe-2.0`), checks sizes, and on R >= 4.5.0 checks the SHA-256 of the weights with `tools::sha256sum`. Files that already exist are not downloaded again.
  - `cohere_models()`, `cohere_languages()` (14 languages), `cohere_read_wav()`, `cohere_backend()` (which BLAS, whether OpenMP is used)

### 4. Problems found while building and testing, and their fixes

- **Rtools OpenBLAS was not found at first.** The top-level `cblas.h` in Rtools is the reference CBLAS, without `openblas_set_num_threads`.
  OpenBLAS's own header is in `include/openblas`. A candidate for this was added. When R runs configure, `pkg-config` finds it.
- **`R CMD config` does not know `SHLIB_OPENMP_CFLAGS`.** Its error text ended up in the flags. It is now read from R's `Makeconf` with `make -f`.
- **`fleurs-nl.wav` failed to load:** it was a float32 WAV and cohere-asr reads only PCM16. The package sample was converted to PCM16 (this also halves its size),
  and the error message now suggests converting audio with `av::av_audio_convert()`.
- **An intermittent install failure after switching BLAS.** Object files of the previous build were reused (e.g. a `cpu.o` built against OpenBLAS but linked
  without `-lopenblas`). `configure` now removes old object files every time it runs.
- **R CMD check NOTE on the OpenMP macros:** with C code using OpenMP but C++ linking, every combination of `SHLIB_OPENMP_CFLAGS` / `SHLIB_OPENMP_CXXFLAGS`
  gave a NOTE. This was solved by letting configure fill in the C flag value and linking with `$(SHLIB_OPENMP_CXXFLAGS)`.
- A long line in an example (> 100 characters) was shortened.
- On request, the `\donttest{}` blocks were removed: all examples run. To avoid downloading 912 MB per example, they use the default `model_dir`
  (`TRANSCRIBE_MODEL_DIR` or the working directory) and do not delete the model, so it is downloaded once and reused.

### 5. Later additions

- **French sample:** `inst/samples/fleurs-fr.wav` (FLEURS, CC-BY-4.0, as provided in the transcribe.cpp repository, PCM16, 10.2 s) was added.
  The examples of `predict.cohere` show Dutch and French with the language code, the language name and automatic detection, clean mode,
  word timestamps, and a recording with Dutch followed by French (the language is detected per chunk):

  ```
  L'accident a eu lieu en terrain montagneux, et il semblerait que cela ait été causé par un incendie malveillant.
  ```

  ```
  De eerste kerstboebloesemfeesten van Japan werden georganiseerd door de keizer en waren alleen bedoeld voor hemzelf en andere aristocraten
  aan het keizerlijke hof. L'accident a eu lieu en terrain montagneux, et il semblerait que cela ait été causé par un incendie malveillant.
  ```
- **Examples and tests:** the examples show how to use each function and run without `\donttest`/`\dontrun`. They contain no assertions
  and no `try()` calls: all checks (`stopifnot`) and expected errors were moved to `inst/tinytest/test_predict.R`, which covers loading,
  downloading, English, Dutch and French transcription, auto language detection, clean mode, word timestamps, numeric input, chunking,
  mixed-language audio, verbose output, silence and the error cases. The model tests run at home and on CI (`TINYTEST_CI=yes` in `tests/tinytest.R`).
- **CUDA:** `COHERE_CUDA=1` compiles the upstream CUDA backend (`src/cohere-asr/gpu.cu`, `gpu_kernels.h`, `gpu_parallel.h`) with nvcc and links
  cuBLAS instead of the CPU backend. `CUDA_HOME` and `COHERE_CUDA_ARCH` (default `native` if `nvidia-smi` finds a GPU, otherwise `all-major`)
  can be set. This is Linux only (also WSL): on Windows nvcc needs MSVC while R uses Rtools (MinGW), and configure stops with a clear message there.
  - `gpu.cu` was compiled successfully with nvcc 12.8 for the local RTX 4090 (`-arch=native`). This shows that the CUDA sources compile, but
    the R build of the CUDA backend was not run locally: WSL Ubuntu has the GPU but no R or nvcc, and installing them there (micromamba)
    was blocked by the permission check of the session.
  - A first version of the Makevars rule for `gpu.o` became the default make target and broke the Windows build. `all: $(SHLIB)` was added first.
- **CI** (`.github/workflows/R-CMD-check.yml`): R CMD check --as-cran on Windows, macOS (arm64, Accelerate), Ubuntu (devel, release, oldrel,
  with OpenBLAS, and release with the built-in fallback BLAS), with the Nano model cached between runs. A separate Ubuntu job installs the CUDA 12.8
  toolkit, installs the package with `COHERE_CUDA=1` and checks that the CUDA backend is used. The GitHub runners have no GPU, so that job checks
  compiling, linking and loading, not transcription on a GPU.

### 6. Logo, push, CI and the 2B model

- **Logo:** `tools/logo-audio-cohere.svg` (sound wave, arrow, transcript card with the R logo, a word-timestamp timeline and speech bubbles with the 14 languages: EN, NL, FR, DE, ES, IT, PT, PL, EL, AR, JA, KO, VI, ZH
  on request extended from EN/NL/FR to all 14), rendered to `tools/logo-audio-cohere-x100.png` with magick. It is in the README, together with a note that the package is vibe-coded.
- **Push and CI:** the package was committed and pushed to https://github.com/bnosac/audio.cohere (main). On the first CI run, R CMD check
  passed on Windows, macOS (arm64), Ubuntu R-devel, release and oldrel, and Ubuntu with the fallback BLAS. The CUDA job failed twice before it passed:
  - the `Jimver/cuda-toolkit` action had no packages for the Ubuntu version of `ubuntu-latest`
  - the `nvidia/cuda` devel container filled the disk of the runner
  - the fix: an `ubuntu-24.04` runner, some disk space freed, and only `cuda-nvcc-12-8`, `cuda-cudart-dev-12-8` and `libcublas-dev-12-8` installed
    from the NVIDIA apt repository. This job builds the package with `COHERE_CUDA=1` and checks that `cohere_backend()` reports CUDA.
- **2B model:** downloaded with `cohere_download_model("2b")` (4.29GB, 2.4 minutes, SHA-256 checked). After loading it uses about 8GB of
  memory and loads in 15 seconds. On 8 threads it runs at about 1.25 times real time (11 seconds of audio in 13.7 seconds). It transcribes
  English, Dutch (`kerstbloesemfeesten`, where Nano gives `kerstboezenfeesten`) and French correctly, also with word timestamps.
  The examples of `cohere`, `predict.cohere` and `cohere_download_model` also use the 2B model. `inst/tinytest/test_predict_2b.R` tests it.
  Because of its memory use, the macOS R CMD check runs on `macos-15-intel` (14GB). A separate `macos-latest` (arm64, 7GB) job installs the
  package with Accelerate and runs the unit tests of the Nano model.

## Results (Windows 11, R 4.5.0, Rtools45, OpenBLAS from Rtools, OpenMP)

The Nano model was downloaded (912,147,414 bytes; SHA-256 `4b59b6ce...edc14`, matching the pinned hash). It loads in about 0.8 seconds.

```
Cohere transcription of 11.0 seconds of audio (took 1.06 seconds)
And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

Word timestamps (`mode = "clean"`, `timestamps = TRUE`):

```
         word start   end
1         And  0.32  0.58
2         so,  0.58  0.96
3          my  0.96  1.25
4      fellow  1.25  1.62
5  Americans,  1.62  2.39
6         ask  3.28  3.84
...
22   country.  9.98 10.48
```

Dutch (also with `language = "auto"`):

```
Cohere transcription of 14.6 seconds of audio (took 1.25 seconds)
De eerste kerstboezenfeesten van Japan werden georganiseerd door de keizer en waren alleen bedoeld voor hemzelf en andere aristocraten aan het keizerlijke hof.
```

Other checks:

- A 44.1 kHz stereo version of `jfk.wav` gives the same text (resampling and channel averaging work). `language = "English"` works as well as `"en"`.
- A 62-second file (jfk + Dutch + jfk + Dutch + jfk) was split into 2 chunks, mixed languages were detected automatically, and the word timestamps continue across
  chunks (last word at 61.3 s). With `segment_seconds = 10` it was split into 8 chunks.
- A numeric vector from `cohere_read_wav()` gives exactly the same transcript as the file.
- Silence returns an empty text. Errors are clear for an unknown language, NA samples, a non-WAV file, timestamps on a model loaded without them,
  and an unknown model name.

Speed on `jfk.wav` (11 seconds of audio), OpenBLAS:

| threads | seconds |
|--------:|--------:|
| 1       | ~6.9    |
| 4       | ~1.25   |
| 8       | ~0.9    |
| 16      | ~1.1    |

The built-in fallback BLAS (`COHERE_BLAS=fallback`) gives identical transcripts and is close in speed with 8 threads (1.16 s for jfk.wav).
One run in the session was about 6 times slower than normal. Repeated benchmarks showed that this came from other load on the machine at the time, not from the package.

Unit tests: `inst/tinytest/test_predict.R` (Nano model, 81 tests) and `inst/tinytest/test_predict_2b.R` (2B model, 20 tests), all passed.
They download the models, so they only run at home or on CI (`TINYTEST_CI=yes`); without the models only the tests which need no model run.

`R CMD check --as-cran --no-manual` (with `TRANSCRIBE_MODEL_DIR` pointing to the downloaded models and `TINYTEST_CI=yes`, so that all examples
and all unit tests really run, with both models): 0 errors, 0 warnings, 2 NOTEs:

- CRAN incoming feasibility: it is a new submission, and when the check first ran the GitHub repository did not exist yet (404)
- examples which take more than 5 seconds: `predict.cohere` (about 4 minutes on 2 threads, of which most is the 2B model) and `cohere`
  (about 24 seconds, loading the models). They really transcribe audio.

On GitHub Actions, the run of commit `41de96e` passed on all jobs: Windows, macOS, Ubuntu R-devel, release and oldrel, Ubuntu with the fallback BLAS
and the CUDA build.

## What was not tested

- Linux and macOS were not tested on this machine. They are tested on GitHub Actions: R CMD check on Ubuntu (OpenBLAS and the fallback BLAS) and macOS
  (Accelerate, Intel), and Apple Silicon (Accelerate) with the Nano model.
- The CUDA backend was compiled and linked on GitHub Actions and `gpu.cu` was compiled locally with nvcc for an RTX 4090, but no transcription
  on an NVIDIA GPU was run through R: CI runners have no GPU, and installing R and nvcc in WSL (which has the GPU) was blocked by the permission
  check of the session.
- The Homebrew OpenBLAS path of `configure` on macOS was not tested (Accelerate is found first).
- Transcription can not be interrupted from R once it has started (cohere-asr has no cancel hook).

## Package layout

```
DESCRIPTION, NAMESPACE, LICENSE, LICENSE.note, NEWS.md, README.md
configure, configure.win, cleanup, cleanup.win
R/cohere.R           cohere(), predict.cohere(), cohere_languages(), cohere_read_wav(), cohere_backend()
R/models.R           cohere_models(), cohere_download_model()
src/cohere-asr/      upstream cohere-asr CPU sources, unmodified
src/r-cran-compatibility/   console redirection + Windows shims, force-included
src/win-compat/sys/mman.h   mmap for Windows
src/blas-fallback/   portable cblas_sgemm/cblas_sgemv
src/blas-accelerate/ cblas.h wrapper for Apple Accelerate
src/rcpp_cohere.cpp  the Rcpp glue
src/cohere_info.c    build info (BLAS, OpenMP)
inst/models/models.csv      pinned model files (from upstream models.json)
inst/samples/        jfk.wav, fleurs-nl.wav, fleurs-fr.wav (PCM16)
inst/tinytest/       unit tests: test_predict.R (Nano) and test_predict_2b.R (2B)
tools/               models.json, the script which makes models.csv, the logo (svg and png)
dev/                 (not in the package build) the downloaded Nano and 2B models
```
