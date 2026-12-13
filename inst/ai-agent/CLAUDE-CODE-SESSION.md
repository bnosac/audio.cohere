# How audio.cohere was created with Claude Code

This file gives an overview of how the R package audio.cohere was built in a Claude Code session on 2026-12-13:
the requests, the core decisions, what was done, the problems found and the results.

## Requests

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
- *add the transcription of https://github.com/jwijffels/example to the README* (5 minutes of English audio: 37.8 seconds with the Nano model on 8 threads),
  and *split README examples which need a scrollbar over several lines*
- *measure the speed difference between CUDA and CPU based on the R package* and *add the Metal backend, with unit tests and
  a speed measurement in CI*
- *align the output of predict as close as possible to the output of predict in audio.whisper*
- *only check the SHA-256 if R >= 4.5 and make sure it runs on older versions of R*
- *add unit tests for sgemm.c, without exposing it in R other than as internal functions*: `inst/tinytest/test_blas.R`
  (301 tests, all combinations of order and transposes, sizes which do and do not fill the vectors, the cache blocks, alpha/beta,
  leading dimensions with padding, increments of sgemv; the values are multiples of 1/64 so that the results must be exactly equal
  to the matrix products of R). They pass with the fallback and with OpenBLAS; 2 bugs planted in sgemm.c were found by 15 failing tests
- *add a CI/CD based on rhub* as in audio.tstt (`.github/workflows/rhub.yaml`, started manually)
- README: *short installation instructions with a collapsible section with the installation options, CUDA and Metal*,
  *a sticker, inspired by the sticker of bnosac/wavesurfer*

## The upstream source code of cohere-asr is kept as is

cohere-asr (https://github.com/antirez/cohere-asr.c, MIT License, Salvatore Sanfilippo) is included in `src/cohere-asr` at commit
`41d2e04e75ed663a369b477e06eda7d29012f14f` (Thu Dec 10 2026). **The raw upstream source files are not modified.**
Each file in `src/cohere-asr` was compared with the file of that commit: all 15 are byte-identical (apart from line endings):

`cohere_asr.c`, `cohere_asr.h`, `timing.c`, `checkpoint.c`, `audio.c`, `cpu.c`, `gpu.cu`, `gpu_kernels.h`, `gpu_parallel.h`,
`internal.h`, `backend.h`, `ops.h`, `metal.m`, `shaders.metal`, `LICENSE`.

Not included from upstream: the command line program (`main.c`), the `Makefile`,
`download_model.py` and the tests. `models.json` is kept in `tools/` and converted to `inst/models/models.csv`.

Everything which adapts cohere-asr to R lives in separate files, see the core decisions below.

## Core decisions

(The list below was extended during the session: points 9 to 11.)

1. **Follow audio.tstt.** Of the three related packages, audio.tstt is the closest: it also wraps a plain C library. Taken from it:
   the force-included `r-cran-compatibility` header, `configure`/`configure.win` writing `src/Makevars` from `src/Makevars.in`, `cleanup`,
   the R API style (a constructor loading a model by name or path, `predict()`, `print()`, a `*_download_model()` returning a 1-row data.frame with
   `download_failed`/`download_message`), `TRANSCRIBE_MODEL_DIR` as the default model folder, tinytest tests and the GitHub Actions workflow.
   From audio.transcribe: downloading to a `.part` file with a size check, and the default `model_dir` in the examples.
2. **Do not change the upstream code; adapt it from the outside.** `src/r-cran-compatibility/r-cran-compatibility.h` is force-included
   (`-include`) in the C files of cohere-asr:
   - output on stdout/stderr and `perror` goes to a buffer which is shown on the R console from the main R thread, `abort()` no longer ends R
     (requirements of Writing R Extensions / R CMD check)
   - Windows, which upstream does not target: `mmap`/`munmap` (`CreateFileMapping`/`MapViewOfFile`, with `src/win-compat/sys/mman.h`),
     `posix_memalign` (malloc; the code uses unaligned loads so alignment only matters for speed), the POSIX 2008 locale functions
     `newlocale`/`freelocale`/`towlower_l`/`iswdigit_l`/`iswalnum_l` used by the word timestamps (on top of the UCRT `_create_locale` functions;
     `wint_t` is 16-bit on Windows, so code points outside the Basic Multilingual Plane are not lowercased), and `_FILE_OFFSET_BITS=64`
     because the weights of the 2B model are larger than 2GB.
3. **Use the original Hugging Face weights.** The model is a folder with `model.safetensors` (BF16), `tokenizer.json` and
   `alignment_tokenizer/tokenizer.json`, exactly as cohere-asr reads it. `cohere_download_model()` downloads the revisions which cohere-asr pins
   in `models.json`, checks the file sizes and, on R >= 4.5.0, the SHA-256 of the weights. No model conversion.
4. **The CPU backend by default, with the best BLAS available.** The CPU backend needs single precision CBLAS (`cblas_sgemm`, `cblas_sgemv`)
   and `openblas_set_num_threads`, which R's own BLAS does not provide. `configure` chooses, in this order:
   1. your own CBLAS: `COHERE_BLAS_CFLAGS` / `COHERE_BLAS_LIBS`
   2. macOS: Apple Accelerate (`src/blas-accelerate/cblas.h` wraps `<Accelerate/Accelerate.h>`)
   3. OpenBLAS: `pkg-config openblas`, Homebrew, the OpenBLAS of Rtools on Windows, `-lopenblas`
   4. otherwise the package's own portable `cblas_sgemm`/`cblas_sgemv` in `src/blas-fallback`, so that the package always installs.
      No R package exports a single precision CBLAS. Eigen (RcppEigen) was tried as the fallback: identical transcripts but 10-15% slower
      than the package's own C code (jfk.wav, Nano: 1.36 versus 1.16 seconds on 8 threads, 6.61 versus 5.96 seconds on 1 thread),
      next to an extra dependency and heavier compilation, so the own C fallback was kept.

   `COHERE_BLAS=openblas|accelerate|fallback` forces a choice. OpenMP is used if the compiler of R supports it. `COHERE_CFLAGS` adds compile flags.
5. **CUDA as an opt-in on Linux.** `COHERE_CUDA=1` compiles the upstream CUDA backend (`gpu.cu`) with nvcc and links cuBLAS instead of the CPU backend
   (`CUDA_HOME`, `COHERE_CUDA_ARCH` can be set). Not on Windows: nvcc requires MSVC while R packages are compiled with Rtools (MinGW).
   Not on macOS: there is no CUDA. configure stops with a clear message there.
6. **R API:**
   - `cohere(x = "nano", threads = 1, timestamps = FALSE, ...)`: load a model by name (`"nano"`, `"2b"`; downloaded if needed), by folder or from
     a `cohere_download_model()` result. The number of threads is fixed when the model is loaded, as in cohere-asr. `timestamps = TRUE` also loads the
     heads needed for word timestamps.
   - `predict(model, newdata, language = "auto", mode = c("verbatim", "clean"), timestamps = FALSE, segment_seconds = 35, search_seconds = 5, verbose = FALSE)`:
     `newdata` is a PCM16 WAV file (any sample rate or number of channels) or a numeric vector of 16 kHz mono samples. Returns `text`, `words`
     (data.frame word/start/end), `n_samples`, `duration`, `stats` (encode_ms, decode_ms, tokens, segments) and `timing`.
   - `cohere_download_model()`, `cohere_models()`, `cohere_languages()` (the 14 languages), `cohere_read_wav()`, `cohere_backend()`
7. **Examples show, tests check.** All examples run (no `\donttest`/`\dontrun`) and show how to use the functions, also with the 2B model
   and with Dutch and French audio. They contain no assertions and no `try()`. All checks and expected errors are in
   `inst/tinytest/test_predict.R` (Nano) and `inst/tinytest/test_predict_2b.R` (2B). The tests that need a model run at home and on CI
   (`TINYTEST_CI=yes`). The examples use the default `model_dir` and do not delete the models, so each model is downloaded only once.
8. **Samples:** `jfk.wav` (English), `fleurs-nl.wav` (Dutch) and `fleurs-fr.wav` (French, FLEURS, CC-BY-4.0, from the transcribe.cpp repository).
   cohere-asr reads only PCM16 WAV, so the Dutch sample, which was a float32 WAV, was converted to PCM16.
9. **Output as audio.whisper.** `predict` returns `n_segments`, `data` (segment, segment_offset, from, to, text), `tokens`
   (the words with token_from/token_to, if `timestamps = TRUE`), `params` and `timing` as `predict` of audio.whisper, next to `text`
   and `stats`. Each chunk of the audio is a segment. cohere-asr only returns the joined text, so the segments are found without changing
   cohere-asr: on the CPU and with Metal the audio is given to `cohere_transcribe_stream` by a reader, which cohere-asr calls after each
   chunk (this tells where each chunk ends, and the text emitted before belongs to that chunk). With CUDA, where long audio is decoded in
   parallel, the chunks are computed as cohere-asr computes them (a copy of its `quiet_cut` in `src/rcpp_cohere.cpp`) and the text
   of each chunk, emitted at once, is matched with them.
10. **Metal as an opt-in on macOS.** `COHERE_METAL=1` compiles the upstream `metal.m` (unmodified) instead of `cpu.c`. configure writes
   `src/cohere-asr/build/shaders.h` with the bytes of `ops.h`, `gpu_kernels.h` and `shaders.metal`, as the upstream Makefile does with `xxd`.
11. **nvcc uses the C++ compiler of R as host compiler** (`-ccbin`). Another one can be set with `COHERE_CUDA_CCBIN` (named as the other COHERE_ variables, no ggml names
   as the package has nothing to do with ggml), `CUDAHOSTCXX` (CMake) or `NVCC_CCBIN` (nvcc). `CUDA_PATH` (as in audio.whisper) can be used next to `CUDA_HOME`: on Ubuntu 26.04 the default gcc 15 is newer
   than CUDA 12.8 supports.

## Problems found and how they were solved

- **Rtools OpenBLAS was not found at first.** The top-level `cblas.h` of Rtools is the reference CBLAS, without `openblas_set_num_threads`.
  The header of OpenBLAS is in `include/openblas`. A candidate for it was added; when R runs configure, `pkg-config` finds it.
- **`R CMD config` does not know `SHLIB_OPENMP_CFLAGS`.** Its error text ended up in the flags. It is now read from R's `Makeconf` with `make -f`.
- **Intermittent install failure after switching BLAS.** Object files of the previous build were reused (a `cpu.o` built against OpenBLAS but linked
  without `-lopenblas`). `configure` now removes old object files.
- **R CMD check NOTE on the OpenMP macros:** C code with OpenMP but C++ linking gave a NOTE for every combination of `SHLIB_OPENMP_CFLAGS` /
  `SHLIB_OPENMP_CXXFLAGS`. configure now fills in the C flag, and linking uses `$(SHLIB_OPENMP_CXXFLAGS)`.
- **The Makevars rule for `gpu.o` became the default make target** and broke the Windows build. `all: $(SHLIB)` was added first.
- **CUDA on GitHub Actions** failed twice: the `Jimver/cuda-toolkit` action had no packages for the Ubuntu version of `ubuntu-latest`, and the
  `nvidia/cuda` devel container filled the disk of the runner. Solved with an `ubuntu-24.04` runner, some disk space freed, and only
  `cuda-nvcc-12-8`, `cuda-cudart-dev-12-8` and `libcublas-dev-12-8` installed from the NVIDIA apt repository.
- **Memory of the 2B model:** it needs about 8GB once loaded, the `macos-latest` (arm64) runners have 7GB. R CMD check on macOS runs on
  `macos-15-intel` (14GB). `macos-latest` (arm64, Accelerate) is in the R-CMD-check matrix with `models: 'nano'`: R CMD check without the
  examples and without the tests which need a model, followed by the unit tests of the Nano model.
- **Speed outlier:** one run was about 6 times slower than normal. Repeated benchmarks showed that this came from other load on the machine.

## Results (Windows 11, R 4.5.0, Rtools45, OpenBLAS from Rtools, OpenMP)

Both models were downloaded with the package, and their SHA-256 matched the pinned hashes:
- Nano: 912MB, loads in 0.8 seconds
- 2B: 4.29GB, downloaded in 2.4 minutes, loads in 15 seconds, uses about 8GB of memory

Nano, English, 8 threads:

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

Dutch and French (Nano; also with `language = "auto"`):

```
De eerste kerstboezenfeesten van Japan werden georganiseerd door de keizer en waren alleen bedoeld voor hemzelf en andere aristocraten aan het keizerlijke hof.
L'accident a eu lieu en terrain montagneux, et il semblerait que cela ait été causé par un incendie malveillant.
```

The 2B model transcribes the same samples correctly, slightly more accurately (`kerstbloesemfeesten`); it takes about 1.25 times real time on 8 threads.

Other checks:

- A 44.1 kHz stereo version of `jfk.wav` gives the same text (resampling, channel averaging). The `language` argument only takes `'auto'` or a 2-letter code (`match.arg`), not the name of the language.
- A 62-second file (English, Dutch, English, Dutch, English) and a recording with Dutch followed by French: the language is detected per chunk,
  and the word timestamps continue across chunks.
- A numeric vector from `cohere_read_wav()` gives exactly the same transcript as the file. Silence gives an empty text.
- Clear errors for an unknown language, NA samples, a file which is not a PCM16 WAV, timestamps on a model loaded without them and an unknown model.

Speed of the Nano model on `jfk.wav` (11 seconds of audio), OpenBLAS:

| threads | seconds |
|--------:|--------:|
| 1       | ~6.9    |
| 4       | ~1.25   |
| 8       | ~0.9    |
| 16      | ~1.1    |

The built-in fallback BLAS gives identical transcripts and is close in speed on 8 threads (1.16 seconds).

Unit tests: `test_predict.R` (Nano, 81 tests) and `test_predict_2b.R` (2B, 20 tests), all passed.

`R CMD check --as-cran --no-manual`, with both models available and `TINYTEST_CI=yes`, so that all examples and all unit tests really run:
0 errors, 0 warnings, 2 NOTEs:

- CRAN incoming feasibility: a new submission, and when the check first ran the GitHub repository did not exist yet (404)
- examples which take more than 5 seconds (`predict.cohere` about 4 minutes on 2 threads, mostly the 2B model; `cohere` about 24 seconds)

The package is on https://github.com/bnosac/audio.cohere. On GitHub Actions the run of commit `41de96e` passed on all jobs:
Windows, macOS, Ubuntu R-devel, release and oldrel, Ubuntu with the fallback BLAS and the CUDA build.

## CUDA versus CPU, measured with the R package

In WSL (Ubuntu 26.04) on the same laptop, with R 4.5, the CUDA 12.8 toolkit and OpenBLAS installed with micromamba: an NVIDIA GeForce
RTX 4090 Laptop GPU versus OpenBLAS on 8 threads of an Intel Core i9-13900HX. All unit tests passed with CUDA (106 Nano, 20 2B).
Time of `predict` with the model loaded (`tools/benchmark.R`):

| Model | Audio       | CPU    | CUDA    | Speedup |
|-------|-------------|-------:|--------:|--------:|
| Nano  | 11 seconds  | 0.98 s | 0.047 s | 20.6x   |
| Nano  | 5 minutes   | 19.5 s | 0.71 s  | 27.6x   |
| 2B    | 11 seconds  | 1.86 s | 0.073 s | 25.5x   |
| 2B    | 5 minutes   | 55.3 s | 1.19 s  | 46.5x   |

Metal versus Accelerate (3 threads), Nano model, on the GitHub Actions `macos-latest` arm64 runner (Metal job of the CI):
106 Nano tests pass with Metal; jfk 1.34 s versus 0.32 s (4.2x), 5 minutes 48.3 s versus 11.7 s (4.1x).

## What was not tested

- Linux and macOS were not tested on this machine, they are tested on GitHub Actions: R CMD check on Ubuntu (OpenBLAS and the fallback BLAS)
  and Windows; the full R CMD check on an Intel Mac (Accelerate, 14GB memory, with the 2B model); on Apple Silicon (Accelerate)
  R CMD check without the examples (the 2B model needs more memory than the 7GB of the runner) and the unit tests of the Nano model.
  The Intel Mac job installs R from CRAN itself: r-lib/actions/setup-r always installs qpdf with Homebrew on macOS, which fails on
  the macos-15-intel runners, and qpdf is only needed to check the size of PDF files (the package has none).
- Metal was not tested on a real Mac, only on the GitHub Actions macOS arm64 runners (virtual machines with 3 cores).
- The Homebrew OpenBLAS path of `configure` on macOS was not tested (Accelerate is found first).
- Transcription can not be interrupted from R once it has started (cohere-asr has no cancel hook).

## Package layout

```
DESCRIPTION, NAMESPACE, LICENSE, LICENSE.note, NEWS.md, README.md
configure, configure.win, cleanup, cleanup.win
R/cohere.R                  cohere(), predict.cohere(), cohere_languages(), cohere_read_wav(), cohere_backend()
R/models.R                  cohere_models(), cohere_download_model()
src/cohere-asr/             upstream cohere-asr sources (CPU and CUDA backends), unmodified
src/r-cran-compatibility/   console output and Windows functions, force-included in the cohere-asr C files
src/win-compat/sys/mman.h   mmap for Windows
src/blas-fallback/          portable cblas_sgemm/cblas_sgemv
src/blas-accelerate/        cblas.h for Apple Accelerate
src/rcpp_cohere.cpp         the Rcpp glue
src/cohere_info.c           build information (BLAS, OpenMP)
inst/models/models.csv      the pinned model files (from upstream models.json)
inst/samples/               jfk.wav, fleurs-nl.wav, fleurs-fr.wav (PCM16)
inst/tinytest/              test_predict.R (Nano) and test_predict_2b.R (2B)
tools/                      models.json, the script which makes models.csv, the logo
dev/                        (not in the package build) the downloaded models
```
