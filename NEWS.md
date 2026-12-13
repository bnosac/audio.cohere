## CHANGES IN audio.cohere VERSION 0.1.0

- predict.cohere returns its output structured as in R package audio.whisper: n_segments, data (segment, segment_offset, from, to, text), tokens (the words with token_from/token_to), params, timing, next to text and stats. Each chunk of the audio is a segment.
- The Metal backend of cohere-asr can be used on macOS with COHERE_METAL=1
- The language argument of predict.cohere uses match.arg: 'auto' (the default) or one of the 14 language codes, language names are no longer accepted

- Initial version based on cohere-asr commit 41d2e04e75ed663a369b477e06eda7d29012f14f (Thu Dec 10 2026), the CPU backend
  - the upstream sources in src/cohere-asr are kept as is: src/r-cran-compatibility/r-cran-compatibility.h is force-included in these C files
    - output on stdout/stderr and perror goes to the R console, abort() no longer terminates R
    - on Windows: mmap/munmap (CreateFileMapping/MapViewOfFile), posix_memalign, the POSIX 2008 locale functions of the word timestamps and 64-bit file sizes
  - configure looks for a CBLAS: Accelerate (macOS), OpenBLAS (pkg-config, Rtools, -lopenblas), otherwise the portable matrix products in src/blas-fallback are used
  - OpenMP is used if the compiler of R supports it
  - COHERE_CUDA=1 compiles the CUDA backend (src/cohere-asr/gpu.cu with nvcc and cuBLAS) instead of the CPU backend, Linux only
- Added function cohere to load a model, predict.cohere to transcribe audio (with word timestamps), cohere_download_model and cohere_models to download the
  Cohere Transcribe 2 and Cohere Transcribe 2 Nano models from Hugging Face, cohere_languages, cohere_read_wav and cohere_backend
- inst/samples: jfk.wav, the Dutch fleurs-nl.wav (PCM16) and the French fleurs-fr.wav
- All examples run, with the Cohere Transcribe 2 Nano and the Cohere Transcribe 2 (2B) model. The unit tests are in inst/tinytest (test_predict.R for Nano, test_predict_2b.R for 2B), they download the models and run at home and on continuous integration
