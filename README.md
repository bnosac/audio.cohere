# audio.cohere <img src="tools/sticker-audio-cohere.png" align="right" height="139" alt="audio.cohere sticker"/>

**Offline speech-to-text in R in 14 languages**, using [Cohere Transcribe 2](https://cohere.com/blog/transcribe-2) and [cohere-asr](https://github.com/antirez/cohere-asr.c).

This repository contains an R package which is an Rcpp wrapper around cohere-asr, the C implementation of the Cohere Transcribe 2 models.

<img src="tools/logo-audio-cohere-x100.png" align="left" alt="audio.cohere logo" style="margin-right: 15px"/>

- :microphone: Transcribe WAV files or numeric audio vectors, fully offline
- :globe_with_meridians: 14 languages, with automatic language detection: Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese and Chinese
- :stopwatch: Segments and word timestamps, punctuated text, a *verbatim* and a *clean* mode (without fillers and repetitions)
- :package: The model is run directly from the original weights of Hugging Face (safetensors), no model conversion needed
- :zap: On the CPU with OpenBLAS (Linux, Windows) or Accelerate (macOS) and OpenMP, on an NVIDIA GPU with CUDA (Linux) or on the GPU of a Mac with Metal

<br clear="left"/>

## Installation

```r
## from GitHub
remotes::install_github("bnosac/audio.cohere")
## or from the bnosac r-universe
install.packages("audio.cohere", repos = c("https://bnosac.r-universe.dev", "https://cloud.r-project.org"))
```

> :rocket: **For faster transcriptions, read the installation options below.** How fast the package transcribes depends on how it was installed:
> with OpenBLAS on the CPU, or on a GPU with CUDA (up to 47 times faster than the CPU) or Metal (about 4 times faster than the CPU).
> Run `cohere_backend()` to see what your installation uses.

<details>
<summary><b>Installation options: BLAS, CUDA (NVIDIA GPU), Metal (Mac) and their speed</b></summary>

### CPU: BLAS

On the CPU, cohere-asr does its matrix products with a BLAS library. Have OpenBLAS available when installing the package

- Windows: OpenBLAS comes with Rtools
- macOS: Apple's Accelerate framework is used
- Linux: install OpenBLAS with e.g. `sudo apt install libopenblas-dev` (Debian/Ubuntu) or `sudo dnf install openblas-devel` (Fedora)

If no OpenBLAS is found, the package uses its own built-in matrix products. Environment variables which can be set before installing the package

- `COHERE_BLAS=openblas|accelerate|fallback`: use this BLAS instead of looking for one
- `COHERE_BLAS_CFLAGS` and `COHERE_BLAS_LIBS`: compiler and linker flags of another CBLAS library, it needs to provide
  `cblas_sgemm`, `cblas_sgemv` and `openblas_set_num_threads`
- `COHERE_CFLAGS`: extra flags to compile cohere-asr, e.g. `COHERE_CFLAGS="-O3 -march=native"`

```r
Sys.setenv(COHERE_CFLAGS = "-O3 -march=native")
remotes::install_github("bnosac/audio.cohere", force = TRUE)
```

### CUDA (NVIDIA GPU)

On Linux (also in WSL) the CUDA backend of cohere-asr can be used instead of the CPU.
This needs the CUDA toolkit (nvcc and cuBLAS e.g. `sudo apt install -y cuda-toolkit-13-1`). Set these environment variables before installing

- `COHERE_CUDA=1`: compile the CUDA backend
- `CUDA_HOME` (or `CUDA_PATH`): the folder of the CUDA toolkit, defaults to the folder of `nvcc` on the PATH, otherwise `/usr/local/cuda`
- `COHERE_CUDA_ARCH`: the GPU architecture for `nvcc -arch`, defaults to `native` if `nvidia-smi` finds a GPU,
  otherwise `all-major`, e.g. `sm_89`
- `COHERE_CUDA_CCBIN`: the host compiler of nvcc (`nvcc -ccbin`), defaults to the C++ compiler of R.
  `CUDAHOSTCXX` (CMake) and `NVCC_CCBIN` (nvcc) work as well

```r
Sys.setenv(COHERE_CUDA = 1, CUDA_HOME = "/usr/local/cuda")
remotes::install_github("bnosac/audio.cohere", force = TRUE)
library(audio.cohere)
cohere_backend()
```

With CUDA, chunks of long audio are decoded in parallel on the GPU and the `threads` argument is not used.
CUDA is not available on Windows: `nvcc` requires the MSVC compiler while R packages are compiled with Rtools (MinGW), use WSL instead.

### Metal (GPU of a Mac)

On macOS the Metal backend of cohere-asr can be used instead of the CPU. No extra software is needed:
the shaders are compiled by the Metal framework when the model is loaded.

```r
Sys.setenv(COHERE_METAL = 1)
remotes::install_github("bnosac/audio.cohere", force = TRUE)
library(audio.cohere)
cohere_backend()
```

### Speed

Measured with this R package: the time of `predict` with the model loaded, on `jfk.wav` (11 seconds, the median of 3 runs)
and on `example.wav` (5 minutes, see below), with `tools/benchmark.R`.

CUDA versus the CPU on a laptop: NVIDIA GeForce RTX 4090 Laptop GPU versus OpenBLAS on 8 threads of an Intel Core i9-13900HX, in WSL (Ubuntu).

| Model | Audio              | CPU (OpenBLAS) | CUDA      | Speedup   |
|-------|--------------------|---------------:|----------:|----------:|
| Nano  | 11 seconds         | 0.98 s         | 0.047 s   | 20.6x     |
| Nano  | 5 minutes          | 19.5 s         | 0.71 s    | **27.6x** |
| 2B    | 11 seconds         | 1.86 s         | 0.073 s   | 25.5x     |
| 2B    | 5 minutes          | 55.3 s         | 1.19 s    | **46.5x** |

With CUDA, 5 minutes of audio are transcribed in 0.7 seconds with the Nano model (425 times real time) and in 1.2 seconds with the 2B model (253 times real time).

Metal versus the CPU on a Mac: Metal versus Accelerate on 3 threads, with the Nano model,
on the Apple Silicon runner of GitHub Actions (`macos-latest`, a virtual machine with 3 cores, see the Metal job of the CI).

| Model | Audio              | CPU (Accelerate) | Metal     | Speedup   |
|-------|--------------------|-----------------:|----------:|----------:|
| Nano  | 11 seconds (en)    | 1.34 s           | 0.32 s    | 4.2x      |
| Nano  | 15 seconds (nl)    | 2.25 s           | 0.46 s    | 5.0x      |
| Nano  | 10 seconds (fr)    | 1.34 s           | 0.35 s    | 3.8x      |
| Nano  | 5 minutes          | 48.3 s           | 11.7 s    | **4.1x**  |

</details>

## Models

Give `cohere` the name of a model and the model is downloaded from Hugging Face (the exact revision which cohere-asr pins).

| Name   | Model                                                                                              | Parameters | Download | Memory |
|--------|----------------------------------------------------------------------------------------------------|-----------:|---------:|-------:|
| `nano` | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 456M       | 912 MB   | ~2 GB  |
| `2b`   | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)           | 2B         | 4.29 GB  | ~9 GB  |

```r
library(audio.cohere)
model <- cohere("nano", threads = 8)
model <- cohere("2b", threads = 8)

## or download the model first and give its path
path  <- cohere_download_model("nano", model_dir = getwd())
model <- cohere(path, threads = 8)
model <- cohere("cohere-transcribe-2.0-nano", threads = 8)
model
```

```
Cohere Transcribe 2 Nano speech-to-text model
  - path: D:/Work/RForgeBNOSAC/BNOSAC/audio.cohere/cohere-transcribe-2.0-nano
  - threads: 8, word timestamps: no
  - BLAS: OpenBLAS (pkg-config), OpenMP: yes
```

Models are downloaded to the folder of the environment variable `TRANSCRIBE_MODEL_DIR` or, if that is not set, the current working directory.
The model is a folder with the weights in BF16 (`model.safetensors`) and the tokenizers. The weights are expanded to 32-bit floats when the model is loaded.

## Example

```r
library(audio.cohere)
model <- cohere("nano", threads = 8)
audio <- system.file(package = "audio.cohere", "samples", "jfk.wav")
trans <- predict(model, newdata = audio, language = "en")
trans
```

```
Cohere transcription of 11.0 seconds of audio (took 1.01 seconds)
[00:00:00.000 --> 00:00:11.000] And so, my fellow Americans, ask not what your
  country can do for you, ask what you can do for your country.
```

The result is structured as the output of R package [audio.whisper](https://github.com/bnosac/audio.whisper), a list with

- `n_segments` and `data`: the segments with columns segment, segment_offset, from, to and text
- `tokens`: the words with their start and end (if `timestamps = TRUE`)
- `params` and `timing`: the parameters, the duration of the audio and how long the transcription took
- `text` and `stats`: the full transcription and the time spent in the encoder and the decoder

For word timestamps, load the model with `timestamps = TRUE`

```r
model <- cohere("nano", threads = 8, timestamps = TRUE)
trans <- predict(model, newdata = audio, language = "en", timestamps = TRUE)
head(trans$tokens)
```

```
  segment      token   token_from     token_to
1       1        And 00:00:00.320 00:00:00.580
2       1        so, 00:00:00.580 00:00:00.960
3       1         my 00:00:00.960 00:00:01.250
4       1     fellow 00:00:01.250 00:00:01.620
5       1 Americans, 00:00:01.620 00:00:02.390
6       1        ask 00:00:03.280 00:00:03.840
```

The package also comes with a Dutch sample from the FLEURS dataset

```r
audio <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
trans <- predict(model, newdata = audio, language = "nl")
trans
```

```
Cohere transcription of 14.6 seconds of audio (took 1.21 seconds)
[00:00:00.000 --> 00:00:14.640] De eerste kerstboezenfeesten van Japan werden
  georganiseerd door de keizer en waren alleen bedoeld voor hemzelf en andere
  aristocraten aan het keizerlijke hof.
```

And a French sample

```r
audio <- system.file(package = "audio.cohere", "samples", "fleurs-fr.wav")
trans <- predict(model, newdata = audio, language = "fr")
trans
```

```
Cohere transcription of 10.2 seconds of audio (took 0.91 seconds)
[00:00:00.000 --> 00:00:10.200] L'accident a eu lieu en terrain montagneux, et
  il semblerait que cela ait été causé par un incendie malveillant.
```

Audio longer than `segment_seconds` (default 35) is split in chunks at a quiet moment, each chunk is a segment.
With `language = "auto"` the language is detected for each chunk, so a recording with Dutch followed by French gives

```r
nl      <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
fr      <- system.file(package = "audio.cohere", "samples", "fleurs-fr.wav")
samples <- c(cohere_read_wav(nl), cohere_read_wav(fr))
trans   <- predict(model, newdata = samples, language = "auto", segment_seconds = 15)
trans
```

```
Cohere transcription of 24.8 seconds of audio (took 2.26 seconds)
[00:00:00.000 --> 00:00:14.700] De eerste kerstboezenfeesten van Japan werden
  georganiseerd door de keizer en waren alleen bedoeld voor hemzelf en andere
  aristocraten aan het keizerlijke hof.
[00:00:14.700 --> 00:00:24.840] L'accident a eu lieu en terrain montagneux, et
  il semblerait que cela ait été causé par un incendie malveillant.
```

The larger `2b` model is slower but somewhat more accurate (about 8GB of memory)

```r
model <- cohere("2b", threads = 8)
audio <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
trans <- predict(model, newdata = audio, language = "nl")
trans
```

```
Cohere transcription of 14.6 seconds of audio (took 18.50 seconds)
[00:00:00.000 --> 00:00:14.640] De eerste kerstbloesemfeesten van Japan werden
  georganiseerd door de keizer en waren alleen bedoeld voor hemzelf en andere
  aristocraten aan het keizerlijke hof.
```
<details>
<summary><b>More options</b></summary>

## Transcribing a longer recording

Transcribe 5 minutes of English audio (from https://github.com/jwijffels/example).

```r
library(audio.cohere)
download.file("https://github.com/jwijffels/example/raw/main/example.wav",
              destfile = "example.wav", mode = "wb")
model <- cohere("nano", threads = 8)
trans <- predict(model, newdata = "example.wav", language = "en")
trans
```

```
Cohere transcription of 300.2 seconds of audio (took 27.59 seconds)
[00:00:00.000 --> 00:00:32.000] Look at the picture. See the skull, the part of
  bone removed, the Master Race Frankenstein radio controls, the Brain Thoughts
  Broadcasting Radio, the Eyesight Television, the Frankenstein Earphone Radio,
  the Threshold Brainwash Radio, the latest new skull reforming to contain all
  Frankenstein controls, even in thin skulls of white pedigree males. Visible
  Frankenstein controls, the synthetic nerve radio directional antenna loop.
  Make copies for yourself.
[00:00:32.000 --> 00:01:05.500] There is no escape from this worst gangster
  police state using all of the deadly gangster Frankenstein controls. In 1965,
  CIA gangster police beat me bloody, dragged me in chains from Kennedy, New
  York Airport. ...
...
```

```r
trans$data[, c("segment", "from", "to")]
```

```
   segment         from           to
1        1 00:00:00.000 00:00:32.000
2        2 00:00:32.000 00:01:05.500
3        3 00:01:05.500 00:01:38.000
4        4 00:01:38.000 00:02:11.400
5        5 00:02:11.400 00:02:45.300
6        6 00:02:45.300 00:03:17.700
7        7 00:03:17.700 00:03:48.900
8        8 00:03:48.900 00:04:20.700
9        9 00:04:20.700 00:04:55.100
10      10 00:04:55.100 00:05:00.160
```

```r
trans$n_segments
trans$stats
```

```
[1] 10
$encode_ms
[1] 17255.09

$decode_ms
[1] 10311.07

$tokens
[1] 1192

$segments
[1] 10
```

## More options

```r
## Give the language as a 2-letter ISO code, or 'auto' to detect it
cohere_languages()
trans <- predict(model, newdata = "example.wav", language = "auto")
trans <- predict(model, newdata = "example.wav", language = "en")

## mode = 'clean' leaves out fillers and repetitions, mode = 'verbatim' keeps them
trans <- predict(model, newdata = "example.wav", language = "en", mode = "clean")

## Print the text while it is being transcribed
trans <- predict(model, newdata = "example.wav", verbose = TRUE)

## Long audio is split in chunks of at most 35 seconds,
## at a quiet moment in the last 5 seconds of a chunk
trans <- predict(model, newdata = "example.wav", segment_seconds = 20, search_seconds = 3)

## A numeric vector of 16 kHz mono samples in [-1, 1] also works
samples <- cohere_read_wav("example.wav")
trans   <- predict(model, newdata = samples)
```

</details>

## Audio format

The audio needs to be a PCM16 WAV file (any sample rate, mono or more channels: the channels are averaged and the audio is resampled to 16 kHz) or a numeric vector of 16 kHz mono samples. 
If your audio has another format, convert it with R package [av](https://cran.r-project.org/package=av).

```r
library(av)
av_audio_convert("audio.mp3", output = "output.wav", format = "wav",
                 sample_rate = 16000, channels = 1)
trans <- predict(model, newdata = "output.wav")
```

## Related R packages

- [audio.transcribe](https://github.com/bnosac/audio.transcribe): speech-to-text with many model families (Whisper, Parakeet, Canary, Cohere Transcribe, Qwen3-ASR, Voxtral, ...) in GGUF format, also on GPU's
- [audio.whisper](https://github.com/bnosac/audio.whisper): speech-to-text with OpenAI's Whisper models (whisper.cpp)
- [audio.tstt](https://github.com/bnosac/audio.tstt): speech-to-text with NVIDIA NeMo models and Cohere Transcribe 2 Nano in int8 using tstt

## Vibe-coded

> :robot: **This R package is vibe-coded.** It was written with [Claude Code](https://claude.com/claude-code) (an AI coding assistant), following the instructions of the maintainer.
> It was tested on Windows (OpenBLAS and the built-in BLAS) and on Linux with CUDA, and runs R CMD check on Windows, macOS and Linux in continuous integration,
> but read the code and check the results before relying on it. An overview of how the package was made is in [inst/ai-agent/CLAUDE-CODE-SESSION.md](inst/ai-agent/CLAUDE-CODE-SESSION.md).

## Licenses

- The R package and the cohere-asr code are MIT licensed, see LICENSE.note
- The models have their own license, see the model cards on Hugging Face

## Support in text mining

Need support in text mining?
Contact BNOSAC: http://www.bnosac.be
