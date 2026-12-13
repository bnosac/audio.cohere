# audio.cohere

**Offline speech-to-text in R in 14 languages**, using [Cohere Transcribe 2](https://cohere.com/blog/transcribe-2) and [cohere-asr](https://github.com/antirez/cohere-asr.c).

This repository contains an R package which is an Rcpp wrapper around cohere-asr, the C implementation of the Cohere Transcribe 2 models.

<img src="tools/logo-audio-cohere-x100.png" align="left" alt="audio.cohere logo" style="margin-right: 15px"/>

- :microphone: Transcribe WAV files or numeric audio vectors, fully offline, on the CPU
- :globe_with_meridians: 14 languages, with automatic language detection: Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese and Chinese
- :stopwatch: Word timestamps, punctuated text, a *verbatim* and a *clean* mode (without fillers and repetitions)
- :package: The model is run directly from the original weights of Hugging Face (safetensors), no model conversion needed
- :zap: On the CPU with OpenBLAS (Linux, Windows) or Accelerate (macOS) and OpenMP, or on an NVIDIA GPU with CUDA (Linux)

<br clear="left"/>

## Installation

For the *development* version of this package:

```r
remotes::install_github("bnosac/audio.cohere")
```

For speed, have OpenBLAS available when installing the package. On Windows, OpenBLAS comes with Rtools. On macOS, Apple's Accelerate framework is used. On Linux, install OpenBLAS with e.g. `sudo apt install libopenblas-dev` (Debian/Ubuntu) or `sudo dnf install openblas-devel` (Fedora). 
If no OpenBLAS is found, the package uses its own built-in matrix products. Run `cohere_backend()` to see which one is used.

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
Cohere transcription of 11.0 seconds of audio (took 0.90 seconds)
And so, my fellow Americans, ask not what your country can do for you, ask what
you can do for your country.
```

The result is a list. `trans$text` holds the transcript; `trans$duration`, `trans$stats` and `trans$timing` say how long the audio is and how long transcribing it took.

For word timestamps, load the model with `timestamps = TRUE`

```r
model <- cohere("nano", threads = 8, timestamps = TRUE)
trans <- predict(model, newdata = audio, language = "en", timestamps = TRUE)
head(trans$words)
```

```
        word start  end
1        And  0.32 0.58
2        so,  0.58 0.96
3         my  0.96 1.25
4     fellow  1.25 1.62
5 Americans,  1.62 2.39
6        ask  3.28 3.84
```

The package also comes with a Dutch sample from the FLEURS dataset

```r
audio <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
trans <- predict(model, newdata = audio, language = "nl")
trans
```

```
Cohere transcription of 14.6 seconds of audio (took 1.25 seconds)
De eerste kerstboezenfeesten van Japan werden georganiseerd door de keizer en
waren alleen bedoeld voor hemzelf en andere aristocraten aan het keizerlijke
hof.
```

And a French sample

```r
audio <- system.file(package = "audio.cohere", "samples", "fleurs-fr.wav")
trans <- predict(model, newdata = audio, language = "fr")
trans
```

```
Cohere transcription of 10.2 seconds of audio (took 1.50 seconds)
L'accident a eu lieu en terrain montagneux, et il semblerait que cela ait été
causé par un incendie malveillant.
```

With `language = "auto"` the language is detected for each chunk of audio, so a recording with Dutch followed by French gives

```r
nl      <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
fr      <- system.file(package = "audio.cohere", "samples", "fleurs-fr.wav")
samples <- c(cohere_read_wav(nl), cohere_read_wav(fr))
trans   <- predict(model, newdata = samples, language = "auto")
trans$text
```

```
De eerste kerstboebloesemfeesten van Japan werden georganiseerd door de keizer
en waren alleen bedoeld voor hemzelf en andere aristocraten aan het keizerlijke
hof. L'accident a eu lieu en terrain montagneux, et il semblerait que cela ait
été causé par un incendie malveillant.
```

The larger `2b` model is slower but somewhat more accurate (about 8GB of memory, on 8 threads about 1.25 times real time on a laptop CPU)

```r
model <- cohere("2b", threads = 8)
audio <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
trans <- predict(model, newdata = audio, language = "nl")
trans
```

```
Cohere transcription of 14.6 seconds of audio (took 18.48 seconds)
De eerste kerstbloesemfeesten van Japan werden georganiseerd door de keizer en
waren alleen bedoeld voor hemzelf en andere aristocraten aan het keizerlijke
hof.
```

## Transcribing a longer recording

Transcribe 5 minutes of English audio (from https://github.com/jwijffels/example). Long audio is split in chunks of at most 35 seconds.

```r
library(audio.cohere)
download.file("https://github.com/jwijffels/example/raw/main/example.wav",
              destfile = "example.wav", mode = "wb")
model <- cohere("nano", threads = 8)
trans <- predict(model, newdata = "example.wav", language = "en")
trans
```

```
Cohere transcription of 300.2 seconds of audio (took 37.76 seconds)
Look at the picture. See the skull, the part of bone removed, the Master Race
Frankenstein radio controls, the Brain Thoughts Broadcasting Radio, the Eyesight
Television, the Frankenstein Earphone Radio, the Threshold Brainwash Radio, the
latest new skull reforming to contain all Frankenstein controls, even in thin
skulls of white pedigree males. Visible Frankenstein controls, the synthetic
nerve radio directional antenna loop. Make copies for yourself. There is no
escape from this worst gangster police state using all of the deadly gangster
Frankenstein controls. In 1965, CIA gangster police beat me bloody, dragged me
in chains from Kennedy, New York Airport. ...
```

```r
trans$stats
```

```
$encode_ms
[1] 24424.29

$decode_ms
[1] 13311.7

$tokens
[1] 1192

$segments
[1] 10
```

## More options

```r
## Give the language as a 2-letter ISO code or English name, or 'auto' to detect it
cohere_languages()
trans <- predict(model, newdata = "example.wav", language = "auto")
trans <- predict(model, newdata = "example.wav", language = "Dutch")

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

## Audio format

The audio needs to be a PCM16 WAV file (any sample rate, mono or more channels: the channels are averaged and the audio is resampled to 16 kHz) or a numeric vector of 16 kHz mono samples. 
If your audio has another format, convert it with R package [av](https://cran.r-project.org/package=av).

```r
library(av)
av_audio_convert("audio.mp3", output = "output.wav", format = "wav",
                 sample_rate = 16000, channels = 1)
trans <- predict(model, newdata = "output.wav")
```

## Installation options

Environment variables which can be set before installing the package

- `COHERE_BLAS=openblas|accelerate|fallback`: use this BLAS instead of looking for one
- `COHERE_BLAS_CFLAGS` and `COHERE_BLAS_LIBS`: compiler and linker flags of another CBLAS library, it needs to provide `cblas_sgemm`, `cblas_sgemv` and `openblas_set_num_threads`
- `COHERE_CFLAGS`: extra flags to compile cohere-asr, e.g. `COHERE_CFLAGS="-O3 -march=native"`

```r
Sys.setenv(COHERE_CFLAGS = "-O3 -march=native")
remotes::install_github("bnosac/audio.cohere", force = TRUE)
```

### CUDA (NVIDIA GPU)

On Linux (also in WSL) the CUDA backend of cohere-asr can be used instead of the CPU. This needs the CUDA toolkit (nvcc and cuBLAS). Set these environment variables before installing

- `COHERE_CUDA=1`: compile the CUDA backend
- `CUDA_HOME`: the folder of the CUDA toolkit, defaults to the folder of `nvcc` on the PATH, otherwise `/usr/local/cuda`
- `COHERE_CUDA_ARCH`: the GPU architecture for `nvcc -arch`, defaults to `native` if `nvidia-smi` finds a GPU, otherwise `all-major`, e.g. `sm_89`

```r
Sys.setenv(COHERE_CUDA = 1, CUDA_HOME = "/usr/local/cuda")
remotes::install_github("bnosac/audio.cohere", force = TRUE)
library(audio.cohere)
cohere_backend()
```

With CUDA, chunks of long audio are decoded in parallel on the GPU and the `threads` argument is not used.

Speed of CUDA versus the CPU, as measured by cohere-asr itself
([BENCHMARKS.md](https://github.com/antirez/cohere-asr.c/blob/41d2e04e75ed663a369b477e06eda7d29012f14f/BENCHMARKS.md),
the version included in this package). Speed is seconds of audio transcribed per second, on 28 recordings
(977 seconds, 14 languages) with the model loaded.

| Backend and hardware                         | 2B speed | Nano speed |
|----------------------------------------------|---------:|-----------:|
| CPU: OpenBLAS, AMD Ryzen AI Max+ 395, 8 threads | 16.4x   | 50.0x      |
| GPU: CUDA, NVIDIA GB10                       | 94.6x    | 190.6x     |
| **Speedup of CUDA over the CPU**             | **5.8x** | **3.8x**   |

For a short 4-second recording with the 2B model: 327 ms on the CPU versus 52 ms with CUDA (6.3x faster).
The CPU and the GPU are different machines, so the speedup on your hardware will differ.
For comparison, the Nano model in this R package on a laptop CPU (8 threads, OpenBLAS) transcribes
the 5 minutes of `example.wav` in 37.8 seconds (7.9x real time).
These CUDA speedups were not yet measured with this R package.
CUDA is not available on Windows: `nvcc` requires the MSVC compiler while R packages are compiled with Rtools (MinGW), use WSL instead.

## Related R packages

- [audio.transcribe](https://github.com/bnosac/audio.transcribe): speech-to-text with many model families (Whisper, Parakeet, Canary, Cohere Transcribe, Qwen3-ASR, Voxtral, ...) in GGUF format, also on GPU's
- [audio.whisper](https://github.com/bnosac/audio.whisper): speech-to-text with OpenAI's Whisper models (whisper.cpp)
- [audio.tstt](https://github.com/bnosac/audio.tstt): speech-to-text with NVIDIA NeMo models and Cohere Transcribe 2 Nano in int8 using tstt

## Licenses

- The R package and the cohere-asr code are MIT licensed, see LICENSE.note
- The models have their own license, see the model cards on Hugging Face

## Support in text mining

Need support in text mining?
Contact BNOSAC: http://www.bnosac.be

## Vibe-coded

> :robot: **This R package is vibe-coded.** It was written with [Claude Code](https://claude.com/claude-code) (an AI coding assistant), following the instructions of the maintainer.
> It was tested on Windows (OpenBLAS and the built-in BLAS) and runs R CMD check on Windows, macOS and Linux in continuous integration,
> but read the code and check the results before relying on it. An overview of how the package was made is in [inst/ai-agent/CLAUDE-CODE-SESSION.md](inst/ai-agent/CLAUDE-CODE-SESSION.md).
