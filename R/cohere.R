#' @title Automatic Speech Recognition using Cohere Transcribe
#' @description Load a Cohere Transcribe 2 speech-to-text model. The model is run on the CPU by the C library
#' \url{https://github.com/antirez/cohere-asr.c}, which reads the original BF16 weights in safetensors format.
#'
#' A model is a folder with the files \code{model.safetensors} and \code{tokenizer.json}
#' (and \code{alignment_tokenizer/tokenizer.json} for word timestamps). Such a folder can be downloaded with \code{\link{cohere_download_model}}.
#'
#' The weights are expanded to 32-bit floats when the model is loaded,
#' so loading the Nano model needs about 2GB of memory, the 2B model about 9GB.
#' @param x either the name of a model ('nano' or '2b'), which is downloaded with \code{\link{cohere_download_model}} if it is not in \code{model_dir} yet,
#' the path to the folder of a model, or an object returned by \code{\link{cohere_download_model}}. Defaults to 'nano'.
#' @param threads the number of threads to use. The number of threads can not be changed after the model is loaded. Defaults to 1.
#' @param timestamps logical indicating to also load the heads of the model which are needed for word timestamps.
#' Only models loaded with \code{timestamps = TRUE} can give word timestamps in \code{\link{predict.cohere}}. Defaults to \code{FALSE}.
#' @param ... further arguments passed on to \code{\link{cohere_download_model}} in case \code{x} is the name of a model, e.g. \code{model_dir}
#' @return an object of class \code{cohere} which is a list with elements
#' \itemize{
#' \item{path: the folder of the model}
#' \item{model: an external pointer to the loaded model}
#' \item{info: a list with the variant of the model, the number of threads, whether word timestamps can be computed,
#' the BLAS library which is used and whether OpenMP is used}
#' }
#' @export
#' @seealso \code{\link{predict.cohere}}, \code{\link{cohere_download_model}}
#' @examples
#' ## Load a model by name, it is downloaded if it is not in model_dir yet
#' ## (to the folder in TRANSCRIBE_MODEL_DIR or else the working directory)
#' model <- cohere("nano", threads = 2)
#' model
#' model$info
#'
#' ## Load a model downloaded with cohere_download_model, also for word timestamps
#' path  <- cohere_download_model("nano")
#' model <- cohere(path, threads = 2, timestamps = TRUE)
#' model
#'
#' ## Load a model from the path of the folder
#' model <- cohere(path$path)
#' model
#'
#' ## The larger Cohere Transcribe 2 model (2B parameters, 4.29GB download, needs about 9GB of memory)
#' rm(model); invisible(gc())
#' model <- cohere("2b", threads = 2)
#' model
#' rm(model); invisible(gc())
cohere <- function(x = "nano", threads = 1L, timestamps = FALSE, ...){
    stopifnot(length(threads) == 1, is.numeric(threads), threads >= 1)
    stopifnot(is.logical(timestamps), length(timestamps) == 1, !is.na(timestamps))
    if(inherits(x, "cohere_download")){
        if(x$download_failed[1]){
            stop(sprintf("Download of the Cohere model '%s' failed: %s", x$model[1], x$download_message[1]))
        }
        x <- x$path[1]
    }
    stopifnot(is.character(x), length(x) == 1)
    if(!dir.exists(x)){
        if(x %in% c("nano", "2b")){
            dl <- cohere_download_model(x, ...)
            if(dl$download_failed){
                stop(sprintf("Download of the Cohere model '%s' failed: %s", x, dl$download_message))
            }
            x <- dl$path
        }else{
            stop(sprintf("'%s' is not the folder of a Cohere Transcribe model nor one of the models 'nano' or '2b'", x))
        }
    }
    x     <- normalizePath(path.expand(x), winslash = "/", mustWork = TRUE)
    files <- c("tokenizer.json", "model.safetensors")
    if(timestamps){
        files <- c(files, file.path("alignment_tokenizer", "tokenizer.json"))
    }
    missing <- files[!file.exists(file.path(x, files))]
    if(length(missing) > 0){
        stop(sprintf("The model folder %s does not contain %s, download the model with cohere_download_model",
                     x, paste(missing, collapse = ", ")))
    }
    model <- rcohere_load(enc2native(x), threads = as.integer(threads), timestamps = timestamps)
    out <- list(path = x, model = model, info = rcohere_info(model))
    class(out) <- "cohere"
    out
}

#' @export
print.cohere <- function(x, ...){
    cat(sprintf("Cohere %s speech-to-text model", x$info$variant), sep = "\n")
    cat(sprintf("  - path: %s", x$path), sep = "\n")
    cat(sprintf("  - threads: %s, word timestamps: %s", x$info$threads, ifelse(x$info$timestamps, "yes", "no")), sep = "\n")
    cat(sprintf("  - BLAS: %s, OpenMP: %s", x$info$blas, ifelse(x$info$openmp, "yes", "no")), sep = "\n")
    invisible(x)
}

#' @title Transcribe audio files using a Cohere Transcribe model
#' @description Automatic Speech Recognition using a Cohere Transcribe 2 model in one of 14 languages,
#' optionally with the start and end time of each word.
#'
#' Audio longer than \code{segment_seconds} is split in chunks of at most \code{segment_seconds} seconds:
#' a quiet interval of 100 ms in the last \code{search_seconds} of a chunk is searched where the next chunk starts.
#' Chunks which are digital silence are skipped.
#' @param object a \code{cohere} object as returned by \code{\link{cohere}}
#' @param newdata either the path to a PCM16 WAV file (any sample rate, mono or more channels: the channels are averaged and the audio is resampled to 16 kHz)
#' or a numeric vector with mono audio samples in the range [-1, 1] at a sample rate of 16 kHz
#' @param language the language of the audio: 'auto' for automatic language detection or the 2-letter ISO code of one of the languages
#' 'ar', 'de', 'el', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'vi' or 'zh'.
#' See \code{\link{cohere_languages}} for the list of languages. Defaults to 'auto'.
#' @param mode either 'verbatim' (keeping fillers and repetitions) or 'clean' (removing disfluencies). Defaults to 'verbatim'.
#' @param timestamps logical indicating to also return the start and end time of each word. Requires a model loaded with \code{cohere(..., timestamps = TRUE)}. Defaults to \code{FALSE}.
#' @param segment_seconds the maximum length of each chunk in seconds, between 1 and 35. Defaults to 35.
#' @param search_seconds the length in seconds at the end of a chunk in which a quiet interval is searched to cut the audio, at most half of \code{segment_seconds}.
#' A value below 0.2 disables the search. Defaults to 5.
#' @param verbose logical indicating to print the text on the console while it is being transcribed. Defaults to \code{FALSE}.
#' @param ... not used
#' @return an object of class \code{cohere_transcription}, structured as the output of \code{predict} in R package audio.whisper,
#' which is a list with the following elements:
#' \itemize{
#' \item{n_segments: the number of audio segments}
#' \item{data: a data.frame with the transcription with columns segment, segment_offset (always 0), from, to and text.
#' Each segment is a chunk of the audio (see the description), from and to are its start and end in the format HH:MM:SS.mmm.
#' Chunks without speech are left out.}
#' \item{tokens: if \code{timestamps = TRUE}, a data.frame with the words of the transcription with columns segment, token,
#' token_from and token_to (the start and end of the word in the format HH:MM:SS.mmm), otherwise \code{NULL}.
#' cohere-asr aligns words, not the subword tokens of the model.}
#' \item{params: a list with the parameters used for inference: audio (the path to the audio file or \code{NA} for a numeric vector),
#' audio_duration_seconds, n_samples (the number of audio samples at 16 kHz), language, mode, timestamps, segment_seconds,
#' search_seconds and system_info (a list with the model variant, n_threads, the backend and the BLAS library)}
#' \item{timing: a list with elements transcription_start, transcription_end and transcription_duration indicating how long the transcription took}
#' \item{text: the full transcription}
#' \item{stats: a list with elements encode_ms and decode_ms (the time in milliseconds spent in the encoder and the decoder),
#' tokens (the number of generated tokens) and segments (the number of chunks, also those without speech)}
#' }
#' @export
#' @seealso \code{\link{cohere}}, \code{\link{cohere_languages}}
#' @examples
#' model <- cohere("nano", threads = 2, timestamps = TRUE)
#' audio <- system.file(package = "audio.cohere", "samples", "jfk.wav")
#'
#' ## Transcribe a WAV file
#' trans <- predict(model, newdata = audio, language = "en")
#' trans
#' trans$data
#' trans$text
#' trans$params$audio_duration_seconds
#' trans$stats
#' trans$timing$transcription_duration
#'
#' ## Clean mode and word timestamps
#' trans <- predict(model, newdata = audio, language = "en", mode = "clean", timestamps = TRUE)
#' trans$tokens
#'
#' ## Transcribe a numeric vector of 16 kHz mono audio samples in the range [-1, 1]
#' ## gives the same transcription as the WAV file
#' samples <- cohere_read_wav(audio)
#' trans_samples <- predict(model, newdata = samples, language = "en", mode = "clean")
#' trans_samples
#'
#' ## Silence gives an empty transcription
#' trans <- predict(model, newdata = numeric(16000))
#' trans$text
#'
#' ## Transcribe Dutch audio, with the language code or detected automatically
#' audio_nl <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
#' trans <- predict(model, newdata = audio_nl, language = "nl")
#' trans
#' trans <- predict(model, newdata = audio_nl, language = "auto")
#' trans
#'
#' ## Dutch with word timestamps
#' trans <- predict(model, newdata = audio_nl, language = "nl", timestamps = TRUE)
#' head(trans$tokens, 10)
#'
#' ## Transcribe French audio
#' audio_fr <- system.file(package = "audio.cohere", "samples", "fleurs-fr.wav")
#' trans <- predict(model, newdata = audio_fr, language = "fr")
#' trans
#' trans <- predict(model, newdata = audio_fr, language = "auto", mode = "clean")
#' trans
#'
#' ## French with word timestamps
#' trans <- predict(model, newdata = audio_fr, language = "fr", timestamps = TRUE)
#' head(trans$tokens, 10)
#'
#' ## Dutch followed by French in one recording: the language is detected per chunk
#' samples <- c(cohere_read_wav(audio_nl), cohere_read_wav(audio_fr))
#' trans   <- predict(model, newdata = samples, language = "auto", timestamps = TRUE)
#' trans
#' trans$data
#'
#' ## Long audio is split in chunks, each chunk is a segment
#' trans <- predict(model, newdata = samples, language = "auto",
#'                  segment_seconds = 10, search_seconds = 3)
#' trans$data
#'
#' ## The larger Cohere Transcribe 2 model (2B parameters, 4.29GB download, needs about 9GB of memory)
#' rm(model); invisible(gc())
#' model <- cohere("2b", threads = 2, timestamps = TRUE)
#' trans <- predict(model, newdata = audio_nl, language = "nl")
#' trans
#' trans <- predict(model, newdata = audio_fr, language = "fr", timestamps = TRUE)
#' trans
#' head(trans$tokens)
#' rm(model); invisible(gc())
predict.cohere <- function(object, newdata,
                           language = c("auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"),
                           mode = c("verbatim", "clean"), timestamps = FALSE,
                           segment_seconds = 35, search_seconds = 5, verbose = FALSE, ...){
    stopifnot(inherits(object, "cohere"))
    mode <- match.arg(mode)
    language <- match.arg(language)
    timestamps <- as.logical(timestamps)
    segment_seconds <- as.numeric(segment_seconds)
    search_seconds  <- as.numeric(search_seconds)
    stopifnot(segment_seconds >= 1, segment_seconds <= 35)
    stopifnot(search_seconds >= 0, search_seconds <= 35)
    if(timestamps && !object$info$timestamps){
        stop("Word timestamps require a model loaded with cohere(..., timestamps = TRUE)")
    }
    start <- Sys.time()
    if(is.character(newdata)){
        stopifnot(length(newdata) == 1, file.exists(newdata))
        out <- rcohere_transcribe_file(object$model, path = enc2native(path.expand(newdata)),
                                       language = language, clean = mode == "clean",
                                       segment_sec = as.numeric(segment_seconds), search_sec = as.numeric(search_seconds),
                                       timestamps = timestamps, verbose = as.logical(verbose))
    }else if(is.numeric(newdata)){
        if(anyNA(newdata)){
            stop("newdata contains missing values")
        }
        out <- rcohere_transcribe_samples(object$model, x = newdata,
                                          language = language, clean = mode == "clean",
                                          segment_sec = as.numeric(segment_seconds), search_sec = as.numeric(search_seconds),
                                          timestamps = timestamps, verbose = as.logical(verbose))
    }else{
        stop("newdata should be the path to a WAV file or a numeric vector of 16 kHz audio samples")
    }
    end <- Sys.time()
    ## Segments with speech, as in audio.whisper
    segments <- out$segments
    Encoding(segments$text) <- "UTF-8"
    segments$text <- trimws(segments$text)
    segments      <- segments[nchar(segments$text) > 0, , drop = FALSE]
    data <- data.frame(segment = seq_len(nrow(segments)),
                       segment_offset = rep(0L, nrow(segments)),
                       from = cohere_timestamp(segments$from),
                       to = cohere_timestamp(segments$to),
                       text = segments$text,
                       stringsAsFactors = FALSE)
    tokens <- NULL
    if(timestamps){
        words  <- out$words
        Encoding(words$word) <- "UTF-8"
        tokens <- data.frame(segment = pmax(findInterval(words$start, segments$from), 1L),
                             token = words$word,
                             token_from = cohere_timestamp(words$start),
                             token_to = cohere_timestamp(words$end),
                             stringsAsFactors = FALSE)
    }
    text <- out$text
    Encoding(text) <- "UTF-8"
    out <- list(n_segments = nrow(data),
                data = data,
                tokens = tokens,
                params = list(audio = if(is.character(newdata)) newdata else NA_character_,
                              audio_duration_seconds = out$duration,
                              n_samples = out$n_samples,
                              language = language,
                              mode = mode,
                              timestamps = timestamps,
                              segment_seconds = segment_seconds,
                              search_seconds = search_seconds,
                              system_info = list(model = object$info$variant,
                                                 n_threads = object$info$threads,
                                                 backend = cohere_backend()$backend,
                                                 blas = object$info$blas)),
                timing = list(transcription_start = start,
                              transcription_end = end,
                              transcription_duration = difftime(end, start, units = "mins")),
                text = text,
                stats = out$stats)
    class(out) <- "cohere_transcription"
    out
}

cohere_timestamp <- function(x){
    ms  <- round(x * 1000)
    hr  <- ms %/% 3600000
    min <- (ms %% 3600000) %/% 60000
    sec <- (ms %% 60000) %/% 1000
    sprintf("%02d:%02d:%02d.%03d", as.integer(hr), as.integer(min), as.integer(sec), as.integer(ms %% 1000))
}

#' @export
print.cohere_transcription <- function(x, ...){
    cat(sprintf("Cohere transcription of %.1f seconds of audio (took %.2f seconds)",
                x$params$audio_duration_seconds, as.numeric(x$timing$transcription_duration, units = "secs")), sep = "\n")
    for(i in seq_len(nrow(x$data))){
        cat(strwrap(sprintf("[%s --> %s]  %s", x$data$from[i], x$data$to[i], x$data$text[i]),
                    width = getOption("width"), exdent = 2), sep = "\n")
    }
    invisible(x)
}

#' @title Languages supported by Cohere Transcribe
#' @description The 14 languages which Cohere Transcribe 2 supports.
#' Pass the code of the language to the \code{language} argument of \code{\link{predict.cohere}}, or 'auto' to detect the language.
#' @return a data.frame with columns code (2-letter ISO code) and language (the English name)
#' @export
#' @seealso \code{\link{predict.cohere}}
#' @examples
#' x <- cohere_languages()
#' x
cohere_languages <- function(){
    x <- strsplit(rcohere_languages(), ", ")[[1]]
    x <- setdiff(x, "auto")
    data.frame(code = sub("^.+ \\((.+)\\)$", "\\1", x),
               language = sub(" \\(.+\\)$", "", x),
               stringsAsFactors = FALSE)
}

#' @title Read a WAV file
#' @description Read a PCM16 WAV file as Cohere Transcribe does: the channels are averaged and the audio is resampled to 16 kHz.
#' @param path the path to a PCM16 WAV file
#' @return a numeric vector with the mono audio samples at 16 kHz in the range [-1, 1]
#' @export
#' @examples
#' audio <- system.file(package = "audio.cohere", "samples", "jfk.wav")
#' x <- cohere_read_wav(audio)
#' length(x) / 16000
#' range(x)
cohere_read_wav <- function(path){
    stopifnot(is.character(path), length(path) == 1, file.exists(path))
    rcohere_read_audio(enc2native(path.expand(path)))
}

#' @title Information on how the package was built
#' @description Shows whether cohere-asr runs on the CPU or on an NVIDIA GPU with CUDA, which BLAS library the CPU backend uses for its matrix products (OpenBLAS, Accelerate or the built-in fallback)
#' and whether OpenMP is used.
#' See the README on how to choose the BLAS library when installing the package.
#' @return a list with elements backend ('CPU' or 'CUDA/cuBLAS'), blas, openmp (logical) and cores (the number of cores OpenMP can use)
#' @export
#' @examples
#' x <- cohere_backend()
#' x
cohere_backend <- function(){
    x <- rcohere_build()
    if(x$backend == "OpenBLAS"){
        x$backend <- "CPU"
    }
    x
}
