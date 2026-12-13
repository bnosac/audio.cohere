library(audio.cohere)

## Functions which do not need a model
langs <- cohere_languages()
expect_inherits(langs, "data.frame")
expect_equal(nrow(langs), 14)
expect_true(all(c("en", "nl", "fr", "zh") %in% langs$code))
models <- cohere_models()
expect_true(all(c("nano", "2b") %in% models$model))
expect_true(all(c("model.safetensors", "tokenizer.json", "alignment_tokenizer/tokenizer.json") %in% models$file[models$model == "nano"]))
info <- cohere_backend()
expect_true(is.character(info$blas) && nchar(info$blas) > 0)
audio   <- system.file(package = "audio.cohere", "samples", "jfk.wav")
samples <- cohere_read_wav(audio)
expect_equal(length(samples) / 16000, 11, tolerance = 0.01)
expect_true(max(abs(samples)) <= 1)
expect_error(cohere_read_wav(system.file(package = "audio.cohere", "DESCRIPTION")))
expect_error(cohere("not-a-model-nor-a-folder"))
expect_error(cohere_download_model("not-a-model"))

if(!at_home()){
  exit_file("Only run at home as this downloads the Cohere Transcribe 2 Nano model (912MB)")
}
model_dir <- Sys.getenv("TRANSCRIBE_MODEL_DIR", unset = tempdir())
path <- cohere_download_model("nano", model_dir = model_dir)
expect_false(path$download_failed)
expect_true(file.exists(file.path(path$path, "model.safetensors")))
expect_true(file.exists(file.path(path$path, "tokenizer.json")))
expect_true(file.exists(file.path(path$path, "alignment_tokenizer", "tokenizer.json")))
expect_equal(file.size(file.path(path$path, "model.safetensors")), 912147414)
## The files are not downloaded again
path <- cohere_download_model("nano", model_dir = model_dir)
expect_false(path$download_failed)

## Loading a model: by download result, by folder
model <- cohere(path$path, threads = 2)
expect_inherits(model, "cohere")
expect_equal(model$info$threads, 2L)
expect_false(model$info$timestamps)
expect_equal(normalizePath(model$path), normalizePath(path$path))
expect_error(cohere(path, threads = 0))
model <- cohere(path, threads = 2, timestamps = TRUE)
expect_inherits(model, "cohere")
expect_equal(model$info$variant, "Transcribe 2 Nano")
expect_true(model$info$timestamps)
expect_true(model$info$blas == cohere_backend()$blas)

## Transcribe a WAV file
trans <- predict(model, newdata = audio, language = "en")
expect_inherits(trans, "cohere_transcription")
expect_true(grepl("ask not what your country can do for you", trans$text))
expect_equal(trans$duration, 11, tolerance = 0.01)
expect_equal(trans$stats$segments, 1L)
expect_true(trans$stats$tokens > 10)
expect_null(trans$words)

## Automatic language detection and the language name
trans_auto <- predict(model, newdata = audio)
expect_true(grepl("ask not what your country can do for you", trans_auto$text))
trans_name <- predict(model, newdata = audio, language = "English")
expect_identical(trans_name$text, trans$text)

## A numeric vector of 16 kHz mono samples gives the same transcript as the WAV file
trans_samples <- predict(model, newdata = samples, language = "en")
expect_identical(trans_samples$text, trans$text)
expect_equal(trans_samples$n_samples, length(samples))

## Word timestamps
trans <- predict(model, newdata = audio, language = "en", mode = "clean", timestamps = TRUE)
expect_inherits(trans$words, "data.frame")
expect_equal(colnames(trans$words), c("word", "start", "end"))
expect_true(nrow(trans$words) >= 20)
expect_true(all(trans$words$end > trans$words$start))
expect_true(all(diff(trans$words$start) >= 0))
expect_true(max(trans$words$end) <= 11)
expect_identical(trans$words$word[1:2], c("And", "so,"))

## Chunks: audio longer than segment_seconds is split
trans <- predict(model, newdata = c(samples, samples, samples), language = "en", segment_seconds = 12, search_seconds = 2, timestamps = TRUE)
expect_true(trans$stats$segments >= 3)
expect_true(lengths(regmatches(trans$text, gregexpr("your country", trans$text))) >= 5)
expect_true(max(trans$words$end) > 30)

## verbose = TRUE prints the text while it is being transcribed
printed <- capture.output(trans_verbose <- predict(model, newdata = audio, language = "en", verbose = TRUE))
expect_true(any(grepl("your country", printed)))
expect_true(grepl("ask not what your country can do for you", trans_verbose$text))

## Silence
trans <- predict(model, newdata = numeric(16000))
expect_identical(trans$text, "")

## Dutch
audio <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
trans <- predict(model, newdata = audio, language = "nl")
expect_true(grepl("georganiseerd door de keizer", trans$text))
expect_true(grepl("keizerlijke hof", trans$text))

trans_name <- predict(model, newdata = audio, language = "Dutch")
expect_true(grepl("georganiseerd door de keizer", trans_name$text))
expect_equal(trans_name$duration, 14.6, tolerance = 0.01)
trans <- predict(model, newdata = audio, language = "auto", timestamps = TRUE)
expect_true(grepl("georganiseerd door de keizer", trans$text))
expect_identical(trans$words$word[1:2], c("De", "eerste"))
trans <- predict(model, newdata = audio, language = "nl", mode = "clean")
expect_true(grepl("keizerlijke hof", trans$text))

## French
audio_fr <- system.file(package = "audio.cohere", "samples", "fleurs-fr.wav")
trans <- predict(model, newdata = audio_fr, language = "fr")
expect_true(grepl("terrain montagneux", trans$text))
expect_true(grepl("incendie malveillant", trans$text))
expect_equal(trans$duration, 10.2, tolerance = 0.01)
trans_auto <- predict(model, newdata = audio_fr, language = "auto")
expect_identical(trans_auto$text, trans$text)
trans_name <- predict(model, newdata = audio_fr, language = "French", timestamps = TRUE)
expect_identical(trans_name$text, trans$text)
expect_identical(trans_name$words$word[1], "L'accident")
expect_true(all(trans_name$words$end > trans_name$words$start))
trans <- predict(model, newdata = audio_fr, language = "fr", mode = "clean")
expect_true(grepl("terrain montagneux", trans$text))

## French and Dutch in one recording, also as small chunks
samples_mixed <- c(cohere_read_wav(audio), cohere_read_wav(audio_fr))
trans <- predict(model, newdata = samples_mixed, timestamps = TRUE)
expect_true(grepl("keizerlijke hof", trans$text))
expect_true(grepl("terrain montagneux", trans$text))
expect_true(max(trans$words$end) > 20)
trans <- predict(model, newdata = samples_mixed, segment_seconds = 8, search_seconds = 2)
expect_true(trans$stats$segments >= 4)
expect_true(grepl("keizer", trans$text))
expect_true(grepl("montagneux", trans$text))

## Errors
expect_error(predict(model, newdata = audio, language = "xx"))
expect_error(predict(model, newdata = tempfile(fileext = ".wav")))
expect_error(predict(model, newdata = list(1, 2)))
expect_error(predict(model, newdata = c(0, NA)))
expect_error(predict(model, newdata = audio, segment_seconds = 40))
expect_error(predict(model, newdata = audio, segment_seconds = 0.5))
expect_error(predict(model, newdata = audio, mode = "summary"))
expect_error(predict(model, newdata = audio, language = NA_character_))
expect_error(predict(model, newdata = numeric(0)))
model <- cohere(path, threads = 1)
expect_false(model$info$timestamps)
expect_error(predict(model, newdata = audio, timestamps = TRUE))
rm(model)
invisible(gc())
