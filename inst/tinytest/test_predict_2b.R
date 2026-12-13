library(audio.cohere)
if(!at_home()){
  exit_file("Only run at home as this downloads the Cohere Transcribe 2 model (4.29GB) and needs about 9GB of memory")
}
model_dir <- Sys.getenv("TRANSCRIBE_MODEL_DIR", unset = tempdir())

## Download
path <- cohere_download_model("2b", model_dir = model_dir)
expect_false(path$download_failed)
expect_equal(basename(path$path), "cohere-transcribe-2.0")
expect_equal(file.size(file.path(path$path, "model.safetensors")), 4294823566)
expect_true(file.exists(file.path(path$path, "alignment_tokenizer", "tokenizer.json")))

## Load, also for word timestamps
model <- cohere(path, threads = 2, timestamps = TRUE)
expect_inherits(model, "cohere")
expect_equal(model$info$variant, "Transcribe 2")
expect_true(model$info$timestamps)

## English
audio <- system.file(package = "audio.cohere", "samples", "jfk.wav")
trans <- predict(model, newdata = audio, language = "en")
expect_true(grepl("ask not what your country can do for you", trans$text))
expect_equal(trans$duration, 11, tolerance = 0.01)

## Dutch, also with automatic language detection and word timestamps
audio_nl <- system.file(package = "audio.cohere", "samples", "fleurs-nl.wav")
trans <- predict(model, newdata = audio_nl, language = "nl")
expect_true(grepl("georganiseerd door de keizer", trans$text))
expect_true(grepl("keizerlijke hof", trans$text))
trans_auto <- predict(model, newdata = audio_nl, language = "auto", timestamps = TRUE)
expect_identical(trans_auto$text, trans$text)
expect_identical(trans_auto$words$word[1:2], c("De", "eerste"))
expect_true(all(trans_auto$words$end > trans_auto$words$start))

## French with word timestamps and in clean mode
audio_fr <- system.file(package = "audio.cohere", "samples", "fleurs-fr.wav")
trans <- predict(model, newdata = audio_fr, language = "fr", timestamps = TRUE)
expect_true(grepl("terrain montagneux", trans$text))
expect_true(grepl("incendie malveillant", trans$text))
expect_identical(trans$words$word[1], "L'accident")
expect_true(max(trans$words$end) <= trans$duration)
trans <- predict(model, newdata = audio_fr, language = "French", mode = "clean")
expect_true(grepl("terrain montagneux", trans$text))

## Errors
expect_error(predict(model, newdata = audio_fr, language = "xx"))
rm(model)
invisible(gc())
