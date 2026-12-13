library(audio.cohere)
## The languages of Cohere Transcribe 2
x <- cohere_languages()
expect_equal(nrow(x), 14)
expect_equal(colnames(x), c("code", "language"))
expect_true(all(c("en", "nl", "fr", "de") %in% x$code))
## the choices of the language argument of predict are 'auto' and the codes of the languages which cohere-asr knows
expect_equal(eval(formals(audio.cohere:::predict.cohere)$language), c("auto", sort(x$code)))
