## Speed of audio.cohere: Rscript tools/benchmark.R <label> <threads> <models> [example.wav]
##  - label: a name for the build which is tested (e.g. CPU, CUDA, Metal), the results are saved in benchmark-<label>.rds
##  - threads: the number of threads (not used by CUDA and Metal)
##  - models: nano, 2b or nano,2b
##  - example.wav: optionally a longer recording, e.g. https://github.com/jwijffels/example/raw/main/example.wav
## The time of predict() is measured with the model loaded, after a warmup: the median of 3 runs for the samples
## of the package, 1 run for the longer recording.
args    <- commandArgs(trailingOnly = TRUE)
label   <- args[1]
threads <- as.integer(args[2])
models  <- strsplit(args[3], ",")[[1]]
library(audio.cohere)
print(cohere_backend())
files <- c(en = system.file(package = "audio.cohere", "samples", "jfk.wav"),
           nl = system.file(package = "audio.cohere", "samples", "fleurs-nl.wav"),
           fr = system.file(package = "audio.cohere", "samples", "fleurs-fr.wav"))
if(length(args) >= 4 && file.exists(args[4])){
    files <- c(files, example = args[4])
}
results <- list()
for(m in models){
    t0    <- Sys.time()
    model <- cohere(m, threads = threads)
    load  <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    invisible(predict(model, files[["en"]], language = "en"))
    for(f in names(files)){
        elapsed <- sapply(seq_len(if(f == "example") 1 else 3), function(i){
            t0  <- Sys.time()
            out <- predict(model, files[[f]], language = "auto")
            as.numeric(difftime(Sys.time(), t0, units = "secs"))
        })
        out <- predict(model, files[[f]], language = "auto")
        results[[length(results) + 1]] <- data.frame(build = label, backend = cohere_backend()$backend, model = m, audio = f,
                                                     audio_seconds = out$params$audio_duration_seconds,
                                                     seconds = median(elapsed), load_seconds = load,
                                                     text = substr(out$text, 1, 50), stringsAsFactors = FALSE)
        print(results[[length(results)]])
    }
    rm(model); invisible(gc())
}
results <- do.call(rbind, results)
results$x_realtime <- round(results$audio_seconds / results$seconds, 1)
print(results[, c("build", "model", "audio", "audio_seconds", "seconds", "x_realtime", "load_seconds")])
saveRDS(results, sprintf("benchmark-%s.rds", label))
