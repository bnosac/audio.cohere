##
## Writes inst/models/models.csv from tools/models.json, which is models.json of https://github.com/antirez/cohere-asr.c
## It pins the Hugging Face revision, the size and the hash of each file of the Cohere Transcribe 2 models.
## The hash is the SHA-256 for the files stored with Git LFS and the Git blob SHA-1 for the small files.
## The regression test fixtures (tests/) of upstream are left out.
## Run from the root of the package: Rscript tools/models-to-csv.R
##
library(jsonlite)
x <- fromJSON("tools/models.json", simplifyVector = FALSE)
names <- c("2b" = "cohere-transcribe-2.0", "nano" = "cohere-transcribe-2.0-nano")
out <- lapply(names(x), FUN = function(model){
    info  <- x[[model]]
    files <- names(info$files)
    files <- files[!startsWith(files, "tests/")]
    data.frame(model = model,
               repo = info$repo,
               revision = info$revision,
               file = files,
               size = sapply(info$files[files], FUN = function(f) as.numeric(f[[1]])),
               hash = sapply(info$files[files], FUN = function(f) f[[2]]),
               stringsAsFactors = FALSE, row.names = NULL)
})
out <- do.call(rbind, out)
out <- out[order(out$model != "nano", out$file), ]
out$url <- sprintf("https://huggingface.co/%s/resolve/%s/%s", out$repo, out$revision, out$file)
con <- file("inst/models/models.csv", open = "wb")
write.csv(out, con, row.names = FALSE)
close(con)
print(out[, c("model", "file", "size")])
