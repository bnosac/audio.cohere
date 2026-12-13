#' @title List the Cohere Transcribe models which can be downloaded
#' @description List the files of the Cohere Transcribe 2 models which \code{\link{cohere_download_model}} downloads from Hugging Face.
#' The Hugging Face revision, the size and the hash of each file are pinned, as in the \code{models.json} file of
#' \url{https://github.com/antirez/cohere-asr.c}.
#' \itemize{
#' \item{nano: Cohere Transcribe 2 Nano, \url{https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano}, 912MB of BF16 weights}
#' \item{2b: Cohere Transcribe 2, \url{https://huggingface.co/CohereLabs/cohere-transcribe-2.0}, 4.29GB of BF16 weights}
#' }
#' The models have their own license, see the model cards on Hugging Face.
#' @return a data.frame with columns
#' \itemize{
#' \item{model: the name of the model, to pass on to \code{\link{cohere_download_model}} or \code{\link{cohere}}}
#' \item{repo: the Hugging Face repository}
#' \item{revision: the pinned revision (git commit) of the Hugging Face repository}
#' \item{file: the file, relative to the folder of the model}
#' \item{size: the size of the file in bytes}
#' \item{hash: the SHA-256 of the file (64 characters, for the large files) or the git blob SHA-1 (40 characters, for the small files)}
#' \item{url: the URL where the file is downloaded from}
#' }
#' @export
#' @seealso \code{\link{cohere_download_model}}
#' @examples
#' x <- cohere_models()
#' x
#' aggregate(size ~ model, data = x, FUN = function(x) sum(x) / 2^20)
cohere_models <- function(){
    x <- utils::read.csv(system.file(package = "audio.cohere", "models", "models.csv"),
                         stringsAsFactors = FALSE, colClasses = c(size = "numeric"))
    rownames(x) <- NULL
    x
}

cohere_model_folder <- function(x){
    switch(x, "nano" = "cohere-transcribe-2.0-nano", "2b" = "cohere-transcribe-2.0")
}

cohere_sha256 <- function(path){
    ## tools::sha256sum is available from R 4.5.0 onwards: on older versions of R no SHA-256 check is done (NA)
    ## getExportedValue instead of tools::sha256sum, such that R CMD check on older versions of R does not complain
    if(getRversion() < "4.5.0"){
        return(NA_character_)
    }
    sha256 <- getExportedValue("tools", "sha256sum")
    unname(sha256(path))
}

cohere_file_ok <- function(path, size, hash, check_hash = FALSE){
    if(!file.exists(path) || isTRUE(file.info(path)$isdir) || file.size(path) != size){
        return(FALSE)
    }
    if(check_hash && nchar(hash) == 64){
        sha <- cohere_sha256(path)
        if(!is.na(sha) && !identical(tolower(sha), tolower(hash))){
            return(FALSE)
        }
    }
    TRUE
}

#' @title Download a pretrained Cohere Transcribe model
#' @description Download the Cohere Transcribe 2 model (2B parameters) or Cohere Transcribe 2 Nano model from Hugging Face.
#' The model is a folder with the weights (\code{model.safetensors}, BF16), the tokenizer (\code{tokenizer.json}), the tokenizer used
#' for the word timestamps (\code{alignment_tokenizer/tokenizer.json}) and the configuration files.
#' Files which are already downloaded and have the right size are not downloaded again. The size of each downloaded file is checked
#' and on R >= 4.5.0 also the SHA-256 hash of the weights. See \code{\link{cohere_models}} for the list of files.
#'
#' Note that the models have their own license, see the model cards on Hugging Face.
#' @param x the name of the model: either 'nano' (Cohere Transcribe 2 Nano, 912MB) or '2b' (Cohere Transcribe 2, 4.29GB). Defaults to 'nano'.
#' @param model_dir a path where the model will be downloaded to. The model is put in a subfolder 'cohere-transcribe-2.0-nano' or 'cohere-transcribe-2.0' of \code{model_dir}.
#' Defaults to the environment variable \code{TRANSCRIBE_MODEL_DIR} and if that is not set, the current working directory
#' @param overwrite logical indicating to download the files again, even if they were already downloaded. Defaults to \code{FALSE}.
#' @param ... not used
#' @return A data.frame with 1 row and the following columns:
#' \itemize{
#'  \item{model: The model as provided by the input parameter \code{x}}
#'  \item{path: The path to the folder on disk where the model was downloaded to}
#'  \item{repo: The Hugging Face repository}
#'  \item{revision: The revision of the Hugging Face repository}
#'  \item{download_failed: logical indicating if the download has failed or not due to internet connectivity issues}
#'  \item{download_message: A character string with the error message in case the downloading of the model failed}
#' }
#' @export
#' @seealso \code{\link{cohere}}, \code{\link{cohere_models}}
#' @examples
#' ## Downloads to the folder in TRANSCRIBE_MODEL_DIR or else the working directory
#' path <- cohere_download_model("nano")
#' path
#' path$path
#' list.files(path$path, recursive = TRUE)
#'
#' ## the files are not downloaded again if they already exist
#' path <- cohere_download_model("nano")
#'
#' ## The larger Cohere Transcribe 2 model (4.29GB)
#' path <- cohere_download_model("2b")
#' path
#' list.files(path$path, recursive = TRUE)
cohere_download_model <- function(x = c("nano", "2b"),
                                  model_dir = Sys.getenv("TRANSCRIBE_MODEL_DIR", unset = getwd()),
                                  overwrite = FALSE,
                                  ...){
    x <- match.arg(x)
    info <- cohere_models()
    info <- info[info$model == x, ]
    if(nchar(model_dir) == 0){
        model_dir <- getwd()
    }
    to <- file.path(model_dir, cohere_model_folder(x))
    download_failed  <- FALSE
    download_message <- "OK"
    todo <- which(overwrite | !mapply(cohere_file_ok, file.path(to, info$file), info$size, info$hash))
    if(length(todo) > 0){
        timeout <- getOption("timeout")
        on.exit(options(timeout = timeout))
        options(timeout = max(timeout, 3600))
        for(i in todo){
            destination <- file.path(to, info$file[i])
            dir.create(dirname(destination), recursive = TRUE, showWarnings = FALSE)
            message(sprintf("Downloading %s (%.1f MB) from %s", info$file[i], info$size[i] / 2^20, info$url[i]))
            partial <- paste0(destination, ".part")
            dl <- suppressWarnings(try(
                utils::download.file(url = info$url[i], destfile = partial, mode = "wb", quiet = info$size[i] < 2^20),
                silent = TRUE))
            if(inherits(dl, "try-error")){
                download_failed  <- TRUE
                download_message <- as.character(dl)
            }else if(inherits(dl, "integer") && dl != 0){
                download_failed  <- TRUE
                download_message <- "Download failed. Please check internet connectivity"
            }else if(!cohere_file_ok(partial, size = info$size[i], hash = info$hash[i], check_hash = TRUE)){
                download_failed  <- TRUE
                download_message <- sprintf("Download of %s is incomplete or corrupt: got %s bytes instead of %s, or the SHA-256 hash differs",
                                            info$file[i], file.size(partial), info$size[i])
            }
            if(download_failed){
                if(file.exists(partial)) file.remove(partial)
                message("Something went wrong")
                message(download_message)
                break
            }
            if(file.exists(destination)) file.remove(destination)
            file.rename(partial, destination)
        }
        if(!download_failed){
            message(sprintf("Downloading finished, model stored at '%s'", to))
        }
    }
    out <- data.frame(model = x,
                      path = to,
                      repo = info$repo[1],
                      revision = info$revision[1],
                      download_failed = download_failed,
                      download_message = download_message,
                      stringsAsFactors = FALSE)
    class(out) <- c("cohere_download", "data.frame")
    out
}
