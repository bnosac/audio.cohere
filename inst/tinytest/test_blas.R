## Unit tests of the matrix products of the BLAS which the CPU backend uses:
## the built-in fallback (src/blas-fallback/sgemm.c), OpenBLAS or Accelerate.
## cblas_sgemm and cblas_sgemv are compared with the matrix products of R.
## All values are multiples of 1/64 with few significant bits, such that each product and sum is exact in single precision:
## the results must be exactly equal to the results of R.
library(audio.cohere)
sgemm <- audio.cohere:::rcohere_sgemm
sgemv <- audio.cohere:::rcohere_sgemv
if(is.null(sgemm(TRUE, FALSE, FALSE, 1L, 1L, 1L, 1, 1, 1L, 1, 1L, 0, 0, 1L))){
  exit_file("No CBLAS: the package uses the CUDA or Metal backend")
}
set.seed(123456789)
values <- function(n) sample(-50:50, size = n, replace = TRUE) / 64
## a rows x cols matrix in a buffer with leading dimension ld (the padding is filled with 999)
buffer <- function(x, ld, rowmajor){
  rows <- nrow(x)
  cols <- ncol(x)
  if(rows == 0 || cols == 0){
    return(numeric(0))
  }
  if(rowmajor){
    out <- matrix(999, nrow = ld, ncol = rows)
    out[seq_len(cols), ] <- t(x)
  }else{
    out <- matrix(999, nrow = ld, ncol = cols)
    out[seq_len(rows), ] <- x
  }
  as.numeric(out)[seq_len(if(rowmajor) (rows - 1) * ld + cols else (cols - 1) * ld + rows)]
}
## the rows x cols matrix in a buffer with leading dimension ld
unbuffer <- function(x, rows, cols, ld, rowmajor){
  if(rowmajor){
    idx <- outer(seq_len(rows) - 1, seq_len(cols) - 1, FUN = function(i, j) i * ld + j + 1)
  }else{
    idx <- outer(seq_len(rows) - 1, seq_len(cols) - 1, FUN = function(i, j) j * ld + i + 1)
  }
  matrix(x[idx], nrow = rows, ncol = cols)
}
check_sgemm <- function(rowmajor, transa, transb, m, n, k, alpha, beta, pad = 0L, nan_c = FALSE){
  A  <- matrix(values(m * k), nrow = if(transa) k else m, ncol = if(transa) m else k)
  B  <- matrix(values(k * n), nrow = if(transb) n else k, ncol = if(transb) k else n)
  C  <- matrix(if(nan_c) rep(NaN, m * n) else values(m * n), nrow = m, ncol = n)
  opA <- if(transa) t(A) else A
  opB <- if(transb) t(B) else B
  expected <- alpha * (opA %*% opB)
  if(beta != 0) expected <- expected + beta * C
  ## the leading dimensions are at least 1, as BLAS requires
  lda <- max(1L, (if(rowmajor) ncol(A) else nrow(A)) + pad)
  ldb <- max(1L, (if(rowmajor) ncol(B) else nrow(B)) + pad)
  ldc <- max(1L, (if(rowmajor) n else m) + pad)
  c_in  <- buffer(C, ldc, rowmajor)
  c_out <- sgemm(rowmajor, transa, transb, m, n, k, alpha, buffer(A, lda, rowmajor), lda,
                 buffer(B, ldb, rowmajor), ldb, beta, c_in, ldc)
  result <- unbuffer(c_out, m, n, ldc, rowmajor)
  label <- sprintf("sgemm %s transa=%s transb=%s m=%d n=%d k=%d alpha=%s beta=%s pad=%d nan_c=%s",
                   ifelse(rowmajor, "row-major", "column-major"), transa, transb, m, n, k, alpha, beta, pad, nan_c)
  expect_identical(result, expected, info = label)
  ## the padding of C is not changed
  untouched <- which(c_in == 999)
  expect_identical(c_out[untouched], c_in[untouched], info = paste(label, "padding"))
}

## All combinations of order and transposes, sizes which do and do not fill the vectors of 4 floats,
## a single row/column, and sizes with which the blocks of the fallback are used (n > 65536 / k)
sizes <- list(c(1, 1, 1), c(1, 7, 5), c(3, 4, 9), c(2, 8, 8), c(5, 13, 17), c(4, 16, 64),
              c(33, 70, 129), c(3, 250, 600))
for(rowmajor in c(TRUE, FALSE)){
  for(transa in c(FALSE, TRUE)){
    for(transb in c(FALSE, TRUE)){
      for(s in sizes){
        check_sgemm(rowmajor, transa, transb, m = s[1], n = s[2], k = s[3], alpha = 1, beta = 0)
      }
      ## alpha and beta, leading dimensions larger than the matrices
      check_sgemm(rowmajor, transa, transb, m = 6, n = 9, k = 11, alpha = 0.5, beta = 1)
      check_sgemm(rowmajor, transa, transb, m = 6, n = 9, k = 11, alpha = -1.25, beta = 2, pad = 3L)
      check_sgemm(rowmajor, transa, transb, m = 7, n = 10, k = 12, alpha = 2, beta = -0.5, pad = 5L)
      ## alpha = 0 only scales C, beta = 0 ignores C (also if it holds NaN)
      check_sgemm(rowmajor, transa, transb, m = 5, n = 6, k = 7, alpha = 0, beta = 0.5)
      check_sgemm(rowmajor, transa, transb, m = 5, n = 6, k = 7, alpha = 1.5, beta = 0, nan_c = TRUE)
    }
  }
}
## k = 0: C = beta * C
check_sgemm(TRUE, FALSE, TRUE, m = 3, n = 4, k = 0, alpha = 1, beta = 0.5)
check_sgemm(FALSE, FALSE, FALSE, m = 3, n = 4, k = 0, alpha = 1, beta = 0)
## m = 0 or n = 0: nothing changes
expect_identical(sgemm(TRUE, FALSE, FALSE, 0L, 3L, 2L, 1, numeric(0), 2L, values(6), 3L, 0, 1:3 / 4, 3L), 1:3 / 4)
## The products as cohere-asr uses them (src/cohere-asr/cpu.c): row-major, A x t(B), output written into a part of the columns of C
check_sgemm(TRUE, FALSE, TRUE, m = 8, n = 48, k = 32, alpha = 1, beta = 0, pad = 16L)
check_sgemm(TRUE, FALSE, TRUE, m = 12, n = 20, k = 64, alpha = 0.125, beta = 0)

check_sgemv <- function(rowmajor, trans, m, n, alpha, beta, pad = 0L, incx = 1L, incy = 1L, nan_y = FALSE){
  A  <- matrix(values(m * n), nrow = m, ncol = n)
  nx <- if(trans) m else n
  ny <- if(trans) n else m
  x  <- values(nx)
  y  <- if(nan_y) rep(NaN, ny) else values(ny)
  opA <- if(trans) t(A) else A
  expected <- alpha * as.numeric(opA %*% x)
  if(beta != 0) expected <- expected + beta * y
  lda <- max(1L, (if(rowmajor) n else m) + pad)
  ## vectors with an increment: x[i] is at 1 + (i - 1) * |inc|, from the end if inc < 0
  stride <- function(v, inc){
    out <- rep(999, 1 + (length(v) - 1) * abs(inc))
    pos <- 1 + (seq_along(v) - 1) * abs(inc)
    if(inc < 0) pos <- rev(pos)
    out[pos] <- v
    list(buffer = out, pos = pos)
  }
  xs <- stride(x, incx)
  ys <- stride(y, incy)
  y_out <- sgemv(rowmajor, trans, m, n, alpha, buffer(A, lda, rowmajor), lda, xs$buffer, incx, beta, ys$buffer, incy)
  label <- sprintf("sgemv %s trans=%s m=%d n=%d alpha=%s beta=%s pad=%d incx=%d incy=%d nan_y=%s",
                   ifelse(rowmajor, "row-major", "column-major"), trans, m, n, alpha, beta, pad, incx, incy, nan_y)
  expect_identical(y_out[ys$pos], expected, info = label)
  untouched <- setdiff(seq_along(ys$buffer), ys$pos)
  expect_identical(y_out[untouched], ys$buffer[untouched], info = paste(label, "untouched"))
}
for(rowmajor in c(TRUE, FALSE)){
  for(trans in c(FALSE, TRUE)){
    for(s in list(c(1, 1), c(5, 3), c(4, 8), c(17, 33), c(64, 128))){
      check_sgemv(rowmajor, trans, m = s[1], n = s[2], alpha = 1, beta = 0)
    }
    check_sgemv(rowmajor, trans, m = 9, n = 14, alpha = -0.75, beta = 1.5, pad = 3L)
    check_sgemv(rowmajor, trans, m = 9, n = 14, alpha = 2, beta = 0.5, incx = 2L, incy = 3L)
    check_sgemv(rowmajor, trans, m = 9, n = 14, alpha = 1, beta = -1, incx = -1L, incy = -2L)
    check_sgemv(rowmajor, trans, m = 6, n = 5, alpha = 0, beta = 0.25)
    check_sgemv(rowmajor, trans, m = 6, n = 5, alpha = 1, beta = 0, nan_y = TRUE)
  }
}

## Wrong sizes give an error instead of reading or writing outside the buffers
expect_error(sgemm(TRUE, FALSE, FALSE, 2L, 2L, 2L, 1, values(3), 2L, values(4), 2L, 0, numeric(4), 2L))
expect_error(sgemm(TRUE, FALSE, FALSE, 2L, 2L, 2L, 1, values(4), 1L, values(4), 2L, 0, numeric(4), 2L))
expect_error(sgemv(TRUE, FALSE, 2L, 3L, 1, values(6), 3L, values(2), 1L, 0, numeric(2), 1L))
expect_error(sgemv(TRUE, FALSE, 2L, 3L, 1, values(6), 3L, values(3), 0L, 0, numeric(2), 1L))
