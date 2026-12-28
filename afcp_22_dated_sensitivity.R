# afcp_22_dated_sensitivity.R -- sensitivity of the AFCP termination estimates (Rambachan and Roth 2023) with a dated reference month.
# afcp_honestdid.R left out August 2024 (k = -4) and passed the other months as if they were consecutive, with the reference next to the change.
# HonestDiD puts its zero between the last month before and the first month after the reference, so the reference has to be a real month in its own place.
# Here every month keeps its place: coefficients are re-expressed against one month, and months between it and the outcome stay in with weight zero (as in tp_15).
# k counts months from December 2024. k = -4 is August 2024, before the October 1 notice. k = 0 is December 2024, mostly before the
# last filing date (December 14), so the main outcome is k = 1 on. The paper averaged k = 0 on, and that is reported too.
# Inputs are committed (metering_out/afcp_es_beta_*, afcp_es_vcov_*). No large file is needed.
# Usage: Rscript afcp_22_dated_sensitivity.R <repository folder>      Writes afcp_out/afcp22_sensitivity.csv in it. Needs HonestDiD.
`%s%` <- file.path
load_es <- function(root, tag) { b <- read.csv(root %s% "metering_out" %s% sprintf("afcp_es_beta_%s.csv", tag)); V <- as.matrix(read.csv(root %s% "metering_out" %s% sprintf("afcp_es_vcov_%s.csv", tag), row.names = 1, check.names = FALSE))
  left <- setdiff(min(b$k):max(b$k), b$k); stopifnot(length(left) == 1, dim(V) == nrow(b)); o <- order(c(b$k, left)); n <- length(o); W <- matrix(0, n, n); W[-n, -n] <- unname(V)
  x <- list(k = c(b$k, left)[o], b = c(b$coef, 0)[o], V = W[o, o]); stopifnot(all(diff(x$k) == 1)); x }                                      # stops on any missing month
dated <- function(x, ref) { n <- length(x$k); r <- which(x$k == ref); A <- diag(n); A[, r] <- A[, r] - 1; b <- drop(A %*% x$b); V <- A %*% x$V %*% t(A); V <- (V + t(V)) / 2
  stopifnot(isTRUE(all.equal(diff(b), diff(x$b)))); list(k = x$k[-r], b = b[-r], V = V[-r, -r], pre = sum(x$k < ref), post = sum(x$k > ref), step = max(abs(diff(b[1:r])))) }
selftest <- function(root) { for (h in c("h90_rce", "h180_unr", "h365_unr")) { a <- dated(load_es(root, paste0(h, "_ref4")), -1); r <- read.csv(root %s% "metering_out" %s% sprintf("afcp_es_beta_%s_ref1.csv", h))
    stopifnot(a$k == r$k, max(abs(a$b - r$coef)) < 1e-9, max(abs(sqrt(diag(a$V)) - r$se)) < 1e-9); d <- dated(load_es(root, paste0(h, "_ref4")), -4); stopifnot(d$pre == 14, d$k[15] == -3) }
  cat("SELF-TEST PASS: moving the reference from August to November reproduces the saved November vectors\n") }
if (!exists("SKIP_RUN")) {
  a <- commandArgs(TRUE); ROOT <- if (length(a)) a[1] else "."; selftest(ROOT); suppressMessages(library(HonestDiD))
  rel <- function(d, l, m) { r <- createSensitivityResults_relativeMagnitudes(betahat = d$b, sigma = d$V, numPrePeriods = d$pre, numPostPeriods = d$post, l_vec = l, Mbarvec = m, gridPoints = 1000); c(r$lb[1], r$ub[1]) }
  smo <- function(d, l, m) { r <- createSensitivityResults(betahat = d$b, sigma = d$V, numPrePeriods = d$pre, numPostPeriods = d$post, l_vec = l, Mvec = m, method = "FLCI"); c(r$lb[1], r$ub[1]) }
  has0 <- function(z) z[1] <= 0 && z[2] >= 0
  bisect <- function(f, top, tol) { if (has0(f(0))) return(0); lo <- 0; hi <- top / 16; while (hi <= top && !has0(f(hi))) { lo <- hi; hi <- hi * 2 }; if (hi > top) return(Inf); while (hi - lo > tol) { m <- (lo + hi) / 2; if (has0(f(m))) hi <- m else lo <- m }; hi }
  b <- read.csv(ROOT %s% "metering_out/afcp_es_beta_h180_unr_ref4.csv"); V <- unname(as.matrix(read.csv(ROOT %s% "metering_out/afcp_es_vcov_h180_unr_ref4.csv", row.names = 1, check.names = FALSE)))
  g <- list(b = b$coef, V = (V + t(V)) / 2, pre = 17, post = 7); l <- matrix(rep(1 / 7, 7)); got <- c(smo(g, l, 0), rel(g, l, .1)); known <- c(.00137, .0229, -.00426, .0523)
  cat("GATE old setup, unresolved at 180 days: got", sprintf("%+.5f", got), " recorded", sprintf("%+.5f", known), "\n"); if (max(abs(got - known)) > .002) stop("GATE FAIL: the recorded July result is not reproduced; nothing written")
  dir.create(ROOT %s% "afcp_out", FALSE); f <- ROOT %s% "afcp_out/afcp22_sensitivity.csv"; out <- NULL
  for (h in c("h90_rce", "h180_unr", "h365_unr")) for (ref in c(-4, -1)) for (from in 1:0) { t0 <- proc.time()[[3]]; d <- dated(load_es(ROOT, paste0(h, "_ref4")), ref); p <- d$k[d$k > ref]; l <- matrix(as.numeric(p >= from) / sum(p >= from)); i <- d$k > ref
    e <- sum(l * d$b[i]); s <- sqrt(drop(t(l) %*% d$V[i, i] %*% l)); z <- smo(d, l, 0); w <- data.frame(outcome = h, reference = ref, from_k = from, estimate = e, se = s, lo = e - qnorm(.975) * s, hi = e + qnorm(.975) * s, largest_step_before = d$step,
      breakdown_relative = bisect(function(m) rel(d, l, m), 2, .02), linear_lo = z[1], linear_hi = z[2], breakdown_smooth = bisect(function(m) smo(d, l, m), .004, .00002)); out <- rbind(out, w)
    cat(sprintf("%-9s reference %2d  from k=%d  %+.4f (%.4f)  relative %.2f  linear trend [%+.4f, %+.4f]  smooth %.5f  %ds\n", h, ref, from, e, s, w$breakdown_relative, z[1], z[2], w$breakdown_smooth, round(proc.time()[[3]] - t0))); flush.console() }
  write.csv(out, f, row.names = FALSE); cat("FINISHED:", f, "\n") }
