library(BYOM)
# sourceCpp launches R from its build directory.
if (nzchar(Sys.getenv("R_TESTS"))) Sys.setenv(R_TESTS = normalizePath(Sys.getenv("R_TESTS")))
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp", package = "BYOM"), echo = FALSE)

# Preserve loo's pointwise scores and diagnostics, including split-chain ESS.
check <- function(ll, chains) {
  relative <- suppressWarnings(loo::relative_eff(exp(sweep(ll, 2L, apply(ll, 2L, max))),
    chain_id = rep(seq_len(chains), nrow(ll) / chains), cores = 1L))
  reference <- suppressWarnings(loo::loo(ll, r_eff = relative, cores = 1L))
  actual <- suppressWarnings(BYOM:::.assessment_loo(ll, chains, 1L))
  threaded <- suppressWarnings(BYOM:::.assessment_loo(ll, chains, 8L))
  stopifnot(isTRUE(all.equal(actual$pointwise, reference$pointwise, tolerance = 1e-10)),
    isTRUE(all.equal(actual$diagnostics, reference$diagnostics, tolerance = 1e-10)),
    isTRUE(all.equal(actual$estimates, reference$estimates, tolerance = 1e-10)),
    identical(actual, threaded))
}
set.seed(193)
for (chains in c(1L, 4L)) for (iterations in c(9L, 100L, 501L)) {
  ll <- matrix(rnorm(chains * iterations * 4L), chains * iterations)
  ll[, 2L] <- -abs(ll[, 2L]) * 5
  for (c in seq_len(chains)) {
    rows <- seq.int(c, nrow(ll), by = chains)
    ll[rows, 3L] <- as.numeric(stats::filter(ll[rows, 3L], .9, method = "recursive"))
  }
  ll[, 4L] <- 2
  check(ll, chains)
}
# Large negative log likelihoods must retain the same scores and finite MCSE.
ll <- matrix(rnorm(400L * 3L), 400L)
a <- suppressWarnings(BYOM:::.assessment_loo(ll, 4L, 2L))
b <- suppressWarnings(BYOM:::.assessment_loo(ll - 1000, 4L, 2L))
stopifnot(max(abs(a$pointwise[, 1L] - b$pointwise[, 1L] - 1000)) < 1e-10,
  max(abs(a$pointwise[, 2L] - b$pointwise[, 2L])) < 1e-10,
  all(is.finite(b$pointwise[, 2L])))

# Expansion preserves trial-level standard errors and loo interoperability.
index <- c(1L, 2L, 1L, 3L, 2L, 3L, 3L)
expanded <- suppressWarnings(BYOM:::.assessment_loo(ll, 4L, 2L, index))
direct <- suppressWarnings(BYOM:::.assessment_loo(ll[, index], 4L, 2L))
stopifnot(identical(expanded, direct),
  all(loo::loo_compare(expanded, direct)[, "elpd_diff"] == 0))

# Complete-factor scores reuse retained likelihoods without new evaluations.
model <- byom_model(location ~ 1, data.frame(row = 1:6), normal_likelihood(seq(-1, 1, length.out = 6)))
fit <- sample_mcmc(model, 20, warmup = 8, adapt = 8, chains = 4, cores = 2, progress = FALSE, rhat = NULL)
assessment <- suppressWarnings(assess(fit, method = "loo", cores = 2))
cached <- matrix(fit$draws$log_likelihood, 80L)
expected <- suppressWarnings(BYOM:::.assessment_loo(cached, 4L, 2L))
stopifnot(identical(assessment$results$loo, expected), assessment$cost$factor_rows == 0)

# All three criteria share moments without including the DIC anchor in WAIC.
for (n in c(2L, 401L)) {
  ll <- matrix(rnorm(n * 4L), n)
  ll[, 2L] <- ll[, 2L] - 1000
  ll[, 3L] <- ll[, 3L] + 1000
  ll[, 4L] <- 2
  anchor <- seq_len(ncol(ll))
  moments <- BYOM:::cpp_assessment_moments(rbind(ll, anchor), n, TRUE, 1L)
  threaded <- BYOM:::cpp_assessment_moments(rbind(ll, anchor), n, TRUE, 8L)
  actual <- suppressWarnings(BYOM:::.assessment_waic(moments, n, index))
  reference <- suppressWarnings(loo::waic(ll[, index]))
  stopifnot(identical(moments, threaded), identical(unname(moments[, "at_mean"]), as.numeric(anchor)),
    max(abs(moments[, "mean"] - colMeans(ll))) < 1e-10,
    isTRUE(all.equal(actual, reference, tolerance = 1e-10)))
}
assessment <- suppressWarnings(assess(fit, method = c("loo", "waic", "dic", "bpic_approx"), cores = 8L))
mean_deviance <- -2 * colMeans(cached)
anchor_deviance <- -2 * dnorm(seq(-1, 1, length.out = 6), mean(fit$draws$fixed), log = TRUE)
p <- mean_deviance - anchor_deviance
stopifnot(abs(assessment$estimates["dic", "ic"] - sum(mean_deviance + p)) < 1e-10,
  abs(assessment$estimates["bpic_approx", "ic"] - sum(mean_deviance + 2 * p)) < 1e-10,
  isTRUE(all.equal(assessment$results$waic, suppressWarnings(loo::waic(cached)), tolerance = 1e-10)),
  identical(assessment$results$loo, expected), assessment$cost$factor_rows == 6)

# Compare concurrent and successive refits at one thread per fit.
data <- BYOM:::.assessment_observations(fit)
training <- list(1:4, 3:6)
seeds <- c(113, 114)
settings <- BYOM:::.assessment_refit_settings(fit, list(), 2L)
collect <- function(i, fitted, offset, threads) fitted
parallel <- BYOM:::.assessment_refits(fit, data, function(i) training[[i]], settings, seeds, collect)
settings$cores <- 1L
for (i in seq_along(training)) {
  sequential <- BYOM:::.assessment_refits(fit, data, function(j) training[[i]], settings, seeds[i], collect)[[1L]]
  stopifnot(identical(parallel[[i]]$draws, sequential$draws),
    identical(parallel[[i]]$cost$factor_rows, sequential$cost$factor_rows),
    identical(parallel[[i]]$cost$physical_callbacks, sequential$cost$physical_callbacks))
}
# Interleaved histories span multiple likelihood factors.
obs <- fit$likelihoods[[1L]]$observations
obs$stream <- c("west", "east", "west", "east", "west", "west")
obs$sensor <- rep(1:3, each = 2L)
attr(obs, "sequence") <- obs$stream
fit$likelihoods[[1L]] <- native_likelihood(fit$likelihoods[[1L]]$pointer, obs)
for (method in c("loo", "kfold", "lfo")) {
  err <- tryCatch(assess(fit, method = method, holdout = ~ sensor), error = identity)
  stopifnot(inherits(err, "error"), grepl("splits a shared history", conditionMessage(err)))
}
# LFO observation scores telescope to the joint score of the same future block.
joint <- assess(fit, method = "lfo", holdout = ~ stream, initial = 1L, horizon = 2L, cores = 2L)
individual <- assess(fit, method = "lfo", holdout = ~ stream, initial = 1L, horizon = 2L,
                     score = "observation", cores = 2L)
stopifnot(identical(joint$results$folds[[1L]]$train, 1:2),
  abs(sum(joint$pointwise$lfo) - sum(individual$pointwise$lfo)) < 1e-12,
  identical(joint$results$refits, individual$results$refits))
