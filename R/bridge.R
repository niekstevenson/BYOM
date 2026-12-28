# A graph identifies the design and priors. The provider can also hold data
# and likelihood settings (e.g. known residual scales) outside the graph.
.likelihood_probe <- function(a) {
  n <- dim(a)[2L]
  part <- a[, c(1L, n), , drop = FALSE]
  matrix(part, 2L * dim(a)[1L], dim(a)[3L])
}

.bridge_probe <- function(draws) {
  if (!is.null(draws$log_likelihood)) return(.likelihood_probe(draws$log_likelihood))
  lapply(draws[c("fixed", "effects", "covariance_coordinates")], .likelihood_probe)
}

.factor_scores <- function(x, rows, cores) {
  plans <- lapply(seq_along(x$model$factors), function(i)
    list(parts = list(list(factor = i, full = TRUE, columns = integer(), weights = numeric())),
         levels = matrix(integer(), 0L, 2L)))
  .assessment_call(x, rows, plans, rows[1:2, , drop = FALSE], 2L, 0, cores)
}

.restore_likelihoods <- function(x, model) {
  if (is.null(x$draws$log_likelihood)) stop("Use read_replication() to reopen a study fit.")
  if (!inherits(model, "byom_model") || !identical(model$graph, x$model) ||
      (length(x$likelihoods) && !identical(lapply(model$likelihoods, `[[`, "observations"),
                                          lapply(x$likelihoods, `[[`, "observations"))))
    stop("Supply the fitted model with its original observations")
  x$likelihoods <- model$likelihoods
  rows <- do.call(cbind, lapply(x$draws[c("fixed", "effects", "covariance_coordinates")], .likelihood_probe))
  probe <- .factor_scores(x, rows, 1L)
  cached <- .likelihood_probe(x$draws$log_likelihood)
  if (any(!is.finite(probe$log_likelihood)) ||
      any(abs(probe$log_likelihood - cached) > 1e-8 * (1 + abs(cached))))
    stop("The supplied likelihood disagrees with the saved fit")
  probe$cost
}

#' Bridge estimate of the marginal likelihood
#'
#' Fits a proposal on the first half of each chain and estimates log evidence
#' on the second half. Automatic selection uses cached likelihoods to assess
#' Warp-III overlap. When overlap is poor, the annealed bridge can apply the
#' original likelihood separately to conditionally independent blocks.
#' Repetitions share the fitted proposal and posterior evaluations.
#'
#' @param x A byom_fit from sample_mcmc().
#' @param cores Maximum native worker threads.
#' @param repetitions Number of independent proposal repetitions.
#' @param seed RNG seed for auxiliary and proposal draws.
#' @param model The original byom_model, when x has no live likelihood providers
#'   (for example after serialization). Its likelihood must be the same target.
#' @param method Automatic selection, Warp-III, or the annealed bridge.
#' @return A byom_bridge with logml, conditional log-scale mcse, overlap,
#'   posterior/proposal effective draws, convergence and added likelihood cost.
#' @export
bridge_sampling <- function(x, ...) UseMethod("bridge_sampling")

#' @export
bridge_sampling.byom_fit <- function(x, cores = 1L, repetitions = 1L, seed = 20261006,
                                     model = NULL, method = c("auto", "warp", "annealed"), ...) {
  rlang::check_dots_empty()
  method <- match.arg(method)
  start <- proc.time()[[3L]]
  cost <- NULL
  if (!is.null(model)) {
    cost <- .restore_likelihoods(x, model)
    x$likelihoods <- model$likelihoods
  }
  x$likelihoods <- lapply(x$likelihoods, .live_likelihood)
  if (!length(x$likelihoods)) stop("Supply the original model to provide its likelihoods")
  draws <- x$draws
  if (is.null(draws$log_likelihood)) {
    scores <- .factor_scores(x, .assessment_draws(x), cores)
    cost <- scores$cost
    draws$log_likelihood <- scores$log_likelihood
    dim(draws$log_likelihood) <- c(dim(draws$fixed)[1:2], length(x$model$factors))
  }
  out <- cpp_bridge(x$model, lapply(x$likelihoods, `[[`, "pointer"), draws,
                    cores, repetitions, seed, method)
  if (!is.null(cost)) {
    out$cost <- .add_cost(out$cost, cost)
    out$wall_seconds <- proc.time()[[3L]] - start
  }
  out$model <- x$model
  out$likelihood_probe <- .bridge_probe(x$draws)
  out$observations <- lapply(x$likelihoods, `[[`, "observations")
  if (any(!out$converged)) warning("Bridge equation did not converge; inspect overlap and effective draws")
  structure(out, class = "byom_bridge")
}

.bridge_check <- function(bridge, x) {
  if (!inherits(bridge, "byom_bridge") || !inherits(x, "byom_fit") ||
      !identical(bridge$model, x$model) ||
      !identical(bridge$likelihood_probe, .bridge_probe(x$draws)) ||
      !identical(bridge$observations, lapply(x$likelihoods, `[[`, "observations")))
    stop("bridge must be a bridge_sampling() result for this fit")
  bridge
}

#' @export
print.byom_bridge <- function(x, ...) {
  print(data.frame(logml = x$logml, mcse = x$mcse, overlap = x$overlap,
                   posterior_ess = x$posterior_ess, proposal_ess = x$proposal_ess,
                   converged = x$converged), row.names = FALSE)
  cat(format(x$cost$factor_rows, big.mark = ","), "added likelihood rows;",
      format(x$wall_seconds, digits = 3), "seconds\n")
  invisible(x)
}
