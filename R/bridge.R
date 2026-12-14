#' Bridge estimate of the marginal likelihood
#'
#' Uses complete joint posterior draws and the original likelihood. Each chain's
#' first half selects and fits the representation. The remaining draws estimate
#' the bridge. For Huang--Wand models, selection compares conditional coordinates with analytic
#' covariance integration and invertible predictor curvature corrections.
#' For poor overlap, an annealed bridge can correct the likelihood
#' separately for conditionally independent groups of factors.
#' Native providers run in a shared pool capped by cores. Repetitions reuse the
#' fitted bridge and posterior evaluations and generate independent proposal draws.
#'
#' @param x A byom_fit from sample_mcmc().
#' @param cores Maximum native worker threads.
#' @param repetitions Number of independent proposal repetitions.
#' @param method Automatic selection, Warp-III, or the annealed bridge.
#' @param seed RNG seed for auxiliary and proposal draws.
#' @param model The original byom_model, when x has no live likelihood providers
#'   (for example after serialization). Its likelihood must be the same target.
#' @return A byom_bridge with logml, conditional log-scale mcse, overlap,
#'   posterior/proposal effective draws, convergence and added likelihood cost.
#' @export
bridge_sampling <- function(x, ...) UseMethod("bridge_sampling")

#' @export
bridge_sampling.byom_fit <- function(x, cores = 1L, repetitions = 1L, seed = 20261006,
                                     model = NULL, method = c("auto", "warp", "annealed")) {
  method <- match.arg(method)
  providers <- x$likelihoods
  if (!is.null(model)) {
    if (!inherits(model, "byom_model") || !identical(model$graph, x$model))
      stop("model must be the original fitted BYOM model")
    providers <- model$likelihoods
  }
  if (!length(providers)) stop("Supply the original model to provide its likelihoods")
  out <- cpp_bridge(x$model, lapply(providers, `[[`, "pointer"), x$draws,
                    cores, repetitions, seed, method)
  out$model <- x$model
  out$observations <- lapply(providers, `[[`, "observations")
  if (any(!out$converged)) warning("Bridge equation did not converge; inspect overlap and effective draws")
  structure(out, class = "byom_bridge")
}

.bridge_check <- function(bridge, x) {
  if (!inherits(bridge, "byom_bridge") || !inherits(x, "byom_fit") ||
      !identical(bridge$model, x$model) ||
      !identical(bridge$observations, lapply(x$likelihoods, `[[`, "observations")))
    stop("bridge must be a bridge_sampling() result for the same model and observations")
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
