#' Draw new individuals conditional on population draws
#'
#' Retains each joint population draw and replaces every fitted random level with
#' a new Gaussian effect from that draw's covariance. Existing design profiles and
#' crossed sharing identities are preserved. No likelihood is evaluated.
#' @export
new_individuals <- function(x, seed = 20260812) {
  if (!inherits(x, "byom_fit") && !inherits(x, "byom_prior") && !inherits(x, "byom_predictive"))
    stop("x must contain population draws")
  structure(list(model = x$model, reporting_graph = x$reporting_graph,
    draws = list(fixed = x$draws$fixed, covariance = x$draws$covariance,
                 effects = cpp_new_effects(x$model, x$draws$covariance, seed))),
    class = "byom_predictive")
}
