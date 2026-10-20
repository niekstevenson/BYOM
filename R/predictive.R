#' Draw new individuals conditional on population draws
#'
#' Retains each joint population draw and replaces selected grouping structures
#' with new Gaussian effects from that draw's covariance. Other fitted effects,
#' design profiles and crossed sharing identities are preserved.
#' @export
new_individuals <- function(x, seed = 20260812, groups = NULL) {
  if (!inherits(x, "byom_fit") && !inherits(x, "byom_prior") && !inherits(x, "byom_predictive"))
    stop("x must contain population draws")
  keys <- vapply(x$model$random, function(term) {
    if (length(term$grouping_variables)) paste(term$grouping_variables, collapse = ":") else term$name
  }, character(1))
  if (!is.null(groups) && (!is.character(groups) || anyNA(groups) || any(!groups %in% keys)))
    stop("groups must select from: ", paste(unique(keys), collapse = ", "))
  selected <- if (is.null(groups)) seq_along(keys) else which(keys %in% groups)
  structure(list(model = x$model, reporting_graph = x$reporting_graph, mapping = x$mapping,
    draws = list(fixed = x$draws$fixed, covariance = x$draws$covariance,
                 effects = cpp_new_effects(x$model, x$draws$covariance, x$draws$effects, selected, seed))),
    class = "byom_predictive")
}
