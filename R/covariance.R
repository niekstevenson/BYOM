#' @export
huang_wand <- function(df = 2, scale = 1) {
  sd <- half_t(df, scale)
  structure(list(df = sd$df, scale = sd$scale), class = "byom_covariance")
}

#' @export
lkj <- function(eta = 1, sd = half_normal()) {
  if (!inherits(sd, "byom_sd")) stop("sd must be half_normal() or half_t()")
  if (!is.numeric(eta) || length(eta) != 1L || !is.finite(eta) || eta <= 0)
    stop("eta must be a positive number")
  structure(list(df = sd$df, scale = sd$scale, eta = eta), class = "byom_covariance")
}

#' @export
half_normal <- function(scale = 1) {
  if (!is.numeric(scale) || !length(scale) || any(!is.finite(scale) | scale <= 0))
    stop("scale must contain positive numbers")
  structure(list(df = Inf, scale = scale), class = "byom_sd")
}

#' @export
half_t <- function(df, scale = 1) {
  if (!is.numeric(df) || length(df) != 1L || !is.finite(df) || df <= 0)
    stop("df must be a positive number")
  sd <- half_normal(scale)
  sd$df <- df
  sd
}

.set_covariance <- function(model, covariance) {
  if (is.null(covariance)) return(model)
  terms <- model$graph$random
  if (!length(terms)) stop("covariance requires random effects")
  if (inherits(covariance, "byom_covariance")) {
    priors <- rep(list(covariance), length(terms))
  } else {
    keys <- names(covariance)
    if (!is.list(covariance) || !length(keys) || anyNA(keys) || any(!nzchar(keys)) ||
        anyDuplicated(keys) || !all(vapply(covariance, inherits, logical(1), "byom_covariance")))
      stop("supply a covariance prior or a named list of priors")
    blocks <- vapply(terms, `[[`, "", "name")
    groups <- vapply(terms, function(t) paste(t$grouping_variables, collapse = ":"), "")
    index <- match(blocks, keys, nomatch = 0L)
    by_group <- match(groups, keys, nomatch = 0L)
    index[index == 0L] <- by_group[index == 0L]
    unused <- setdiff(seq_along(keys), index)
    if (length(unused)) stop("unused covariance prior for ", paste(keys[unused], collapse = ", "))
    priors <- lapply(index, function(i) if (i) covariance[[i]])
  }
  for (i in seq_along(terms)) {
    prior <- priors[[i]]
    if (is.null(prior)) next
    coefficients <- terms[[i]]$coefficient_names
    scale <- prior$scale
    if (!is.null(names(scale))) {
      if (anyDuplicated(names(scale)) || !setequal(names(scale), coefficients))
        stop("scale names must match the coefficients of ", terms[[i]]$name)
      scale <- scale[coefficients]
    }
    if (!length(scale) %in% c(1L, length(coefficients)))
      stop("supply one scale or one per coefficient of ", terms[[i]]$name)
    for (graph in c("graph", "reporting_graph")) {
      if (is.null(model[[graph]])) next
      model[[graph]]$random[[i]]$df <- prior$df
      model[[graph]]$random[[i]]$scale <- rep_len(unname(scale), length(coefficients))
      model[[graph]]$random[[i]]$eta <- prior$eta
    }
  }
  model
}
