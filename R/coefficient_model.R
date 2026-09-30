#' Compile a hierarchy of coefficients with observation-level parameter designs
#'
#' Each group owns one likelihood factor whose input is its complete coefficient
#' vector. Named design matrices map those coefficients to observation parameters;
#' the same matrices are retained for posterior and prior reporting.
#' @export
coefficient_model <- function(designs, data, group, likelihood = NULL,
                              mean_designs = NULL, prior = list(), blocks = NULL,
                              constants = numeric(),
                              links = character(), offset = 0, multiplier = 1,
                              target_id = "", observation_count = NULL) {
  if (length(group) != 1L || !is.character(group) || is.na(group))
    stop("group must name one grouping column")
  matrices <- function(x) lapply(x, function(m) {
    m <- as.matrix(m)
    storage.mode(m) <- "double"
    m
  })
  if (is.null(constants)) constants <- numeric()
  if (!is.list(designs) || !is.list(prior)) stop("designs and prior must be lists")
  if (!is.null(prior$covariance)) prior$covariance <- matrices(list(prior$covariance))[[1L]]
  if (!is.null(observation_count) &&
      any(!is.finite(observation_count) | observation_count < 1 |
          observation_count != floor(observation_count)))
    stop("observation_count must contain positive integers")
  providers <- if (is.null(likelihood)) list() else list(likelihood)
  invisible(lapply(providers, .check_provider))
  compiled <- cpp_coefficient_model(parameter_designs(designs), as.data.frame(data), group,
                                    matrices(mean_designs), prior, constants, if (is.null(blocks)) list() else blocks,
                                    as.integer(observation_count),
                                    list(links = links, offset = offset, multiplier = multiplier), target_id)
  structure(c(compiled, list(likelihoods = providers)), class = "byom_model")
}

#' Complete group coefficients before observation mapping
#' @export
coefficient_draws <- function(x) {
  if (!inherits(x, c("byom_fit", "byom_prior", "byom_predictive")) ||
      is.null(x$reporting_graph))
    stop("x must contain draws from coefficient_model()")
  cpp_draws(x$model, x$draws, "individual", "linear", NULL)
}

#' Compose linear parameter designs before native transforms
#'
#' A matrix with attribute parameter_design = TRUE names source parameters in
#' its columns. Other matrices name coefficients. Only requested outputs remain.
#' @export
parameter_designs <- function(designs, outputs = names(designs)) {
  prepared <- lapply(designs, function(x) {
    mapped <- isTRUE(attr(x, "parameter_design"))
    x <- as.matrix(x)
    storage.mode(x) <- "double"
    attr(x, "parameter_design") <- mapped
    x
  })
  cpp_parameter_designs(prepared, as.character(outputs))
}
