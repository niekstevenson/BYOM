#' Compile a hierarchy of coefficients with observation-level parameter designs
#'
#' Named observation designs are retained for posterior and prior reporting.
#' Likelihood blocks update disjoint coefficient sets while sharing the declared
#' population covariance.
#' @export
coefficient_model <- function(designs, data, group = NULL, likelihood = NULL,
                              mean_designs = NULL, prior = list(), covariance_blocks = NULL,
                              likelihood_blocks = NULL,
                              constants = numeric(),
                              links = character(), offset = 0, multiplier = 1,
                              target_id = "", observation_count = NULL, mapping = NULL,
                              covariance = NULL, observed = NULL, simulator = NULL, formulas = NULL) {
  if (!is.null(covariance) && any(c("df", "scale") %in% names(prior)))
    stop("specify the random-effect prior only in covariance")
  if (!is.null(group) && (length(group) != 1L || !is.character(group) || is.na(group) || !nzchar(group)))
    stop("group must name a grouping factor or be NULL for a model without random effects")
  if (is.null(group) && (length(mean_designs) || length(covariance_blocks) ||
                         any(c("df", "scale") %in% names(prior))))
    stop("a model without random effects has no population regression or covariance prior")
  if (!is.null(mapping) && !is.function(mapping)) stop("mapping must be a native mapping factory")
  if (!is.null(observed)) {
    if (is.null(group)) stop("observed requires a grouping factor")
    observed <- .observed_matrix(observed, group, unique(as.character(data[[group]])))
  }
  matrices <- function(x) lapply(x, function(m) {
    m <- as.matrix(m)
    storage.mode(m) <- "double"
    m
  })
  if (is.null(constants)) constants <- numeric()
  if (!is.list(designs) || !is.list(prior)) stop("designs and prior must be lists")
  if (!is.null(prior$covariance)) prior$covariance <- matrices(list(prior$covariance))[[1L]]
  if (is.list(observation_count)) {
    if (!length(likelihood_blocks) ||
        !setequal(names(observation_count), names(likelihood_blocks)))
      stop("observation_count must name the likelihood blocks")
    groups <- if (is.null(group)) 1L else length(unique(data[[group]]))
    observation_count <- unlist(lapply(observation_count[names(likelihood_blocks)], function(x) {
      if (!length(x) %in% c(1L, groups))
        stop("each observation_count block needs one value or one per group")
      rep_len(x, groups)
    }), use.names = FALSE)
  }
  if (!is.null(observation_count) &&
      any(!is.finite(observation_count) | observation_count < 1 |
          observation_count != floor(observation_count)))
    stop("observation_count must contain positive integers")
  if (!is.null(likelihood) && length(likelihood_blocks))
    stop("Supply likelihood or likelihood_blocks, not both")
  providers <- if (length(likelihood_blocks)) lapply(likelihood_blocks, `[[`, "likelihood") else
    if (is.null(likelihood)) list() else list(likelihood)
  invisible(lapply(providers, .check_provider))
  reporting <- .reporting_design(formulas, names(designs), data, group)
  compiled <- cpp_coefficient_model(parameter_designs(designs), reporting$data, if (is.null(group)) "" else group,
                                    matrices(mean_designs), prior, constants,
                                    if (is.null(covariance_blocks)) list() else covariance_blocks,
                                    lapply(likelihood_blocks, `[[`, "coefficients"),
                                    as.integer(observation_count),
                                    list(links = links, offset = offset, multiplier = multiplier,
                                         observed = observed), target_id)
  compiled$fixed_terms <- reporting$terms
  compiled$mapping <- mapping
  .byom_model(compiled, providers, covariance, simulator)
}

#' Combined coefficients by level before applying the observation design
#' @export
coefficient_draws <- function(x, regenerate = NULL, seed = 20260812) {
  if (!inherits(x, c("byom_fit", "byom_prior")) ||
      is.null(x$reporting_graph))
    stop("x must contain draws from coefficient_model()")
  cpp_draws(x$model, .regenerated_draws(x, regenerate, seed), "combined", "coefficient",
            NULL, grouped = TRUE)[[1L]]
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
