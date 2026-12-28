#' Compile a hierarchy of coefficients with observation-level parameter designs
#'
#' Named observation designs are retained for posterior and prior reporting.
#' Likelihood blocks update disjoint coefficient sets while sharing the declared
#' population covariance.
#' @export
coefficient_model <- function(designs = NULL, data, group = NULL, likelihood = NULL,
                              mean_designs = NULL, prior = list(), covariance_blocks = NULL,
                              likelihood_blocks = NULL,
                              constants = numeric(),
                              links = character(), offset = 0, multiplier = 1,
                              target_id = "", observation_count = NULL, mapping = NULL,
                              covariance = NULL, observed = NULL, simulator = NULL, formulas = NULL,
                              post_transform = NULL) {
  if (!is.null(covariance) && any(c("df", "scale") %in% names(prior)))
    stop("specify the random-effect prior only in covariance")
  if (is.null(designs) && !is.null(formulas)) designs <- design_matrices(formulas, data)
  structured <- length(attr(designs, "mixed")) > 0L
  if (structured && (length(mean_designs) || length(likelihood_blocks) || !is.null(observed)))
    stop("Specify regressions within mixed() and use one likelihood provider.")
  if (!structured && !is.null(group) &&
      (length(group) != 1L || !is.character(group) || is.na(group) || !nzchar(group)))
    stop("group must name a grouping factor or be NULL for a model without random effects")
  if (!structured && is.null(group) && (length(mean_designs) || length(covariance_blocks) ||
                         any(c("df", "scale") %in% names(prior))))
    stop("a model without random effects has no population regression or covariance prior")
  if (!is.null(mapping) && !is.function(mapping)) stop("mapping must be a native mapping factory")
  if (!is.null(observed)) {
    if (is.null(group)) stop("observed requires a grouping factor")
    observed <- .observed_matrix(observed, group, unique(as.character(data[[group]])))
  }
  as_design <- function(m) {
    m <- as.matrix(m)
    storage.mode(m) <- "double"
    m
  }
  # A block can bring its own observation design. The hierarchy then needs
  # only the coefficient channels and the rows of the grouping factor.
  sources <- lapply(likelihood_blocks, `[[`, "model")
  separate <- any(lengths(sources) > 0L)
  if (separate) {
    if (is.null(names(sources)) || anyNA(names(sources)) || any(!nzchar(names(sources))) ||
        anyDuplicated(names(sources))) stop("Name each likelihood block.")
    if (!is.null(designs) || !all(vapply(sources, function(m)
        inherits(m, "byom_model") && length(m$reports) == 1L && is.null(names(m$reports)), TRUE)))
      stop("Supply either designs or one coefficient model per likelihood block.")
    if (length(constants) || length(links) || !is.null(formulas) || !is.null(mapping) ||
        !is.null(post_transform) || !identical(offset, 0) || !identical(multiplier, 1))
      stop("Specify parameter mappings on each block's model.")
    for (k in names(sources)) {
      if (!is.null(likelihood_blocks[[k]]$coefficients))
        stop("Block models define their own coefficients.")
      likelihood_blocks[[k]]$coefficients <- paste(k, sources[[k]]$graph$response_names, sep = ".")
    }
    channels <- unlist(lapply(likelihood_blocks, `[[`, "coefficients"), use.names = FALSE)
    designs <- stats::setNames(lapply(channels, function(k)
      matrix(1, nrow(data), 1L, dimnames = list(NULL, k))), channels)
  }
  if (is.null(constants)) constants <- numeric()
  if (!is.list(designs) || !is.list(prior)) stop("designs and prior must be lists")
  if (!is.null(prior$covariance)) prior$covariance <- as_design(prior$covariance)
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
      any(!is.finite(observation_count) | observation_count < 0 |
          observation_count != floor(observation_count)))
    stop("observation_count must contain nonnegative integers")
  if (!is.null(likelihood) && length(likelihood_blocks))
    stop("Supply likelihood or likelihood_blocks, not both")
  providers <- if (length(likelihood_blocks)) lapply(likelihood_blocks, `[[`, "likelihood") else
    if (is.null(likelihood)) list() else list(likelihood)
  invisible(lapply(providers, .check_provider))
  if (is.null(formulas)) formulas <- attr(designs, "formulas")
  multipliers <- attr(designs, "multipliers")
  if (length(multipliers)) {
    if (is.null(mapping)) stop("Dynamic design columns require a native mapping.")
    formulas <- design_formulas(formulas)
    # Provider-supplied predictors are absent from the observed design grid.
    dynamic <- unique(unlist(multipliers, use.names = FALSE))
    formulas$predictors <- lapply(formulas$predictors, setdiff, y = dynamic)
    formulas$dynamic <- names(multipliers)
    formulas$dynamic_parameters <- names(Filter(function(x)
      any(colnames(x) %in% names(multipliers)), designs))
  }
  if (structured) {
    formulas <- design_formulas(formulas)
    if (is.null(group)) group <- likelihood_groups(formulas, data)
    else if (length(group) == 1L && is.character(group)) group <- likelihood_groups(formulas, data, group)
    if (length(group) != nrow(data) || anyNA(group)) stop("Supply one likelihood group per design row.")
    compiled <- .mixed_graph(designs, data, group, observation_count, target_id, prior,
      list(links = links, offset = offset, multiplier = multiplier), constants = constants,
      partition = covariance_blocks, plan = formulas)
    compiled$reporting_graph$mapping <- mapping
    return(.byom_model(compiled, providers, covariance, simulator, post_transform, formulas))
  }
  reporting <- .reporting_design(formulas, names(designs), data, group)
  compiled <- cpp_coefficient_model(lapply(designs, as_design), reporting$data, if (is.null(group)) "" else group,
                                    lapply(mean_designs, as_design), prior, constants,
                                    if (is.null(covariance_blocks)) list() else covariance_blocks,
                                    lapply(likelihood_blocks, `[[`, "coefficients"),
                                    as.integer(observation_count),
                                    list(links = links, offset = offset, multiplier = multiplier,
                                         observed = observed), target_id)
  compiled$fixed_terms <- reporting$terms
  compiled$reporting_graph$mapping <- mapping
  model <- .byom_model(compiled, providers, covariance, simulator, post_transform, reporting$plan)
  if (separate) {
    provider <- vapply(model$graph$factors, `[[`, 0L, "evaluator")
    factors <- split(seq_along(provider), provider)
    model$reports <- Map(function(key, part, ids)
      .align_report(model$reports[[1L]], part$reports[[1L]], key, ids), names(sources), sources, factors)
  }
  model
}

# Link a design to the shared hierarchy by coefficient and level names.
# Covariance blocks can split or combine the original random terms.
.align_report <- function(target, report, key, factors) {
  qualify <- function(x) paste(key, x, sep = ".")
  index <- function(x, labels) {
    j <- match(x, labels)
    if (anyNA(j)) stop("Unknown level or coefficient in ", key, ": ", x[which(is.na(j))[1L]])
    j
  }
  if (!identical(target$grouping_variables, report$grouping_variables))
    stop("Use the same grouping factor for each reporting design.")
  blocks <- report$observation_design$blocks
  fixed <- function(x) unlist(lapply(x$fixed, `[[`, "coefficient_names"), use.names = FALSE)
  if (length(report$dynamic)) report$dynamic <- qualify(report$dynamic)
  j <- index(qualify(fixed(report)), fixed(target))
  blocks[[2L]][2L, ] <- j[blocks[[2L]][2L, ] + 1L] - 1L
  report$fixed <- target$fixed
  levels <- 1L
  if (length(target$random)) {
    levels <- index(report$random[[1L]]$level_names, target$random[[1L]]$level_names)
    membership <- levels[report$random[[1L]]$membership]
    inputs <- do.call(cbind, blocks[-(1:2)])
    columns <- unlist(Map(function(t, b) qualify(t$coefficient_names[b[2L, ] + 1L]),
                          report$random, blocks[-(1:2)]), use.names = FALSE)
    report$random <- target$random
    blocks <- blocks[1:2]
    for (i in seq_along(report$random)) {
      report$random[[i]]$membership <- membership
      j <- match(columns, report$random[[i]]$coefficient_names)
      b <- inputs[, !is.na(j), drop = FALSE]
      b[2L, ] <- j[!is.na(j)] - 1L
      blocks[[2L+i]] <- b
    }
  }
  report$observation_design$blocks <- blocks

  # Keep the level order expected by the local mapping and simulator.
  report$factors_by_level <- factors[levels]
  report
}

# A selected component uses local indices. A masked refit keeps the original ones.
.factor_graph <- function(graph, factors, indices = seq_along(factors)) {
  graph$factors <- lapply(seq_along(factors), function(i) {
    f <- graph$factors[[factors[i]]]
    f$evaluator <- 1L
    f$data_index <- indices[i]
    f
  })
  if (nrow(graph$design_data)) graph$design_data <- graph$design_data[factors, , drop = FALSE]
  if (nrow(graph$linear_offset)) graph$linear_offset <- graph$linear_offset[factors, , drop = FALSE]
  subset <- function(b) {
    b$design <- b$design[factors]
    if (!is.null(b$membership)) b$membership <- b$membership[factors]
    b
  }
  graph$fixed <- lapply(graph$fixed, subset)
  graph$random <- lapply(graph$random, subset)
  graph
}

#' Combined coefficients by level before applying the observation design
#' @export
coefficient_draws <- function(x, regenerate = NULL, seed = 20260812) {
  if (!inherits(x, c("byom_fit", "byom_prior")) ||
      is.null(x$reports))
    stop("x must contain draws from coefficient_model()")
  cpp_draws(x$model, .regenerated_draws(x, regenerate, seed), "combined", "coefficient",
            NULL, grouped = TRUE)[[1L]]
}
