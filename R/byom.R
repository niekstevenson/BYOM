.formula_text <- function(formulas) {
  if (inherits(formulas, "formula")) return(deparse1(formulas))
  if (is.list(formulas)) return(vapply(formulas, function(x) {
    if (inherits(x, "formula")) deparse1(x) else as.character(x)
  }, character(1)))
  formulas
}

# Use the same reference level for text predictors as the formula compiler.
.design_levels <- function(data) {
  for (name in names(data)) {
    x <- data[[name]]
    if (is.character(x)) data[[name]] <- factor(x, levels = unique(x))
  }
  data
}

# Explicit matrices already define the mapping. Retain the columns needed
# to identify conditions and the comparisons declared for each parameter.
.reporting_design <- function(formulas, parameters, data, grouping) {
  if (!is.null(data)) data <- as.data.frame(data)
  if (is.null(formulas)) return(list(data = .design_levels(data)))
  terms <- cpp_reporting_terms(.formula_text(formulas))
  if (anyDuplicated(names(terms)) || !setequal(names(terms), parameters))
    stop("Supply one formula per parameter in ", paste(parameters, collapse = ", "))
  predictors <- unlist(strsplit(unlist(terms, use.names = FALSE), ":", fixed = TRUE))
  columns <- unique(c(grouping, predictors))
  missing <- setdiff(columns, names(data))
  if (length(missing)) stop("Missing design columns: ", paste(missing, collapse = ", "))
  list(data = .design_levels(data[columns]), terms = terms[parameters])
}

#' Compile a factorized mixed model
#'
#' Formulas and all design matrices are compiled in C++. Each data row identifies
#' one likelihood factor; its callback can own an entire participant's trial data.
#' @export
byom_model <- function(formulas, data, likelihood = NULL, fixed_prior_mean = 0,
                       fixed_prior_scale = 10, huang_wand_df = 2,
                       huang_wand_scale = 1, observation_count = 1L,
                       target_id = "", contrasts = list(), links = character(),
                       offset = 0, multiplier = 1, covariance = NULL, observed = NULL,
                       simulator = NULL) {
  if (!is.null(covariance) && (!missing(huang_wand_df) || !missing(huang_wand_scale)))
    stop("specify the random-effect prior only in covariance")
  formulas <- .formula_text(formulas)
  data <- as.data.frame(data, stringsAsFactors = FALSE)
  if (!length(observation_count) %in% c(1L, nrow(data)) ||
      any(!is.finite(observation_count) | observation_count < 1 |
          observation_count != floor(observation_count)))
    stop("observation_count must contain positive integers, one or one per factor")
  for (name in names(contrasts)) attr(data[[name]], "contrasts") <- contrasts[[name]]
  providers <- if (is.null(likelihood)) list() else if (inherits(likelihood, "byom_likelihood")) list(likelihood) else likelihood
  if (length(providers) > 1L)
    stop("The formula constructor takes one shared provider; use byom_graph for multiple providers")
  invisible(lapply(providers, .check_provider))
  compiled <- cpp_compile_formula(formulas, data, rep_len(as.integer(observation_count), nrow(data)),
                                  list(fixed_prior_mean = fixed_prior_mean,
                                       fixed_prior_scale = fixed_prior_scale,
                                       huang_wand_df = huang_wand_df,
                                       huang_wand_scale = huang_wand_scale,
                                       links = links, offset = offset, multiplier = multiplier), target_id)
  compiled$graph <- .observe_terms(compiled$graph, observed, fixed_prior_mean, fixed_prior_scale)
  .byom_model(compiled, providers, covariance, simulator)
}

#' Construct a model from explicit numerical factor designs
#' @export
byom_graph <- function(response_names, factors, fixed = list(), random = list(),
                       likelihoods = list(), target_id = "", associations = list(), shifts = list(),
                       data = NULL, grouping = character(), links = character(),
                       offset = 0, multiplier = 1, covariance = NULL, observed = NULL,
                       simulator = NULL, formulas = NULL) {
  if (inherits(likelihoods, "byom_likelihood")) likelihoods <- list(likelihoods)
  invisible(lapply(likelihoods, .check_provider))
  if (!is.null(formulas) && is.null(data)) data <- data.frame(row.names = seq_along(factors))
  reporting <- .reporting_design(formulas, response_names, data, grouping)
  graph <- cpp_compile_graph(list(response_names = response_names, factors = factors,
                                 fixed = fixed, random = random, associations = associations,
                                 shifts = shifts, target_id = target_id,
                                 design_data = reporting$data,
                                 grouping_variables = grouping),
                              list(links = links, offset = offset, multiplier = multiplier))
  graph <- .observe_terms(graph, observed)
  .byom_model(list(graph = graph, fixed_terms = reporting$terms), likelihoods, covariance, simulator)
}

.byom_model <- function(compiled, likelihoods, covariance, simulator) {
  compiled$likelihoods <- likelihoods
  compiled$simulator <- simulator
  class(compiled) <- "byom_model"
  .set_covariance(compiled, covariance)
}

#' Construct an observation design using standard R formula semantics
#'
#' Formulas are evaluated once during setup. The left side names a model parameter
#' and need not occur in data; all observation rows must have complete covariates.
#' @export
design_matrix <- function(formula, data, contrasts = list()) {
  data <- as.data.frame(data, stringsAsFactors = FALSE)
  terms <- stats::delete.response(stats::terms(stats::as.formula(formula), data = data))
  frame <- stats::model.frame(terms, data, na.action = stats::na.fail)
  frame <- .design_levels(frame)
  matrix <- stats::model.matrix(terms, frame,
                                contrasts.arg = if (length(contrasts)) contrasts else NULL)
  if (any(!is.finite(matrix))) stop("Design values must be finite")
  attributes(matrix) <- list(dim = dim(matrix), dimnames = list(NULL, colnames(matrix)))
  list(matrix = matrix, names = colnames(matrix))
}

.check_provider <- function(x) {
  if (!inherits(x, "byom_likelihood") || typeof(x$pointer) != "externalptr")
    stop("Supply a native BYOM likelihood provider")
}

#' Wrap a compiled likelihood callback
#' @export
native_likelihood <- function(pointer, observations = NULL, rebuild = NULL) {
  if (typeof(pointer) != "externalptr") stop("pointer must be an external pointer to byom::Likelihood")
  if (!is.null(rebuild) && !is.function(rebuild)) stop("rebuild must be a function of simulated data")
  if (!is.null(observations)) {
    observations <- as.data.frame(observations)
    if (!all(c(".factor", ".observation") %in% names(observations)) ||
        !all(vapply(observations[c(".factor", ".observation")], function(v)
          is.numeric(v) && all(is.finite(v) & v >= 1 & v == floor(v)), logical(1))))
      stop("observations needs positive integer .factor and .observation indices")
  }
  structure(list(pointer = pointer, observations = observations, rebuild = rebuild), class = "byom_likelihood")
}

#' Sample a BYOM mixed model
#'
#' iterations is the minimum retained count per chain. Construction stops when its
#' geometry stabilizes. warmup and adapt are upper bounds. Both phases are
#' discarded; guides and tuning remain fixed throughout retained sampling.
#' cores caps the shared sampler thread pool; native providers prepare private scratch slots.
#' @export
sample_mcmc <- function(model, iterations, chains, warmup, seed, adapt, store_predictors,
                        checkpoint = NULL, checkpoint_every, resume, progress = interactive(),
                        cores, transport_acceptance, coordinate_acceptance, collapsed_batch,
                        rhat, ess, max_iterations = NULL) {
  if (!inherits(model, "byom_model")) stop("model must be a BYOM model")
  settings <- list(iterations = iterations, chains = chains, warmup = warmup, adapt = adapt,
    transport_acceptance = transport_acceptance, coordinate_acceptance = coordinate_acceptance,
    collapsed_batch = collapsed_batch, rhat = rhat, ess = ess, max_iterations = max_iterations)
  options <- c(settings, list(cores = cores, seed = seed, store_predictors = store_predictors,
    checkpoint = if (is.null(checkpoint)) "" else checkpoint, checkpoint_every = checkpoint_every,
    resume = resume, progress = progress))
  result <- cpp_sample(model$graph, lapply(model$likelihoods, `[[`, "pointer"), options)
  result$model <- model$graph
  result$likelihoods <- model$likelihoods
  result$simulator <- model$simulator
  result$reporting_graph <- model$reporting_graph
  result$mapping <- model$mapping
  result$sampling <- settings
  class(result) <- "byom_fit"
  result
}

# Keep the public signature in sync with the native sampler.
.onLoad <- function(libname, pkgname) {
  defaults <- cpp_sampler_defaults()
  formals(sample_mcmc)[names(defaults)] <<- defaults
}

.diagnostic_arrays <- function(x) {
  d <- x$draws
  arrays <- list(fixed = d$fixed, effects = d$effects, covariance = d$covariance_coordinates)
  arrays[lengths(arrays) > 0L]
}

#' Rank-normalized split Rhat and bulk ESS
#' @export
diagnostics <- function(x) {
  if (inherits(x, "byom_fit")) {
    out <- .diagnostic_arrays(x)
    for (name in names(out))
      out[[name]] <- cpp_diagnostics(out[[name]], if (name == "covariance") x$model)
    return(out)
  }
  dimensions <- dim(x)
  if (length(dimensions) < 3L) stop("draws must have chain, iteration and feature dimensions")
  if (length(dimensions) > 3L) dim(x) <- c(dimensions[1:2], prod(dimensions[-(1:2)]))
  cpp_diagnostics(x)
}

print.byom_model <- function(x, ...) {
  cat("BYOM model:", length(x$graph$factors), "factors,",
      length(x$graph$fixed), "fixed blocks,", length(x$graph$random), "random-effects terms\n")
  if (length(x$prior_specs)) {
    rows <- lapply(names(x$prior_specs), function(p) {
      spec <- x$prior_specs[[p]]
      raw <- vapply(spec, inherits, TRUE, "byom_coefficient")
      data.frame(parameter = p, effect = attr(spec, "labels"),
                 scale = ifelse(raw, "coefficient", "natural"),
                 prior = vapply(spec, function(v) paste(names(v), v, collapse = ", "), ""),
                 row.names = NULL)
    })
    print(do.call(rbind, rows), row.names = FALSE)
  }
  invisible(x)
}

print.byom_fit <- function(x, ...) {
  dimensions <- dim(x$draws$fixed)
  cat("BYOM:", dimensions[1L], "chains ×", dimensions[2L], "retained draws\n")
  if (identical(x$stopping$reason, "max_iterations"))
    cat("Reached max_iterations before meeting the sampling targets.\n")
  cat(format(x$cost$factor_rows, big.mark = ","), "likelihood rows; mean same-factor batch",
      format(x$cost$mean_rows_per_same_factor_call, digits = 4), "\n")
  invisible(x)
}
