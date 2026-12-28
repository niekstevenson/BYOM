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
  plan <- design_formulas(formulas)
  if (!setequal(plan$outputs, parameters))
    stop("Supply formulas for ", paste(parameters, collapse = ", "))
  terms <- lapply(plan$regressions, function(f) attr(stats::terms(f), "term.labels"))
  for (f in plan$mixed$selectors) {
    key <- as.character(f[[2L]][[2L]])
    labels <- attr(stats::terms(f), "term.labels")
    if (identical(f[[2L]][[1L]], quote(effect))) labels <- paste(deparse1(f[[2L]][[3L]]), labels, sep = ":")
    terms[[key]] <- union(terms[[key]], labels)
  }
  columns <- union(grouping, unlist(plan$predictors, use.names = FALSE))
  missing <- setdiff(columns, names(data))
  if (length(missing)) stop("Missing design columns: ", paste(missing, collapse = ", "))
  list(data = .design_levels(data[columns]), terms = terms, plan = plan)
}

#' Compile a factorized mixed model
#'
#' Each data row identifies one likelihood factor. Its callback can own an
#' entire participant's trial data.
#' @export
byom_model <- function(formulas, data, likelihood = NULL, fixed_prior_mean = 0,
                       fixed_prior_scale = 10, huang_wand_df = 2,
                       huang_wand_scale = 1, observation_count = 1L,
                       target_id = "", contrasts = list(), links = character(),
                       offset = 0, multiplier = 1, covariance = NULL, observed = NULL,
                       simulator = NULL, post_transform = NULL, covariance_blocks = NULL) {
  if (!is.null(covariance) && (!missing(huang_wand_df) || !missing(huang_wand_scale)))
    stop("specify the random-effect prior only in covariance")
  providers <- if (is.null(likelihood)) list() else if (inherits(likelihood, "byom_likelihood")) list(likelihood) else likelihood
  if (length(providers) > 1L)
    stop("The formula constructor takes one shared provider; use byom_graph for multiple providers")
  invisible(lapply(providers, .check_provider))
  data <- as.data.frame(data, stringsAsFactors = FALSE)
  if (!length(observation_count) %in% c(1L, nrow(data)) ||
      any(!is.finite(observation_count) | observation_count < 1 |
          observation_count != floor(observation_count)))
    stop("observation_count must contain positive integers, one or one per factor")
  fs <- if (inherits(formulas, "formula")) list(formulas) else formulas
  tagged <- function(x) is.call(x) && ((identical(x[[1L]], quote(`|`)) &&
    is.call(x[[2L]]) && identical(x[[2L]][[1L]], quote(`|`))) || any(vapply(as.list(x)[-1L], tagged, TRUE)))
  structured <- inherits(fs, "byom_mixed") || (inherits(fs, "byom_formulas") && length(fs$mixed)) ||
    length(covariance_blocks) || any(vapply(fs, tagged, TRUE))
  plan <- if (structured) design_formulas(fs) else .plain_formulas(fs)
  if (length(plan$mixed)) {
    X <- design_matrices(plan, data, contrasts)
    graph <- .mixed_graph(X, data, NULL, observation_count, target_id,
      list(mean = fixed_prior_mean, df = huang_wand_df, scale = huang_wand_scale),
      list(links = links, offset = offset, multiplier = multiplier), fixed_prior_scale,
      partition = covariance_blocks)
    graph$graph <- .observe_terms(graph$graph, observed, fixed_prior_mean, fixed_prior_scale)
    return(.byom_model(graph, providers, covariance, simulator, post_transform, plan))
  }
  if (length(covariance_blocks)) stop("Specify covariance_blocks with mixed().")
  formulas <- vapply(plan$regressions, deparse1, "")
  if (length(intersect(names(plan$groups), names(data))))
    stop("Choose a contrast name distinct from data columns")
  for (name in names(plan$groups)) {
    labels <- plan$groups[[name]]
    data[[name]] <- factor(rep(labels[1L], nrow(data)), levels = labels)
  }
  for (name in names(contrasts)) {
    x <- data[[name]]
    labels <- if (is.factor(x)) levels(x) else if (is.logical(x)) c("FALSE", "TRUE") else unique(x)
    attr(data[[name]], "contrasts") <- .contrast_matrix(contrasts[[name]], labels)
  }
  options <- list(fixed_prior_mean = fixed_prior_mean, fixed_prior_scale = fixed_prior_scale,
                  huang_wand_df = huang_wand_df, huang_wand_scale = huang_wand_scale,
                  links = links, offset = offset, multiplier = multiplier)
  if (length(plan$groups) || length(plan$linear) || length(plan$derived)) {
    options$outputs <- plan$outputs
    options$projections <- .projections(plan)
  }
  compiled <- cpp_compile_formula(formulas, data, rep_len(as.integer(observation_count), nrow(data)),
                                  options, target_id)
  compiled$graph <- .observe_terms(compiled$graph, observed, fixed_prior_mean, fixed_prior_scale)
  .byom_model(compiled, providers, covariance, simulator, post_transform, plan)
}

#' Construct a model from explicit numerical factor designs
#' @export
byom_graph <- function(response_names, factors, fixed = list(), random = list(),
                       likelihoods = list(), target_id = "", associations = list(), shifts = list(),
                       data = NULL, grouping = character(), links = character(),
                       offset = 0, multiplier = 1, covariance = NULL, observed = NULL,
                       simulator = NULL, formulas = NULL, post_transform = NULL) {
  if (inherits(likelihoods, "byom_likelihood")) likelihoods <- list(likelihoods)
  invisible(lapply(likelihoods, .check_provider))
  if (!is.null(formulas) && is.null(data)) data <- data.frame(row.names = seq_along(factors))
  reporting <- .reporting_design(formulas, response_names, data, grouping)
  if (length(reporting$plan$derived) || length(reporting$plan$linear))
    stop("byom_graph() uses explicit numerical designs. Use byom_model() for derive().")
  graph <- cpp_compile_graph(list(response_names = response_names, factors = factors,
                                 fixed = fixed, random = random, associations = associations,
                                 shifts = shifts, target_id = target_id,
                                 design_data = reporting$data,
                                 grouping_variables = grouping),
                              list(links = links, offset = offset, multiplier = multiplier))
  graph <- .observe_terms(graph, observed)
  .byom_model(list(graph = graph, fixed_terms = reporting$terms), likelihoods, covariance,
              simulator, post_transform, reporting$plan)
}

.byom_model <- function(compiled, likelihoods, covariance, simulator, post_transform, plan) {
  key <- if (is.null(compiled$reporting_graph)) "graph" else "reporting_graph"
  parameters <- compiled[[key]]$response_names
  if (length(plan$derived)) {
    compiled[[key]]$derived <- plan$derived
    for (name in names(plan$derived)) if (plan$derived[[name]]$natural)
      compiled[[key]]$parameter_links[[match(name, parameters)]] <- list(link = 0L, offset = 0, multiplier = 1)
  }
  if (!is.null(post_transform)) {
    A <- post_transform
    if (!is.matrix(A) || !is.numeric(A) || nrow(A) != ncol(A) || any(!is.finite(A)) ||
        is.null(rownames(A)) || anyDuplicated(rownames(A)) ||
        !setequal(rownames(A), colnames(A)) || !all(rownames(A) %in% parameters))
      stop("post_transform needs a finite square matrix with matching model parameter names")
    weights <- diag(length(parameters))
    dimnames(weights) <- list(parameters, parameters)
    weights[rownames(A), colnames(A)] <- A
    compiled[[key]]$post_transform <- weights
  }
  compiled$likelihoods <- likelihoods
  compiled$simulator <- simulator
  class(compiled) <- "byom_model"
  compiled <- .set_covariance(compiled, covariance)
  graph <- compiled[[key]]
  graph$fixed_terms <- compiled$fixed_terms
  compiled$fixed_terms <- NULL
  if (length(plan$groups)) graph$joint <- plan$groups
  graph$dynamic <- plan$dynamic
  graph$dynamic_parameters <- plan$dynamic_parameters
  vars <- setdiff(names(graph$design_data), graph$grouping_variables)
  predictors <- lapply(parameters, function(p)
    as.character(if (is.null(plan)) vars else intersect(vars, plan$predictors[[p]])))
  graph$grids <- cpp_parameter_grids(graph, predictors)
  if (key == "graph") compiled$graph <- graph else {
    compiled$reports <- list(graph)
    compiled$reporting_graph <- NULL
  }
  compiled
}

#' Construct an observation design using standard R formula semantics
#'
#' Formulas are evaluated once during setup. The left side names a model parameter
#' and need not occur in data; all observation rows must have complete covariates.
#' @export
design_matrix <- function(formula, data, contrasts = list()) {
  data <- as.data.frame(data, stringsAsFactors = FALSE)
  formula <- stats::as.formula(formula)
  if (!is.null(attr(formula, "derive"))) stop("Supply derive() with its sources to design_matrices()")
  if (length(formula) == 3L && is.call(formula[[2L]])) {
    matrices <- design_matrices(formula, data, contrasts)
    X <- do.call(rbind, unname(matrices))
    return(list(matrix = X, names = colnames(X)))
  }
  terms <- stats::delete.response(stats::terms(formula, data = data))
  matrix <- .model_matrix(terms, data, contrasts)
  attributes(matrix) <- list(dim = dim(matrix), dimnames = list(NULL, colnames(matrix)))
  list(matrix = matrix, names = colnames(matrix))
}

.model_matrix <- function(terms, data, contrasts) {
  frame <- stats::model.frame(terms, data, na.action = stats::na.fail)
  frame <- .design_levels(frame)
  matrix <- stats::model.matrix(terms, frame,
                                contrasts.arg = if (length(contrasts)) contrasts else NULL)
  if (any(!is.finite(matrix))) stop("Design values must be finite")
  matrix
}

.check_provider <- function(x) {
  if (!inherits(x, "byom_likelihood") || typeof(x$pointer) != "externalptr")
    stop("Supply a native BYOM likelihood provider")
}

# Reopen a saved provider once per analysis. Custom providers may require
# new data and can only be restored by supplying the model.
.live_likelihood <- function(provider) {
  if (cpp_likelihood_live(provider$pointer)) return(provider)
  rebuild <- provider$rebuild
  if (is.null(rebuild) || any(vapply(formals(rebuild), rlang::is_missing, TRUE)))
    stop("Supply the original model to restore its likelihood.")
  restored <- rebuild()
  if (!identical(restored$observations, provider$observations))
    stop("Rebuilt observations differ from the saved fit. Reopen simulated fits with read_replication().")
  provider$pointer <- restored$pointer
  provider
}

#' Select observations while preserving the full design and trial history
#' @export
likelihood_rows <- function(data, likelihood_trials = NULL, group = NULL, expand = NULL, block = 1L) {
  use <- if (is.null(likelihood_trials)) TRUE else likelihood_trials
  if (inherits(use, "formula")) {
    if (length(use) != 2L) stop("Use a one-sided formula for likelihood_trials")
    use <- eval(use[[2L]], data, environment(use))
  }
  if (!is.logical(use) || !is.null(dim(use)) || !length(use) %in% c(1L, nrow(data)) || anyNA(use))
    stop("likelihood_trials must give TRUE or FALSE for each trial")
  use <- if (length(use) == 1L) rep.int(use, nrow(data)) else as.vector(use)
  if (!any(use)) stop("likelihood_trials selects no observations")
  if (!is.null(expand) && (length(expand) != nrow(data) || !is.numeric(expand) ||
      any(!is.finite(expand) | expand < 1 | expand != floor(expand))))
    stop("expand must give one positive row index per trial")
  if (!is.numeric(block) || length(block) != 1L || !is.finite(block) || block < 1 || block != floor(block))
    stop("block must be a positive integer")
  if (is.null(group)) group <- rep.int(1L, nrow(data))
  if (length(group) != nrow(data) || anyNA(group)) stop("Supply a group for each trial")
  group <- factor(group, levels = unique(group))
  groups <- split(seq_len(nrow(data)), group)
  rows <- counts <- vector("list", length(groups))
  names(rows) <- names(counts) <- names(groups)
  block <- as.integer(block)
  column <- integer(nrow(data))
  for (g in seq_along(groups)) {
    i <- groups[[g]]
    active <- which(use[i])
    if (is.null(expand)) {
      keep <- active
      column[i[active]] <- seq_along(active)
      counts[[g]] <- rep.int(1L, length(active))
    } else {
      # Keep the order of compact rows even if their first occurrence was excluded.
      id <- expand[i]
      compact <- match(id[active], unique(id))
      count <- tabulate(compact)
      keep <- which(count > 0L)
      counts[[g]] <- count[keep]
      column[i[active]] <- if (length(active) == length(i)) compact else match(compact, keep)
    }
    rows[[g]] <- if (block == 1L) keep else
      rep((keep - 1L) * block, each = block) + rep.int(seq_len(block), length(keep))
  }
  observations <- if (all(use)) data else data[use, , drop = FALSE]
  if (!".id" %in% names(observations)) observations$.id <- which(use)
  observations$.factor <- as.integer(group)[use]
  observations$.observation <- column[use]
  list(trials = use, observations = observations, rows = rows, counts = counts)
}

#' Wrap a compiled likelihood callback
#' @export
native_likelihood <- function(pointer, observations = NULL, rebuild = NULL) {
  if (typeof(pointer) != "externalptr") stop("pointer must be an external pointer to byom::Likelihood")
  if (!is.null(rebuild) && !is.function(rebuild)) stop("rebuild must be a function of simulated data")
  if (!is.null(observations)) {
    observations <- as.data.frame(observations)
    sequence <- attr(observations, "sequence", exact = TRUE)
    if (!is.null(sequence) && (!is.atomic(sequence) || !is.null(dim(sequence)) ||
        length(sequence) != nrow(observations) || anyNA(sequence)))
      stop("Supply one nonmissing sequence label per observation")
    if (!all(c(".factor", ".observation") %in% names(observations)) ||
        !all(vapply(observations[c(".factor", ".observation")], function(v)
          is.numeric(v) && all(is.finite(v) & v >= 1 & v == floor(v)), logical(1))))
      stop("observations needs positive integer .factor and .observation indices")
  }
  structure(list(pointer = pointer, observations = observations, rebuild = rebuild), class = "byom_likelihood")
}

#' Sample a BYOM mixed model
#'
#' iterations is the minimum retained count per chain. Native gradients can
#' initialize coefficients and train proposals. warmup and adapt are upper
#' bounds on discarded phases. Guides and tuning stay fixed during sampling.
#' cores caps the shared thread pool. Native providers use private scratch slots.
#' @export
sample_mcmc <- function(model, iterations, chains, warmup, seed, adapt, store_predictors,
                        checkpoint = NULL, checkpoint_every, resume, progress = interactive(),
                        cores, transport_acceptance, coordinate_acceptance, collapsed_batch,
                        rhat, ess, max_iterations, joint_hmc, gradients) {
  if (!inherits(model, "byom_model")) stop("model must be a BYOM model")
  settings <- list(iterations = iterations, chains = chains, warmup = warmup, adapt = adapt,
    transport_acceptance = transport_acceptance, coordinate_acceptance = coordinate_acceptance,
    collapsed_batch = collapsed_batch, rhat = rhat, ess = ess, max_iterations = max_iterations,
    joint_hmc = joint_hmc, gradients = gradients)
  options <- c(settings, list(cores = cores, seed = seed, store_predictors = store_predictors,
    checkpoint = if (is.null(checkpoint)) "" else checkpoint, checkpoint_every = checkpoint_every,
    resume = resume, progress = progress))
  result <- cpp_sample(model$graph, lapply(model$likelihoods, `[[`, "pointer"), options)
  .byom_fit(result, model, settings)
}

.byom_fit <- function(result, model, settings) {
  result$model <- model$graph
  result$likelihoods <- model$likelihoods
  result$simulator <- model$simulator
  result$reports <- model$reports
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
  cat("BYOM:", dimensions[1L], "chains \u00d7", dimensions[2L], "retained draws\n")
  if (identical(x$stopping$reason, "max_iterations"))
    cat("Reached max_iterations before meeting the sampling targets.\n")
  cat(format(x$cost$factor_rows, big.mark = ","), "likelihood rows; mean same-factor batch",
      format(x$cost$mean_rows_per_same_factor_call, digits = 4), "\n")
  invisible(x)
}
