.model_graph <- function(x) {
  if (inherits(x, "byom_model")) return(x$graph)
  if (inherits(x, "byom_fit") || inherits(x, "byom_prior")) return(x$model)
  stop("x must be a BYOM model, posterior fit or prior draws")
}

# A linked input and the resulting parameter have different supports when
# the latter combines several inputs, e.g. a threshold plus a positive gap.
.has_post_transform <- function(graph, i) {
  A <- graph$post_transform
  !is.null(A) && (A[i, i] != 1 || any(A[i, -i] != 0))
}

.natural_range <- function(graph, i) {
  limits <- function(j, weight) {
    link <- graph$parameter_links[[j]]
    if (link$multiplier == 0) return(rep(weight * link$offset, 2L))
    if (link$link == 0L) return(c(-Inf, Inf))
    upper <- if (link$link == 1L) Inf else 1
    sort(weight * c(link$offset, link$offset + link$multiplier * upper))
  }
  if (is.null(graph$post_transform)) return(limits(i, 1))
  w <- graph$post_transform[i, ]
  rowSums(vapply(which(w != 0), function(j) limits(j, w[j]), numeric(2L)))
}

# Flatten either a shared grid or a vector of named quantities.
.draw_labels <- function(labels, k = seq_len(prod(lengths(labels)))) {
  if (length(labels) == 1L) return(labels[[1L]][k])
  rows <- length(labels[[1L]])
  if (rows == 1L) return(labels[[2L]][k])
  paste0(labels[[2L]][(k - 1) %/% rows + 1], "[", labels[[1L]][(k - 1) %% rows + 1], "]")
}

# Plots and hypotheses apply the design when a formula is supplied.
.reporting_scale <- function(scale, formula) {
  if (!is.null(scale)) return(match.arg(scale, eval(formals(draws.default)$scale)))
  if (is.null(formula)) "coefficient" else "linear"
}

# Every selection retains joint chain/iteration alignment.
draws <- function(x, ...) UseMethod("draws")

draws.byom_average <- function(x, ...) {
  if (...length()) stop("Define draw options inside the model average's quantity functions")
  .average_draws(x)
}

draws.default <- function(x, selection = c("combined", "fixed", "random", "mean",
                                           "variance", "covariance", "correlation"),
                          scale = c("natural", "linear", "coefficient"), formula = NULL,
                          regenerate = NULL, seed = 20260812, ...) {
  rlang::check_dots_empty()
  if (!inherits(x, "byom_fit") && !inherits(x, "byom_prior"))
    stop("x must contain posterior or prior draws")
  selection <- match.arg(selection)
  if (missing(scale) && selection == "random") scale <- .reporting_scale(NULL, formula)
  .extract_draws(x, selection, match.arg(scale), formula, regenerate, seed)
}

.extract_draws <- function(x, selection, scale, formula, regenerate = NULL, seed = NULL,
                           select = NULL) {
  if (selection == "random" && scale == "natural")
    stop("Random effects are deviations. Use scale = 'linear' or selection = 'combined'.")
  if (selection == "random" && !length(x$model$random))
    stop("This model has no random effects.")
  if (!is.null(regenerate) && !selection %in% c("combined", "random"))
    stop("regenerate requires selection = 'combined' or 'random'.")
  if (!is.null(formula)) {
    if (scale == "coefficient") stop("a marginalization formula cannot be used on the coefficient scale")
    if (!inherits(formula, "formula") || length(formula) != 2L)
      stop("formula must be one-sided, such as ~ A or ~ 1")
    formula <- paste(deparse(formula[[2L]]), collapse = " ")
  }
  values <- .regenerated_draws(x, regenerate, seed)
  if (scale == "coefficient") {
    if (selection %in% c("fixed", "mean") || (selection == "combined" && !length(x$model$random))) {
      if (is.null(select)) return(values$fixed)
      columns <- select(list(dimnames(values$fixed)[3L]))[[1L]]
      return(list(values$fixed[, , columns, drop = FALSE]))
    }
    return(cpp_draws(x$model, values, selection, scale, NULL, select = select,
                     grouped = selection == "combined" && !is.null(x$reports) &&
                       length(x$model$grouping_variables) == 1L &&
                       (length(x$model$factors) == length(x$model$random[[1L]]$level_names) ||
                        length(x$model$factors[[1L]]$columns) > 0L)))
  }
  reports <- .reports(x)
  derived <- any(vapply(reports, function(g) length(g$derived) + length(g$dynamic) > 0L, TRUE))
  if (derived && selection == "mean" && !length(x$model$random)) selection <- "fixed"
  if (derived && !selection %in% c("fixed", "combined"))
    stop("For nonlinear definitions or dynamic predictors use fixed or combined draws, or the coefficient scale.")
  mapping <- lapply(reports, function(g) {
    if (is.null(g$mapping)) return(NULL)
    if (selection == "random")
      stop("A custom mapping can mix fixed and random effects. Use scale = 'coefficient'.")
    g$mapping(population = !selection %in% c("combined", "fixed"))
  })
  cpp_draws(reports, values, selection, scale, formula, mapping, x$model, select)
}

# Formula and numerical models report directly from their sampling design.
.reports <- function(x) {
  if (!is.null(x$reports)) x$reports else list(.model_graph(x))
}

.report_names <- function(reports) {
  if (is.null(names(reports))) return(reports[[1L]]$response_names)
  unlist(Map(function(key, g) paste(key, g$response_names, sep = "."), names(reports), reports),
         use.names = FALSE)
}

# Resolve a parameter or a labelled condition to its design and local column.
.report_parameter <- function(reports, label) {
  parameters <- .report_names(reports)
  i <- match(label, parameters)
  if (is.na(i)) {
    matches <- which(startsWith(label, paste0(parameters, "[")))
    if (!length(matches)) stop("Unknown parameter ", label)
    i <- matches[which.max(nchar(parameters[matches]))]
  }
  ends <- cumsum(vapply(reports, function(g) length(g$response_names), 0L))
  h <- findInterval(i - 1L, ends) + 1L
  list(graph = reports[[h]], column = i - c(0L, ends)[h])
}

.report_range <- function(reports, label) {
  p <- .report_parameter(reports, label)
  .natural_range(p$graph, p$column)
}

# Shared by mapped extraction and provider-level response simulation.
.regenerate_terms <- function(x, regenerate) {
  if (is.null(regenerate)) return(integer())
  keys <- vapply(x$model$random, function(term) {
    if (length(term$grouping_variables)) paste(term$grouping_variables, collapse = ":") else term$name
  }, character(1))
  if (!is.character(regenerate) || anyNA(regenerate) || any(!regenerate %in% keys))
    stop("regenerate must select from: ", paste(unique(keys), collapse = ", "))
  which(keys %in% regenerate)
}

.regenerated_draws <- function(x, regenerate, seed) {
  values <- x$draws
  selected <- .regenerate_terms(x, regenerate)
  if (length(selected))
    values$effects <- cpp_new_effects(x$model, values$covariance_coordinates, values$effects, selected, seed)
  values
}

# Independent draws from the declared hierarchy. No likelihood is evaluated.
sample_prior <- function(model, ...) UseMethod("sample_prior")

sample_prior.default <- function(model, iterations = 1000L, seed = 20260812, effects = TRUE, ...) {
  rlang::check_dots_empty()
  iterations <- .replicate_count(iterations, "iterations")
  .prior_draws(model, cpp_prior(.model_graph(model), iterations, seed, effects))
}

.prior_draws <- function(model, draws) {
  keys <- if (inherits(model, "byom_prior")) model$provider_names else names(model$likelihoods)
  structure(list(draws = draws, model = .model_graph(model), reports = model$reports,
                 simulator = model$simulator, provider_names = keys,
                 cost = list(factor_rows = 0, observation_rows = 0, physical_callbacks = 0)),
            class = "byom_prior")
}

print.byom_prior <- function(x, ...) {
  cat("BYOM:", dim(x$draws$fixed)[2L], "independent prior draws; zero likelihood evaluations\n")
  invisible(x)
}
