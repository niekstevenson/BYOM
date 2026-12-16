.model_graph <- function(x) {
  if (inherits(x, "byom_model")) return(x$graph)
  if (inherits(x, "byom_fit") || inherits(x, "byom_prior")) return(x$model)
  stop("x must be a BYOM model, posterior fit or prior draws")
}

# Draw arrays start with chain and iteration, then coefficient or row and parameter.
.draw_labels <- function(labels, k = seq_len(prod(lengths(labels)))) {
  if (length(labels) == 1L) return(labels[[1L]][k])
  rows <- length(labels[[1L]])
  if (rows == 1L) return(labels[[2L]][k])
  paste0(labels[[2L]][(k - 1) %/% rows + 1], "[", labels[[1L]][(k - 1) %% rows + 1], "]")
}

# Plots and hypotheses apply the design when a formula is supplied.
.reporting_scale <- function(scale, formula) {
  if (!is.null(scale)) return(match.arg(scale, eval(formals(draws)$scale)))
  if (is.null(formula)) "coefficient" else "linear"
}

# Every selection retains joint chain/iteration alignment.
draws <- function(x, selection = c("combined", "fixed", "random", "mean",
                                  "variance", "covariance", "correlation"),
                   scale = c("natural", "linear", "coefficient"), formula = NULL,
                   regenerate = NULL, seed = 20260812) {
  if (inherits(x, "byom_average")) {
    if (!missing(selection) || !missing(scale) || !missing(formula) ||
        !missing(regenerate) || !missing(seed))
      stop("Define draw options inside the model average's quantity functions")
    return(.average_draws(x))
  }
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
                     grouped = selection == "combined" && !is.null(x$reporting_graph)))
  }
  graph <- if (is.null(x$reporting_graph)) x$model else x$reporting_graph
  mapping <- if (!is.null(x$mapping))
    x$mapping(population = !selection %in% c("combined", "fixed", "random")) else NULL
  if (!is.null(mapping) && selection == "random")
    stop("A custom mapping can mix fixed and random effects. Use scale = 'coefficient'.")
  cpp_draws(graph, values, selection, scale, formula, mapping,
            if (!is.null(mapping)) x$model, select)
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
sample_prior <- function(model, iterations = 1000L, seed = 20260812, effects = TRUE) {
  graph <- .model_graph(model)
  if (length(iterations) != 1L || !is.finite(iterations) || iterations < 1 ||
      iterations != floor(iterations) || iterations > .Machine$integer.max)
    stop("iterations must be a positive integer")
  structure(list(draws = cpp_prior(graph, iterations, seed, effects), model = graph,
                 reporting_graph = model$reporting_graph, mapping = model$mapping,
                 simulator = model$simulator, provider_names = names(model$likelihoods),
                 cost = list(factor_rows = 0, observation_rows = 0, physical_callbacks = 0)),
            class = "byom_prior")
}

print.byom_prior <- function(x, ...) {
  cat("BYOM:", dim(x$draws$fixed)[2L], "independent prior draws; zero likelihood evaluations\n")
  invisible(x)
}
