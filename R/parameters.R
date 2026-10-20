.model_graph <- function(x) {
  if (inherits(x, "byom_model")) return(x$graph)
  if (inherits(x, "byom_fit") || inherits(x, "byom_prior") || inherits(x, "byom_predictive")) return(x$model)
  stop("x must be a BYOM model, posterior fit or prior draws")
}

# Every selection retains joint chain/iteration alignment.
draws <- function(x, selection = c("individual", "mean", "variance", "covariance", "correlation"),
                   scale = c("natural", "linear", "coefficient"), formula = NULL) {
  if (inherits(x, "byom_average")) {
    if (!missing(selection) || !missing(scale) || !missing(formula))
      stop("Define the selection, scale and conditions inside the model average's quantity functions")
    return(.average_draws(x))
  }
  if (!inherits(x, "byom_fit") && !inherits(x, "byom_prior") && !inherits(x, "byom_predictive"))
    stop("x must contain posterior, prior or new-individual draws")
  selection <- match.arg(selection)
  scale <- match.arg(scale)
  if (!is.null(formula)) {
    if (scale == "coefficient") stop("a marginalization formula cannot be used on the coefficient scale")
    if (!inherits(formula, "formula") || length(formula) != 2L)
      stop("formula must be one-sided, such as ~ A or ~ 1")
    formula <- paste(deparse(formula[[2L]]), collapse = " ")
  }
  graph <- if (scale != "coefficient" && !is.null(x$reporting_graph)) x$reporting_graph else x$model
  mapped <- selection == "individual" && scale != "coefficient" && !is.null(x$mapping)
  cpp_draws(graph, x$draws, selection, scale, formula,
            if (mapped) x$mapping() else NULL,
            if (mapped) coefficient_draws(x) else NULL)
}

# Independent draws from the declared hierarchy. No likelihood is evaluated.
sample_prior <- function(model, iterations = 1000L, seed = 20260812, effects = TRUE) {
  graph <- .model_graph(model)
  if (length(iterations) != 1L || !is.finite(iterations) || iterations < 1 ||
      iterations != floor(iterations) || iterations > .Machine$integer.max)
    stop("iterations must be a positive integer")
  structure(list(draws = cpp_prior(graph, iterations, seed, effects), model = graph,
                 reporting_graph = model$reporting_graph, mapping = model$mapping,
                 cost = list(factor_rows = 0, observation_rows = 0, physical_callbacks = 0)),
            class = "byom_prior")
}

print.byom_prior <- function(x, ...) {
  cat("BYOM:", dim(x$draws$fixed)[2L], "independent prior draws; zero likelihood evaluations\n")
  invisible(x)
}
