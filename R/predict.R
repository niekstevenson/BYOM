#' Simulate observations from a fitted model or prior draws
#' @export
predict.byom_fit <- function(object, n_post = 50L, regenerate = NULL, seed = NULL,
                             cores = 1L, simulator = object$simulator, ...) {
  keys <- if (inherits(object, "byom_prior")) object$provider_names else names(object$likelihoods)
  simulator <- .simulators(simulator, keys)
  if (length(simulator) == 1L && length(keys) > 1L && !is.null(names(simulator))) {
    block <- object$reports[[names(simulator)]]
    if (is.null(block$factors_by_level)) stop("Select a block with its own observation design.")
    object$model <- .factor_graph(object$model, block$factors_by_level)
  }
  if (!is.null(seed)) set.seed(seed)
  shape <- dim(object$draws$fixed)
  total <- prod(shape[1:2])
  indices <- if (is.null(n_post)) seq_len(total) else
    sample.int(total, .replicate_count(n_post), replace = TRUE)
  values <- cpp_predict(object$model, simulator, object$draws, indices,
                        .regenerate_terms(object, regenerate), sample.int(.Machine$integer.max, 1L), cores)
  counts <- attr(values, "counts")
  labels <- vapply(object$model$factors, `[[`, "", "name")
  draws <- data.frame(.chain = (indices - 1L) %% shape[1L] + 1L,
                      .iteration = (indices - 1L) %/% shape[1L] + 1L)
  frame <- function(columns, factors) {
    rows <- counts[factors]
    ids <- list(postn = rep(seq_along(indices), each = sum(rows)),
                .factor = structure(rep(rep.int(factors, rows), length(indices)),
                                    levels = labels, class = "factor"),
                .observation = rep(sequence(rows), length(indices)))
    out <- list2DF(c(ids, columns))
    attr(out, "draw_indices") <- draws
    out
  }
  if (length(values) == 1L) return(frame(values[[1L]], seq_along(labels)))
  provider <- vapply(object$model$factors, `[[`, 0L, "evaluator")
  groups <- split(seq_along(labels), factor(provider, levels = seq_along(values)))
  names(values) <- if (is.null(keys)) names(simulator) else keys
  Map(frame, values, groups)
}

.simulators <- function(simulator, keys, refit = FALSE) {
  if (is.function(simulator)) {
    simulator <- if ("refit" %in% names(formals(simulator))) simulator(refit = refit) else simulator()
  }
  if (is.null(simulator)) stop("Supply a native simulator when building the model or calling predict().")
  if (!is.list(simulator)) simulator <- list(simulator)
  if (!is.null(names(simulator)) && !is.null(keys)) {
    if (anyDuplicated(names(simulator)) || !all(names(simulator) %in% keys))
      stop("Simulator names must match the likelihood providers")
    if (length(simulator) == length(keys)) simulator <- simulator[keys]
    else if (refit || length(simulator) != 1L)
      stop("Supply one simulator per likelihood provider.")
  }
  simulator
}

# Use each supplied prior draw once unless a sample size is requested.
#' @export
predict.byom_prior <- function(object, n_post = NULL, ...) {
  predict.byom_fit(object, n_post = n_post, ...)
}

.replicate_count <- function(n, name = "n_post") {
  if (length(n) != 1L || !is.finite(n) || n < 1 || n > .Machine$integer.max || n != floor(n))
    stop(name, " must be a positive integer")
  as.integer(n)
}
