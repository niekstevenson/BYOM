#' Simulate observations from a fitted model or prior draws
#' @export
predict.byom_fit <- function(object, n_post = 50L, regenerate = NULL, seed = NULL,
                             cores = 1L, simulator = object$simulator, ...) {
  keys <- if (inherits(object, "byom_prior")) object$provider_names else names(object$likelihoods)
  simulator <- .simulators(simulator, keys)
  if (!is.null(seed)) set.seed(seed)
  shape <- dim(object$draws$fixed)
  total <- prod(shape[1:2])
  indices <- if (is.null(n_post)) seq_len(total) else
    sample.int(total, .replicate_count(n_post), replace = TRUE)
  values <- cpp_predict(object$model, simulator, object$draws, indices,
                        .regenerate_terms(object, regenerate), sample.int(.Machine$integer.max, 1L), cores)
  counts <- diff(attr(values, "offsets"))
  attr(values, "offsets") <- NULL
  labels <- vapply(object$model$factors, `[[`, "", "name")
  n <- length(indices)
  ids <- list(postn = rep(seq_len(n), each = sum(counts)),
              .factor = structure(rep(rep.int(seq_along(labels), counts), n),
                                  levels = labels, class = "factor"),
              .observation = rep(sequence(counts), n))
  out <- list2DF(c(ids, values))
  attr(out, "draw_indices") <- data.frame(.chain = (indices - 1L) %% shape[1L] + 1L,
                                         .iteration = (indices - 1L) %/% shape[1L] + 1L)
  out
}

.simulators <- function(simulator, keys) {
  if (is.null(simulator)) stop("Supply a native simulator when building the model or calling predict().")
  if (!is.list(simulator)) simulator <- list(simulator)
  if (!is.null(names(simulator)) && !is.null(keys)) {
    if (anyDuplicated(names(simulator)) || !setequal(keys, names(simulator)))
      stop("Simulator names must match the likelihood providers")
    simulator <- simulator[keys]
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
