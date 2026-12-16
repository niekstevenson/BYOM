#' @export
huang_wand <- function(df = 2, scale = 1) {
  sd <- half_t(df, scale)
  structure(list(df = sd$df, scale = sd$scale), class = "byom_covariance")
}

#' @export
lkj <- function(eta = 1, sd = half_normal()) {
  if (!inherits(sd, "byom_sd") || !is.null(sd$dim)) stop("sd must be half_normal() or half_t()")
  if (!is.numeric(eta) || length(eta) != 1L || !is.finite(eta) || eta <= 0)
    stop("eta must be a positive number")
  structure(list(df = sd$df, scale = sd$scale, eta = eta), class = "byom_covariance")
}

#' @export
half_normal <- function(scale = 1, dim = NULL) {
  if (!is.numeric(scale) || !length(scale) || any(!is.finite(scale) | scale <= 0))
    stop("scale must contain positive numbers")
  structure(list(df = Inf, scale = scale, dim = dim), class = "byom_sd")
}

#' @export
half_t <- function(df, scale = 1, dim = NULL) {
  if (!is.numeric(df) || length(df) != 1L || !is.finite(df) || df <= 0)
    stop("df must be a positive number")
  sd <- half_normal(scale, dim)
  sd$df <- df
  sd
}

.observed_matrix <- function(x, group, ids) {
  if (!is.data.frame(x) && !is.matrix(x))
    stop("observed needs a matrix or data frame with one row per group")
  if (is.data.frame(x)) x <- as.data.frame(x)
  if (anyDuplicated(colnames(x))) stop("observed columns need distinct names")
  keys <- if (length(group) == 1L && group %in% colnames(x)) {
    key <- as.character(x[, group])
    x <- x[, colnames(x) != group, drop = FALSE]
    key
  } else if (is.matrix(x) || .row_names_info(x) > 0L) rownames(x)
  if (!is.null(keys)) {
    if (anyDuplicated(keys) || !setequal(keys, ids))
      stop("observed identifiers must match the grouping levels exactly once")
    x <- x[match(ids, keys), , drop = FALSE]
  }
  x <- as.matrix(x)
  if (!is.numeric(x) || !ncol(x) || is.null(colnames(x)) || anyNA(colnames(x)) ||
      nrow(x) != length(ids) || any(!is.finite(x)))
    stop("observed needs named, finite numeric columns with one row per group")
  storage.mode(x) <- "double"
  x
}

.observe_terms <- function(graph, observed, mean = 0, scale = 10) {
  if (is.null(observed)) return(graph)
  terms <- graph$random
  if (is.matrix(observed) || is.data.frame(observed)) {
    if (length(terms) != 1L) stop("supply observed as a named list by random term or grouping factor")
    observed <- stats::setNames(list(observed), terms[[1L]]$name)
  }
  keys <- names(observed)
  if (!is.list(observed) || !length(keys) || anyNA(keys) || any(!nzchar(keys)) || anyDuplicated(keys))
    stop("observed must name distinct random terms")
  values <- vector("list", length(terms))
  blocks <- vapply(terms, `[[`, "", "name")
  groups <- vapply(terms, function(t) paste(t$grouping_variables, collapse = ":"), "")
  for (key in keys) {
    index <- which(blocks == key)
    if (!length(index)) index <- which(groups == key)
    if (length(index) != 1L || !is.null(values[[index]]))
      stop("observed must identify one distinct covariance block for ", key)
    t <- terms[[index]]
    values[[index]] <- .observed_matrix(observed[[key]], t$grouping_variables, t$level_names)
  }
  for (group in unique(groups))
    if (anyDuplicated(unlist(lapply(values[groups == group], colnames), use.names = FALSE)))
      stop("a measurement can appear only once per grouping factor")
  cpp_compile_graph(graph, list(observed = values, mean = mean, scale = scale))
}

# An exact term name takes precedence over its grouping factor.
.covariance_blocks <- function(terms, keys) {
  blocks <- vapply(terms, `[[`, "", "name")
  groups <- vapply(terms, function(t) paste(t$grouping_variables, collapse = ":"), "")
  index <- match(blocks, keys, nomatch = 0L)
  missing <- index == 0L
  index[missing] <- match(groups[missing], keys, nomatch = 0L)
  unused <- setdiff(seq_along(keys), index)
  if (length(unused)) stop("Unused covariance for ", paste(keys[unused], collapse = ", "))
  index
}

.set_covariance <- function(model, covariance) {
  if (is.null(covariance)) return(model)
  terms <- model$graph$random
  if (!length(terms)) stop("covariance requires random effects")
  if (inherits(covariance, "byom_covariance")) {
    priors <- rep(list(covariance), length(terms))
  } else {
    keys <- names(covariance)
    if (!is.list(covariance) || !length(keys) || anyNA(keys) || any(!nzchar(keys)) ||
        anyDuplicated(keys) || !all(vapply(covariance, inherits, logical(1), "byom_covariance")))
      stop("supply a covariance prior or a named list of priors")
    index <- .covariance_blocks(terms, keys)
    priors <- lapply(index, function(i) if (i) covariance[[i]])
  }
  for (i in seq_along(terms)) {
    prior <- priors[[i]]
    if (is.null(prior)) next
    coefficients <- terms[[i]]$coefficient_names
    if (!is.null(prior$parameters)) {
      spec <- list(covariance_model = .covariance_spec(prior, length(coefficients)))
    } else {
      scale <- prior$scale
      if (!is.null(names(scale))) {
        if (anyDuplicated(names(scale)) || !setequal(names(scale), coefficients))
          stop("scale names must match the coefficients of ", terms[[i]]$name)
        scale <- scale[coefficients]
      }
      if (!length(scale) %in% c(1L, length(coefficients)))
        stop("supply one scale or one per coefficient of ", terms[[i]]$name)
      spec <- unclass(prior)
      spec$scale <- rep_len(unname(scale), length(coefficients))
    }
    for (graph in c("graph", "reporting_graph")) {
      if (is.null(model[[graph]])) next
      term <- model[[graph]]$random[[i]]
      term[c("df", "scale", "eta", "covariance_model")] <- NULL
      model[[graph]]$random[[i]] <- c(term, spec)
    }
  }
  model
}

#' @export
normal <- function(mean = 0, sd = 1, dim = NULL) {
  if (!is.numeric(mean) || !length(mean) || any(!is.finite(mean)) ||
      !is.numeric(sd) || !length(sd) || any(!is.finite(sd) | sd <= 0))
    stop("normal requires finite means and positive standard deviations")
  structure(list(mean = mean, scale = sd, df = 0, dim = dim), class = "byom_normal")
}

#' @export
covariance_model <- function(parameters, covariance) {
  keys <- names(parameters)
  if (!is.function(covariance) || !is.list(parameters) || !length(keys) ||
      anyNA(keys) || any(!nzchar(keys)) || anyDuplicated(keys) ||
      !setequal(keys, names(formals(covariance))) ||
      !all(vapply(parameters, inherits, logical(1), c("byom_normal", "byom_sd"))))
    stop("supply one named normal, half_normal or half_t prior per covariance argument")

  # Resolve captured constants now. The fitted graph contains no R closures.
  nodes <- list()
  slots <- stats::setNames(seq_along(keys) - 1L, keys)
  outputs <- slots
  emit <- function(op, left = 0L, right = 0L, value = NULL, index = NULL) {
    node <- list(op = op, left = left, right = right)
    if (!is.null(value)) node$value <- value
    if (!is.null(index)) node$index <- index
    nodes[[length(nodes) + 1L]] <<- node
    length(keys) + length(nodes) - 1L
  }
  subscripts <- function(x) {
    if (!length(x) %in% 3:4 || !is.null(names(x)))
      stop("use [i], [i,j], [i,] or [,j] in a covariance expression")
    if (length(x) == 3L && identical(x[[3L]], quote(expr = ))) return(c(0L, 0L))
    vapply(seq.int(3L, length(x)), function(i) {
      if (identical(x[[i]], quote(expr = ))) return(0L)
      j <- x[[i]]
      if (is.name(j)) {
        name <- as.character(j)
        if (!name %in% names(slots)) j <- get(name, envir = environment(covariance), inherits = TRUE)
        else if (slots[[name]] >= length(keys)) j <- nodes[[slots[[name]] - length(keys) + 1L]]$value
      }
      if (!is.numeric(j) || length(j) != 1L || !is.finite(j) ||
          j < 1 || j > .Machine$integer.max || j != floor(j))
        stop("covariance subscripts must be fixed positive integers")
      as.integer(j)
    }, integer(1))
  }
  compile <- function(x) {
    if (is.name(x)) {
      name <- as.character(x)
      if (name %in% names(slots)) return(slots[[name]])
      x <- get(name, envir = environment(covariance), inherits = TRUE)
    }
    if (is.numeric(x) && length(x) && all(is.finite(x)) && length(dim(x)) <= 2L) {
      value <- as.matrix(x)
      storage.mode(value) <- "double"
      return(emit("constant", value = unname(value)))
    }
    if (!is.call(x) || !is.name(x[[1L]])) stop("expected a parameter or numeric constant")
    op <- as.character(x[[1L]])
    args <- as.list(x)[-1L]
    n <- length(args)
    if (op == "{" && n) {
      for (a in args[-n]) {
        if (!is.call(a) || !identical(a[[1L]], as.name("<-")))
          stop("only local assignments may precede the covariance expression")
        lhs <- a[[2L]]
        if (is.name(lhs)) {
          slots[[as.character(lhs)]] <<- compile(a[[3L]])
        } else if (is.call(lhs) && identical(lhs[[1L]], as.name("[")) && is.name(lhs[[2L]])) {
          name <- as.character(lhs[[2L]])
          slots[[name]] <<- emit("replace", compile(lhs[[2L]]), compile(a[[3L]]), index = subscripts(lhs))
          if (name %in% keys) outputs[[name]] <<- slots[[name]]
        } else stop("assign to a name or an indexed parameter or local variable")
      }
      return(compile(args[[n]]))
    }
    if (op %in% c("(", "return") && n == 1L) return(compile(args[[1L]]))
    if (op == "[") return(emit("subset", compile(args[[1L]]), index = subscripts(x)))
    if (op == "diag" && n == 1L && is.numeric(args[[1L]]))
      return(compile(diag(args[[1L]])))
    if (op == "^" && n == 2L && is.numeric(args[[2L]]) && args[[2L]] == 2)
      return(emit("square", compile(args[[1L]])))
    if (op == "-" && n == 1L) return(emit("-", compile(0), compile(args[[1L]])))
    if (op %in% c("diag", "t", "tanh", "exp", "solve") && n == 1L)
      return(emit(op, compile(args[[1L]])))
    if (op %in% c("rbind", "cbind") && n >= 2L)
      return(Reduce(function(a, b) emit(op, a, b), lapply(args, compile)))
    if (op %in% c("+", "-", "*", "%*%") && n == 2L)
      return(emit(op, compile(args[[1L]]), compile(args[[2L]])))
    stop("unsupported covariance expression: ", deparse1(x))
  }
  result <- compile(body(covariance))
  if (result != length(keys) + length(nodes) - 1L) stop("return the final covariance expression")
  for (name in keys) parameters[[name]]$output <- outputs[[name]]
  structure(list(parameters = parameters, nodes = nodes), class = "byom_covariance")
}

.covariance_spec <- function(prior, d) {
  parameters <- lapply(prior$parameters, function(p) {
    shape <- if (is.null(p$dim)) d else p$dim
    if (!is.numeric(shape) || !length(shape) || length(shape) > 2L ||
        any(!is.finite(shape) | shape < 1 | shape != floor(shape)) || prod(shape) > .Machine$integer.max)
      stop("dim must give a vector length or matrix dimensions")
    if (length(shape) == 1L) shape <- c(shape, 1L)
    n <- prod(shape)
    expand <- function(x) {
      if (!length(x) %in% c(1L, n)) stop("prior values must be scalar or match the parameter size")
      rep_len(as.numeric(x), n)
    }
    list(dim = as.integer(shape), mean = if (p$df == 0) expand(p$mean) else numeric(n),
         scale = expand(p$scale), df = as.numeric(p$df), output = p$output)
  })
  list(parameters = parameters, nodes = prior$nodes)
}

#' @export
covariance_parameters <- function(x) {
  if (!inherits(x, c("byom_fit", "byom_prior"))) stop("supply a BYOM fit or prior draws")
  cpp_covariance_parameters(x$model, x$draws$covariance_coordinates)
}
