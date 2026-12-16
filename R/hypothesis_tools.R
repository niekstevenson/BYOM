.hypothesis_means <- function(x, scale, formula, selection) {
  a <- draws(x, selection, scale, formula)
  if (is.list(a)) a <- a$all
  shape <- dim(a)
  columns <- .draw_labels(dimnames(a)[-(1:2)])
  dim(a) <- c(prod(shape[1:2]), prod(shape[-(1:2)]))
  dimnames(a) <- list(NULL, columns)
  a
}

.check_natural_null <- function(link, H0, order = 0L) {
  point <- (H0 - link$offset) / link$multiplier
  bounded <- link$link %in% 2:3
  outside <- if (order > 0L) {
    bounded && abs(H0) >= abs(link$multiplier) * 2^(order - 1L)
  } else {
    (link$link == 1L && point <= 0) || (bounded && (point <= 0 || point >= 1))
  }
  if (link$multiplier == 0 || outside)
    stop("H0 must be inside the range of the transformed quantity")
}

.hypothesis_mean_design <- function(x, scale, formula) {
  if (scale == "natural" || (scale == "linear" && !is.null(x$mapping))) return(NULL)
  coefficients <- dimnames(x$draws$fixed)[[3L]]
  d <- dim(x$draws$fixed)[3L]
  if (scale == "coefficient") {
    out <- cbind(matrix(0, d, 1L), diag(d))
    dimnames(out) <- list(coefficients, c("(offset)", coefficients))
    return(out)
  }
  graph <- if (is.null(x$reporting_graph)) x$model else x$reporting_graph
  rhs <- if (is.null(formula)) NULL else paste(deparse(formula[[2L]]), collapse = " ")
  cpp_hypothesis_design(graph, rhs)
}

# Recognize arithmetic whose affine form follows from its syntax, never from
# agreement at a finite collection of sample points. Other functions use logspline.
.hypothesis_affine <- function(fun, names) {
  if (!is.function(fun) || length(formals(fun)) != 1L) return(NULL)
  argument <- names(formals(fun))
  environment <- environment(fun)
  width <- length(names) + 1L
  fail <- function() stop("not certified affine", call. = FALSE)
  constant <- function(x) {
    if (!typeof(x) %in% c("double", "integer") || is.object(x) ||
        !is.null(dim(x)) || any(!is.finite(x))) fail()
    out <- matrix(0, length(x), width, dimnames = list(names(x), NULL))
    out[, 1L] <- x
    out
  }
  literal <- function(e) {
    if (is.atomic(e) || is.null(e)) return(e)
    if (is.symbol(e) && as.character(e) != argument)
      return(get(as.character(e), environment, inherits = TRUE))
    if (is.call(e) && as.character(e[[1L]]) %in% c("c", ":", "+", "-")) {
      op <- as.character(e[[1L]])
      if (!identical(get(op, environment, mode = "function", inherits = TRUE), get(op, baseenv()))) fail()
      return(do.call(get(op, baseenv()), lapply(as.list(e)[-1L], literal)))
    }
    fail()
  }
  parse <- function(e) {
    if (is.symbol(e) && as.character(e) == argument) {
      out <- cbind(0, diag(length(names)))
      rownames(out) <- names
      return(out)
    }
    if (!is.call(e)) return(constant(literal(e)))
    if (!is.symbol(e[[1L]])) fail()
    op <- as.character(e[[1L]])
    allowed <- c("(", "{", "[", "[[", "+", "-", "*", "/", "^", "sum", "mean", "c")
    if (!op %in% allowed || !identical(get(op, environment, mode = "function", inherits = TRUE), get(op, baseenv()))) fail()
    args <- as.list(e)[-1L]
    if (op == "c") return(constant(literal(e)))
    if (op %in% c("(", "{")) {
      if (length(args) != 1L) fail()
      return(parse(args[[1L]]))
    }
    a <- parse(args[[1L]])
    if (op %in% c("[", "[[")) {
      if (length(args) != 2L) fail()
      index <- literal(args[[2L]])
      if (is.character(index)) index <- match(index, rownames(a))
      if (op == "[[" && length(index) != 1L) fail()
      return(a[index, , drop = FALSE])
    }
    if (op %in% c("sum", "mean")) {
      if (length(args) != 1L) fail()
      return(matrix(if (op == "sum") colSums(a) else colMeans(a), 1L))
    }
    if (length(args) == 1L && op %in% c("+", "-")) return(if (op == "+") a else -a)
    if (length(args) != 2L) fail()
    b <- parse(args[[2L]])
    n <- max(nrow(a), nrow(b))
    if (!nrow(a) || !nrow(b) || n %% min(nrow(a), nrow(b))) fail()
    labels <- if (nrow(a) == n && !is.null(rownames(a))) rownames(a) else
      if (nrow(b) == n) rownames(b) else NULL
    a <- a[rep_len(seq_len(nrow(a)), n), , drop = FALSE]
    b <- b[rep_len(seq_len(nrow(b)), n), , drop = FALSE]
    rownames(a) <- rownames(b) <- labels
    ac <- !any(a[, -1L, drop = FALSE] != 0)
    bc <- !any(b[, -1L, drop = FALSE] != 0)
    if (op == "+") return(a + b)
    if (op == "-") return(a - b)
    if (op == "*" && (ac || bc)) return(if (bc) a * b[, 1L] else b * a[, 1L])
    if (op == "/" && bc && all(b[, 1L] != 0)) return(a / b[, 1L])
    if (op == "^" && bc && all(b[, 1L] %in% 0:1)) {
      a[b[, 1L] == 0, ] <- constant(rep(1, sum(b[, 1L] == 0)))
      return(a)
    }
    fail()
  }
  tryCatch({
    expression <- body(fun)
    while (is.call(expression) && is.symbol(expression[[1L]]) && length(expression) == 2L &&
           as.character(expression[[1L]]) %in% c("(", "{", "return")) {
      op <- as.character(expression[[1L]])
      if (!identical(get(op, environment, mode = "function", inherits = TRUE), get(op, baseenv()))) fail()
      expression <- expression[[2L]]
    }
    out <- parse(expression)
    if (nrow(out) != 1L || any(!is.finite(out))) return(NULL)
    stats::setNames(as.numeric(out), c("(offset)", names))
  }, error = function(e) NULL)
}
