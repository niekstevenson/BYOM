# Fixed-effect priors are compiled once into the model's Gaussian blocks.
coefficient <- function(mean, sd) {
  if (length(mean) != 1L || length(sd) != 1L) stop("Supply one coefficient mean and SD")
  structure(c(mean = unname(mean), sd = unname(sd)), class = "byom_coefficient")
}

.prior_layout <- function(model, parameters) {
  if (!inherits(model, "byom_model")) stop("Supply a BYOM model")
  reports <- .reports(model)
  keys <- names(reports)
  layout <- list()
  available <- character()
  for (i in seq_along(reports)) {
    graph <- reports[[i]]
    local <- if (is.null(graph$fixed_terms)) graph$response_names else names(graph$fixed_terms)
    labels <- if (is.null(keys)) local else paste(keys[i], local, sep = ".")
    available <- c(available, labels)
    keep <- if (missing(parameters)) local else local[labels %in% parameters]
    if (!length(keep)) next
    part <- .prior_design(graph, keep)
    names(part) <- labels[match(names(part), local)]
    layout <- c(layout, part)
  }
  if (!missing(parameters) && any(!parameters %in% available))
    stop("Choose parameters from ", paste(available, collapse = ", "))
  layout
}

.prior_design <- function(graph, parameters) {
  cells <- cpp_prior_design(graph)
  predictors <- setdiff(names(graph$design_data), graph$grouping_variables)
  frame <- graph$design_data[cells$rows, predictors, drop = FALSE]
  columns <- unlist(lapply(graph$fixed, `[[`, "coefficient_names"), use.names = FALSE)
  layout <- list()
  for (p in parameters) {
    data <- frame
    weights <- cells$weights
    group <- graph$joint[[p]]
    if (length(group)) {
      X <- do.call(rbind, cells$designs[group])
      data <- .joint_cells(frame, p, group)
      weights <- rep(weights, length(group))
    } else X <- cells$designs[[p]]
    active <- which(colSums(abs(X[, -1L, drop = FALSE])) != 0)
    if (!length(active)) next
    X <- X[, c(1L, active + 1L), drop = FALSE]
    vars <- graph$fixed_terms[[p]]
    columns_p <- columns[active]
    rows <- list()
    labels <- character()
    add <- function(key, variables, from = NULL, to = NULL) {
      effect <- .effect_contrast(data, variables, from, to, weights)
      if (key %in% names(rows)) stop('Ambiguous effect name for ', p, ': ', key)
      rows[[key]] <<- effect$weights
      labels[key] <<- effect$label
    }
    add("average", character())
    for (term in vars) {
      v <- strsplit(term, ":", fixed = TRUE)[[1L]]
      if (!all(v %in% names(data))) next
      levels <- lapply(data[v], .effect_levels)
      if (any(lengths(levels) < 2L) || any(lengths(levels) > ncol(X))) next
      if (any(lengths(levels) > 2L & vapply(data[v], is.numeric, TRUE))) next
      if (prod(lengths(levels)) != nrow(unique(data[v]))) next
      alternatives <- expand.grid(lapply(levels, function(x) seq_along(x)[-1L]))
      for (i in seq_len(nrow(alternatives))) {
        from <- vapply(levels, function(x) as.character(x[1L]), "")
        to <- vapply(seq_along(v), function(j) as.character(levels[[j]][alternatives[i,j]]), "")
        short <- lengths(levels) == 2L & !v %in% c("average", "intercept")
        key <- ifelse(short, v, paste0(v, "[", to, " - ", from, "]"))
        add(paste(key, collapse = ":"), v, from, to)
      }
    }
    W <- do.call(rbind, rows)
    B <- .contrast_design(W, X[, -1L, drop = FALSE])
    dynamic <- columns_p %in% graph$dynamic
    intercept <- which(!dynamic & colSums(X[, -1L, drop = FALSE] != 1) == 0L)
    i <- match(if (length(group)) group else p, graph$response_names)
    links <- graph$parameter_links[i]
    direct <- any(graph$response_names[i] %in% graph$dynamic_parameters) ||
      any(vapply(i, function(j) .has_post_transform(graph, j), TRUE)) ||
      !all(vapply(links, identical, TRUE, links[[1L]]))
    layout[[p]] <- list(X = X, W = W, B = B, labels = labels, columns = active,
      names = columns_p, terms = vars, intercept = if (length(intercept) == 1L) intercept,
      link = links[[1L]], direct_only = direct, mapping = graph$mapping)
  }
  layout
}

# Keep requested contrasts first. Complete the basis with independent
# design effects, then any coefficients needed for the remaining directions.
.prior_basis <- function(plan, p, spec) {
  d <- length(plan$columns)
  fallback <- order(seq_len(d) %in% plan$intercept, -seq_len(d))
  B <- rbind(plan$B, diag(d)[fallback, , drop = FALSE])
  direct <- seq_len(nrow(B)) > nrow(plan$W)
  raw <- plan$names[fallback]
  reserved <- raw %in% c(rownames(plan$W), "intercept")
  raw[reserved] <- paste0("coefficient[", raw[reserved], "]")
  raw[fallback %in% plan$intercept] <- "intercept"
  keys <- c(rownames(plan$W), raw)

  # Prefer differences and numeric slopes over a dependent average.
  # A factor with a separate column per level still has a free average.
  priority <- seq_along(keys)
  if (plan$direct_only) {
    if (any(!names(spec) %in% raw))
      stop(p, " requires coefficient priors. See prior_template(model).")
    priority <- which(direct)
  } else if (!length(plan$intercept)) {
    slopes <- direct & keys %in% plan$terms
    priority <- c(which(!direct & keys != "average"), which(slopes),
                  which(keys == "average"), which(direct & !slopes))
  } else if ("intercept" %in% names(spec)) {
    priority <- priority[keys != "average"]
  }
  requested <- match(names(spec), keys)
  if (anyNA(requested))
    stop("Unknown effect for ", p, " in prior(). See prior_template(model)")
  priority <- union(requested, priority)
  used <- priority[qr(t(B[priority, , drop = FALSE]))$pivot[seq_len(d)]]
  if (!all(requested %in% used)) {
    if (length(requested) == 1L)
      stop("The design has no free linear contrast for ", p, " (", names(spec), ")")
    if (length(requested) == 2L)
      stop("Choose either ", paste(names(spec), collapse = " or "), " for ", p,
           ". The design ties these effects together.")
    stop("These effects cannot vary independently for ", p, ". Choose a subset of ",
         paste(names(spec), collapse = ", "))
  }
  used <- used[order(keys[used] != "intercept", used)]
  if (anyDuplicated(keys[used])) stop("Ambiguous prior names for ", p)
  plan$direct <- direct[used]
  W <- matrix(0, d, ncol(plan$W), dimnames = list(keys[used], NULL))
  W[!plan$direct, ] <- plan$W[used[!plan$direct], , drop = FALSE]
  plan$W <- W
  plan$B <- B[used, , drop = FALSE]
  plan$labels <- c(plan$labels, plan$names[fallback])[used]
  plan
}

prior_template <- function(model) {
  layout <- .prior_layout(model)
  if (!length(layout)) stop("This design has no fixed coefficients")
  for (p in names(layout))
    layout[[p]] <- .prior_basis(layout[[p]], p, model$prior_specs[[p]])
  entries <- lapply(names(layout), function(p) {
    plan <- layout[[p]]
    out <- lapply(plan$direct, function(raw)
      if (raw) coefficient(NA_real_, NA_real_) else c(mean = NA_real_, sd = NA_real_))
    names(out) <- rownames(plan$W)
    saved <- model$prior_specs[[p]]
    out[names(saved)] <- saved
    if (identical(names(out), "average") && length(plan$intercept)) out[[1L]] else out
  })
  structure(entries, names = names(layout), class = "byom_prior_template", model = substitute(model),
            labels = lapply(layout, `[[`, "labels"))
}

print.byom_prior_template <- function(x, ...) {
  key <- function(name) deparse1(as.name(name), backtick = TRUE)
  entry <- function(name, value) {
    fun <- if (inherits(value, "byom_coefficient")) "coefficient" else "c"
    fields <- paste(names(value), "=", ifelse(is.na(value), "NA", as.character(value)))
    paste0(key(name), " = ", fun, "(", paste(fields, collapse = ", "), ")")
  }
  lines <- vapply(names(x), function(p) {
    value <- x[[p]]
    if (is.numeric(value)) return(entry(p, value))
    fields <- vapply(names(value), function(k) entry(k, value[[k]]), "")
    paste0(key(p), " = list(\n    ", paste(fields, collapse = ",\n    "), "\n  )")
  }, "")
  cat("prior(model = ", deparse1(attr(x, "model")), ",\n  ", paste(lines, collapse = ",\n  "), "\n)\n", sep = "")
  labels <- unique(unlist(attr(x, "labels"), use.names = FALSE))
  for (label in labels[grepl(" - ", labels, fixed = TRUE)]) cat("#", label, "\n")
  invisible(x)
}

prior <- function(model, ...) {
  specs <- list(...)
  if (length(specs) == 1L && inherits(specs[[1L]], "byom_prior_template"))
    specs <- specs[[1L]]
  if (is.null(names(specs)) || anyDuplicated(names(specs)) || any(!nzchar(names(specs))))
    stop("Supply named parameters as shown by prior_template(model)")
  layout <- .prior_layout(model, union(names(specs), names(model$prior_specs)))
  blocks <- model$graph$fixed
  size <- vapply(blocks, function(b) length(b$prior_mean), 0L)
  indices <- split(seq_len(sum(size)), rep(seq_along(size), size))
  mu <- unlist(lapply(blocks, `[[`, "prior_mean"), use.names = FALSE)
  V <- matrix(0, length(mu), length(mu))
  for (j in seq_along(blocks)) V[indices[[j]],indices[[j]]] <- blocks[[j]]$prior_covariance
  previous <- layout[setdiff(names(model$prior_specs), names(specs))]
  used <- unlist(lapply(previous, `[[`, "columns"), use.names = FALSE)
  for (p in names(specs)) {
    plan <- layout[[p]]
    if (is.null(plan)) stop(p, " has no fixed coefficients")
    idx <- plan$columns
    spec <- specs[[p]]
    if (is.numeric(spec) || is.logical(spec)) spec <- list(average = spec)
    if (!is.list(spec)) stop("Supply a named list of effects for ", p)
    if (!length(names(spec)) || anyDuplicated(names(spec)) || any(!nzchar(names(spec))))
      stop("Supply distinct named effects for ", p)
    spec <- Filter(function(x) !(identical(names(x), c("mean", "sd")) && all(is.na(x))), spec)
    if (!length(spec) && !length(model$prior_specs[[p]])) next
    if (any(idx %in% used)) stop("Parameters sharing coefficients need one joint coefficient prior")
    used <- c(used, idx)
    if (!length(spec)) next
    saved <- model$prior_specs[[p]]
    if (inherits(spec[["average"]], "byom_coefficient"))
      stop("Specify average in parameter units", if (length(plan$intercept))
        " or use intercept = coefficient(mean, sd)")
    if (all(c("average", "intercept") %in% names(spec)))
      stop("Choose either average or intercept for ", p)
    if ("intercept" %in% names(spec)) saved$average <- NULL
    if ("average" %in% names(spec)) saved$intercept <- NULL
    requested <- names(spec)[!vapply(names(spec), function(k) identical(spec[[k]], saved[[k]]), TRUE)]
    if (!length(requested)) next
    if (length(saved) && length(idx) > 1L) {
      saved[names(spec)] <- spec
      spec <- saved
    }
    plan <- .prior_basis(plan, p, spec)
    if (!is.null(plan$mapping) && !all(vapply(spec, inherits, TRUE, "byom_coefficient")))
      plan$mapping(population = TRUE)
    fitted <- .calibrate_prior(plan, spec, mu, V, requested)
    mu <- fitted$mean
    V <- fitted$cov
    model$prior_specs[[p]] <- fitted$spec
  }
  if (any(!is.finite(mu)) || any(!is.finite(V)) || inherits(try(chol(V), silent = TRUE), "try-error"))
    stop("The specified effects do not give a finite, positive definite coefficient prior")
  .set_fixed_prior(model, mu, V, indices)
}

.set_fixed_prior <- function(model, mu, V, indices) {
  # Columns can belong to different sampler blocks, e.g. a random intercept
  # and a fixed slope. Join blocks only where the prior couples them.
  owner <- rep(seq_along(indices), lengths(indices))
  component <- seq_along(indices)
  edges <- which(lower.tri(V) & V != 0, arr.ind = TRUE)
  for (i in seq_len(nrow(edges))) {
    pair <- component[owner[edges[i, ]]]
    component[component == pair[2L]] <- pair[1L]
  }
  groups <- split(seq_along(indices), match(component, unique(component)))
  update <- function(graph) {
    blocks <- graph$fixed
    graph$fixed <- unname(lapply(groups, function(group) {
      idx <- unlist(indices[group], use.names = FALSE)
      block <- blocks[[group[1L]]]
      if (length(group) > 1L) {
        parts <- blocks[group]
        qualify <- length(unique(vapply(parts, `[[`, "", "parameter"))) > 1L
        block$coefficient_names <- unlist(lapply(parts, function(part) {
          if (qualify && nzchar(part$parameter)) paste(part$parameter, part$coefficient_names, sep = ":")
          else part$coefficient_names
        }), use.names = FALSE)
        if (qualify) block$parameter <- ""
        block$design <- unname(do.call(Map, c(list(cbind), lapply(parts, `[[`, "design"))))
      }
      block$prior_mean <- mu[idx]
      block$prior_covariance <- V[idx, idx, drop = FALSE]
      block
    }))
    if (length(groups) < length(blocks)) {
      # Transport needs a map for the entire merged block. The sampler
      # identifies individual columns for Gaussian recentering separately.
      old <- graph$associations
      graph$associations <- list()
      for (i in seq_along(groups)) {
        group <- groups[[i]]
        active <- Filter(function(a) a$fixed %in% group, old)
        for (term in unique(vapply(active, `[[`, 0L, "term"))) {
          parts <- Filter(function(a) a$term == term, active)
          if (length(parts) != length(group)) next
          parts <- parts[match(group, vapply(parts, `[[`, 0L, "fixed"))]
          a <- parts[[1L]]
          a$fixed <- i
          a$maps <- do.call(Map, c(list(cbind), lapply(parts, `[[`, "maps")))
          graph$associations <- c(graph$associations, list(a))
        }
      }
      for (j in seq_along(graph$random)) {
        b <- graph$random[[j]]$observed_fixed
        if (length(b)) graph$random[[j]]$observed_fixed <- match(component[b], unique(component))
      }
    }
    graph
  }
  model$graph <- update(model$graph)
  if (length(model$reports)) model$reports <- lapply(model$reports, update)
  model
}
