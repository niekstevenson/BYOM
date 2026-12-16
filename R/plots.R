plot_chains <- function(x, ...) UseMethod("plot_chains")

plot_posterior <- function(x, ...) UseMethod("plot_posterior")

plot_chains.byom_fit <- function(x, selection = "fixed", scale = NULL,
                                 formula = NULL, parameters = NULL, page = 1L, ...) {
  scale <- .reporting_scale(scale, formula)
  chains <- seq_len(dim(x$draws$fixed)[1L])
  args <- list(...)
  if (is.null(args$col)) args$col <- if (length(chains) <= 4L)
    c("#0072B2", "#D55E00", "#009E73", "#B95A99") else grDevices::hcl.colors(length(chains), "Dark 3")
  key <- stats::setNames(rep_len(args$col, length(chains)), paste("Chain", chains))
  args$col <- grDevices::adjustcolor(key, 0.72)
  trace <- function(post, prior, info) {
    defaults <- list(x = t(post), type = if (ncol(post) == 1L) "p" else "l",
                     lty = 1, xlab = "Iteration", ylab = selection, bty = "l")
    do.call(graphics::matplot, utils::modifyList(defaults, args))
  }
  .plot_draws(x, selection, scale, formula, parameters, page, key, trace)
}

plot_posterior.byom_fit <- function(x, selection = "fixed", scale = NULL,
                                    formula = NULL, parameters = NULL, prior = FALSE,
                                    xlim = NULL, page = 1L, ...) {
  scale <- .reporting_scale(scale, formula)
  if (!is.null(xlim) && (!is.numeric(xlim) || length(xlim) != 2L ||
      any(!is.finite(xlim)) || xlim[1L] >= xlim[2L]))
    stop("Supply two increasing finite values for xlim.")
  if (!isTRUE(prior) && !identical(prior, FALSE) && !(inherits(prior, "byom_prior") &&
      identical(prior$model, x$model) && identical(prior$reporting_graph, x$reporting_graph)))
    stop("Use prior = TRUE or supply sample_prior() draws from the fitted model.")
  graph <- if (is.null(x$reporting_graph)) x$model else x$reporting_graph
  key <- c(Posterior = "#006E73")
  if (!identical(prior, FALSE)) key <- c(key, Prior = "#BB531B")
  args <- list(...)
  if (!is.null(args$col)) key[] <- rep_len(args$col, length(key))
  density <- function(post, before, info) {
    bounds <- .density_bounds(info, scale, graph)
    .density_panel(post, before, selection, key, bounds, xlim, args)
  }
  .plot_draws(x, selection, scale, formula, parameters, page, key, density, prior)
}

# Resolve the page from axis labels before extracting any chain values.
.plot_index <- function(blocks, selection, parameters) {
  paired <- selection %in% c("covariance", "correlation")
  diagonal <- selection == "covariance"
  sizes <- vapply(blocks, function(axes) if (length(axes)) prod(lengths(axes)) else 0, numeric(1))
  counts <- if (paired) sizes * (sizes + 2 * diagonal - 1) / 2 else sizes
  total <- sum(counts)
  if (!total) stop("No parameters to plot for this selection.")
  positions <- if (is.null(parameters) || is.character(parameters)) seq_len(total) else parameters
  if (!is.numeric(positions) || !length(positions) || anyNA(positions) ||
      any(positions < 1 | positions > total | positions != floor(positions)))
    stop("Choose parameter names or positions from the selected draws.")

  # Locate a panel directly, even when a covariance matrix has millions of pairs.
  ends <- cumsum(counts)
  block <- findInterval(positions - 1, ends) + 1L
  i <- j <- positions - c(0, ends)[block]
  if (paired) {
    j <- ceiling((sqrt(8 * i + 1) - 1) / 2)
    i <- i - j * (j - 1) / 2
    if (!diagonal) j <- j + 1
  }
  column <- if (paired) i + (j - 1) * sizes[block] else i
  rows <- vapply(blocks, function(axes) lengths(axes)[1L], integer(1))[block]
  labels <- character(length(block))
  for (at in split(seq_along(block), block)) {
    b <- block[at[1L]]
    axes <- blocks[[b]]
    text <- .draw_labels(axes, i[at])
    if (paired)
      text <- ifelse(i[at] == j[at], text, paste(text, .draw_labels(axes, j[at]), sep = " / "))
    group <- names(blocks)[b]
    if (length(group) && group != "all") text <- paste(group, text, sep = " | ")
    labels[at] <- text
  }
  data.frame(block, column, label = labels,
             first = (i - 1) %/% rows + 1, second = (j - 1) %/% rows + 1,
             selection = ifelse(diagonal & i == j, "variance", selection))
}

.plot_page <- function(axes, selection, parameters, page) {
  index <- .plot_index(axes, selection, parameters)
  titles <- sub("^fixed:([^:]+?)(#[0-9]+)?:", "\\1 | ", index$label, perl = TRUE)
  titles <- sub("^([^:]+):\\(.* \\|+ (.*)\\) \\| ", "\\2 | \\1 | ", titles)
  if (is.character(parameters)) {
    ids <- match(parameters, index$label)
    ids <- ifelse(is.na(ids), match(parameters, titles), ids)
    if (!length(ids) || anyNA(ids)) stop("Choose parameter names or positions from the selected draws.")
    index <- index[ids, , drop = FALSE]
    titles <- titles[ids]
  }
  pages <- ceiling(nrow(index) / 6)
  if (!is.null(page) && (!is.numeric(page) || length(page) != 1L || !page %in% seq_len(pages)))
    stop("Choose a page from 1 to ", pages, ".")
  rows <- if (is.null(page)) seq_len(nrow(index)) else
    seq.int(6 * (page - 1) + 1, min(6 * page, nrow(index)))
  index <- index[rows, , drop = FALSE]
  columns <- lapply(seq_along(axes), function(b) index$column[index$block == b])
  index$column <- stats::ave(index$column, index$block, FUN = seq_along)
  list(columns = columns, index = index, titles = titles, rows = rows, pages = pages)
}

.plot_draws <- function(x, selection, scale, formula, parameters, page, key, panel,
                        prior = FALSE) {
  selection <- match.arg(selection, eval(formals(draws)$selection))
  view <- NULL
  select <- function(axes) {
    if (is.null(view)) view <<- .plot_page(axes, selection, parameters, page)
    view$columns
  }
  extract <- function(object) .extract_draws(object, selection, scale, formula, select = select)
  post <- extract(x)
  index <- view$index
  titles <- view$titles[view$rows]
  rows <- seq_len(nrow(index))
  overlay <- !identical(prior, FALSE)
  if (isTRUE(prior))
    prior <- sample_prior(x, effects = selection %in% c("random", "combined"))
  if (overlay) before <- extract(prior)
  values <- function(blocks, k) {
    a <- blocks[[index$block[k]]]
    matrix(a[, , index$column[k]], dim(a)[1L], dim(a)[2L])
  }

  old <- .panel_layout(length(rows))
  on.exit(graphics::par(old))
  for (k in rows) {
    a <- values(post, k)
    if (any(is.finite(a))) {
      panel(a, if (overlay) values(before, k), index[k, ])
    } else {
      graphics::plot.new()
      graphics::text(0.5, 0.5, "Undefined", col = "#677887")
    }
    .panel_title(titles[k])
  }
  if (view$pages > 1L) graphics::mtext(paste(page, "/", view$pages), outer = TRUE, adj = 0.97, col = "#405363")
  graphics::legend(x = graphics::grconvertX(0.5, "ndc"), y = graphics::grconvertY(0.975, "ndc"),
                   xjust = 0.5, yjust = 0.5, legend = names(key), col = key, lwd = 2,
                   lty = if (overlay) c(1, 2) else 1, horiz = TRUE, bty = "n", xpd = NA)
  invisible(view$titles)
}

.panel_layout <- function(n) {
  cols <- if (n > 2L) 2L else 1L
  settings <- list(mfrow = c(ceiling(n / cols), cols),
                   mar = c(3.1, 3.8, 2, 1), oma = c(0, 0, 1.8, 0),
                   mgp = c(2.25, 0.55, 0), tcl = -0.25, las = 0,
                   col.axis = "#405363", fg = "#677887")
  old <- graphics::par(c(names(settings), "col", "cex", "mex"))
  graphics::par(settings)
  old
}

.panel_title <- function(title) {
  width <- graphics::strwidth(title, units = "inches", font = 2)
  graphics::title(main = title, col.main = "#203B46",
                  cex.main = min(1, graphics::par("pin")[1L] / width))
}

.density_bounds <- function(info, scale, graph) {
  if (info$selection == "correlation") return(c(-1, 1))
  support <- function(i) {
    if (scale != "natural") return(c(-Inf, Inf))
    link <- graph$parameter_links[[i]]
    if (link$link == 0L || link$multiplier == 0) return(c(-Inf, Inf))
    upper <- if (link$link == 1L) Inf else 1
    sort(c(link$offset, link$offset + link$multiplier * upper))
  }
  bounded <- support(info$first)
  # The standard deviation of a bounded variable is at most half its range.
  if (info$selection == "variance") return(c(0, (diff(bounded) / 2)^2))
  if (info$selection == "covariance")
    return(c(-1, 1) * diff(bounded) * diff(support(info$second)) / 4)
  bounded
}

# Reflect kernels at the support limits, never at the edges of a zoomed view.
.plot_density <- function(values, limits, bounds) {
  x <- values[is.finite(values)]
  if (!length(x)) return(NULL)
  if (min(x) == max(x)) return(list(x = x[1L], y = 0))
  bw <- stats::bw.nrd0(x)
  # Give a narrow curve its own grid even when the two scales differ greatly.
  from <- max(limits[1L], min(x) - 4 * bw)
  to <- min(limits[2L], max(x) + 4 * bw)
  if (from >= to) return(NULL)
  reflected <- c(x, 2 * bounds[1L] - x[x < bounds[1L] + 4 * bw],
                     2 * bounds[2L] - x[x > bounds[2L] - 4 * bw])
  curve <- stats::density(reflected, bw = max(bw, (to - from) / 2048),
                          n = 2048, from = from, to = to)
  curve$y <- curve$y * length(reflected) / length(values)
  curve
}

.density_panel <- function(post, prior, selection, key, bounds, xlim, args) {
  if (is.null(xlim)) {
    q <- stats::quantile(post[is.finite(post)], c(.005, .25, .75, .995), names = FALSE)
    xlim <- grDevices::extendrange(q, f = if (is.null(prior)) 0.1 else 0.5)
    # Tukey's outer fences keep a long tail from compressing the main peak.
    if (q[3L] > q[2L]) {
      fence <- grDevices::extendrange(q[2:3], f = 3)
      xlim <- c(max(xlim[1L], fence[1L]), min(xlim[2L], fence[2L]))
    }
    if (xlim[1L] == xlim[2L]) xlim <- xlim + c(-1, 1) * max(abs(xlim), 1) * 0.05
  }
  limits <- c(max(bounds[1L], xlim[1L]), min(bounds[2L], xlim[2L]))
  if (limits[1L] >= limits[2L]) stop("xlim must overlap the parameter's support.")
  curves <- list(.plot_density(post, limits, bounds))
  if (!is.null(prior)) curves[[2L]] <- .plot_density(prior, limits, bounds)
  height <- max(vapply(curves, function(d) max(c(0, d$y)), 0))
  defaults <- list(x = NA, xlim = limits, ylim = c(0, if (height > 0) height * 1.06 else 1),
                   xaxs = "i", yaxs = "i", xlab = selection, ylab = "Density", bty = "l")
  do.call(graphics::plot, utils::modifyList(defaults, args))
  for (j in seq_along(curves)) {
    d <- curves[[j]]
    if (is.null(d)) next
    if (length(d$x) == 1L) graphics::abline(v = d$x, col = key[j], lwd = 2, lty = j)
    else graphics::lines(d$x, d$y, col = key[j], lwd = 2, lty = j)
  }
}
