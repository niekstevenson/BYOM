.hypothesis_covariance <- function(x, parameter, H0, selection, block, seed) {
  if (selection == "correlation" && abs(H0) >= 1)
    stop("A correlation null must be strictly between -1 and 1.")
  if (selection == "covariance" && H0 == 0)
    stop("The prior covariance density is singular at zero. Test selection = 'correlation' instead.")
  if (selection == "variance" && H0 <= 0)
    stop("H0 must be positive. To test zero variance, compare models with and without the random effect.")
  if (selection == "sd_ratio" && H0 <= 0) stop("An SD ratio must be positive.")
  count <- if (selection == "variance") 1L else 2L
  if (!is.character(parameter) || length(parameter) != count || anyNA(parameter) ||
      anyDuplicated(parameter))
    stop("For ", selection, ", supply ", if (count == 1L) "one random coefficient name."
         else "two distinct random coefficient names.")

  terms <- x$model$random
  if (!length(terms)) stop("This model has no random effects.")
  blocks <- vapply(terms, `[[`, "", "name")
  matches <- vapply(terms, function(t) all(parameter %in% t$coefficient_names), logical(1))
  if (!is.null(block)) {
    if (!is.character(block) || length(block) != 1L || is.na(block) || !nzchar(block))
      stop("Supply one covariance block or grouping factor name.")
    keys <- if (block %in% blocks) blocks else
      vapply(terms, function(t) paste(t$grouping_variables, collapse = ":"), "")
    matches <- matches & keys == block
  }
  if (!any(matches))
    stop("Choose coefficients from the same block in draws(x, 'variance', 'coefficient').")
  if (sum(matches) > 1L)
    stop("Specify block. Matching covariance blocks are ", paste(blocks[matches], collapse = ", "))
  b <- which(matches)
  term <- terms[[b]]
  if (!is.null(term$covariance_model))
    stop("These tests require a Huang-Wand or LKJ covariance prior.")
  if (selection == "correlation" && is.null(term$eta))
    warning("Under Huang-Wand, fixing the correlation at ", H0,
            " also changes the prior on the standard deviations.",
            if (H0 == 0) " This Bayes factor can differ from a comparison with independent random effects.",
            call. = FALSE)

  index <- match(parameter, term$coefficient_names)
  prior <- .covariance_log_prior(term, index, selection, H0)
  post <- cpp_hypothesis_covariance(x$model, x$draws, b, index, selection, H0, seed)
  logs <- post$conditional_log_density
  density <- if (is.null(logs)) .covariance_log_spline(post, selection, H0) else .log_mean_exp(logs)
  analytic <- selection %in% c("correlation", "variance") ||
    (selection == "sd_ratio" && is.infinite(term$df))
  .hypothesis_result(H0, parameter, selection, "coefficient", NULL, post$values,
                     prior, density, if (analytic) "analytic" else "quadrature",
                     if (is.null(logs)) "logspline" else "conditional inverse-Wishart",
                     logs, term$name)
}

.covariance_log_prior <- function(term, index, selection, H0) {
  hw <- is.null(term$eta)
  df <- term$df
  scales <- term$scale[index]
  shape <- if (hw) df / 2 else term$eta + (length(term$coefficient_names) - 2) / 2
  if (selection == "correlation")
    return((shape - 1) * log1p(-H0^2) - lbeta(.5, shape))
  if (selection == "variance")
    return(stats::dt(sqrt(H0) / scales, df, log = TRUE) - log(scales) - .5 * log(H0))

  # Conditional on rho, the two Huang-Wand SDs are independent half-t(df+1)
  # with a common scale multiplier sqrt(df / ((df+1)(1-rho^2))).
  # This multiplier cancels in the ratio. Products retain it and the sign of rho.
  nu <- df + hw
  log_sd_density <- function(z) exp(log(2) + z + stats::dt(exp(z), nu, log = TRUE))
  quadrature <- function(f) stats::integrate(f, -Inf, Inf, abs.tol = 0, rel.tol = 1e-8)$value
  if (selection == "sd_ratio") {
    if (is.infinite(nu)) return(log(2) + stats::dcauchy(H0, scale = scales[1] / scales[2], log = TRUE))
    z <- .5 * (log(H0) - log(scales[1]) + log(scales[2]))
    return(log(quadrature(function(t) log_sd_density(t + z) * log_sd_density(t - z))) - log(H0))
  }
  # Integrate the log product over rho^2 ~ Beta(1/2, shape). For two
  # half-normal SDs the product density has a closed Bessel form.
  product <- if (is.infinite(nu)) function(z) {
    u <- exp(pmin(z, log(.Machine$double.xmax)))
    2 / pi * u * besselK(u, 0)
  } else function(z) {
    vapply(z / 2, function(k)
      quadrature(function(t) log_sd_density(k + t) * log_sd_density(k - t)), numeric(1))
  }
  z <- log(abs(H0)) - sum(log(scales))
  integrand <- function(t) {
    lr <- .5 * stats::plogis(t, log.p = TRUE)
    rest <- stats::plogis(-t, log.p = TRUE)
    shift <- if (hw) lr + log(df / nu) - rest else lr
    product(z - shift) * exp(lr + shape * rest - lbeta(.5, shape))
  }
  log(quadrature(integrand)) - log(2) - log(abs(H0))
}

.covariance_log_spline <- function(post, selection, H0) {
  if (selection == "correlation")
    return(.hypothesis_log_density(post$transformed, atanh(H0), "posterior") - log1p(-H0^2))
  if (selection != "covariance")
    return(.hypothesis_log_density(post$transformed, log(H0), "posterior") - log(H0))
  # Fit log magnitudes on the requested side of the singularity at zero.
  values <- post$values
  keep <- sign(values) == sign(H0)
  if (sum(keep) < 10L) {
    warning("Too few posterior draws on the requested side of zero to fit a density.", call. = FALSE)
    return(NA_real_)
  }
  log(mean(keep)) + .hypothesis_log_density(log(abs(values[keep])), log(abs(H0)), "posterior") -
    log(abs(H0))
}
