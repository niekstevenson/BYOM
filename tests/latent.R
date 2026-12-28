library(BYOM)
if (nzchar(Sys.getenv("R_TESTS"))) Sys.setenv(R_TESTS = normalizePath(Sys.getenv("R_TESTS")))
example <- readLines(system.file("examples", "observations.cpp", package = "BYOM"))
Rcpp::sourceCpp(code = paste(c(example, '
// [[Rcpp::export]]
Rcpp::NumericVector score_gradient(SEXP ptr, Rcpp::NumericVector p) {
    Rcpp::XPtr<byom::Likelihood> likelihood(ptr);
    byom::Mat x = Eigen::Map<byom::Mat>(p.begin(), 1, p.size()), g(1, p.size());
    auto ll = likelihood->gradient(0, x, 0, g);
    Rcpp::NumericVector out(g.data(), g.data() + g.size());
    out.push_front(ll[0]);
    return out;
}'), collapse = "\n"))
score <- function(model, p) {
  score_gradient(model$likelihoods[[1]]$pointer, p[model$graph$response_names])
}

# Four observations, with different numbers of contributions to each mean.
d <- data.frame(y = c(.12,.7,-.3,1.1), x = c(.6,-.1,.2,-.3), n = c(1,2,3,1))
id <- rep(1:4, d$n)
h <- hmm(c("a","b"), initial = c(.6,.4))
model <- observation_model(mu ~ state*z, d[id,], function(d) gaussian_observations(d),
  observation = id, hmm = h, measurements = list(z = GaussianNoise("x", .4)),
  prior = list(covariance = diag(.1,8)))
fit <- sample_mcmc(model, iterations = 25, chains = 2, cores = 2,
                   warmup = 20, adapt = 20, rhat = NULL, seed = 12)

# Integrate the Gaussian signal analytically and sum all 16 possible paths.
paths <- as.matrix(expand.grid(rep(list(1:2),4)))
reference <- function(p) {
  tau <- exp(p["z.sd"])
  sd <- sqrt(tau^2 + .4^2)
  z <- p["z.mean"] + (tau/sd)^2 * (d$x - p["z.mean"])
  emission <- sapply(0:1, function(k) {
    slope <- p["mu_z"] + k*p["mu_stateb:z"]
    dnorm(d$y, d$n*(p["mu"] + k*p["mu_stateb"] + slope*z),
          sqrt(1 + (d$n*slope*tau*.4/sd)^2))
  })
  a <- plogis(p["transition.a.b"])
  b <- plogis(p["transition.b.a"])
  tr <- rbind(c(1-a,a),c(b,1-b))
  mass <- apply(paths, 1, function(s)
    prod(h$initial[s[1]], tr[cbind(s[1:3],s[2:4])], emission[cbind(1:4,s)]))
  c(log(sum(mass)) + sum(dnorm(d$x,p["z.mean"],sd,log = TRUE)),
    colSums((paths == 1)*mass)/sum(mass))
}
beta <- coefficient_draws(fit)
ref <- apply(beta[,,1,], c(1,2), reference)
prob <- state_probabilities(fit)[[1]]
stopifnot(max(abs(fit$draws$log_likelihood[,,1] - ref[1,,])) < 1e-7,
          max(abs(prob[,"a"] - rowMeans(ref[-1,,]))) < 1e-7,
          identical(prob, state_probabilities(unserialize(serialize(fit,NULL)))[[1]]),
          identical(predict(fit, 5, seed = 13, cores = 1), predict(fit, 5, seed = 13, cores = 2)))

# A zero-density emission in one state leaves the other path differentiable.
m <- observation_model(mu ~ state + z, d, gaussian_observations, hmm = h,
                       measurements = list(z = GaussianNoise("x", .4)))
p <- c(mu = .3, mu_stateb = -1e200, mu_z = .2, z.mean = 0, z.sd = 0,
       transition.a.b = 0, transition.b.a = 0)
g <- score(m, p)
stopifnot(all(is.finite(g)), abs(g[1 + match("transition.a.b", m$graph$response_names)] + 1.5) < 1e-10)

# Most of the integrand lies beyond eight conditional standard deviations.
for (nodes in list(NULL, 512L)) {
  m <- observation_model(mu ~ z, data.frame(y = 23.5, x = 0), gaussian_observations,
                         measurements = list(z = GaussianNoise("x", 1, nodes)))
  p <- c(mu = 0, mu_z = 2*sqrt(2), z.mean = 0, z.sd = 0)
  exact <- dnorm(0, sd = sqrt(2), log = TRUE) + dnorm(23.5, sd = sqrt(5), log = TRUE)
  stopifnot(abs(score(m, p)[1] - exact) < 1e-8)
}

# The post-transform combines named channels independently of row order.
A <- rbind(mu = c(mu = 1, extra = 2), extra = c(mu = 0, extra = 1))
m <- observation_model(list(mu ~ 1, extra ~ 1), d, gaussian_observations, post_transform = A[2:1,])
stopifnot(abs(score(m, c(mu = .2, extra = .3))[1] - sum(dnorm(d$y, .8, log = TRUE))) < 1e-10)

folder <- tempfile()
study <- recovery(model, truth = fit$draws$fixed[1,1,], iterations = 18, chains = 2, warmup = 12,
                  adapt = 12, rhat = NULL, samples_folder = folder, seed = 44)
refit <- read_replication(model, folder, 1)$fit
stopifnot(identical(state_probabilities(refit), state_probabilities(unserialize(serialize(refit, NULL)))))
unlink(folder, recursive = TRUE)

# A between-person interaction can move with the random slope. A separate
# within-person predictor stays fixed. Check every retained likelihood.
d <- expand.grid(x = c(-1,1), w = c(-1,1), id = factor(1:5))
d$age <- as.integer(d$id) - 3
d$y <- d$x + .25*d$w - .1*d$age
m <- observation_model(mixed(id = mu ~ x, fixed = list(mu ~ x + w, effect(mu,x) ~ age)),
                       d, gaussian_observations)
fit <- sample_mcmc(m, iterations = 25, warmup = 20, adapt = 20, chains = 2,
                   seed = 82, rhat = NULL, cores = 2, store_predictors = TRUE)
p <- coefficient_draws(fit)
stopifnot(identical(fit$centering$id, c("mean:mu", "mean:mu_x", "mean:mu_x_age")),
          max(abs(p - fit$draws$predictors)) < 1e-10)
for (i in seq_len(nlevels(d$id))) {
  u <- d[as.integer(d$id) == i, ]
  X <- with(u, cbind(mu = 1, mu_x = x, mu_x_age = x*age, mu_w = w))
  exact <- apply(p[,,i,], c(1,2), function(b) sum(dnorm(u$y, X[,names(b)] %*% b, log = TRUE)))
  stopifnot(max(abs(exact - fit$draws$log_likelihood[,,i])) < 1e-9)
}
