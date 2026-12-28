library(BYOM)
if (nzchar(Sys.getenv("R_TESTS"))) Sys.setenv(R_TESTS = normalizePath(Sys.getenv("R_TESTS")))
Rcpp::sourceCpp(system.file("examples", "observations.cpp", package = "BYOM"))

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
