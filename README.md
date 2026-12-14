# BYOM

Bring Your Own Model (BYOM) fits Bayesian mixed models in R. You supply a
likelihood, either from a model package or one you write, and a formula
for each model parameter. BYOM estimates how those parameters vary across
conditions, participants and items.

Open `?BYOM` in R for a glossary and a worked example. Use
`vignette("BYOM")` to browse the interactive guide.

## Installation

You need R, a C++17 compiler and the dependencies listed in
[DESCRIPTION](DESCRIPTION). To include the interactive guide, install
`knitr` and `jsonlite` and build the package from its source directory.

```sh
R CMD build .
R CMD INSTALL BYOM_0.1.0.tar.gz
```

## Do average scores differ between two conditions?

Suppose eight participants each respond to six items in both conditions.
Some participants tend to score higher than others, and some items are
easier. We want to estimate the average difference between conditions
while accounting for both sources of variation.

### Simulate scores

The example uses a Gaussian likelihood included with BYOM. We simulate a
condition difference of 0.4 points and assume a known residual standard
deviation of 0.5 points.

```r
library(BYOM)
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp",
                            package = "BYOM"), echo = FALSE)

set.seed(42)
dat <- expand.grid(participant = factor(1:8), item = factor(1:6),
                   condition = 0:1)
y <- 0.4 * dat$condition +
  rnorm(8, sd = 0.6)[dat$participant] +
  rnorm(6, sd = 0.3)[dat$item] + rnorm(nrow(dat), sd = 0.5)
lik <- normal_likelihood(y, sd = 0.5)
```

### Specify and fit the model

`location` is the mean score for a trial. The intercept gives the population
mean in condition 0. The coefficient for `condition` gives the change from
condition 0 to condition 1. The terms `(1 | participant)` and `(1 | item)`
let each participant and each item have their own baseline.

```r
model <- byom_model(
  location ~ condition + (1 | participant) + (1 | item),
  dat, likelihood = lik, fixed_prior_scale = 2,
  covariance = huang_wand(scale = 0.5), target_id = "crossed-condition"
)
fit <- sample_mcmc(model, iterations = 1000, cores = 4,
                   max_iterations = 5000)
fit$stopping
diagnostics(fit)$fixed
```

BYOM runs four chains by default. Here it keeps at least 1,000 draws per
chain and continues up to 5,000 if needed. Check `fit$stopping` to see
whether the chains met the default target of Rhat below 1.1. Rhat measures
agreement across chains. Values close to 1 indicate better agreement.
Bulk effective sample size (ESS) tells you how much information the
draws provide about the center of the posterior distribution. Read the
bulk ESS from `diagnostics(fit)`. The stopping summary reports it when
you set an ESS target.

Use a trace plot to see whether the chains explore the same range of
values. A density plot shows which values are most plausible after
observing the data. The dashed curve shows the prior.

```r
plot_chains(fit)
plot_posterior(fit, prior = TRUE)
```

### Estimate the difference

Calculate the two population means for each draw and subtract them
within that draw. This preserves the dependence between the estimates.
The three quantiles give the lower limit of a 95% credible interval,
the median and the upper limit.

```r
mu <- draws(fit, "mean", formula = ~ condition)$all
difference <- mu[, , "condition=1", "location"] - mu[, , "condition=0", "location"]
quantile(difference, c(0.025, 0.5, 0.975))
```

In this simulation the posterior median is about 0.57 points, with a
95% credible interval from 0.37 to 0.77 points. The positive difference
means scores tend to be higher in condition 1.

The example continues in `?BYOM` with a comparison against a model that
assumes the same mean in both conditions.

## Prior and posterior draws

Use `selection` to choose a quantity and `scale` to choose how to express
it. `draws(fit)` returns the combined model parameters on the natural scale
for every trial. Use `draws(sample_prior(model))` to see what the priors
imply for those parameters.

| Selection | `coefficient` | `linear` | `natural` |
|---|---|---|---|
| `fixed` | Fixed coefficients | Fixed contribution | Parameter with all deviations set to zero |
| `random` | Deviations for each level | Random contribution | Use the linear scale |
| `combined` | Combined coefficients by grouping factor | Full linear predictor | Full model parameter |
| `mean` | Fixed coefficients | Population mean of the predictor | Population mean of the parameter |
| `variance` | Random-effect variances | Predictor variances | Parameter variances |
| `covariance` | Random-effect covariances | Predictor covariances | Parameter covariances |
| `correlation` | Random-effect correlations | Predictor correlations | Parameter correlations |

To estimate a mean score for each participant in each condition, average
their expected scores across the items they saw.

```r
by_person <- draws(fit, "combined", formula = ~ condition | participant)
apply(by_person[[1]][, , , "location"], 3, median)  # First participant
```

The population mean averages over new participants and items. With a
nonlinear transformation, it can differ from the parameter obtained by
setting all random effects to zero. See `?draws` for a numerical example.

## Where to go next

| Question | R help |
|---|---|
| How do I let a condition effect vary across participants? | `?byom_model` |
| How do I set priors on the size and correlation of random effects? | `?huang_wand`, `?lkj` |
| How do I check convergence or continue a fit? | `?sample_mcmc` |
| How much evidence is there for a particular difference? | `?hypothesis` |
| Which model predicts new trials or new participants better? | `?assess`, `?compare` |
| How do I compare models using their full priors? | `?bridge_sampling` |
| How do I account for uncertainty about which model to use? | `?model_average` |
| How do I supply a likelihood for my own model? | `?native_likelihood`, `?coefficient_model` |
