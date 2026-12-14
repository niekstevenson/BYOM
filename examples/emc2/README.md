# Fitting a response-time model with EMC2

The [Forstmann example](lba.R) fits a linear ballistic accumulator model
to choice and response-time data. It lets the decision threshold vary
with the experimental instruction and the response. Run the example in
a fresh R session with the BYOM branch of EMC2, BYOM and AccumulatR
installed.

## How the packages work together

| Package | Responsibility |
|---|---|
| EMC2 | Cognitive-model specifications, observation preparation, likelihood providers, posterior predictive simulation and plotting. |
| BYOM | Mixed-model designs, random-effects distributions, C++ sampling, compiled parameter mapping, prior/posterior draws and population moments. |
| AccumulatR | Race-model accumulator expansion and distribution calculations. |

EMC2 passes prepared native likelihood providers and model declarations to BYOM.
Likelihood callbacks use BYOM's compiled observation mapping. Reporting uses the
retained designs and transformations. Population means integrate over all
random effects. Population variances, covariances and correlations describe
each grouping factor separately. Combined draws include the fixed effects
and the random effects for the observed levels.

EMC2 supplies trend kernels and bases as native BYOM mapping operations.
BYOM resolves their dependencies once, builds designs for ordinary and trend
parameters, and executes the same mapping for likelihoods and combined draws.
For a trend that depends on preceding trials, BYOM follows the trial
sequence. For a trend that depends only on the current row, it can reuse
results for identical inputs. Population summaries describe the baseline
and the trend parameters separately.

EMC2 also owns the sequential simulation loop and native feedback callbacks.
BYOM exposes incremental mapping with private state, using the retained designs
and links. EMC2 predicts each trial, generates its response, then advances the
same trend kernel used for likelihood mapping. AccumulatR supplies reusable
native race simulation workspaces.
