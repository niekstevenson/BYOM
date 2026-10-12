# Adaptive guides and local transitions

`sample_mcmc(..., adaptation="online")` learns during warm-up and retention.
`adaptation="warmup"` runs the same learning machinery, then freezes it.
All learning uses the compiled graph, paid likelihood values and trajectories.
There are no benchmark labels, likelihood derivatives or dense covariances
across participants.

## Factor geometry

`src/guides.cpp` separates recent fitting, prospective scoring and historical
coverage. Each factor keeps three bounded buffers of at most 256 endpoint pairs,
including rejected proposals. Nonfinite endpoints are counted separately.

A regression fits actual likelihood differences minus the current quadratic's
predictions, using linear and symmetric quadratic differences. Each squared
residual has weight `1 / (1 + abs(actual difference))^2`, so extreme likelihood
drops cannot dominate the fit by their magnitude alone. Columns are scaled, and
generalized cross-validation selects the ridge penalty, including zero correction.
After projecting curvature to positive semidefinite form, the gradient is refitted
under the same weighted ridge objective. These weights affect guide learning only;
likelihood values, proposal corrections and prospective scoring are unchanged.

The candidate remains a shadow until it predicts later proposals. A uniform
reservoir represents that later window; birth counters prevent reuse of training
observations as prospective evidence. The first window can promote an existing
chart, but cannot install a regression.

Candidates are scored with `1 - exp(-abs(actual - predicted))` on likelihood
differences. Bayesian-bootstrap weights select a chart. No fixed improvement
threshold permanently excludes a candidate. GCV and bootstrap selection are
heuristics on dependent observations, not calibrated evidence of improved ESS.

A separate archive preserves visited geometry. Pair midpoints and unoriented
directions use fixed first-window median/MAD scales and bounded arctangent
coordinates. Greedy max-min compression retains up to 256 coverage witnesses;
its largest distance matrix is 512 by 512 per factor at a learning update.
Duplicates retain the older witness. The archive is not a posterior sample.

Promoting an existing chart preserves the bank. Installing a regression selects
companion charts by their combined prediction coverage on the archive. The bank
never grows; a one-chart guide has no companion. The corrected proposal combines
incident factor charts by common component index, not their Cartesian product.
Guide replacement clears the affected geometry caches.

This passive guide learning buys **no additional likelihood evaluations**.
The separate independence guide described below uses paid finite differences.
Initial probes and all proposals are charged as usual. Finite memory
can forget rare regions; visited coverage cannot establish unseen-mode coverage
or containment of future kernels.

## Local transition selection

`src/controllers.cpp` considers Metropolis, slice dimensions `1..d`, and an
eight-candidate independence-resampling transition for each random-effect level.
Slice subsets are uniform in whitened coordinates; every rejected bracket is
charged. One method per level is held throughout a learning window and shared
across chains. Diagnostic method indices are `0`, `1..d`, and `d+1` respectively.

The batched transition draws eight independent candidates from a Student-t
mixture and resamples them together with the incumbent using exact target/proposal
weights. The mixture includes its component determinants. Conditional on the
other levels and the Huang–Wand auxiliaries, its distribution is independent of
the incumbent. Ordinary sweeps condition on covariance; periodic collapsed
refreshes integrate it out. Each sweep restores covariance before transport.

Only factors touched by selected independence updates receive fresh quadratic
charts at window boundaries. These charts belong to a separate guide; the
passively validated guide still serves ordinary Metropolis, slice and global
transport. Shared-factor refresh costs are divided among the selecting levels
and included in their next-window rewards. All evaluations enter total cost once.
Frozen mode refreshes every factor with positive independence probability at the
end of warm-up, then holds both guides fixed. Refreshes at completed window
boundaries prepare the next window even when the requested run ends there, so
checkpoint continuation follows the same trajectory.

Predictor projections supply linear, squared and cross-product features.
First-window whitening and feature scales remain fixed, making rewards
comparable across windows. Displacements at lags 1, 4 and 16, divided by lag,
penalize reflection without exploration. A lower feature quantile supplies the
mixing proxy, divided by actual likelihood-row cost. Global sweep costs are
allocated by factor incidence.

Each chain has its own log reward. Their average is **one observation per
window**, and uncertainty comes from variation between window averages.
Shared conditions are not counted as independent chain replicates.

Within each random term, an empirical-Bayes inverse-chi-square model pools
within-method residual variances across levels and methods. Mean differences
do not enter the variance fit. Residual marginal likelihood learns pooling
strength and scale, including the common-variance boundary. With insufficient
replication, pooled/local variances supply provisional uncertainty.

Each level/method's mean follows a scalar random walk. A term-wide drift
fraction `h` is fitted by innovation marginal likelihood, including `h=0`
(stationary rewards) and `h=1` (no observation noise). Its fitted cell variance
multiplies process variance `h` per window and observation variance `1-h`.
Flat initial means consume the first observation without residual evidence.
Positive drift increases uncertainty when a tried method is not observed.

Student-t draws of latent current means first select a slice dimension. A fresh
draw then compares that dimension against Metropolis and batched independence.
This prevents the number of slice dimensions from giving slice more chances to
win. Inverse-window-count exploration assigns equal mass to the three families,
then divides slice's mass among dimensions. This learns slice dimension and usage
without equating eventual slice acceptance with efficiency. No method is
permanently rejected. Historical `scores` and filtered `current_scores` are
computed from the same saved window observations; no duplicate running-moment
state is stored.

This reward is a movement proxy, **not posterior ESS**. It can miss variance
allocation between crossed terms and cannot perfectly attribute whole-window
movement to one local method. Adjacent windows are dependent and hyperparameters
are plug-in estimates. Winner frequencies are not probabilities of optimal ESS;
retained effect and covariance diagnostics remain essential.

## Schedule and guarantees

The first window spans 64 sweeps. After `j` completed windows, its length is
`64 + j + U{0,...,floor(sqrt(64+j))}`. The slowly growing randomized schedule
keeps adapting during short runs while eventually reducing update frequency.
Online mode also continues diminishing-gain Metropolis scale and covariance
Hamiltonian step-size adaptation, plus rolling scalar-coordinate allocation.
During warm-up, scales use pooled acceptance after each sweep. During retention,
all tuning stays fixed within a window. Native chains execute that window
independently in the shared thread pool, then join to replay paid proposal pairs
and pool the window's observations. Candidate and factor parallelism within each
chain still uses the same pool, capped at `cores`.

At a completed window, proposal scales receive one adjustment from mean
acceptance, in logit coordinates for Metropolis and log coordinates for HMC.
The gain is `3 * (j + 1)^(-0.6)`, where `j` counts completed learning windows,
including warm-up. The multiplier was selected from the recorded experiments.
Only Metropolis windows tune local Metropolis scales. Using the window clock
also bounds late adjustments to rarely selected methods; warm-up retains its
per-method visit clock. Checkpoint and requested output boundaries never trigger
tuning. Partial-window sums are saved and continued.

When the compiled design has likelihood-invariant shifts between random terms,
each sweep adds eight existing structural/covariance Gibbs scans before global
transport. These redistribute variation between the coupled terms without
likelihood evaluations. Nested models without these shifts keep the original
schedule. Covariance has already been restored after all collapsed updates before
these scans begin.

For fixed guides, methods and tuning, the likelihood-corrected transitions
preserve the declared target. This does **not** prove convergence of the
history-dependent online process. Containment or comparable adaptive-chain
conditions have not been established for arbitrary supplied likelihoods.
Scalar tuning increments decrease, but guide replacements and learned allocation
probabilities can still change substantially at window boundaries. Increasing
window lengths reduce their frequency. This removes feedback between chains
within a window; it does not establish a reduction in posterior bias.
Warm-up-only mode freezes the learned mixture and tuning before retention.
It draws a method from that fixed mixture each sweep; online mode holds the
method through its attribution window. Comparisons between modes therefore
include a cadence difference.

The memory bounds, feature family, reward lags/quantile, first-window whitening,
eight independence candidates, eight structural scans, 256 uncertainty draws and
initial window length remain design choices. Numeric
bounds and Metropolis/HMC acceptance targets also remain. Learning these choices
recursively would add another controller without current supporting evidence.

## Reporting and continuation

`result.mechanism_diagnostics` reports guide promotions, window boundaries,
method probabilities, historical/current scores, fitted drift/variance prior,
and production usage/rows. Reported uncertainty is the Student-t **scale**, not
its standard deviation. A null variance prior means insufficient residual
information; null prior degrees denote the common-variance limit.

Version-6 checkpoints retain both guides, both controller RNGs, partial windows, guide buffers,
shadow candidates, archive coordinates, window-average rewards and tuning.
Reward history storage is linear in levels times completed windows. Extending
an online run continues its trajectory; ending a requested horizon does not
finalize or reset learning. Resume cache checks are charged separately.

See [BENCHMARKS.md](BENCHMARKS.md) for measured results and the frozen experiment
records, including the primary-source reviews that motivated the controller.
