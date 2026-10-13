# Adaptive guides and local transitions

`sample_mcmc(..., warmup=500, adapt=1000, refit_every=125)` learns during
discarded warmup and adaptation. Retained sampling uses frozen guides, maps,
step sizes and coordinate probabilities. Local updates try independent mixture
proposals with full-block mapped slice as fallback.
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

## Warmup transition selection

During warmup, `src/controllers.cpp` considers Metropolis, slice dimensions `1..d`, and an
eight-candidate independence-resampling transition for each random-effect level.
Slice subsets are uniform in whitened coordinates; every rejected bracket is
charged. One method per level is held throughout a learning window and shared
across chains. Diagnostic method indices are `0`, `1..d`, and `d+1` respectively.

The batched transition draws eight independent candidates from a Student-t
mixture and resamples them together with the incumbent using exact target/proposal
weights. The mixture includes its component determinants. Conditional on the
other levels and the Huang–Wand auxiliaries, its distribution is independent of
the incumbent. Sweeps integrate covariance out every `collapsed_every` iterations,
defaulting to every iteration. This replaces the conditional sweep when due;
intervening sweeps condition on covariance. Both restore covariance before transport.

Only factors touched by selected independence updates receive fresh quadratic
charts at window boundaries. These charts belong to a separate guide; the
passively validated guide still serves ordinary Metropolis, slice and global
transport. Shared-factor refresh costs are divided among the selecting levels
and included in their next-window rewards. All evaluations enter total cost once.
At the end of warmup, every factor with positive independence probability is
refreshed. Discarded adaptation retains the controller's window records and
schedule, while full-block mapped slice overrides its method choices. Both guides
are held fixed throughout retained sampling.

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

## Local maps

`src/local_transport.cpp` fits one map per random level and likelihood block
from up to 512 recent coefficient states per chain. Each state stores fixed coefficients,
random coefficients and covariance coordinates; required predictor rows are
reconstructed during fitting. Triangular polynomial shifts remove fitted linear
or quadratic relationships after affine scaling. Their inverse reverses the
shifts, and their Jacobian determinant is one.

The learned Student-t reference has five degrees of freedom and uses coordinatewise
Yeo–Johnson powers of the shear coordinates. Its mean can regress on held hierarchy
and predictor contributions. Two guided references have 30 degrees of freedom;
one uses the powered coordinates and the other stays in the shear coordinates.
Their means and scales use the frozen likelihood quadratic and current held
conditional prior, with residual calibration from discarded states. Contiguous
folds select regression regularization and estimate the three mixture weights
without likelihood calls. Context columns constant to floating-point precision
are omitted during regression fitting.

Maps are fitted at the end of warmup and every `refit_every` adaptation sweeps
before the final boundary. Defaults give refits every 125 sweeps through sweep
875 of 1,000 discarded sweeps. Zero keeps the initial map. Guide updates and
step-size tuning continue during this phase. There is no final refit and no fitting
during retention.

Each mapped update draws a slice height and first tries an independent mixture
proposal. If that proposal falls outside the slice, it selects a component from
its responsibilities at the incumbent. Matching the selected Student radius to
a Gaussian radial quantile gives coordinates for full-block elliptical slice at
the same height. The residual uses the true likelihood and conditional prior
divided by the complete normalized mixture in common shear coordinates, including
the power Jacobians for both powered components. The radial Jacobian cancels with
the selected reference density; the constant affine Jacobian also cancels.
Recomputing references from held variables is part of the fixed kernel; it does
not update fitted coefficients, powers or mixture weights.

## Schedule

The first window spans 64 sweeps. After `j` completed windows, its length is
`64 + j + U{0,...,floor(sqrt(64+j))}`. The slowly growing randomized schedule
sets the discarded learning windows. During warmup, scales use pooled acceptance
after each sweep. During adaptation, native chains execute each window independently,
then join to replay paid proposal pairs and pool its observations. Map refits can
split a window without resetting its partial sums. Candidate and factor parallelism
within each chain uses the same pool, capped at `cores`.

At a completed window, proposal scales receive one adjustment from mean
acceptance, in logit coordinates for Metropolis and log coordinates for HMC.
The gain is `3 * (j + 1)^(-0.6)`, where `j` counts completed learning windows,
including warm-up. The multiplier was selected from the recorded experiments.
Only Metropolis windows tune local Metropolis scales; adaptation uses full slice,
so its window adjustments affect fixed proposals and HMC. Warmup retains its
per-method visit clock. The end of adaptation finalizes any partial tuning window.
Checkpoint and requested output boundaries do not trigger tuning; partial-window
sums are saved and continued.

When the compiled design has likelihood-invariant shifts between random terms,
each sweep adds eight existing structural/covariance Gibbs scans before global
transport. These redistribute variation between the coupled terms without
likelihood evaluations. Nested models without these shifts keep the original
schedule. Covariance has already been restored after all collapsed updates before
these scans begin.

Before retention, the last window is finalized, scalar-coordinate probabilities
are fixed, proposal observation stops, and fitting history is released. Retained
chains use the fixed mapped transition without drawing controller methods. They share
read-only geometry and join only to collect output or save checkpoints. The fixed
likelihood-corrected transitions preserve the declared target.

The memory bounds, feature family, reward lags/quantile, first-window whitening,
eight independence candidates, eight structural scans, 256 uncertainty draws and
initial window length remain design choices. Numeric
bounds and Metropolis/HMC acceptance targets also remain. Learning these choices
recursively would add another controller without current supporting evidence.

## Reporting and continuation

`result.mechanism_diagnostics` reports guide promotions, window boundaries,
method probabilities, historical/current scores, fitted drift/variance prior,
and production usage/rows. Scores describe the discarded controller history;
production probabilities identify the fixed mapped transition.
Reported uncertainty is the Student-t **scale**, not
its standard deviation. A null variance prior means insufficient residual
information; null prior degrees denote the common-variance limit.

Version-7 checkpoints retain both guides, both controller RNGs, partial windows,
guide buffers, shadow candidates, archive coordinates, window-average rewards
and tuning. They also store fitted local maps, their cached geometry, the
adaptation counter and the bounded coefficient history while learning is unfinished.
Saved shear coefficients, powers, references and mixture weights are restored directly.
Reward history storage is linear in levels times completed learning windows.
Extending a retained run continues the same frozen transition and RNG streams.
Resume cache checks are charged separately.

See [BENCHMARKS.md](BENCHMARKS.md) for measured results and the frozen experiment
records, including the primary-source reviews that motivated the controller.
