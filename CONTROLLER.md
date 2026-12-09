# Adaptive guides and local transitions

`sample_mcmc(..., warmup=500, adapt=4096)` learns during
discarded warmup and adaptation, with those counts as upper bounds.
Retained sampling uses frozen guides, maps,
step sizes and coordinate probabilities. Local updates try independent mixture
proposals with full-block mapped slice as fallback.
All learning uses the compiled graph, paid likelihood values and trajectories.
There are no benchmark labels, likelihood derivatives or dense covariances
across participants.

Models without random effects use the same construction and learning phases.
Warmup uses guided fixed-block Metropolis updates. The saved coefficient draws
then fit the existing triangular shear, power warp and robust Student reference.
Adaptation refits this map every 125 sweeps; sampling freezes it. Each fixed block
uses generalized elliptical slice sampling in mapped coordinates, with the true
likelihood, Gaussian coefficient prior and inverse-map Jacobian in its residual.
No population covariance or hierarchy updates are needed. Native chains use the
same parallel executor as hierarchical fits.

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
The final learning window can select an existing shadow but does not fit another.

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
the incumbent. Each random term learns how often to integrate covariance out.
Intervening sweeps condition on covariance and can update levels in parallel.
Both restore covariance before transport.

Only factors touched by selected independence updates receive fresh quadratic
charts at window boundaries. These charts belong to a separate guide; the
passively validated guide still serves ordinary Metropolis, slice and global
transport. Shared-factor refresh costs are divided among the selecting levels
and included in their next-window rewards. All evaluations enter total cost once.
The final warmup boundary does not refresh independence charts because later
phases use mapped slice. Mechanism selection, reward collection and scoring stop
at that boundary. Training traces, feature projections and window observations
are released; compact scores remain for reporting. Adaptation and retention use
full-block mapped slice directly, and the warmup independence guide is discarded.
The selected likelihood guide is held fixed throughout retained sampling.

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
and predictor contributions. Three guided references have 30 degrees of freedom;
one uses the powered coordinates, one stays in the shear coordinates, and one
uses the original affine coordinates.
Their means and scales use the frozen likelihood quadratic and current held
conditional prior, with residual calibration from discarded states. Contiguous
folds select regression regularization and estimate the four mixture weights
without likelihood calls. Context columns constant to floating-point precision
are omitted during regression fitting.

Maps are fitted at the end of warmup and every 125 adaptation sweeps.
The ordinary readiness checks can end adaptation after two stable windows.
The first cost review follows the first opportunity to compare the directional
move with an ordinary window (378 sweeps for adaptation limits of 500 or more).
Further reviews are spaced 50% farther into adaptation, with a final opportunity
at the cap. The history thins by a factor of two whenever it reaches the number
of requested retained sweeps. It is released before sampling.

Let $H$ be the requested number of retained sweeps, $a$ the completed adaptation
sweeps and $w$ the span of the recent diagnostic. The first review compares
$\tfrac12\log(1+(\widehat R^2-1)_+ w/H)$ with $\log(1+a/(2H))$.
The first quantity projects excess between-chain variance under inverse-length
decay. The second prices another half-window at the running average sweep cost.
If the projected disagreement is small, ordinary readiness checks continue.

At a substantive review, BYOM fits quadratic charts on the first third and
first two thirds of the recorded states. It compares both with the incumbent
on the final third, using pairs across times and chains and estimating the
blending weight outside each of four scored blocks. An improved long-window
chart replaces the incumbent. Whether to buy more adaptation depends on the
gain of the long over the short fit, a held-out score for population location
and spread, and, if needed, a replay of local Hamiltonian moves. The estimate
adds one block standard error to the mean gain. A review can adopt a chart
and finish adaptation at the same time.

Each mapped update draws a slice height and first tries an independent mixture
proposal. If that proposal falls outside the slice, it selects a component from
its responsibilities at the incumbent. Matching the selected Student radius to
a Gaussian radial quantile gives coordinates for full-block elliptical slice at
the same height. The residual uses the true likelihood and conditional prior
divided by the complete normalized mixture in common affine coordinates, including
the power Jacobians for both powered components. The radial Jacobian cancels with
the selected reference density; the constant affine Jacobian also cancels.
Recomputing references from held variables is part of the fixed kernel; it does
not update fitted coefficients, powers or mixture weights.

## Schedule

Warmup and adaptation can finish at a complete learning-window boundary, starting
after 128 sweeps. The readiness calculation reuses up to 512 recent coefficient
states, including fixed effects, individual deviations and every covariance
coordinate. Rank-normalized split Rhat includes folding to detect differences in
dispersion. Bulk ESS measures the information available for fitting. No new
likelihood values are requested. Coordinates are checked in the shared thread pool.

Let `d` be the largest fixed-block or local-update dimension. Initial warmup
requires maximum Rhat below 1.2 and minimum ESS at least `2 * (d + 1)`.
This is enough to start map learning; adaptation has the stronger requirements
of Rhat below 1.1 and ESS at least `12 * (d + 1)` for both location and absolute
deviations from the pooled median. The latter checks exploration of spread;
coordinates that never move prevent early stopping. Fixed proposal scales,
transport step sizes and the population metric's Cholesky diagonal
must change by less than 0.15 in log units between windows. Normalized Cholesky
loadings and proposal frequencies must change by less than 0.15.
Both phases require two consecutive qualifying windows. If no adaptation phase
will follow, warmup uses the stronger criterion too.

These are fitting-precision tolerances, selected in the recorded experiments,
not retained-sample convergence thresholds. The effective-sample requirement
grows with local dimension rather than the number of participants. All sampled
coordinates enter the maxima and minima, so slow levels cannot disappear into
an average. Warmup can end while its step sizes are still changing because the
following adaptation phase continues tuning them. No readiness checks or learning
run during retained sampling. The requested retained horizon is unchanged.

The first window spans 64 sweeps. After `j` completed windows, its length is
`64 + j + U{0,...,floor(sqrt(64+j))}`. The slowly growing randomized schedule
has its own seeded random stream, independent of mechanism selection, and sets
the discarded learning windows. During warmup, local scales use pooled acceptance
after each sweep. Population transport geometry and coordinate steps are updated
only at window boundaries, using a robust fit to paid population draws and
pooled coordinate acceptance. During adaptation, native chains execute each window independently,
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

Guide fitting, map refits, scale tuning, covariance-coordinate allocation and
population-proposal frequency learning continue during adaptation. None uses
the stopped mechanism-reward controller to schedule its windows.

Fixed population-mean proposals also learn their frequency in these windows.
The measured locations are `(X'X)^+ X'(X beta + Z b)`, using the compiled designs
and a pseudoinverse for redundant columns. Centered hierarchy moves preserve
these locations. For each coordinate, the learner divides squared accepted fixed
jumps by that block's likelihood rows, and the net squared movement of the other
updates by their rows. Posterior variance scaling cancels in their ratio.
Both rates use window averages with gain `(j + 1)^(-0.6)`, starting at `j = 1`.
The block's target frequency is the largest `fixed_rate / (fixed_rate + other_rate)`
among its coordinates. Its frequency starts at one and approaches this target
with the same gain. A block can therefore remain frequent because it serves one
direction well. If neither rate contains movement evidence, its frequency is unchanged.

The learned frequency is the fraction of opportunities in the existing block
rotation. At opportunity `n`, the proposal runs when
`floor((n + 1) * frequency) > floor(n * frequency)`. This spreads updates evenly
without random draws or synchronization between chains. Blocks without a
certified centered alternative retain their regular updates. Frequencies freeze
before retention, and movement measurement stops. The resulting deterministic
composition of corrected kernels and identity steps preserves the target.

Surrogate Hamiltonian covariance moves run every two sweeps, with
three cheap leapfrog steps and one true-likelihood endpoint correction. Joint
population/effect coordinate moves supplement them. Their allocation measures
the fitted coefficient means and empirical covariance across levels, alongside
the fitted locations above. Thus Gibbs recentering or covariance draws that
leave fitted coefficients unchanged receive no movement credit.

For each random term, accepted joint displacement and the net displacement of
an ordinary sweep have separate squared-movement rates per likelihood row.
The ordinary sweep excludes all supplementary coordinate moves, including their
costs. Window averaging uses the same decreasing gain as fixed-proposal allocation.
The proposed likelihood share maximizes the geometric mean of the directional
rates of the mixture. The shared feature scales cancel, and a scalar concave
optimization requires no likelihood calls.

Rank-normalized split Rhat for the term's population coordinates supplies an
exploration weight `d = 1 - 1 / max(1, Rhat)^2`, using the same recent history as
metric fitting. A proposed share `w` becomes `1 - (1-w)(1-d)`. Thus persistent
chain disagreement increases coordinate work even when short-term movement is
unimpressive. Measured costs convert the share to a frequency, at most one per
sweep. Frequency starts at one eighth and approaches the window target without
an exclusion threshold. Step sizes and frequencies freeze before sampling.
Allocation and disagreement measurements stop at that boundary.

When the compiled design has likelihood-invariant shifts between random terms,
each sweep adds eight existing structural/covariance Gibbs scans before global
transport. These redistribute variation between the coupled terms without
likelihood evaluations. Nested models without these shifts keep the original
schedule. Covariance has already been restored after all collapsed updates before
these scans begin.

Before retention, the last window is finalized, scalar-coordinate probabilities
are fixed, proposal observation stops, and fitting history is released, including
guide pairs, archives and unused shadows. Retained
chains use the fixed mapped transition without drawing controller methods. They share
read-only geometry. Local Hamiltonian sweeps can group endpoint evaluations across chains. The fixed
likelihood-corrected transitions preserve the declared target.

The memory bounds, feature family, reward lags/quantile, first-window whitening,
eight independence candidates, eight structural scans, 256 uncertainty draws and
initial window length remain design choices. Numeric
bounds and Metropolis/HMC acceptance targets also remain. Learning these choices
recursively would add another controller without current supporting evidence.

## Local Hamiltonian proposals

For an individual coefficient vector $a=m+u$, write $g=\Sigma^{-1}u$.
Under the joint posterior, integration by parts gives
$E[\nabla\log L]=E[g]$ and
$\operatorname{Cov}(\nabla\log L,a)=\operatorname{Cov}(g,a)-I$
when the boundary terms vanish. Discarded draws estimate these moments.
The Gaussian prior at the current population state supplies exact conditional
precision. The fit keeps positive likelihood curvature and estimates the
remaining log likelihood from cached values using penalized, piecewise bilinear
surfaces in pairs of coefficient directions.

In whitened block coordinates, eight symmetric steps alternate Gaussian
Hamiltonian rotations and kicks from the fitted residual. A momentum reversal
makes the volume-preserving proposal an involution. Its Metropolis ratio uses
the true endpoint log likelihood, the Gaussian prior difference and the change
in kinetic energy. Each affected factor scores one new row per chain.
Centered population means and covariances then use antithetic Gaussian and
Bartlett updates. Ordinary sweeps retain opportunities to move every block.

Discarded states and common random numbers compare five dyadic trajectory
lengths separately for each random level. Each squared proposal displacement is
weighted by its Metropolis acceptance probability. The mixture weights maximize
average log movement across coordinates and pilot contexts, with one uniform
pseudo-observation. Two short discarded trajectories then compare ordinary and
Hamiltonian sweeps on changes in population means, covariances and individual
coefficients at several lags, at approximately equal likelihood cost. If the
Hamiltonian move is selected, its discarded pilot states and cached likelihoods
join the original training data for one final force fit. This needs no further
likelihood calls. Sampling freezes the forces, durations and allocation.

## Reporting and continuation

`result.mechanism_diagnostics` reports guide promotions, window boundaries,
method probabilities, historical/current scores, fitted drift,
and production usage/rows. Scores describe warmup only; `warmup_windows` counts
those scoring windows, while `windows` counts all warmup and adaptation windows.
Production probabilities identify the fixed mapped transition.
Reported uncertainty is the Student-t **scale**, not
its standard deviation.
`result.fixed_frequency` gives the frozen fraction of opportunities for each
fixed block; `fixed_acceptance` counts proposals actually attempted.
`result.learning` gives actual and maximum warmup/adaptation lengths, whether
each stopped early, readiness histories and time spent checking readiness.

Native checkpoints retain the active guides, separate RNGs for guides, mechanisms
and scheduling, partial windows, guide buffers, shadow candidates, archive
coordinates and tuning. They also store fitted local maps, their cached geometry,
the adaptation counter, proposal-allocation statistics and the bounded
coefficient history while learning is unfinished. Mechanism window-average
rewards, feature state and the independence guide are retained only while warmup
is unfinished. Construction populations and bootstrap samples are released when
initialization finishes. Guide fitting buffers are released before retention;
their diagnostic counts remain.
Saved shear coefficients, powers, references and mixture weights are restored directly.
Warmup reward history storage is linear in levels times completed warmup windows.
Extending a retained run continues the same frozen transition and RNG streams.
Resume cache checks are charged separately.

See [BENCHMARKS.md](BENCHMARKS.md) for measured results and the frozen experiment
records, including the primary-source reviews that motivated the controller.

## Collapsed and conditional sweeps

Each random term starts with an equal allocation. During discarded phases,
measure each local sweep's changes in fitted coefficient locations, empirical
means and covariances across levels, and individual coefficients. Individual
squared changes are averaged across levels separately for each coefficient.
Measurements bracket only that term's local sweep. Covariance draws and later
population transports receive no credit for these changes.

At learning-window boundaries, average directional squared movement per
likelihood row with gain `(window + 1)^(-0.6)`. Choose the likelihood-budget
share maximizing the geometric mean of the two kernels' directional rates,
then convert it to a sweep frequency using their measured costs. Apply the same
decreasing gain to the frequency. Neither kernel is permanently excluded by a
performance cutoff. Map fitting uses both conditional priors in the learned
proportions. The resulting allocation is reported as `collapsed_frequency` in
`transport_diagnostics`, alongside retained counts per chain for both kinds of sweep.

The retained schedule is deterministic and state-independent, using the same
frequency rule as fixed and joint-coordinate proposals. Every collapsed sweep
restores covariance before another update conditions on it, as required for
[partially collapsed Gibbs sampling](https://www.ma.imperial.ac.uk/~dvandyk/Research/08-jasa-pcg.pdf).
The movement objective is a finite-feature mixing proxy, related to the
Dirichlet-form objectives used in [adaptive Gibbs sampling](https://arxiv.org/abs/1801.09299).
All allocation learning ends before retained sampling.
