# Adaptive guides and local transitions

`sample_mcmc(..., warmup=500, adapt=4096)` learns during
discarded warmup and adaptation, with those counts as upper bounds.
Ordinary sweeps try an independent mixture proposal for each local block,
with full-block mapped slice as fallback. Calibration can also allocate
sweeps to local Hamiltonian proposals. Learning uses discarded states,
likelihood values and, when available, gradients. The guides, maps,
step sizes and allocations stay fixed throughout retained sampling.

For models with only fixed effects, warmup uses guided Metropolis updates
for each block. The coefficient draws train the triangular shear, power
transformation and Student reference on the same schedule used for random
effects. Generalized elliptical slice sampling then updates each block in
mapped coordinates. Its residual includes the likelihood, Gaussian
coefficient prior and inverse-map Jacobian.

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
differences. Bayesian-bootstrap weights select a chart. Candidates remain
eligible at each review. GCV and bootstrap scores are heuristics based on
dependent observations. Evaluate ESS separately on retained draws.

A separate archive preserves visited geometry. Pair midpoints and unoriented
directions use fixed first-window median/MAD scales and bounded arctangent
coordinates. Greedy max-min compression retains up to 256 coverage witnesses;
its largest distance matrix is 512 by 512 per factor at a learning update.
Duplicate points count once. The archive is used for proposal training.

Promoting an existing chart preserves the bank. Installing a regression selects
companion charts by their combined prediction coverage on the archive. The bank
never grows; a one-chart guide has no companion. The corrected proposal combines
incident factor charts by common component index, not their Cartesian product.
Guide replacement clears the affected geometry caches.
The final learning window can select an existing shadow but does not fit another.

Guide learning reuses likelihood values from proposals. The independence
guide below uses additional likelihood evaluations for finite differences.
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
the incumbent. Each random-effects term learns how often to integrate covariance out.
Intervening sweeps condition on covariance and can update levels in parallel.
Both restore covariance before transport.

Only factors touched by selected independence updates receive fresh quadratic
charts at window boundaries. These charts belong to a separate guide; the
passively validated guide serves ordinary Metropolis, slice and global
transport. Shared-factor refresh costs are divided among the selecting levels
and included in their next-window rewards. All evaluations enter total cost once.
The final warmup boundary does not refresh independence charts because later
phases use mapped slice. Mechanism selection, reward collection and scoring stop
at that boundary. Training traces, feature projections and window observations
are released along with the warmup independence guide. Compact scores
remain for reporting.

Predictor projections supply linear, squared and cross-product features.
First-window whitening and feature scales remain fixed, making rewards
comparable across windows. Displacements at lags 1, 4 and 16, divided by lag,
penalize reflection without exploration. A lower feature quantile supplies the
mixing proxy, divided by actual likelihood-row cost. Global sweep costs are
allocated by factor incidence.

Each chain has its own log reward. Their average is **one observation per
window**, and uncertainty comes from variation between window averages.
Shared conditions are not counted as independent chain replicates.

Within each random-effects term, an empirical-Bayes inverse-chi-square model pools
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
then divides slice's mass among dimensions. Every method remains eligible in later windows.
Historical `scores` and filtered `current_scores` use the same window data.

The reward measures movement during a window. It can miss slow changes
in how variation is divided between crossed terms. Several updates affect
each window, so the contribution of one local method is uncertain.
Adjacent windows are dependent and the hyperparameters are plug-in estimates.
Assess posterior ESS separately for effects and covariance parameters.

## Local maps

`src/local_transport.cpp` fits one map per level and likelihood block
from discarded coefficient states. Each state stores fixed coefficients,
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

### Warmup

Warmup readiness is checked at window boundaries after 128 sweeps. It uses
up to 512 recent states and covers fixed effects, random effects and
every covariance coordinate. Two consecutive windows with maximum rank-normalized
split Rhat below 1.2 and minimum bulk ESS of at least `2 * (d + 1)` qualify,
where `d` is the largest fixed-block or local-update dimension.

When no adaptation phase follows, warmup uses the stricter readiness diagnostic.
This requires Rhat below 1.1, bulk and folded ESS of at least `12 * (d + 1)`,
and a maximum change below 0.15 in log scales, normalized Cholesky loadings
and proposal frequencies.

### Adaptation

BYOM fits local maps at the end of warmup and halfway to the first review
from up to 512 recent states per chain. With `adapt >= 500`, reviews start
at 252 sweeps and recur at 50% extensions (378, 567, 850, …). BYOM also
reviews at the cap if at least 16 training states per chain are available.
It stores up to 4,096 per chain, doubling the thinning stride when full.
A separate rolling window supplies maximum rank-normalized split Rhat
over the most recent 128 to 512 adaptation sweeps.

**Guide reviews.** The first two thirds of the history train a quadratic
likelihood guide and two alternatives using half that span each. All three
predict the same subsequent likelihood differences across times and chains.
For each of four held-out blocks, the other three determine how much to
blend each candidate with the current guide. A separate comparison fits
Student densities to population coordinates on the middle half of the
history or either half of that interval, scoring them on the final quarter.

Each gain is the long fit's average advantage over the better short fit
per block, minus one standard error across blocks. Replacing the current
guide requires a positive gain against that guide. This can happen even
when the shorter fits predict equally well. BYOM then refits local maps
once using the selected guide.

Two successive reviews without a positive gain normally end adaptation.
For models with random effects, if maximum Rhat still exceeds 1.1 and
at least 128 sweeps remain, BYOM can try the sampling moves early.
It first requires a full 512-sweep window. At the first qualifying review
it calibrates the moves and starts a fresh history. Otherwise calibration
runs at the end.

**Proposal reviews.** If calibration selects local Hamiltonian or learned
joint transport moves, BYOM can refine them within the remaining adaptation
budget. Only target-temperature states train replacements. The most recent
quarter of this history, restricted to states since the preceding review,
is held out. The current and refitted proposals start at the same held-out
states with matched random numbers. For expected squared movement `m` and
training variance `v`, the local score is `log(1 + m/v)`. Joint comparisons
account for attempt frequency and emphasize population directions where
chains disagree.
Only improvements exceeding one standard error replace a proposal.

Refinement ends when maximum Rhat falls to 1.1 or below, two successive
proposal reviews find no improvement, or `adapt` is reached. Without an
active proposal to refit, adaptation ends at calibration. Neither the requested retained
draw count nor its diagnostic targets affect these decisions.

### Tuning windows

The first window spans 64 sweeps. After `j` completed windows, its length is
`64 + j + U{0,...,floor(sqrt(64+j))}`. The slowly growing randomized schedule
has its own seeded random stream, independent of mechanism selection, and sets
the windows up to calibration. During warmup, local scales use pooled acceptance
after each sweep. Population transport geometry and coordinate steps are updated
only at window boundaries, using a robust fit to population draws and
pooled coordinate acceptance. While learning guides, native chains replay
proposal pairs in a fixed order after each sweep. Map refits can
split a window without resetting its partial sums. Candidate and factor parallelism
within each chain uses the same pool, capped at `cores`.

At a completed window, proposal scales receive one adjustment from mean
acceptance, in logit coordinates for Metropolis and log coordinates for HMC.
The gain is `3 * (j + 1)^(-0.6)`, where `j` counts completed learning windows,
including warm-up. The multiplier was selected from the recorded experiments.
Only Metropolis windows tune local Metropolis scales. After warmup,
window adjustments affect fixed proposals and HMC. Warmup retains its
per-method visit clock. Calibration finalizes any partial tuning window.
Checkpoint and requested output boundaries do not trigger tuning; partial-window
sums are saved and continued.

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

While tuning, one pass visits every coordinate in the scan. The allocation
prices a scan at twice that cost because calibration, refinement and retention
use two passes.
For each random-effects term, accepted joint displacement and the net displacement of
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

A separate pilot can select a direction involving two coefficients.
Pairs of 64-sweep windows compare the sampler with and without these
directional moves, reversing the order in successive pairs. The change in
bulk ESS per likelihood row adjusts the odds of attempting the moves.
This comparison affects their frequency only. It has no role in deciding
when to end adaptation.

When the compiled design has likelihood-invariant shifts between random-effects terms,
each sweep adds eight structural and covariance Gibbs scans before global
transport. These redistribute variation between the coupled terms without
likelihood evaluations. These scans follow the covariance draw at the end
of a collapsed update.

Calibration fixes scalar-coordinate probabilities and releases guide pairs,
archives and unused shadows. All remaining training states are released
before retention. Chains share read-only geometry. Local Hamiltonian sweeps
can group endpoint evaluations across chains.

## Local Hamiltonian proposals

For a combined coefficient vector $a=m+u$, write $g=\Sigma^{-1}u$.
Under the joint posterior, integration by parts gives
$E[\nabla\log L]=E[g]$ and
$\operatorname{Cov}(\nabla\log L,a)=\operatorname{Cov}(g,a)-I$
when the boundary terms vanish. Discarded draws estimate these moments.
The Gaussian prior at the current population state supplies exact conditional
precision. The fit keeps positive likelihood curvature and estimates the
remaining log likelihood from cached values using penalized, piecewise bilinear
surfaces in pairs of coefficient directions.

In whitened block coordinates, eight symmetric steps alternate Gaussian
Hamiltonian rotations and kicks from the fitted residual. A purely quadratic
fit needs only one rotation. A momentum reversal
makes the volume-preserving proposal an involution. Its Metropolis ratio uses
the true endpoint log likelihood, the Gaussian prior difference and the change
in kinetic energy. Each affected factor scores one new row per chain.
Centered population means and covariances then use antithetic Gaussian and
Bartlett updates. Ordinary sweeps retain opportunities to move every block.

For terms with one block per level, BYOM can also fit a force from native
likelihood gradients after a volume-preserving quadratic change of coordinates.
Training uses up to 128 discarded states per chain. A shared factor is
differentiated once and its gradient projected through each term's design.

Calibration and proposal reviews replay local moves at up to eight saved
sweeps, keeping all chains. Each squared displacement is weighted by its
Metropolis acceptance probability. Calibration compares five trajectory
lengths separated by successive halvings. Each level's mixture weights
maximize average log movement across coordinates and pilot contexts, with
one uniform pseudo-observation. The gradient fit replaces the value fit
when the gain in log movement exceeds one standard error across levels.

Two discarded runs from the same state compare ordinary and Hamiltonian
sweeps at approximately equal likelihood cost. Their length in sweeps is
the square root of the number of stored chain states, capped at the number
of adaptation sweeps completed. Movement in population means, covariances
and combined coefficients at several lags determines the allocation.
With values alone, a selected Hamiltonian proposal reuses pilot states and
cached likelihoods for a further force fit, keeping the calibrated durations.

## Reporting and continuation

Each ordinary hierarchical sweep contributes its four Gibbs states after
the local updates and its final state, with weight 1/5 each. At each of these
points all collapsed covariances have been redrawn. In a sweep with `k` local
Hamiltonian updates, the first `k - 1` corrected states and the final state
after any exchanges each receive weight `1/k`. Rejections keep the current
state. Only the target replica contributes. The sampler accumulates coefficient
and covariance means online and stores one endpoint per sweep for diagnostics
and draws.

`fit$mechanism_diagnostics` reports guide promotions, window boundaries,
method probabilities, warmup scores and retained usage. The reported
uncertainty is the Student-t scale. `fit$fixed_frequency` gives the frozen
fraction of opportunities for each fixed block. `fit$fixed_acceptance`
counts proposals actually attempted.
`fit$learning$warmup$history` records readiness checks.
`fit$learning$adapt$reviews` records Rhat, gains and decisions.
`improving` indicates a positive gain and `refitted` indicates a replacement.
`fit$learning$adapt$activated` gives the sweep when BYOM switched to the
sampling moves, or zero if it waited until the end of adaptation.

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

## Collapsed and conditional sweeps

Each Huang–Wand term starts with an equal allocation. Until calibration,
measure each local sweep's changes in fitted coefficient locations, empirical
means and covariances across levels, and coefficients for each level. The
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
