# Refining the common sampler, 2026-09-09

The objective is high all-family ESS and low Rhat at few site likelihood rows
and at most 5000 retained iterations per chain. Adaptive spending is a means
of reducing unnecessary work, not an independent reason to retain a mechanism.
Observation-weighted rows and same-site grouping are reported separately.

## Starting evidence and decision

The [paired audit](../output/lmm-refinement-study/paired-audit.json) covers 77
fresh unary summaries and 30 configurations evaluated on both DDM and LNR.
The [headline table](../output/lmm-refinement-study/headline-pairs.json) records
complete stage costs, both seeds where available, six diagnostic families and
the identical archived likelihood callbacks within each benchmark. This is a
zero-query audit of existing evidence.

The strongest replicated common starting point uses four Student likelihood
charts and occasional independent chart jumps, the Gaussian auxiliary scalar
slice every sweep, and supplementary likelihood-marginal covariance HMC every
second sweep. DDM ESS is 297.70/347.15 at 3,412,900 site rows; LNR is
37.21/68.35 at 2,609,764. The cheaper prior-scalar control costs about 12% less
but gives DDM 238.79/149.08 and LNR 42.41/18.87. The combination is a practical
starting point, not a demonstrated uniform winner. V3 remains the DDM cost
comparator: ESS 241.63/158.93 at 2,169,500/1,783,700 site rows. Its LNR result
is 22.79 at 2,679,380 rows. V7's extra repair did not improve overall LNR.

The first refinement addresses an actual confound. Before guide fitting, V3
automatic scheduling already reduces location updates. The same-seed manual
and automatic runs therefore have different entire guide banks. The earlier
prior-scalar and Gaussian-slice/HMC guide banks are bitwise identical. Their
later warm-up dynamics still differ, so identical initial guides do not make
their retained kernels an isolated comparison.

## First experiment: passive allocation under the reference warm-up

This design was chosen before its fresh results. Automatic unpaired warm-up
now runs the complete established manual schedule: cyclic fixed-block updates,
scalar transport each sweep and HMC on even sweeps, with the same initial
diagonal hold, guide fitting, covariance release and scale tuning. The global
allocator observes features and costs without actuating its provisional rates.
At retention it freezes a selected cadence. HMC's cap is one half, and its
clock preserves the manual even-sweep phase. Local refresh is disabled in this
first comparison to isolate the scheduling change.

For a requested joint fixed/term route, reference warm-up alternates the joint
replacement with its ordinary base over fixed-block cycles. The associated
optional fixed move is not also credited under the joint kernel's event key.
This preserves measurements of both replacement and base; it does not claim
bitwise agreement with a manual always-joint trajectory. With several fixed
blocks, individual caps do not impose a whole-sweep manual cost ceiling.

The declared target is unchanged: every retained kernel has its existing
correction and the selected schedule is independent of retained state/history.
Observer calculations require no likelihood calls. All actual warm-up and
endpoint rows are still charged, including the full reference warm-up cost;
this experiment deliberately forgoes V3's warm-up pruning. No claim that the
movement proxy predicts ESS is made.

For a reversible transition and feature f, accepted squared movement estimates
twice its Dirichlet form. A finite feature set need not see the slowest mode,
and adding per-event movements is not the integrated autocorrelation of an
ordered composite sweep. [Chimisov, Latuszynski and Roberts](https://arxiv.org/abs/1801.09299)
give Gaussian-Gibbs spectral results and a broader pseudo-gap method; they do
not validate this transport scheduler. Complementary centered/noncentered
parameterizations motivate retaining the measured combination during discovery
([Papaspiliopoulos, Roberts and Skold](https://arxiv.org/abs/0708.3797)), without
implying that every pass remains necessary during sampling. These are
structural/analytic results, not black-box query-budget guarantees.

The test boundary is exact unpaired warm-up agreement, all-cap unary retained
agreement including HMC phase, paired/base measurement integrity, and checkpoint
continuation. The fresh comparison uses both original seeds, four chains,
warm-up 6000 and retained 5000, with the same flags for DDM and LNR. It reuses
neither fitted proposals nor states. Source, commands and all paid costs are
recorded under `output/lmm-refinement-study/`. No longer continuation will be
used to rescue a weak result.

If preserving discovery retains the stronger LNR behavior but saves DDM work,
the next question is which portion of reference warm-up can safely be pruned.
If the selected retained policy degrades mixing, the next question is the
allocator's prediction under a controlled geometry. These possibilities are
kept separate from adding local repair or changing covariance proposal geometry.

## A / V8: completed two-seed results

The four fresh runs used the same generic flags: Student proposals with four
charts, diagonal warm-up, warm-up scalar selection, auxiliary Gaussian scalar
slice, supplementary marginal HMC, automatic unpaired scheduling and no local
refresh. Each used four chains, 6000 warm-up and 5000 retained iterations. The
source is [source-adaptive-v8.zip](../output/lmm-refinement-study/source-adaptive-v8.zip),
SHA256 `64a190154641a1e35dda932851c22526e413de43ed7f651ddd121edabc58a6c1`.
[Execution](../output/lmm-refinement-study/execution-v8.json) records commands;
[results-v8.json](../output/lmm-refinement-study/results-v8.json) records every
stage, factor and kernel bill, source/data checks, six diagnostic families,
worst named coordinates and matching historical controls. Its collector makes
zero likelihood calls.

| Run / seed suffix | Warm-up site rows | Retained site rows | Total site rows | Total observation rows | Max Rhat | Min bulk ESS |
|---|---:|---:|---:|---:|---:|---:|
| LNR / 05 | 1,254,000 | 1,330,000 | 2,609,764 | 2,172,697,208 | 1.09846 | 37.21 |
| LNR / 06 | 1,254,000 | 1,330,000 | 2,609,764 | 2,172,697,208 | 1.05638 | 68.35 |
| DDM25 / 05 | 1,650,000 | 578,100 | 2,241,000 | 448,200,000 | 1.06608 | 60.80 |
| DDM25 / 06 | 1,650,000 | 1,062,500 | 2,725,400 | 545,080,000 | 1.03516 | 125.64 |

Totals include construction and initialization: 25,688 + 76 site rows per LNR
run and 12,800 + 100 per DDM run. All rows were grouped. Mean rows per same-site
callback were LNR 4.039645 for both seeds and DDM 4.022798/4.018727. Physical
callbacks were LNR 646,038 per seed and DDM 557,075/678,175. Sampler wall times
were LNR 221.76/215.82 seconds and DDM 205.43/235.66 seconds; the two models ran
concurrently within each seed, so these times include contention. The complete
incremental A bill is **10,185,928 site rows, 5,338,674,416 observation rows and
2,527,326 physical callbacks**. Historical controls are not charged again.

Both LNR runs selected the full manual caps: location and scalar each sweep,
HMC every second sweep. Every retained draw array, final state and likelihood
cache, RNG state, predictor moments, tuning/movement record and untimed cost
counter is exactly equal to its historical manual control. This verifies that
the passive observer preserves the reference path when nothing is pruned.
It supplies no LNR improvement: both runs still fail the agreed diagnostics.

DDM seed05 selected location every32 sweeps, scalar every8 and no HMC. It failed
despite the learned proxy declaring the schedule feasible. Seed06 selected
location every8, scalar each sweep and no HMC; it passed, but used 2,725,400
site rows for ESS125.64, compared with matching V3's 1,783,700 rows and ESS158.93.
Seed05 also lost to matching V3: 2,241,000 versus 2,169,500 rows and ESS60.80
versus241.63. Full reference warm-up consumed the savings from cheaper retained
schedules, while the first seed's pruning degraded mixing too far.

**A is unfavorable as an efficiency refinement.** It resolved the warm-up
confound and demonstrated exact all-cap agreement, but produced no gain on LNR
and no improvement over V3 on either DDM seed. Its finite-feature movement
prediction was insufficient to protect the retained DDM diagnostic threshold.
This result concerns the tested passive allocator; it does not prove that all
adaptive schedules or all reduced cadences fail. The next local-proposal
comparison therefore holds the stronger manual global schedule fixed.

## B / V9: conditional residual calibration, chosen before fresh results

Zero-query probes of the controls distinguish three hypotheses. HMC's cheap
integrator is already accurate (mean proxy acceptance about .993); its true
likelihood residual, rather than numerical integration error, limits steps.
A conservative cadence rule based on the final warm-up autocorrelation would
retain the full budget on all four runs. Fitting an unconditional local Student
proposal usually worsens its fit because it loses the dependence on the current
hierarchy. None of these findings justifies paying for a fresh variant of those
particular mechanisms. The probe records and scripts are in the study directory.

Instead, calibrate the existing conditional proposal in its own standardized
coordinates. For the held hierarchy and neighboring effects, let the chart-zero
Gaussian precision be Q=C C^T and its conditional mean be m. Fit a Student_5
reference to z=C^T(u-m), using the first half of the final 512 actual warm-up
states. Its mean b and scale S=.6(.99 Cov(z)+.01 diag(Cov(z))) retain all
coefficient dimensions. The factor .6 converts Student_5 covariance to scale;
the diagonal term regularizes the finite-sample covariance. A machine-precision
floor protects numerical positive definiteness. A rank-deficient likelihood
design is supported because the Gaussian prior makes Q positive definite.

At the current conditional context the resulting normalized density is

    q_cal(u | context) = |C| t_5(C^T(u-m); b, S).

The existing 80% local Student-pCN branch is unchanged. The remaining independent
branch uses q_mix=.5 q_old+.5 q_cal, where q_old is the existing uniform mixture
of four normalized conditional Student charts. The acceptance ratio includes
the true likelihood difference, the full conditional Gaussian-prior difference,
and log q_mix(old)-log q_mix(new). The log density includes both determinant
terms, +log|C| and -log|chol(S)|. Every chart at both endpoints uses the same
held complement. Covariance transports continue to use the original chart zero.

For each level, the fit is enabled only when its fixed 50/50 mixture has a
positive mean log-density gain on **every chain** in the remaining half of
warm-up. Fewer than 128 stored sweeps disable the fit. The validated training
fit is retained unchanged; there is no refit on validation states and no weight
search. This is a proposal-fit heuristic, not an ESS predictor or proof of tail
coverage. It needs no likelihood evaluations or model-specific directions.
The original component supplies a defensive bound: the independent branch's
stationary flow between any pair of points is at least half that of its old
version. This is not a bound on the ESS of the complete ordered sampler.

The target is unchanged, with ordinary exact conditional MH after freezing the
fit. The live context dependence is part of the conditional proposal, not
uncontrolled adaptation. [Parno and Marzouk](https://arxiv.org/abs/1412.5492)
motivate sample-fitted transports with exact Jacobian/MH correction;
[Schär, Habeck and Rudolf](https://proceedings.mlr.press/v235/schar24a.html)
study affine transformations learned from parallel histories. These methods
can fit geometry from samples without target gradients; their algebra does not
require extra target queries, while their base transitions still pay for target
evaluations. They do not establish this particular gate's efficiency or a
5000-iteration guarantee. [Giordani and Kohn](https://arxiv.org/pdf/0801.1864)
retain a fixed heavy-tailed component in adaptive independent MH; our frozen
conditional mixture uses ordinary MH validity, not their continuing-adaptation
theorem. None of these papers supplies a same-site batching gain for this change.

The fresh test holds the strongest manual global schedule fixed: scalar slice
each sweep and HMC every second sweep, four chains, warm-up 6000, retained 5000,
both original seeds on both models. All states and fits are generated from
scratch. Fit/validation add zero likelihood rows; production still evaluates
one endpoint per chain for each local proposal with the existing same-site
batching. Algebra and history storage count toward wall time. Unit tests check
normalized correction independently against SciPy, Gaussian invariance, crossed
held complements and caches, unchanged inactive/local branches, zero-query
fitting, and active calibration resumed across the fit boundary. A separate
boundary comparison confirms identical pre-fit warm-up states and RNGs when
calibration is enabled versus disabled. Fresh benchmark warm-up guide arrays and
costs are compared with the archived controls; their overwritten warm-up
checkpoints do not permit a direct benchmark boundary-state comparison.

## B / V9: completed results

All four fresh runs completed from
[source-conditional-calibration-v1.zip](../output/lmm-refinement-study/source-conditional-calibration-v1.zip),
SHA256 `9f9d1a62dcdb4f17e9e753ee120f9ea49c57e4fcf440e93bfc536be87ab08c7c`.
[Execution](../output/lmm-refinement-study/execution-v9.json) verifies source
files before and after each run. The
[complete B ledger](../output/lmm-refinement-study/results-v9.json) reconciles
all stage, factor and kernel counts and records each site's four held-out
chain scores. Callback/prior-factory source and immutable data match the
historical manual controls. Original guide-component arrays and all untimed
construction, initialization and warm-up costs match exactly for all four runs.

| Run / seed suffix | Active fitted sites | Total site rows | Manual min ESS | B min ESS | B max Rhat |
|---|---:|---:|---:|---:|---:|
| LNR / 05 | 18 / 19 | 2,609,764 | 37.21 | 30.73 | 1.11296 |
| LNR / 06 | 16 / 19 | 2,609,764 | 68.35 | 36.18 | 1.09184 |
| DDM25 / 05 | 22 / 25 | 3,412,900 | 297.70 | 355.50 | 1.01858 |
| DDM25 / 06 | 19 / 25 | 3,412,900 | 347.15 | 308.55 | 1.01471 |

The total site and observation bills equal the manual controls. Each LNR run
costs 2,172,697,208 observation rows: 1,254,000 warm-up site rows, 1,330,000
retained site rows, 25,688 construction rows and 76 initialization rows. Each
DDM run costs 682,580,000 observation rows: 1,650,000 warm-up, 1,750,000 retained,
12,800 construction and 100 initialization site rows. All rows are grouped;
mean rows per same-site callback are 4.039645 for LNR and 4.014940 for DDM.
Physical callbacks are respectively 646,038 and 850,050 per run. Wall times
are LNR 202.04/200.01 seconds and DDM 267.02/267.12 seconds, with the two models
running concurrently within each seed. Fitting performs no additional
likelihood evaluations; its algebra is included in these wall times.

The incremental B bill is **12,045,328 site rows, 5,710,554,416 observation rows
and 2,992,176 physical callbacks**. A and B together cost 22,231,256 site rows
and 11,049,228,832 observation rows across eight fresh runs. Historical controls
and zero-query diagnostics are not recharged in these totals.

B does not improve the common sampler on these two seeds. Both DDM runs pass,
with an ESS gain on seed05 and a loss on seed06; both LNR runs fail and have
lower overall ESS than their respective manual controls. LNR seed05's limiting
family becomes Gaussian hierarchy density (ESS30.73 versus the control's
density ESS100.70); seed06 is limited by the individual `kd6t:t0` coordinate.
The held-out density gate therefore selected many positive-scoring fits without
establishing a whole-chain mixing benefit. Mean local acceptance did improve
modestly on seed05, from .3842 to .4019 on LNR and .5611 to .5708 on DDM, which
also did not predict the full diagnostic outcome.

This conclusion is specific to augmenting the independent 20% proposal branch.
Its calibrated component is proposed on 10% of all local updates at an active
site; the 80% local Student-pCN reference is unchanged. The result does not test
using the fitted conditional geometry in that local reference branch. No run
was extended beyond 5000 retained iterations.

The [cost/mixing plot](../output/lmm-refinement-study/refinement-cost-mixing.png)
([PDF](../output/lmm-refinement-study/refinement-cost-mixing.pdf)) shows all 77
audited historical runs plus A and B. Its x-axis counts total site-likelihood
evaluations, its y-axis is the minimum ESS across all six families, and triangles
mark Rhat failures. Exact source/input hashes and plotted values are preserved
in [plot metadata](../output/lmm-refinement-study/refinement-cost-mixing.json).

## C / V10: calibrate routine local movement at the same budget

After the unfavorable B results, the next controlled question is whether the
fitted geometry helps ordinary local movement. C preserves B's original warm-up,
validated fits, fixed proposal scales, global schedule and independent branch.
On an active level, half of the 80% local branch now uses the calibrated Student
reference; half retains the original reference. This reuses the existing weight
of .5 and introduces no public option or extra likelihood endpoint.

Write r=L^-1[C^T(u-m)-b], where L L^T=S. The calibrated local transition draws
lambda conditional on r from Gamma((5+d)/2, rate=(5+r^T r)/2), then makes the
Gaussian pCN move r'=sqrt(1-s^2)r+s epsilon/sqrt(lambda). It reconstructs
u'=m+C^-T(b+L r'). The ordinary Student helper supplies this calculation and its
log reference-density ratio; the code does not duplicate the Student algorithm.
Each local branch uses its own exact MH correction. The 20% independent branch
continues to use the complete normalized mixture density, as in B.

All branch probabilities are independent of retained state. At a held
conditional context, C retains at least half the old conditional kernel's
off-diagonal stationary flow. This protects some existing movement but does not
prove an improvement in the ordered sampler's ESS. A single affine fit may still
miss nonlinear ridges; the unchanged old-reference step sizes may also be poorly
scaled for the new coordinates. Paired fixed/term proposals use their separate
Gaussian kernel, so the number of accepted fits is not a count of actual uses
on such a route.

The [derivation](../output/lmm-refinement-study/calibrated-local-C.md) includes the
oracle, correction, cost and primary-source scope. The same fresh four-run
comparison is used: DDM25 and LNR, both original seeds, four chains, 6000 warm-up
and 5000 retained, with the manual scalar/HMC schedule. The distinct checkpoint
fingerprint prevents a B checkpoint silently acquiring C semantics. Independent
SciPy correction/replay, Gaussian invariance, live crossed complements, caches,
costs, inactive/old-branch behavior, fitting and continuation checks passed before
dispatch. Fit storage currently includes 512 complete coefficient states and
rebuilds their predictors together; the latter has memory cost proportional to
512 × chains × factors × response dimension. It adds no likelihood rows but
would need bounded batching for very large graphs.

## C / V10: completed results

The four fresh runs completed from
[source-conditional-calibration-v2.zip](../output/lmm-refinement-study/source-conditional-calibration-v2.zip),
SHA256 `0adc45458ef11708e6bde16b65606b3373cb5177c153800cd34aafadf16399d4`.
The [execution record](../output/lmm-refinement-study/execution-v10.json) verifies
the source before and after every run. The
[C ledger](../output/lmm-refinement-study/results-v10.json) compares each run
with both B and its historical manual control. Original likelihood-chart arrays,
fitted calibration arrays, all held-out gate scores, frozen step sizes and scalar
selection probabilities match B exactly. Stored warm-up transport statistics and
all untimed early-stage costs also match; production acceptance/jump statistics
are correctly allowed to differ. Callback/prior-factory source and data hashes
remain equal to the controls.

| Run / seed suffix | Total site rows | Manual min ESS | B min ESS | C min ESS | C max Rhat |
|---|---:|---:|---:|---:|---:|
| LNR / 05 | 2,609,764 | 37.21 | 30.73 | 28.96 | 1.13796 |
| LNR / 06 | 2,609,764 | 68.35 | 36.18 | 35.15 | 1.08827 |
| DDM25 / 05 | 3,412,900 | 297.70 | 355.50 | 350.43 | 1.01807 |
| DDM25 / 06 | 3,412,900 | 347.15 | 308.55 | 321.58 | 1.01985 |

Every stage and total likelihood bill equals B, including 2,172,697,208
observation rows per LNR run and 682,580,000 per DDM run. All rows are grouped;
mean rows per same-site callback remain 4.039645/4.014940 for LNR/DDM. Each LNR
run uses 646,038 physical callbacks and each DDM run 850,050. Wall times are
LNR 201.32/202.29 seconds and DDM 270.55/267.54 seconds, with concurrent models
within each seed. The incremental C bill is **12,045,328 site rows,
5,710,554,416 observation rows and 2,992,176 physical callbacks**. A, B and C
together cost 34,276,584 site rows and 16,759,783,248 observation rows across
12 fresh runs; separately scored probes and historical controls are outside
that total.

C also fails to improve the common sampler. Both DDM seeds pass; one improves
on the manual ESS and one declines. Both LNR seeds have lower overall ESS than
both their manual and B controls. Local improvements do occur: on seed06 the
individual-family minimum rises from B's 36.18 to 65.10, but the raw-family
minimum falls from 67.11 to 35.15 and becomes limiting. On seed05 even the
conditional family fails, at Rhat1.06482/ESS65.09. The extra use of calibrated
geometry therefore does not establish a whole-chain mixing benefit.

These results test the fitted affine Student reference with B's unchanged step
sizes and the specified fixed branch weights. They do not rule out a different
metric or an independently justified step-size calibration; they provide no
reason to extend the same weak chains. Every run stopped at 5000 retained
iterations. The strongest replicated common starting point remains the
historical manual scalar-slice/HMC combination, with LNR convergence unresolved.

The [updated plot](../output/lmm-refinement-study/refinement-cost-mixing-with-C.png)
([PDF](../output/lmm-refinement-study/refinement-cost-mixing-with-C.pdf)) contains
89 completed runs: the 77-run historical audit plus A, B and C. Its
[metadata](../output/lmm-refinement-study/refinement-cost-mixing-with-C.json)
records exact plotted values and source/input hashes. The earlier B-only plot
and its source snapshot remain preserved separately.

## D / V11: paid metric discriminator and predeclared fresh comparison

The [predeclared metric probe](../output/lmm-refinement-study/metric-endpoint-plan.md)
was scored once after C. Its [paid plan](../output/lmm-refinement-study/metric-endpoint-probe/paid-plan.json)
and [results](../output/lmm-refinement-study/metric-endpoint-probe/summary.json)
preserve all endpoints, true likelihoods, corrections and source/data hashes.
Each of the four manual parent panels supplies four final coherent states and
eight fixed standardized momenta per chain. The two arms use the same three
leapfrog steps and parent epsilon. Five assessment directions per panel were
chosen from the lowest-ESS eigenvector projections of its paid warm-up history
before any endpoint was scored.

The metric improves true-acceptance-weighted squared movement per site row in
19 of these 20 directions. The five ratios are 23.56/6.10/2.31/2.32/3.67 for
LNR05, 3.60/5.14/6.65/3.36/2.14 for LNR06, 3.66/3.03/2.23/3.73/2.04 for
DDM05 and 4.81/9.34/.91/1.43/1.17 for DDM06. Full acceptance probabilities
are respectively .7071→.7324, .8554→.8411, .5612→.6277 and .7001→.7759.
Totals over log scales, raw partial correlations and empirical cloud correlations
are mixed; the result supports this particular slow-direction hypothesis, not
a general improvement in covariance movement or stationary mixing.

The incremental probe bill is **5,632 site rows, 2,664,704 observation rows and
44 physical/same-site callbacks**, with every row grouped and 128 rows per
callback. Callback time is .13415 seconds and scoring wall time .14075 seconds.
No invalid endpoint was replaced or omitted. These costs are added once: A+B+C
and this probe total **34,282,216 site rows and 16,762,447,952 observation rows**.
The parent sampler bills remain lineage and are not charged again. This probe
uses paid final states and cannot establish a from-scratch ESS improvement.

D now tests one changed mechanism against the historical manual controls.
After its own 6000 requested warm-up sweeps, each fresh run fits a velocity
covariance G from its last512 packed covariance states, pooled over four chains.
For sample covariance V, use Vreg=.99V+.01diag(max(diag(V),
eps×max(1,max(diag(V))))) and G=Vreg/(trace(Vreg)/dimension). G is frozen during
retained sampling. If G=LLᵀ, momentum is L⁻ᵀξ, kinetic energy is pᵀGp/2 and
the position leapfrog uses epsilon×Gp. The existing proxy-gradient dynamics,
canonical Gaussian endpoint transport and final exact correction remain the
same. A fixed positive-definite metric changes neither the declared posterior
nor the volume-preserving/reversible leapfrog argument.

B/C's fitted Student calibration is removed. D retains the original four-chart
Student local kernel, manual location/scalar-slice schedule, HMC every second
sweep, original epsilon and three leapfrog steps; local refresh is disabled.
Identity mass is used throughout warm-up, so metric fitting adds no likelihood
rows and does not change warm-up proposals or tuning. Two DDM25 and two LNR
runs use seeds20260905/06, four chains, 6000 warm-up and exactly5000 retained.
They start fresh; no probe endpoint or fitted metric is reused.

The [launcher](../output/lmm-refinement-study/launch_v11.py) records the exact
source as `source-warm-covariance-metric-v1.zip` before dispatch. The
[collector](../output/lmm-refinement-study/collect_metric.py) checks source/data
identity, all six diagnostic families, every cost ledger, grouping and wall
time. It also checks exact original guide arrays, frozen steps, warm-up
statistics and early costs against each manual control, plus bitwise agreement
between the newly fitted metric and the probe's predeclared matrix. Equality of
every historical warm-up state/RNG is a separate unit-test claim because those
benchmark boundary checkpoints were overwritten. Production row costs are
expected to match, except when an invalid HMC trajectory skips its endpoint.
Warm covariance can include between-chain separation and is marginal over local
effects, while each trajectory holds its Gaussian residual coordinates fixed;
therefore a useful conditional metric and improved retained ESS remain empirical
questions for this four-run comparison.

## D / V11: completed results

All four fresh runs completed from
[source-warm-covariance-metric-v1.zip](../output/lmm-refinement-study/source-warm-covariance-metric-v1.zip),
SHA256 `821a183ae3260b7ac1611f9902da5317183bcadfbc95ebf29ab888e73ce36acd`.
The [execution record](../output/lmm-refinement-study/execution-v11.json) verifies
unchanged source before and after every run. The
[D ledger](../output/lmm-refinement-study/results-v11.json) verifies identical
callback/prior-factory bytes and immutable data, original likelihood-chart
arrays, frozen steps and scalar-selection weights, stored warm-up transport
statistics, and every early-stage cost against each manual control. Every
newly fitted metric is bitwise identical to its corresponding predeclared
probe matrix. Thus the fresh runs test the specified metric, without calibration
or warm-up differences explaining the results.

| Run / seed suffix | Total site rows | Manual min ESS | D min ESS | D max Rhat |
|---|---:|---:|---:|---:|
| LNR / 05 | 2,609,764 | 37.21 | 20.20 | 1.13764 |
| LNR / 06 | 2,609,764 | 68.35 | 12.59 | 1.23326 |
| DDM25 / 05 | 3,412,900 | 297.70 | 423.28 | 1.01133 |
| DDM25 / 06 | 3,412,900 | 347.15 | 342.60 | 1.01716 |

All six DDM families pass on both seeds. Both LNR runs fail, with every family's
ESS below 100; `kd6t:t0` is the individual coordinate with both the lowest ESS
and highest Rhat. DDM gains 42% ESS on seed05 and loses 1% on seed06. LNR loses 46%
and 82% relative to its two controls. There is no common mixing improvement, and
the two LNR minima cannot be interpreted as established stationary ESS/row.

The actual bills equal the controls in every stage and kernel, with zero invalid
HMC trajectories. Per LNR run the total is 2,172,697,208 observation rows:
1,254,000 warm-up site rows, 1,330,000 retained, 25,688 construction and 76
initialization. Per DDM run it is 682,580,000 observation rows: 1,650,000 warm-up
site rows, 1,750,000 retained, 12,800 construction and 100 initialization. All rows
are grouped. LNR uses 646,038 callbacks per run and 4.039645 rows per same-site
callback; DDM uses 850,050 and 4.014940. Callback seconds are LNR 69.63/89.75 and
DDM 149.04/179.41, and wall seconds are LNR 192.77/250.35 and DDM 256.65/314.32.
The two models ran concurrently within each seed, so timings include contention.
The metric fit uses no additional likelihood values.

The incremental D bill is **12,045,328 site rows, 5,710,554,416 observation rows
and 2,992,176 physical callbacks**. A–D comprise 16 fresh runs totaling 46,321,912
site rows and 22,470,337,664 observation rows. Adding the single separately scored
metric probe gives **46,327,544 site rows, 22,473,002,368 observation rows and
11,503,898 physical callbacks**. Historical controls are not charged again;
zero-query analysis and mathematical tests are outside this paid comparison.

The failure is informative about the tested coupling. On LNR, production HMC
acceptance rises from 64.61%/64.62% to 70.37%/75.22%, and mean absolute proxy
energy defects fall substantially. Accepted log-scale squared movement rises
from 58.90 to 102.60 on seed05 but falls from 49.60 to 44.38 on seed06; partial
correlation movement changes in the opposite direction. These measurements do
not show an invalid or persistently rejected HMC proposal. They show that the
warm covariance metric and the endpoint probe's slow-direction gains did not
resolve the full chain's local/hierarchy bottleneck. The warm metric condition
numbers are 923.5/221.0 on LNR and 37.5/65.2 on DDM; this describes the fitted
geometry, without establishing that condition number causes the outcome.

D therefore does not justify replacing the manual identity-mass HMC combination
as a common DDM/LNR method. This result applies to the covariance metric fitted to the last 512 pooled
warm-up states, normalized by its trace, with the original epsilon and three steps.
It does not rule out a differently justified conditional metric, and it provides
no reason to extend these runs beyond the declared 5000 retained iterations.
The manual combination remains the strongest replicated common starting point;
LNR convergence remains unresolved.

The [updated plot](../output/lmm-refinement-study/refinement-cost-mixing-with-D.png)
([PDF](../output/lmm-refinement-study/refinement-cost-mixing-with-D.pdf)) shows 93
completed runs: 77 historical results and the 16 fresh A–D runs. The probe is not
an ESS point. Its [plot metadata](../output/lmm-refinement-study/refinement-cost-mixing-with-D.json)
records exact source/input hashes and all plotted values. Earlier B/C figures
and their original plot sources remain preserved separately.

## Final decision and implementation state

Retain the common four-chart Student kernel, auxiliary Gaussian scalar slice
each sweep and identity-mass covariance HMC every second sweep. This is a
replicated starting point, not a uniform Pareto winner or a satisfactory LNR
solution. HMC every second sweep was effective on DDM too; the historical
prior-scalar alternative was cheaper but less consistent across LNR seeds.
None of A–D improved the common sampler enough to retain its added machinery.

The unsuccessful passive scheduler, conditional Student calibration and learned
HMC metric have been removed from active code, together with their now-unused
tests. Their implementations and tests remain in the pre-run source archives,
so each negative result remains reproducible. Earlier general level-dependent
fixed-effect associations, fixed coupling and experimental adaptive mechanisms
are preserved. The existing automatic mode remains an experimental opt-in:
neither invariance nor a favorable local movement score establishes that its
budget allocation improves the whole chain. No new benchmark-specific switch,
default change or extra retained iterations were introduced.

A final [zero-query fixed-pass redundancy check](../output/lmm-refinement-study/free-fixed-variance-note.md)
also does not justify removing that pass. Across all four Gaussian charts,
the free fixed-effect conditional refresh supplies only a small fraction of
the marginal variance in some directions. For example, DDM's `log_sv` fraction
is about 1.2% in both retained controls; LNR's neutral/accuracy nondecision-time
fixed effects receive roughly 40–49%. These are Gaussian variance diagnostics,
not ESS fractions or a theorem that the paid pass is optimal. They establish
that the free and paid moves cannot simply be treated as duplicates.

After restoration, all 70 LMM tests pass, Ruff passes, and `git diff --check`
is clean. The five restored runtime/runner files match their pre-study archive
byte for byte, except for an explanatory sampler docstring; their syntax trees
are identical after removing docstrings. The
[restoration verification](../output/lmm-refinement-study/final-restoration-verification.json)
and [cleanup record](../output/lmm-refinement-study/rejected-code-cleanup.json)
identify the exact files and hashes. This verifies restoration of the previously
tested behavior; it is not a claim of another fresh benchmark replication.

The scientific outcome is negative for the proposed LNR refinements. Better
acceptance, held-out proposal fit and corrected short-probe movement each failed
to predict better full-chain mixing in at least one controlled comparison.
Automatic spending remains the objective, but the current local difficulty
signals are not sufficiently reliable to promote as the strongest generic
configuration. The [README](README.md) now gives one explicit common benchmark
command, its complete costs and diagnostics, and the cheaper alternatives.

## Requested baseline cleanup

Following the user's explicit request to remove the other parts, the remaining
experimental automatic allocator, state-dependent local repair and shared
fixed/random proposal have also been removed. Their modules, dedicated tests,
public arguments, benchmark flags, scheduler-only result field, checkpoint
plumbing and experimental synthetic runner are gone. Earlier paragraphs that
describe these mechanisms as retained opt-ins refer to the pre-cleanup state.
Historical research records are now marked accordingly, and removed source
links point to archived files.

The selected baseline's numerical kernels, cadence, warm-up tuning, guide
construction and ordinary checkpoint fingerprint are unchanged. General
level-dependent fixed-effect associations and crossed/nested graph support
remain. The active orchestration matches the earlier committed implementation
apart from a more precise docstring; the experimental fixed-term helper removal
also restores its original retained proposal bodies.

All 51 remaining LMM tests pass. Both benchmark CLIs import successfully and
Ruff/compile checks pass. In addition, the
[replay script](../output/lmm-refinement-study/baseline-cleanup/check_parity.py)
compares the cleaned code with the archived implementation using four charts,
diagonal warm-up, warm-up scale selection, both interweaves and HMC every second
sweep. A Gaussian model and a crossed quartic model with level-dependent maps
give identical full checkpoint records after removing timing fields. Continuing
both old baseline checkpoints gives identical draws, caches, RNG states,
movement and tuning, with the additional 12/24 cache-validation rows charged.
The [replay results](../output/lmm-refinement-study/baseline-cleanup/after-parity.json)
are regression evidence; no new DDM/LNR mixing or efficiency claim is made.

## Retained independent-chart jumps: 5% versus 20%

At the user's request, four fresh runs lowered the independent Student branch
from 20% to 5% during retention. Both fixed/population and random-effect proposals
use this branch. Warm-up remained at 20%, separating the retained allocation
change from discovery and tuning. Each run used four chains, 6000 warm-up and
exactly 5000 retained iterations, with the selected scalar-slice plus alternate
HMC baseline. No starts or fitted proposals were reused. The pre-run
[plan](../output/lmm-refinement-study/jump-rate-study/PLAN.md),
[source archive](../output/lmm-refinement-study/jump-rate-study/source-retained-jumps-005.zip)
and [execution record](../output/lmm-refinement-study/jump-rate-study/execution.json)
identify every configuration and seed. All four source-integrity checks passed.

| Model / seed suffix | Min ESS, 20% | Min ESS, 5% | Max Rhat, 20% | Max Rhat, 5% |
|---|---:|---:|---:|---:|
| LNR / 05 | 37.21 | 15.77 | 1.09846 | 1.17914 |
| LNR / 06 | 68.35 | 19.16 | 1.05638 | 1.15975 |
| DDM25 / 05 | 297.70 | 83.71 | 1.02930 | 1.03929 |
| DDM25 / 06 | 347.15 | 339.13 | 1.01493 | 1.02177 |

The [collector](../output/lmm-refinement-study/jump-rate-study/collect.py) and
[complete results](../output/lmm-refinement-study/jump-rate-study/results.json)
verify unchanged callbacks, priors and immutable data; exact chart arrays,
frozen step sizes, scalar selection weights and warm-up transport statistics;
and equality of every untimed stage/factor/kernel cost ledger against each
20% control. A separate small mathematical test verified identical warm-up
states/RNGs at the boundary and exact resume behavior. The default 20% path also
reproduced the archived full synthetic checkpoint, apart from timing fields.

Each LNR run costs 2,609,764 site rows / 2,172,697,208 observation rows, with
646,038 callbacks and 4.039645 rows per same-site callback. Each DDM25 run costs
3,412,900 site rows / 682,580,000 observation rows, with 850,050 callbacks and
4.014940 rows per same-site callback. All rows are grouped; rejected proposals
are included. The new four-run bill is **12,045,328 site rows, 5,710,554,416
observation rows and 2,992,176 physical callbacks**. Callback time totals 488.14
seconds across concurrent runs; individual wall/stage costs remain in the ledger.
There were no invalid production HMC endpoints. No inference-efficiency ratio
is established for the incompletely mixed LNR chains.

Five percent loses under the user's emphasis on improving the weakest result:
its worst-seed ESS is lower for both models, and its first DDM seed newly fails
ESS100. Combined local and fixed-block acceptance increased in all four runs,
so the loss is not explained by an overall decrease in proposal
acceptance. Branch-specific acceptances were not instrumented. This tests one
retained mixture rate applied to both block types, not every rate or a
fixed-versus-random allocation ablation.

The temporary rate option and its test extensions were removed after the
comparison. Their complete source remains in the pre-run archive. The
[restoration record](../output/lmm-refinement-study/jump-rate-study/restore-baseline.json)
identifies the five files restored to the clean fixed-20% baseline. All 51
remaining LMM tests and Ruff pass. No other proposal mechanism was added.

## Proposal-construction feasibility after the rate test

The [primary-source review](../output/lmm-refinement-study/jump-rate-study/proposal-construction-review.md)
and [mathematical note](../output/lmm-refinement-study/jump-rate-study/proposal-math-note.md)
explain why the conditional Student charts are not ideal proposals, while exact
conditional draws would still leave hierarchical Gibbs dependence. Nonlinear
factor likelihood surrogates with reversible inner subchains and one exact
endpoint correction are a valid construction; the standard framework already
contains its unary Matérn/GESS form. A sparse normalized nonlinear transport is
another route. Neither is established as an improvement for this LMM baseline.

A separately planned [zero-query representation probe](../output/lmm-refinement-study/jump-rate-study/proposal-residual-probe.md)
fit one bounded 32-center RBF residual per factor from existing paid retained
states, then predicted log-likelihood differences on the later half of each
chain. It improved most factors, but worsened the critical first-seed LNR
`kd6t` factor: RMSE 6.840 to 7.819. The all-site improvement therefore does not
justify deploying that fit.

After that result, separately declared affine and quadratic residual controls
used the same training points and validation pairs. The refitted quadratic beat
the RBF in all 88 factors and 351/352 factor-chain comparisons. At `kd6t`, its
RMSE was 0.823/0.996 across seeds, compared with the original quadratic's
6.840/13.989. These are retrospective function-approximation results: they
suggest that fitted geometry has substantial room to improve, but do not
establish a need for nonlinear modeling, proper proposal geometry, endpoint
acceptance or better MCMC mixing. The fitted retained cloud cannot be treated
as free construction for a future sampler. All fit/control likelihood costs
are zero; the source/splits/coefficients and original data lineage are archived
with the probe. The earlier unsuccessful warm-up quadratic-regression experiment
is not overturned by this different diagnostic.

A final separately declared, no-refit check transformed the fitted quadratic
back to predictor coordinates and applied the existing PSD curvature and
gradient-range projections. Pooled held-out difference RMSE remained
0.817/0.813 for LNR and 0.404/0.422 for DDM25, compared with the original
3.381/4.598 and 1.794/2.403 respectively. Every one of the 88 projected factor
fits beat both the original chart and the RBF. At the first-seed LNR `kd6t`
factor, projection raised refit RMSE from 0.823 to 1.360, still substantially
below the original 6.840. Thus most of the observed gain survives the current
Gaussian-reference constraints; these data do not establish that nonlinear
proposals are needed. The next discriminating sampler test is whether equally
useful geometry can be learned during paid, sufficiently representative warm-up
and improve exact proposals. Neither retained-cloud fit quality nor the fitted
curvature eigenvalues establish actual posterior coverage or improved mixing.


## Framework surrogate integration, 9 September 2026

The [four-run report](../output/lmm-refinement-study/surrogate-integration/RESULTS.md)
and [machine-readable ledger](../output/lmm-refinement-study/surrogate-integration/results.json)
record a fresh exact-corrected surrogate comparison. Four chains, seed20260905,
2,000 discarded warm-up and 5,000 retained sweeps were common to both routes.
The framework's bounded Matérn fit and generalized elliptical slice kernel were
reused; four cheap conditional surrogate transitions received one exact
true-minus-surrogate endpoint correction. This changed the local proposal
construction; existing hierarchy transports remained quadratic.

| Model | Quadratic control ESS / Rhat | Local surrogate ESS / Rhat | Site rows per run | Observation rows per run |
|---|---:|---:|---:|---:|
| DDM25 | 251.30 / 1.0132 | 111.75 / 1.0393 | 2,312,900 | 462,580,000 |
| LNR | 6.22 / 1.7259 | 5.51 / 1.9467 | 1,773,764 | 1,476,705,208 |

All values are minimum bulk ESS and maximum rank Rhat over declared families.
Both DDM runs pass the development criteria; neither LNR run does. At equal
true-likelihood costs, the tested surrogate loses mixing on both models.
Evaluation time is recorded but plays no part in this decision. All rows were
grouped, with mean same-site batch size 4.0221 for DDM and 4.0586 for LNR.
The four new runs together cost 8,173,328 site rows and 3,878,570,416 observation
rows. Full construction, warm-up, production and physical callback ledgers are
in the linked artifacts. Analytic implementation probes are recorded separately.

This experiment did not reproduce the framework's population discovery or its
complete operational fit-selection pipeline. Training used cached four-chain
warm-up panels. It therefore rules out this fitted local-surrogate recipe under
these conditions, not nonlinear surrogates or population construction generally.
The surrogate branch and its dedicated tests were removed after archiving the
complete tested source. The shared generic GESS extraction remains. At that
extraction, it reproduced the original kernel's state, cache, RNG and cost
behavior; the subsequent numerical fix below changes floating-point trajectories.

## Population construction without a proposal-quality rejection gate

The framework's held-group population GESS construction was integrated into the
general factor graph. Its references use the certified centered coordinates
`b_g + H_g beta`, including level-dependent maps. Opposite population halves
supply the references, and every true conditional bracket is billed. Whole
members, including their hierarchy, predictors, caches and RNGs, are handed off
to the existing four-chart sampler. This changes construction; the retained
kernel and its 3.5-pass unary schedule remain unchanged.

The first trial imported the framework's temporal-regret stopping rule and 99%
Student-radius eligibility screen. DDM completed, but LNR stopped after 50
population sweeps and 505,793 site rows without any retained draw. That screen
was a heuristic about proposal geometry, not target validity. It prevented the
needed empirical comparison and was removed, along with the regret stop and
the hidden 100-sweep ceiling. The
[initial experiment](../output/lmm-refinement-study/surrogate-integration/population-study/RESULTS.md)
remains in the research bill; it is not a failed 5,000-draw convergence result.

The current optional `population_sweeps=N` specifies an explicit construction
budget, followed by the requested ordinary warm-up. A zero value preserves the
baseline. The complete-member geometry score ranks starts within fixed strata;
it never refuses a distant finite start. This is a budget experiment, **not an
established automatic allocation rule**. Neither 50 nor 100 is an upper bound
or an asserted optimum.

The four fresh seed20260905 runs below use 64 population members, four retained
chains, 1,000 guided warm-up sweeps and 5,000 retained sweeps. The
[budget report](../output/lmm-refinement-study/surrogate-integration/population-budget-study/RESULTS.md)
and [diagnosis](../output/lmm-refinement-study/surrogate-integration/population-budget-diagnosis/N100.md)
give frozen source, complete stage bills and all-family diagnostics.

| Model / population sweeps | Total site rows | Observation rows | Minimum bulk ESS | Maximum Rhat |
|---|---:|---:|---:|---:|
| DDM25 / 50 | 2,459,862 | 491,972,400 | 487.23 | 1.0095 |
| DDM25 / 100 | 2,820,601 | 564,120,200 | 394.67 | 1.0179 |
| LNR / 50 | 2,101,793 | 1,750,399,330 | 8.21 | 1.4149 |
| LNR / 100 | 2,643,784 | 2,203,037,743 | 37.56 | 1.0914 |

All four completed. In particular, the rejected LNR geometry did not justify
refusing retained sampling: the 50-sweep run reached the ordinary likelihood
region during guided warm-up, although its ridge mixing remained poor. The
additional 50 sweeps bought 4.58 times its minimum ESS and about 10.4 times its
retained HMC displacement, at 25.8% more total site rows. DDM's minimum ESS fell
with the additional budget despite increased HMC displacement. Acceptance,
jump distance, fit residuals and likelihood levels therefore do not replace
retained all-family mixing and full cost comparisons.

The four-run bill is 10,026,040 site rows, 5,009,529,673 observation rows and
2,101,460 physical callbacks. Mean same-site batch sizes are 4.405/4.801 for
DDM50/100 and 4.691/5.209 for LNR50/100; grouped fractions are
99.690%/99.566% and 99.302%/98.533%. The larger overall batches come from
population construction; production still groups four chains per site call.
Timing is recorded but is not a selection criterion.

The [second-seed replication](../output/lmm-refinement-study/surrogate-integration/population-replication-study/results.json)
completed DDM100 at 2,822,038 site rows, ESS 367.10 and Rhat 1.0162. LNR100
encountered a numerical slice failure in sweep 100 after exactly 1,067,776 site
rows and 890,255,391 observation rows; no retained diagnostic is assigned to
it. The combined replication bill is 3,889,814 site rows and 1,454,662,991
observation rows. This failure is investigated separately below, rather than
raising the bracket limit or treating it as evidence against population GESS.

## Numerical support-boundary failure in population GESS

The [paired probe](../output/lmm-refinement-study/surrogate-integration/population-numerical-probe/RESULTS.md)
isolates a floating-point discrepancy in the failed LNR replication. Rebuilding
a conditional predictor as `(eta - Z b) + Z b_candidate` changes the predictor
at an unchanged coefficient. For population member 13, site `kd9t`, two trial
decision times change from one positive ULP to zero. The unchanged proposal
then loses 350.318 log-likelihood units relative to its cached target.

There is a second cancellation in the ordinary ellipse expression
`mean + (current - mean) * cos(angle) + direction * sin(angle)` near zero.
The algebraically equivalent expressions
`eta + Z * (candidate - current)` and
`current - 2 * (current - mean) * sin(angle / 2)^2 + direction * sin(angle)`
preserve the incumbent at zero displacement. No likelihood floor, support rule,
prior or bracket limit is changed.

Under the same fresh RNG, reference and conditional, the original arithmetic
fails after 1,000 brackets; the stable arithmetic accepts after 81. The accepted
coefficient movement is only 2.22e-15. This demonstrates a numerical termination
repair, **not effective exploration of the thin boundary feature**. The probe
costs 1,083 site rows, 919,467 observation rows and 1,082 callbacks, with two
grouped rows. These calls are additional research cost, not part of either
fresh replication's bill.

Both arithmetic changes are implemented, with two support-boundary regressions.
Thirteen focused GESS/population/resume tests and the frozen-power surrogate
endpoint-correction test pass. Coefficients and incrementally maintained
predictors can still differ from a canonical coefficient rebuild by rounding
(maximum observed drift 2.04e-14). Near one-ULP support boundaries that is a
material numerical limitation. Preserving the cached zero-move identity does
not prove exact floating-point target accuracy or justify an uncorrected cache
rebuild. The fresh follow-up comparison includes this limitation.

The [fresh numerical-fix replications](../output/lmm-refinement-study/surrogate-integration/population-numerical-fix-study/results.json)
both complete at seed20260906. DDM reproduces its previous result: 2,822,038
site rows, ESS 367.09 and Rhat 1.01618. LNR costs 2,703,624 site rows but gives
ESS 6.65 and Rhat 1.61557. The corrected arithmetic therefore repairs the
construction error without establishing adequate LNR mixing. The common
N100/1,000-warm-up policy is inconsistent across its two LNR seeds; it is not
promoted over the historical common baseline.

The completed LNR06 chains show a separate substantive bottleneck: one chain
occupies a different `kd6t` nondecision-time/contrast region for all 5,000
retained draws, while the other three agree more closely. Its average local
movement is similar to the historical control, but covariance HMC movement is
smaller. No one-ULP case occurs in the saved chart anchors, final predictor
cache or exported retained states. This is a ridge/basin mixing failure,
distinct from the earlier numerical stall. Exact selected start states were
not saved, so the origin of that chain's region cannot be assigned from these
artifacts without new paid evaluations.

## Completed-transition performance diagnostics do not abort retention

The active standard framework no longer aborts after its completed validation
or frozen exercise solely because a movement diagnostic is below its heuristic
threshold. It stores the failed diagnostic evidence and proceeds with the
selected routes. Exact correction, cache validation, covariance validity and
unfinished-slice errors remain unchanged. This is a controller correction,
not an observed mixing improvement. Ten framework, checkpoint, surrogate and
adaptive-kernel tests pass, including a new actual-kernel boundary test with
both forced performance failures and exact cost closure.

The [isolated patch record](../output/lmm-refinement-study/surrogate-integration/terminal-performance-cleanup/active-cleanup.patch)
contains only that cleanup and its test. The experiment-specific adapter for
resuming an old failed checkpoint was not added to active source. The standard
framework's earlier population compatibility screen is a separate remaining
heuristic; the new LMM population constructor does not use it.

## Fitting budgets and retained scheduling assumptions

The shared surrogate fitter now accepts larger positive training, centre and
held-out budgets. The former upper validators were implementation restrictions,
not conditions for exact endpoint correction. Defaults remain 512 training
rows, 64 centres and 256 held-out rows; the paired-partition minimum sizes remain
checked. The enlarged-budget fit, correction and serialization test passes,
along with the other four surrogate tests. This removal adds no true-likelihood
queries and does not establish that the default capacity is sufficient for LNR.

The prototype's four inner steps, fixed fit capacity, chronological partition,
bounded predictions and correction coefficient clipped to [0, 1] are explicit
experimental choices. They are not necessary consequences of the endpoint
invariance proof or grounds for rejecting other surrogate constructions. In
particular, a zero fitted coefficient invokes the baseline proposal; it does
not demonstrate that the factor cannot benefit from a different fitted guide.

The [conditional scheduling derivation](../output/lmm-refinement-study/surrogate-integration/retained-complement-scheduling.md)
also corrects the earlier blanket warm-up-freeze assumption. At an update of
active block x conditional on c, a cheap subchain length drawn before the path
using only c preserves cheap reversibility; the same endpoint correction then
applies. An opt-in probability depending only on c can mix exact kernels,
including identity. These rules may respond to the live held hierarchy or
neighbors throughout retention. Active-state or acceptance-history scheduling
does not inherit that argument. No useful difficulty signal or efficiency gain
has yet been established by this mathematical result, and no new schedule is
silently added to the benchmarks.

## Full standard framework: the missing retained comparison

The [full selected LNR pipeline](../output/lmm-refinement-study/surrogate-integration/full-framework-continuation/RESULTS.md)
now completes at seed20260905: minimum ESS 22.61, maximum Rhat 1.12432,
9,253,345 site rows and 7,704,121,799 observation rows. This includes its
595,425-row paid prefix, 76 resume checks, 210,710 exercise rows and 8,447,134
production rows. Mean same-site batch size is 3.1921 and grouped fraction
91.2463%. Its existing macro-depth two means that 5,000 saved draws contain
10,000 underlying transitions per chain. It is not a 5,000-sweep comparator.

The selected composition retains 16 surrogate-GESS and three qPCN local routes,
plus all selected scale and common-location transports. Global scale slice
searches consume 82.11% of production rows because each valid bracket queries
the true likelihood across sites. Native, reporting, conditional and density
families pass, while the raw local cloud and individual families do not. The
worst individual feature is `kd9t:s`; that site's selected local route is qPCN.
Neither the high cost nor that bottleneck can be assigned to the Matérn local
proposal alone.

The historical seed05 LMM baseline costs 2,609,764 site rows, with minimum ESS
37.21 and maximum Rhat 1.09846. Full framework improves several hierarchy
families but uses 3.55 times the complete rows and has a worse individual
minimum. This establishes the cost and mixing of this specific full pipeline;
it does not justify rejecting surrogate construction or population discovery
as families. The whole method bill includes its prefix, but a research ledger
that already counts that prefix adds only the 8,657,920 new continuation rows.

## Matched population-plus-surrogate test

The first combined prototype preserves 100 population sweeps and 1,000 guided
warm-up sweeps, including all 20% independent chart jumps. During warm-up it
records paid incumbent/candidate likelihood pairs without consuming RNG or new
likelihood rows. It then fits the shared bounded Matérn surrogate once and
replaces the 80% local branch of both fixed and random blocks by four cheap
Student-pCN MH steps. Their common reference, held complement and cheap target
remain fixed; one true endpoint correction uses the true-minus-surrogate
likelihood difference. An exactly unchanged endpoint reuses its true cache.

Both seed05 benchmark pairs have bitwise-identical completed warm-up state,
RNGs, base guides, tuning and integer costs. The benchmark observer failed after
saving those complete boundaries because it attempted to hash a deque. Ordinary
checkpoint continuations completed all four runs; their paid prefixes and
100/76 DDM/LNR cache-check rows are fully included. No initialization was repeated.

| Model / retained proposal | Total site rows | Observation rows | Minimum ESS | Maximum Rhat |
|---|---:|---:|---:|---:|
| DDM25 / baseline | 2,820,701 | 564,140,200 | 451.77 | 1.01068 |
| DDM25 / surrogate | 2,739,539 | 547,907,800 | 300.86 | 1.01745 |
| LNR / baseline | 2,639,939 | 2,199,920,331 | 36.69 | 1.09305 |
| LNR / surrogate | 2,549,420 | 2,124,426,330 | 28.09 | 1.09576 |

Both DDM runs pass all diagnostic families; neither LNR run does. Surrogate
cache reuse saves 81,162 DDM and 90,519 LNR site rows, but minimum ESS falls in
both pairs. Whole-run mean batches are 4.8008/4.6628 for DDM and 5.2020/5.0248
for LNR; grouped fractions are 99.5663%/99.5295% and 98.5502%/98.4310%. The
[four-run ledger](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/study/harness-revision-1/results.json)
totals 10,749,599 unique site rows and 5,436,394,661 observation rows, counting
each original prefix once. This is a negative result for this construction,
not evidence that fewer warm-up sweeps or surrogate proposals cannot help.

The movement diagnosis distinguishes the models without introducing a model
label into the algorithm. DDM's paid fixed-block ESJD falls 64%, whereas local
aggregate ESJD barely changes. LNR's fixed and local ESJD increase 74% and 32%
despite worse minimum ESS. Acceptance and squared movement therefore cannot
serve as an unqualified automatic allocation objective. The next two controlled
changes test the baseline fixed proposal and greater fitting capacity separately.

## Exact restoration of frozen guide matrices

The [saved-matrix audit](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/guide-restore-diagnosis.md)
found that the quadratic guide constructor reconstructed every factor matrix
when any factor had a small negative rounding eigenvalue, but added its positive
rounding margin only to affected factors. That could create new tiny negative
eigenvalues in other factors and change the guide again on checkpoint reload.

New construction now repairs only the affected factors. `from_record` shares
dimension, finite-value, symmetry and semidefinite-tolerance validation while
preserving the stored numbers exactly. Both sampler restoration paths use it.
Actual saved-matrix repeated-restoration/construction and sampler continuation
checks pass; their bill is 1,000 synthetic site rows and zero DDM/LNR queries.
All 16 audited old and new DDM/LNR chart records restore exactly in the additional
zero-query check. This repairs replay, not posterior mixing.
The separate four-chart interrupted-warm-up and retained-continuation test also
passes, adding 5,056 synthetic site rows and no DDM/LNR queries. Both the single
guide and mixture restoration paths are therefore covered.

The matched study's frozen source predates this repair. Both arms reload the same
guide, so the retained comparison remains matched, but its uninterrupted replay
claim is withdrawn. Earlier population arithmetic also changed its warm-up
trajectory relative to the original N100 study. Neither numerical change alone
can be assigned responsibility for the difference between their seeded ESS.

## Checking surrogate capacity without new true queries

The [capacity audit](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/capacity-audit/RESULTS.md)
refits only the original paid warm-up pairs at 512 rows/64 centres and 2,048
rows/256 centres. All 88 fits complete, preserving chronology and whitening;
the 25 default DDM fits reproduce the deployed fits bitwise apart from time.
No retained data or new true likelihood queries enter the fits. The final
chronological role is used for reporting, not fitting or power selection.

Across all 800 final-role pairs per factor, larger fits improve powered
likelihood-difference RMSE at all 19 LNR factors. Median factor error changes
from 5.415 to 4.343 log units; pooled error changes from 15.717 to 14.524.
DDM improves at 15 of 25 factors, with mixed aggregate evidence: pooled error
79.413 to 77.723, but median factor error 2.067 to 2.411. This establishes fit
capacity sensitivity, not retained efficiency or an automatic complexity rule.

The fitter's 128-pair diagnostic subsample can miss rare large differences:
one DDM factor has error 0.632 on that subsample versus 199.296 on all 800 pairs.
Both scores describe paid baseline proposals, including rejected endpoints;
neither is a stationary mixing measurement. Consequently the next larger-fit
test reaches 5,000 retained draws without a fit-error eligibility threshold.

The separate [power-cap audit](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/power-cap-audit/RESULTS.md)
reconstructs the unconstrained nonnegative regression coefficient on the exact
calibration pairs. The upper cap binds frequently. Removing it worsens pooled
DDM held-out error and slightly improves LNR error, with mixed factor effects.
This is evidence about calibration, not a retained-kernel comparison. The
current fitted coefficient still uses the tested [0, 1] regularization policy.

The shared classes no longer reject a caller-specified finite power above one:
a bounded surrogate with a proper Gaussian prior remains a proper cheap target,
and the same exact endpoint correction applies. Five surrogate tests pass,
including explicit correction, cache and row checks at power 1.75 and record
restoration above one. Default fitted powers and all frozen benchmark runtimes
are unchanged. This separates an empirical fitting policy from an unnecessary
API restriction; it does not establish that uncapped calibration mixes better.

## Assumptions that remain experimental

The objective is retained mixing, complete true-likelihood cost and same-site
grouping. Callback time is recorded, not used to eliminate candidates. Rhat
1.05 and bulk ESS 100 are reporting targets, not eligibility gates: the exact
values and diagnostic families are retained even when a method misses them.
The 5,000-retained-sweep comparison is the user's requested operating budget.

Several controls still have empirical, rather than optimality, justifications:

| Control | What it does and what has not been established |
|---|---|
| 100 population sweeps, 1,000 guided warm-up sweeps | Declares the tested construction budget. There is no implicit maximum of 100, but these results do not establish an automatic allocation rule. |
| At least 64 complete population members | The held-half Student fitting recipe uses at least 32 members per half and grows with block dimension. The constant is a design choice, not a proved sufficient population size. |
| Minimum worst conditional Mahalanobis distance when selecting starts | Ranks whole members within predetermined strata. It never rejects a handoff, but can favor central regions and does not measure coverage of posterior basins. |
| Four cheap MH steps | Specifies one reversible surrogate subchain. Any predetermined positive length is possible; four is not claimed to optimize movement or cost. |
| 512 fitting rows, 64 centres, subsampled calibration/reporting pairs | Limits the default regression work, not collection of paid proposal pairs. Larger fits were run through retained MCMC. All available final-role pairs were also audited; the subsampled error can miss rare large differences. |
| Fitted power clipped to [0, 1] | Regularizes the fitted proposal. Powers above one are mathematically allowed and accepted by the shared classes; their retained efficiency has not been tested here. |
| Chronological 60/20/10/10 roles and covariance regularization | Prevents reuse of reporting outcomes for fitting and gives stable proposal geometry. These are fitting choices, not changes to the posterior or validated optimal fractions. |
| 20% independent chart jumps | Retains the replicated baseline mixture. The tested 5% variant was worse on both models and seeds; this does not establish a universal optimal jump probability. |

The existing GESS 1,000-bracket numerical guard raises with all completed queries
billed; it does not substitute rejection for an unfinished slice transition.
The observed LNR guard failure was traced to an unchanged endpoint being
reconstructed across a floating-point support boundary. Stable predictor deltas
repaired that case. A guard failure is numerical evidence to investigate, not
an efficiency verdict on GESS or a likelihood family.

No acceptance, ESJD, proposal radius, held-out RMSE or likelihood-regret cutoff
terminates the current candidate experiments. All planned arms finish their
retained budget or report an actual numerical failure and its bill. Better
held-out prediction at all 19 LNR sites nevertheless accompanied worse retained
ESS in the larger-fit run. Conversely, stronger fixed/local movement accompanied
worse ESS in the first surrogate composition. These are direct counterexamples
to treating either proxy as a sufficient automatic allocation objective.

Retained adaptation is not prohibited in general. A block can choose a subchain
length or mixture weight using only its held complement and preserve conditional
invariance; the [scheduling derivation](../output/lmm-refinement-study/surrogate-integration/retained-complement-scheduling.md)
states the conditions. A useful difficulty signal and protection against
starvation remain unvalidated, so no automatic scheduling success is claimed.

## Completed local-only and larger-fit comparison

The two follow-up variants have now completed both models at four chains,
seed 20260905 and 5,000 retained sweeps, after the same 100 population and
1,000 guided warm-up sweeps as the matched controls above. The local-only
variant retains the baseline fixed-block proposal and uses the default
512-row/64-centre surrogate only for random-effect blocks. The larger-fit
variant uses 2,048 rows/256 centres for both fixed and random-effect blocks.
Both retain four cheap MH steps in the surrogate branch and the original 20%
independent four-chart jumps.

| Model / retained proposal | Total site rows | Observation rows | Minimum ESS | Maximum Rhat |
|---|---:|---:|---:|---:|
| DDM25 / local-only surrogate | 2,782,350 | 556,470,000 | 408.92 | 1.01359 |
| DDM25 / larger-fit surrogate, both blocks | 2,737,014 | 547,402,800 | 341.98 | 1.00953 |
| LNR / local-only surrogate | 2,588,035 | 2,156,537,222 | 71.21 | 1.06266 |
| LNR / larger-fit surrogate, both blocks | 2,552,299 | 2,126,843,933 | 18.82 | 1.15680 |

Relative to the matched baseline, local-only raises LNR minimum ESS by 94.1%
while reducing site rows by 1.97%; DDM minimum ESS falls 9.49% with 1.36% fewer
rows. This is the strongest common tradeoff among these four configurations
on this seed. All DDM variants meet the reported diagnostic targets; no LNR
variant does. LNR's local-only bottleneck remains `kmat:t0_Eneutral`.
The larger fit improves DDM minimum ESS relative to the default both-block
surrogate, but reduces LNR minimum ESS to 18.82 despite better held-out fitting
error at all 19 factors. Neither fit error nor movement alone identifies the
best retained sampler.

The [complete eight-arm comparison](../output/lmm-refinement-study/surrogate-integration/final-evidence/matched-comparison.md)
and its [machine-readable ledger](../output/lmm-refinement-study/surrogate-integration/final-evidence/matched-comparison.json)
include all six diagnostic families, worst features, warm-up/resume/production
costs, grouping, timings and source records. The unique research bill is
16,648,369 site rows and 8,210,214,098 observation rows: four original paid
prefixes contribute 4,760,928 site rows, and the eight continuation increments
contribute 11,887,441. The follow-ups' shared prefixes are charged in each
whole-method comparison but only once in this research total. Independent sums
of the three study collectors close for rows, observations, physical and
same-site callbacks, grouped rows and callback seconds. Across this bill there
are 3,729,698 same-site callbacks, a mean batch of 4.4637 and 99.3542% of rows
in batches larger than one. Collection itself makes no likelihood queries.

This remains a one-seed comparison with shared starts. All eight arms take the
same single original guide-constructor reload; their frozen source predates
the exact stored-matrix restoration repair described above. The controlled
comparisons remain matched, but are not independent restart replications or
evidence for uninterrupted replay under the repaired source. Four entirely
fresh local-only candidate runs on the corrected source, covering both models
and seeds 20260905/20260906, are reported below and are excluded from the
eight-arm results and research bill. No automatic allocation policy or generic
surrogate-family verdict follows from these finite runs.


## Fresh corrected-source local-only validation: both seeds complete

The four previously pending runs now completed from scratch under one corrected
source (`bd6c099f63b1fd66216b2c48b062f5c742a24f55fe0158260bbc8b86077083ea`).
They use four chains, 100 population sweeps with 64 members, 1,000 guided warmup
sweeps and 5,000 retained sweeps. The fixed-block baseline and global transports
remain in place; only random-effect local proposals use the default 512-row /
64-center surrogate with four cheap steps and exact endpoint correction.
No previous paid prefix, fitted proposal or posterior state is reused. The
corrected guide constructor/restoration is shared across all four runs.

| Model / seed | Pre-production site rows | Production site rows | Whole site rows | Observation rows | Minimum ESS | Maximum Rhat |
|---|---:|---:|---:|---:|---:|---:|
| ddm25 / 05 | 1,070,601 | 1,711,746 | 2,782,347 | 556,469,400 | 422.12 | 1.00921 |
| ddm25 / 06 | 1,072,038 | 1,711,470 | 2,783,508 | 556,701,600 | 445.92 | 1.01491 |
| lnr / 05 | 1,309,863 | 1,274,858 | 2,584,721 | 2,153,820,280 | 28.18 | 1.10862 |
| lnr / 06 | 1,373,624 | 1,277,219 | 2,650,843 | 2,208,796,141 | 6.56 | 1.64834 |

Both DDM runs meet all six diagnostic targets. LNR seed 05 passes only the
conditional family; seed 06 fails all six. The limiting LNR features are
individual `zk1t:t0` at seed 05 and raw `local_log_variance:t0_Eneutral` at seed 06.
The earlier shared-prefix local-only ESS 71.21 has **not replicated**; the complete
N100-plus-surrogate policy is not promoted as a common LNR solution.

DDM exceeds the historical manual and population quadratic minima at both seeds
while spending fewer site rows. LNR is below the historical manual minima
37.21 / 68.35, and seed 06 resembles the earlier population quadratic failure
(ESS 6.65 / Rhat 1.61557). These are historical whole-policy comparisons: source,
numerical arithmetic and construction differ, so they do not isolate the
surrogate effect or prove that initialization causes the failure. A separate
four-run comparison using the historical 6,000/3,000 diagonal warmup has now
completed and is reported below. Poor N100 performance does not
reject the surrogate family.

The complete new bill is **10,801,419 site rows / 5,475,787,421 observation rows /
2,205,439 same-site callbacks**, including all construction, warmup and retained
proposals. There are 10,693,341 grouped rows (98.9994%), with a mean 4.8976 rows
per callback. Production means are 3.9128 / 3.9122 for DDM and 3.8358 / 3.8417
for LNR; cached unchanged endpoints save rows but reduce some batch sizes.
There is no interruption/resume charge. These four full fresh bills are new
research cost, separate from the preceding eight-arm shared-prefix ledger.

The [completed replication report](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/candidate-replication-study/RESULTS.md)
and [collector](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/candidate-replication-study/results.json)
contain every family, historical source-qualified comparison, pre-production
and production costs, grouping, callback/wall time and cheap-work counts.
No performance gate suppressed retention, and report collection makes no true
likelihood queries. Nonconverged LNR draws do not establish stationary ESS per row.

The [zero-query prefix comparison](../output/lmm-refinement-study/surrogate-integration/fresh-prefix-diagnosis/DIAGNOSIS.md)
localizes a saved numerical difference to guide construction, before the old
checkpoint reload. Discovery traces, selected members, initial warmup incumbents
and integer pre-production costs agree. LNR warmup candidate predictors stay
within 4.51e-8 of the old tape, and all frozen tuning agrees. GP ridge choices
agree at all 19 factors; powered differences on the common stored panel change
by at most 1.17e-6 log units. This panel provides no evidence of large fitting
amplification. DDM's warmup trajectory separates materially, so its subsequent
fit changes involve different training data. Neither comparison identifies a
causal explanation for the retained ESS change or demonstrates another checkpoint
defect. The diagnostic uses 11,264 cheap prediction rows and no true queries.


## Completed common-warmup comparison: no GP promotion

The final four fresh runs used the identical corrected candidate source
`bd6c099f63b1fd66216b2c48b062f5c742a24f55fe0158260bbc8b86077083ea`, now with zero
population sweeps, 6,000 warmup sweeps and calibrated diagonal covariance held
for the first 3,000. Four chains retained 5,000 sweeps each. The local-only GP,
fixed-block baseline, scalar/HMC transports, four cheap local steps, default
512/64 fit and 20% chart jumps were unchanged. Initialization was fresh at
`diag(A**2)`, not a full covariance-prior draw. Full Huang–Wand updates resumed
after the discarded hold; retained sampling targets the same model.

| Model / seed | Pre-production site rows | Production site rows | Whole site rows | Observation rows | Minimum ESS | Maximum Rhat |
|---|---:|---:|---:|---:|---:|---:|
| ddm25 / 05 | 1,662,900 | 1,704,031 | 3,366,931 | 673,386,200 | 327.97 | 1.01662 |
| ddm25 / 06 | 1,662,900 | 1,696,440 | 3,359,340 | 671,868,000 | 353.90 | 1.02001 |
| lnr / 05 | 1,279,764 | 1,287,562 | 2,567,326 | 2,137,416,408 | 18.36 | 1.16600 |
| lnr / 06 | 1,279,764 | 1,286,979 | 2,566,743 | 2,136,992,595 | 22.44 | 1.13717 |

Both DDM runs meet all six diagnostic targets. LNR seed 05 passes only the
conditional family, and seed 06 only the density family. Their limiting features
are individual `kmat:t0_Eneutral` and raw `local_fisher_corr:12,7`, respectively.
The longer historical warmup policy did **not recover LNR performance**. Compared
with the same-source N100 policy, LNR minimum ESS falls from 28.18 to 18.36 at
seed 05 and rises from 6.56 to 22.44 at seed 06, still well below the requirement.
DDM minimum ESS falls from 422.12 / 445.92 to 327.97 / 353.90 while site costs rise.

The historical common no-GP policy reached DDM ESS 297.70 / 347.15 and LNR
37.21 / 68.35. Current DDM has modestly higher observed ESS with fewer site rows;
current LNR has lower ESS at both seeds with small row savings. These historical
comparators have older numerical source. There is no fresh same-source no-GP
control, so these differences do not causally isolate the GP.

The unchanged tape observes all 6,000 warmup sweeps. Its chronological roles are
1–3,600 training/whitening, 3,601–4,800 tuning, 4,801–5,400 power calibration and
5,401–6,000 held-out reporting. Thus training includes the initial held-diagonal
unguided phase, unlike N100's fully guided warmup. The current comparison changes
both reached states and training data; it cannot attribute the failure to either
alone. Fitting uses only paid warmup values, and no fit-error, acceptance or
movement cutoff prevented all four runs from reaching the retained budget.

The complete **new** bill is **11,860,340 site rows / 5,619,663,203 observation
rows / 2,992,055 same-site callbacks**, including every initialization,
construction, warmup and production query. There are 11,857,565 grouped
rows (99.9766%), with a mean 3.9639 rows/callback. Production means are
3.8953 / 3.8779 for DDM and 3.8726 / 3.8708 for LNR. These four full bills
are counted once, separate from N100 and all earlier shared-prefix studies.
There are no population or resume charges and no true queries from reporting.

The [completed common-warmup report](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/common-warmup-study/RESULTS.md)
and [collector](../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/common-warmup-study/results.json)
contain all six families, complete stage costs, batching, cached-row savings,
cheap work and timings. Neither tested fresh GP policy is promoted as the common
sampler; the earlier LNR 71.21 remains unreplicated. This is a conclusion about
the tested complete policies, not rejection of the surrogate family or a claim
that the remaining training/proposal choices are optimal. No further paid runs
are planned, and nonconverged LNR chains do not establish stationary ESS per row.
