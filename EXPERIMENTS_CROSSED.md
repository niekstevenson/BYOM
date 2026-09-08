# Crossed DDM development record — 2026-09-05

This is the historical crossed-development record. Its strongest tested combination was **conditional quadratic proposals plus centered/noncentered location and scale interweaving**. It improves the smaller crossed control and meets the sparse full-DDM diagnostic thresholds at the tested horizons. Full balanced/confounded DDM remain below the required mixing standard. The early unary LNR and DDM25 results below predate the 55-run follow-up in [EXPERIMENTS_LNR.md](EXPERIMENTS_LNR.md); they do not describe the current unary configuration. See [README.md](README.md) for the consolidated comparison. The newer Student/chart-jump and covariance-transport combination has not been benchmarked on these crossed designs, and no default was changed.

This record separates invariant-target mathematics, numerical likelihood conventions, and empirical mixing. Passing diagnostics does not prove coverage of all posterior modes. Changes during this study were inside `LMM/`; the then-current `framework/` was unchanged. The subsequent consolidation shares common model/covariance/archive utilities while preserving the standard sampler transition. The benchmarks call the same graph sampler and contain no special sampler tuning by benchmark label.

## Benchmarks actually built

The [benchmark specification](../benchmarks/CROSSED_DDM.md) gives priors, effect maps, transforms, numerical simulation checks, and commands. Every version has 25 participants and 12 items by default and uses a full Huang–Wand covariance for each random-effect family.

| Version | Factors / trials | Free parameters | Purpose |
|---|---:|---:|---|
| core | 300 / 4,800 | 83 | Balanced crossing with free `log_v`, item-owned `v_effect`, and `log_a`; the other DDM channels are declared fixed constants. Isolates crossing from weakly identified DDM nuisances. |
| balanced | 300 / 4,800 | 238 | All eight DDM25 channels. Participant effects have dimension seven; items own drift intercept and condition slope. |
| sparse | 125 / 4,846 | 238 | Five items per participant and unequal trial counts; connected, incomplete crossing. |
| confounded | 180 / 2,880 | 302 | Two communities with bridge participants, condition imbalance, and strongly correlated participant/item drift and boundary effects. |

The last version changes information, covariance and connectivity together, so a difference from balanced cannot identify a single causal source. The core is a declared different model, not a passing result for the full eight-channel DDM.

The full DDM models preserve DDM25's numerical density floor, including its whole-condition nondecision-time support screen. Generation uses the unfloored Wiener density and numerical inverse CDF. Recorded mass and mesh checks are sensitivity estimates, not exact simulation or posterior calibration. One truth dataset is not SBC. `--data` reuses immutable data only; no posterior starts, proposals, or fitted guides are reused. NumPy versions can change generated multivariate-normal draws from the same seed, so the stored arrays, rather than the seed alone, identify a comparison dataset.

## What was changed, and why

1. **Repair the centered/noncentered mismatch.** A centered fixed mean can have conditional variance approximately `tau² / number_of_levels`, even when its marginal posterior is weakly informed. `interweave="location"` additionally moves a due fixed block while deviations stay fixed, using the existing exact proposal. The due blocks cycle deterministically. `interweave="scales"` changes one randomly selected marginal scale per chain/term and rescales its entire effect column. The squared scale has an exact conditional Huang–Wand beta-prime prior; proposing from it cancels the prior/proposal terms and leaves the true likelihood ratio. `both` composes the two jobs. There is no scale-proposal tuning parameter and no retained adaptation.
2. **Learn likelihood geometry without assuming a Gaussian likelihood.** `proposal="quadratic"` fits a frozen factor quadratic from `2*p²` new value probes at a cached warm-up anchor. Its conditional Gaussian proposal uses the live covariance and neighboring predictors. The exact acceptance residual is `Delta(log L - quadratic)`. The guide changes proposals, not the posterior. One transient anchor, finite-difference sensitivity, and clipped nonconcave directions remain serious efficiency limitations.
3. **Joint Gaussian coefficient proposal.** `quadratic_joint` uses the same correction on all coefficients and scores every factor once. This reduces factor passes, but pays dense cubic algebra and aggregates approximation error across factors. The tested joint implementation did not solve mixing. Joint proposals with noncentered covariance moves, a better guide, or factor-wise correction remain untested.
4. **Joint certified predictor invariances.** `joint_nullspace=True` combines the already certified centered/crossed-shift directions into one exact Gaussian conditional draw at zero likelihood cost. It does not discover an arbitrary numerical near-nullspace. It helps a controlled correlated-fiber problem dramatically, but its full balanced-DDM run did not improve the overall sampler.
5. **Preserve same-factor adjacency in physical packing.** The final scorer packs factor-major instead of candidate-major. This keeps candidates for a cell together through the DDM evaluator's internal row chunks. The direct replay verifies identical likelihood values and unchanged row/call counts; historical full-run summaries predate this ordering change.

The [mathematical/literature review](RESEARCH_CROSSED.md) derives the conditional and joint references, covariance Jacobian cancellation, fiber conditional, and query costs. It reviews current primary work on crossed Gibbs methods, factor graphs, surrogates, transports, particles/fusion and multiple proposals. In particular, numerical CG sampling is not silently treated as an exact Gaussian draw, and the practical nonquadratic DART normalizer approximation is not presented as exact.

## Comparisons at similar total likelihood cost

Every row below is a fresh four-chain run with 1,000 discarded warm-up sweeps and sampler seed 20260905. The retained horizons were chosen for approximately matched **total** likelihood rows, including warm-up and construction. The long comparisons were specified after the initial 3,000-draw experiments. They are development evidence, not a pre-registered held-out study.

`both` rows use the conditional quadratic guide and both interweaves. A pass requires rank-normalized split/folded Rhat < 1.05 and rank bulk ESS > 100 in every declared family.

| Artifact | Draws/chain | Factor rows | Scheduled observation rows | Max Rhat | Min bulk ESS | All families pass? |
|---|---:|---:|---:|---:|---:|---|
| core-prior-9000 | 9,000 | 24,001,200 | 384,019,200 | 1.0194 | 192.2 | yes |
| core-quadratic-both | 3,000 | 24,006,600 | 384,105,600 | 1.0060 | 727.8 | yes |
| ddm25-prior-11000 | 11,000 | 1,200,100 | 240,020,000 | 1.6326 | 6.5 | no |
| ddm25-quadratic-both-r2 | 3,000 | 1,203,300 | 240,660,000 | 1.0323 | 130.6 | yes |
| balanced-prior-15000 | 15,000 | 38,401,200 | 614,419,200 | 2.1829 | 5.1 | no |
| balanced-both-5000 | 5,000 | 36,039,600 | 576,633,600 | 1.0578 | 102.4 | no |
| sparse-prior-15000 | 15,000 | 16,000,500 | 620,307,384 | 1.9650 | 5.5 | no |
| sparse-both-5000 | 5,000 | 15,016,500 | 582,159,672 | 1.0255 | 183.6 | yes |
| confounded-prior-15000 | 15,000 | 23,040,720 | 368,651,520 | 1.5511 | 7.2 | no |
| confounded-both-5000 | 5,000 | 21,623,760 | 345,980,160 | 1.0678 | 51.7 | no |

- **Core:** both methods pass. The new method has 3.79 times the minimum ESS for only 0.0225% more total rows. Both minima concern the participant `log_v` scale. This is the cleanest positive row-efficiency comparison, on one dataset/seed.
- **Sparse full DDM:** the new method passes using 6.15% fewer total rows than the failed longer baseline. A second sampler seed also passes at the same new-method budget: Rhat 1.0300, ESS 126.7. This does not establish the baseline's minimum cost to converge.
- **DDM25:** the first new-method seed passes at almost the same row cost as the failed 11,000-draw baseline. The second new-method seed fails at Rhat 1.2387 / ESS 12.4, limited by site_020 `log_t0` and a nondecision-time correlation family. The method is not reliable on DDM25 at this fixed horizon.
- **Balanced full DDM:** the 5,000-draw endpoint still fails at Rhat 1.0578 despite ESS 102.4; the limiting correlation is participant `log_sv:log_a`. Its earlier 3,000-draw endpoint had better Rhat but insufficient ESS. Mixing does not improve monotonically with an extension.
- **Confounded:** the new method remains limited by `log_sv` location, correlations and a factor-likelihood family. Its 5,000-draw result does not meet either full requirement.
- **LNR:** all tested configurations fail. At 3,000 draws, prior alone gives Rhat 4.516; quadratic alone 18.669; quadratic+both 4.596; prior+both 2.880. These runs are not valid stationary ESS-per-row comparisons. A fixed local quadratic is not adequate generic geometry for this example.

One factor row in DDM25 covers 200 trials. Balanced/core/confounded crossed cells cover 16; sparse cells vary. Therefore factor-row counts cannot be compared directly across these models as equal lower-level work. Scheduled observation rows expose the multiplicity, but include support-screened work and are not exact counts of low-level Wiener evaluations. Factor and observation counts remain comparable within each identical-data comparison.

## Ablations and what they establish

On balanced DDM at 3,000 retained draws per chain:

| Route | Total factor rows | Max Rhat / min ESS |
|---|---:|---:|
| prior | 9,601,200 | 2.5216 / 4.8 |
| quadratic | 9,639,600 | 1.4187 / 8.5 |
| quadratic + scales | 19,239,600 | 1.2330 / 12.6 |
| prior + both interweaves | 24,001,200 | 1.5482 / 7.1 |
| quadratic + both interweaves | 24,039,600 | 1.0420 / 73.5 |
| quadratic + joint certified fiber | 9,639,600 | 1.6019 / 6.7 |
| full joint quadratic | 5,439,600 | 2.2296 / 5.1 |

These support separate roles for coefficient geometry and population-location/scale movement. Both are needed for the best tested combination; neither alone solves this full target. The construction is refitted from each run's own warm-up, so this compares from-scratch pipelines, not fixed identical guides with one transition toggled. Some early runs preceded numerical symmetry/canonicalization hardening; their source identities are in their summaries. Tiny floating-point differences can change a seeded path and should not be dismissed as exact paired-path evidence.

The full joint route used about 43% fewer rows than conditional term waves at the initial horizon, but mixing was worse on balanced, sparse and confounded. This is a batching/row-count versus mixing tradeoff, not a winning sampler. The zero-row fiber probe, with fixed covariance correlation 0.995, reduced lag-one correlation from about 0.99 to 0.02/0.002. The full DDM result shows why that narrow Gaussian-fiber result cannot be extrapolated to covariance funnels or likelihood ridges.

## Batching, callbacks, warm-up and runtime

Historical full runs report 100% grouped rows and mean same-factor batch size approximately four, with slightly larger means from the one-time quadratic construction. Those are **declared evaluator-boundary** measurements. Packing several factors in one callback does not count as same-factor batching.

The audit found that candidate-major flattening plus 256-row internal chunks separated same-cell candidates in the balanced/core Wiener routine. The final factor-major packing fixes their adjacency. Its real-DDM replay pays 1,200 factor rows / 19,200 trial rows in each order, makes ten Wiener calls per order, and returns bitwise identical scores. On those supported replay endpoints, internal same-cell grouping changes from 0% to 100%, and the mean candidate group size from one to four. This replay does not retroactively change historical runtime/grouping measurements or guarantee the same internal grouping for arbitrary callbacks and support patterns.

The machine-readable [index](../output/lmm-crossed-study/index.json) retains total, stage and kernel costs for every completed run, including factor rows, observation rows, evaluator callbacks, logical calls, grouped rows and callback seconds. Each run also keeps per-factor accounting, named draws, checkpoint and detailed diagnostics. Examples:

| Artifact | Warm-up rows | Construction rows | Production rows | Evaluator callbacks, total | Mean rows/same-factor call | Callback / wall seconds |
|---|---:|---:|---:|---:|---:|---:|
| core-prior-9000 | 2,400,000 | 0 | 21,600,000 | 20,001 | 4.0000 | 70.09 / 110.59 |
| core-quadratic-both | 6,000,000 | 5,400 | 18,000,000 | 20,002 | 4.0007 | 72.54 / 105.85 |
| sparse-prior-15000 | 1,000,000 | 0 | 15,000,000 | 32,001 | 4.0000 | 109.89 / 203.21 |
| sparse-both-5000 | 2,500,000 | 16,000 | 12,500,000 | 30,002 | 4.0041 | 102.96 / 166.03 |

Initialization rows are additional and included in totals (1,200 for core, 500 for sparse). Runs overlapped on this computer; wall-time ratios are not isolated timing experiments. `wall_seconds` also excludes the documented terminal archive/result materialization. A structural-update count is an event count, including rejected noncentered proposals; it is not an acceptance count.

## Validation at this study's completion

At the end of this study, all 29 focused tests and the compile/Ruff checks passed. That historical test set covered the analytic multivariate Gaussian conditional and joint law, induced crossed-level covariance, exact nonlinear residual acceptance, accepted/rejected cache integrity, guide construction costs, guide immutability/model-scoped caching, Huang–Wand scale/proposal/Jacobian cancellation, its conditional beta-prime distribution, the joint certified fiber law, DDM parity and data reconstruction, every-free-parameter diagnostics, and bitwise checkpoint continuation of the new routes and cyclic schedule. The final packing test checked both payload ordering and returned-panel identity. These are implementation checks, not posterior-accuracy proofs or a count of the current test suite.

The subsequent [follow-up](EXPERIMENTS_LNR.md) tested reference tails, chart coverage, discovery initialization, scale selection, scalar transports and full-covariance transports on DDM25 and LNR. It improved DDM25 reliability but did not establish a reliable LNR solution. It did not rerun these crossed comparisons. Research is now on hold; the mathematical possibilities retained in [RESEARCH_CROSSED.md](RESEARCH_CROSSED.md) are not an active work plan. No universal tuning policy, automatic route selector, posterior accuracy certification, SMC extension or new default is claimed.

## Complete artifacts and research overhead

All artifacts below are under `output/lmm-crossed-study/`. Data and configurations are saved per crossed run; the [environment](../output/lmm-crossed-study/environment.json) records the runtime. The end-of-study source closure was copied to `source/`; full-run source hashes are recorded where available. Early unary-run source hashes were not captured by that runner; later runs record them. Pre-existing uncommitted work was not reset; `pyproject.toml` was not changed by this study. No commit is claimed.

The 33 completed from-scratch runs contain **357,495,268 factor rows** and **10,030,954,232 scheduled observation rows** in aggregate. These research totals are not the cost of a single fit. Three interweaving runs failed in orchestration after their first complete production sweep, before retention counters could be updated. Their completed warm-up plus deterministic final-sweep work totals another **11,193,600 factor rows**. They are recorded in [failed-runs.json](../output/lmm-crossed-study/failed-runs.json), and none of their states was reused for a successful run. Callback time for the uncheckpointed last sweep was not retained and is not reported as zero. The subsequent integration test exercises that boundary and continuation.

Data generation, the separately recorded packing/fiber probes, and early unit/integration experiments are additional research work. Early uncheckpointed development-probe totals were not fully retained; the aggregate above must not be called a complete all-session query total. In contrast, every completed sampler run counts its initialization, construction, warm-up, rejected proposals and production inside its own from-scratch cost.

| Artifact (summary link) | Proposal / interweave | Draws/chain | Factor rows | Max Rhat | Min ESS |
|---|---|---:|---:|---:|---:|
| [balanced-both-5000](../output/lmm-crossed-study/balanced-both-5000/summary.json) | quadratic/both | 5,000 | 36,039,600 | 1.0578 | 102.4 |
| [balanced-prior](../output/lmm-crossed-study/balanced-prior/summary.json) | prior/none | 3,000 | 9,601,200 | 2.5216 | 4.8 |
| [balanced-prior-15000](../output/lmm-crossed-study/balanced-prior-15000/summary.json) | prior/none | 15,000 | 38,401,200 | 2.1829 | 5.1 |
| [balanced-prior-both](../output/lmm-crossed-study/balanced-prior-both/summary.json) | prior/both | 3,000 | 24,001,200 | 1.5482 | 7.1 |
| [balanced-quadratic](../output/lmm-crossed-study/balanced-quadratic/summary.json) | quadratic/none | 3,000 | 9,639,600 | 1.4187 | 8.5 |
| [balanced-quadratic-both-r2](../output/lmm-crossed-study/balanced-quadratic-both-r2/summary.json) | quadratic/both | 3,000 | 24,039,600 | 1.0420 | 73.5 |
| [balanced-quadratic-null](../output/lmm-crossed-study/balanced-quadratic-null/summary.json) | quadratic/none + fiber | 3,000 | 9,639,600 | 1.6019 | 6.7 |
| [balanced-quadratic-scales-r2](../output/lmm-crossed-study/balanced-quadratic-scales-r2/summary.json) | quadratic/scales | 3,000 | 19,239,600 | 1.2330 | 12.6 |
| [balanced-quadratic_joint](../output/lmm-crossed-study/balanced-quadratic_joint/summary.json) | quadratic_joint/none | 3,000 | 5,439,600 | 2.2296 | 5.1 |
| [confounded-both-5000](../output/lmm-crossed-study/confounded-both-5000/summary.json) | quadratic/both | 5,000 | 21,623,760 | 1.0678 | 51.7 |
| [confounded-prior](../output/lmm-crossed-study/confounded-prior/summary.json) | prior/none | 3,000 | 5,760,720 | 2.1358 | 5.2 |
| [confounded-prior-15000](../output/lmm-crossed-study/confounded-prior-15000/summary.json) | prior/none | 15,000 | 23,040,720 | 1.5511 | 7.2 |
| [confounded-quadratic](../output/lmm-crossed-study/confounded-quadratic/summary.json) | quadratic/none | 3,000 | 5,783,760 | 1.5949 | 6.8 |
| [confounded-quadratic_joint](../output/lmm-crossed-study/confounded-quadratic_joint/summary.json) | quadratic_joint/none | 3,000 | 3,263,760 | 2.5849 | 4.7 |
| [core-prior](../output/lmm-crossed-study/core-prior/summary.json) | prior/none | 3,000 | 9,601,200 | 1.0656 | 41.8 |
| [core-prior-9000](../output/lmm-crossed-study/core-prior-9000/summary.json) | prior/none | 9,000 | 24,001,200 | 1.0194 | 192.2 |
| [core-quadratic-both](../output/lmm-crossed-study/core-quadratic-both/summary.json) | quadratic/both | 3,000 | 24,006,600 | 1.0060 | 727.8 |
| [ddm25-both-seed2](../output/lmm-crossed-study/ddm25-both-seed2/summary.json) | quadratic/both | 3,000 | 1,203,300 | 1.2387 | 12.4 |
| [ddm25-prior](../output/lmm-crossed-study/ddm25-prior/summary.json) | prior/none | 3,000 | 400,100 | 2.0238 | 5.4 |
| [ddm25-prior-11000](../output/lmm-crossed-study/ddm25-prior-11000/summary.json) | prior/none | 11,000 | 1,200,100 | 1.6326 | 6.5 |
| [ddm25-prior-both](../output/lmm-crossed-study/ddm25-prior-both/summary.json) | prior/both | 3,000 | 1,200,100 | 1.2089 | 15.7 |
| [ddm25-quadratic](../output/lmm-crossed-study/ddm25-quadratic/summary.json) | quadratic/none | 3,000 | 403,300 | 1.2229 | 13.3 |
| [ddm25-quadratic-both-r2](../output/lmm-crossed-study/ddm25-quadratic-both-r2/summary.json) | quadratic/both | 3,000 | 1,203,300 | 1.0323 | 130.6 |
| [lnr-prior](../output/lmm-crossed-study/lnr-prior/summary.json) | prior/none | 3,000 | 304,076 | 4.5162 | 4.2 |
| [lnr-prior-both](../output/lmm-crossed-study/lnr-prior-both/summary.json) | prior/both | 3,000 | 912,076 | 2.8800 | 4.6 |
| [lnr-quadratic](../output/lmm-crossed-study/lnr-quadratic/summary.json) | quadratic/none | 3,000 | 310,498 | 18.6688 | 4.0 |
| [lnr-quadratic-both](../output/lmm-crossed-study/lnr-quadratic-both/summary.json) | quadratic/both | 3,000 | 918,498 | 4.5963 | 4.2 |
| [sparse-both-5000](../output/lmm-crossed-study/sparse-both-5000/summary.json) | quadratic/both | 5,000 | 15,016,500 | 1.0255 | 183.6 |
| [sparse-both-5000-seed2](../output/lmm-crossed-study/sparse-both-5000-seed2/summary.json) | quadratic/both | 5,000 | 15,016,500 | 1.0300 | 126.7 |
| [sparse-prior](../output/lmm-crossed-study/sparse-prior/summary.json) | prior/none | 3,000 | 4,000,500 | 2.6481 | 4.7 |
| [sparse-prior-15000](../output/lmm-crossed-study/sparse-prior-15000/summary.json) | prior/none | 15,000 | 16,000,500 | 1.9650 | 5.5 |
| [sparse-quadratic](../output/lmm-crossed-study/sparse-quadratic/summary.json) | quadratic/none | 3,000 | 4,016,500 | 1.6840 | 6.3 |
| [sparse-quadratic_joint](../output/lmm-crossed-study/sparse-quadratic_joint/summary.json) | quadratic_joint/none | 3,000 | 2,266,500 | 1.8918 | 5.6 |
