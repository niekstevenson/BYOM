# Adaptive local-work experiments

Historical research record. The automatic allocator, local repair and experimental fixed/random coupling described here have been removed from the active sampler. Their source archives preserve the tested implementations; see [README.md](README.md) for the retained baseline.

V4–V7 evidence, 2026-09-08. V7 restores the successful V3 global allocator and
retains the exact online local budget. DDM reproduces the complete passing V3
trajectory and deterministic cost counters exactly, with no refresh queries.
LNR's individual minimum ESS improves, but a collective correlation becomes
more limiting; its overall ESS is 17.37 at 1.66% more observation work than V3.
The online local move therefore does not establish an overall LNR improvement.
Earlier changes improved batching or avoided unnecessary pilots without solving
generic allocation and mixing. LNR remains unresolved.

The **fifteen completed fresh runs** below total **14,434,356,668 observation rows**,
**56,700,566 factor rows**, and **6,693,281 physical callbacks**. The six-run V4,
five-run V5 and two-run V6 records remain fully charged; the V7 pair follows them.
Separately scored probes, unit tests and historical V3 controls
are outside this total. It is not an all-session bill.

The mathematical proposal, feature construction and controller are described in
[RESEARCH_ADAPTIVE.md](RESEARCH_ADAPTIVE.md). The earlier controller studies are
in [EXPERIMENTS_EFFICIENCY.md](EXPERIMENTS_EFFICIENCY.md). The preceding
[saved-draw diagnosis](../output/lmm-efficiency-study/local-geometry-diagnosis.md)
performed zero additional likelihood evaluations; its artifacts are separate
from the paid fresh-run ledger below.

## Cross-study comparison and adaptivity audit, 2026-09-09

**The current V7 implementation is not the strongest measured LNR version.**
The earlier comparison of V7 with V3 alone omitted better earlier evidence.
The [saved-summary audit](../output/lmm-adaptive-study/lnr-best-ever-audit.json)
and [headline records](../output/lmm-adaptive-study/lnr-best-headlines.json)
compare the historical LNR, efficiency and adaptive studies without new
likelihood evaluations. The headline runs below all have four chains, 6000
discarded warm-up sweeps and 5000 retained draws per chain, with the same
current target and all six diagnostic families. Their archived LNR callback
sources match exactly. Seeds one/two are 20260905/20260906; a dash is untested.
Reported ESS is the minimum across all families, not just individuals.

| LNR configuration | Complete observation rows, millions/run | Seed one: max Rhat / min ESS | Seed two: max Rhat / min ESS |
|---|---:|---:|---:|
| Earlier Gaussian scale slice + supplementary covariance HMC | 2172.697208 | 1.09846 / 37.2095 | **1.05638 / 68.3522** |
| Earlier conditional-prior scalar + four-chart jumps | 1919.609208 | 1.07731 / 42.4053 | 1.17599 / 18.8707 |
| V4 automatic directional slice refresh | 2875.990662 | **1.06870 / 42.2770** | — |
| V3 automatic, no local refresh | 2230.654360 | 1.13890 / 22.7896 | — |
| V7 automatic online refresh, current code | 2267.745512 | 1.15743 / 17.3678 | — |

The 68.35 result is the highest all-family ESS among the audited comparable
5000-draw runs. Its same-configuration replication gives 37.21. The cheaper
prior-scalar control nearly matches V4's first-seed ESS but has worse Rhat and
performs much worse in its second seed. V4 has the strongest all-family ESS
among the tested automatic LNR variants. It also has substantially better
population-family diagnostics than V7, at a higher observation bill. These
facts identify useful controls; they do not establish a uniformly best sampler
or a stationary ESS-per-row ranking.

The two numbers in the user's question refer to different versions: **42.28
is V4's overall minimum ESS; 17.37 is V7's overall minimum ESS**. V7's individual
minimum is 35.93. Separately, V5's individual ESS is 42.93 while its overall
minimum is 26.89; that family-only value must not be used as the headline.

| LNR configuration | Complete factor rows | Same-factor grouped fraction | Mean rows / same-factor call |
|---|---:|---:|---:|
| Earlier Gaussian scale slice + HMC, each seed | 2,609,764 | 100% | 4.0396 |
| Earlier prior-scalar control, each seed | 2,305,764 | 100% | 4.0449 |
| V4 refresh | 3,447,339 | 94.470% | 3.2256 |
| V3 automatic | 2,679,380 | 100% | 4.0386 |
| V7 refresh | 2,724,062 | 99.567% | 3.9672 |

All initialization, construction, warm-up, rejected endpoints and retained
sampling are charged. The linked headline records include full stage costs,
callbacks and callback seconds; the original ledgers retain wall times.
V4's local refresh alone costs 1045.22 million observations versus V7's 37.09
million. Changing both the operator and its allocated work prevents attributing
the mixing difference to either one alone. Older standard-sampler successes
with different floors or longer retained horizons are not equivalent controls.

Current automatic behavior is narrower than full online learning:

| Choice | Implemented adaptation | Retained behavior |
|---|---|---|
| Optional population/fixed block | Warm-up allocation from movement and observation cost | Off or every 1, 2, 4, 8, 16 or 32 sweeps; interval frozen |
| Scale/effect and covariance-HMC steps for each term | Same warm-up allocator | Off or the same discrete intervals; frozen |
| Joint fixed/random-term replacement | Available when `fixed_coupling="term"` is supplied | Warm-up selects its cadence; frozen |
| Local repair eligibility, geometry and effort | Free fits to already-paid warm-up states and lag estimates | Frozen; no new level activation from retained history |
| Local repair query count | Exact auxiliary selection from the current retained state | Zero to four proposal slots per chain and enabled level each sweep |

Global allocation updates every 256 eligible warm-up sweeps. Local fitting
requires a non-final 256-sweep update; a short warm-up can therefore enable no
repair. The local state statistic is a fitted directional displacement, not
a rolling retained-ESS monitor. A zero count spends no likelihood rows. The
API still defaults to `interweave="none"`, and the user supplies the proposal
and transport menu. Thus automatic cadences and exact online local spending
exist, but the requested fully automatic discovery and budgeting are incomplete.

In the V3 and V7 LNR runs, all three global rates are one. The strongest earlier
common configuration instead runs HMC every second sweep, with location and
scalar updates every sweep. Automatic allocation therefore spends twice as
many retained HMC passes without better measured LNR mixing. Changed warm-up
paths and learned geometry prevent attributing the loss to that cadence alone.
The next discriminating comparison should hold global learning and geometry
fixed while testing the actual V4 slice operator, then test its allocation
separately. The [research audit](RESEARCH_ADAPTIVE.md#refinement-audit-2026-09-09)
records the exact online-selection boundary and variable slice-row cost. No
new sampler run or runtime change was made for this audit.

## V4 scope and reproducibility

All six runs start fresh with four chains, 5000 retained draws, seed 20260905
and one likelihood worker. Unary warm-up is 6000 sweeps, with `quadratic_t`,
four independent-jump charts, diagonal warm-up, warm-up scale selection,
Hamiltonian covariance transport, automatic interweaving and separate fixed
updates. Each unary ablation changes only `--no-local-refresh`. Gaussian
warm-up is 1000, with `quadratic`, automatic interweaving, term coupling and
scalar covariance transport; data seed is also 20260905.

The two unary pairs ran concurrently within each pair; the Gaussian runs ran
sequentially alongside them. Timing therefore includes contention. No chains
were extended or restarted. No fitted proposal or posterior state was reused.
The same archived benchmark factories, likelihoods, priors and immutable data
serve both unary arms. Gaussian arrays and declared targets match their V3
controls exactly. Selection and warm-up paths can differ between ablation
arms: this tests the availability of refresh, not a forced identical retained
schedule. One seed cannot establish an expected efficiency improvement.

Exact commands, source hashes, data hashes, per-kernel costs and named diagnostic
coordinates are in [results.json](../output/lmm-adaptive-study/results.json),
[execution.json](../output/lmm-adaptive-study/execution.json), and
[gaussian-results-v4.json](../output/lmm-adaptive-study/gaussian-results-v4.json).
The [source archive](../output/lmm-adaptive-study/source-adaptive-v4.zip) has
SHA256 `bed6f9068de74479085808cadc8e8cdcf07323a13f11ff66f56e1ee4f3635eca`;
the unary source digest is
`4a2f39d41aec112211d80d8f1a706659f787fb6ac8ce16aea509947f9fb2c146`.
The Gaussian runner is separately preserved in
[source-gaussian-driver-v4.zip](../output/lmm-adaptive-study/source-gaussian-driver-v4.zip);
its shared engine files match the same archive. V4 remains an immutable tested
snapshot if later implementation changes replace it.

## V4 complete costs

These **six fresh runs** total **6,049,591,078 observation rows**, **14,255,163
factor rows**, and **3,037,300 physical callbacks**. This excludes historical
controls, unit tests and separately recorded probes; it is not an all-session
bill. Every construction, initialization, rejected proposal, slice expansion,
slice shrinkage and production likelihood query in these runs is included.
The collector verifies that factor, kernel and stage ledgers reconcile.

Observation quantities below are millions. A DDM25 factor row evaluates 200
trials; LNR trial counts vary by participant and retain multiplicities. Each
Gaussian cell has four observations. Factor-row counts alone cannot compare
their expensive work.

| Run directory under `output/lmm-adaptive-study/` | Total observations | Warm-up | Production | Init + construction | Factor rows | Physical callbacks |
|---|---:|---:|---:|---:|---:|---:|
| lnr-v4-refresh | 2875.990662 | 1210.873535 | 1643.667919 | 21.449208 | 3,447,339 | 1,068,749 |
| lnr-v4-no-refresh | 2200.283800 | 913.394592 | 1265.440000 | 21.449208 | 2,642,900 | 654,322 |
| ddm25-v4-refresh | 524.314000 | 269.609600 | 252.124400 | 2.580000 | 2,621,570 | 735,087 |
| ddm25-v4-no-refresh | 435.540000 | 232.960000 | 200.000000 | 2.580000 | 2,177,700 | 541,250 |
| gaussian-easy-v4 | 6.704836 | 1.903396 | 4.800000 | 0.001440 | 1,676,209 | 18,214 |
| gaussian-funnel-v4 | 6.757780 | 1.956340 | 4.800000 | 0.001440 | 1,689,445 | 19,678 |

Grouping refers to rows sharing one factor, not cross-factor concurrency. The
Gaussian physical callback groups several factors; it represents 428,709 and
436,594 logical same-factor calls respectively. Unary physical and logical
callback counts coincide. Larger construction panels explain whole-run means
slightly above four in the no-refresh runs.

| Run | Grouped rows | Mean rows / same-factor call | Callback seconds | Wall seconds | Refresh observation rows |
|---|---:|---:|---:|---:|---:|
| LNR refresh | 94.470% | 3.2256 | 111.113 | 339.989 | 1,045,215,342 |
| LNR no refresh | 100% | 4.0391 | 81.339 | 253.364 | 0 |
| DDM25 refresh | 97.230% | 3.5663 | 129.506 | 252.852 | 99,734,000 |
| DDM25 no refresh | 100% | 4.0235 | 104.760 | 208.607 | 0 |
| Gaussian easy | 99.527% | 3.9099 | 0.308 | 21.522 | 263,716 |
| Gaussian funnel | 99.225% | 3.8696 | 0.328 | 21.794 | 316,660 |

The refresh callbacks alone group 84.727% of LNR rows, averaging 2.376 rows
per same-factor call; DDM groups 85.435%, averaging 2.403. Ragged slice brackets
therefore measurably reduce within-site grouping. Gaussian refresh work occurs
only in discarded warm-up. All runs retain production costs separately in JSON.

## V4 diagnostic families and selected work

Each entry is maximum rank split Rhat / minimum rank bulk ESS for that family.
The required criteria are **Rhat < 1.05 and ESS > 100 for every family**.
Convergence diagnostics do not by themselves prove target correctness.

| Run | Native | Reporting | Raw | Conditional | Density | Individual |
|---|---:|---:|---:|---:|---:|---:|
| LNR refresh | 1.0390 / 91.87 | 1.0475 / 89.21 | 1.0584 / 83.12 | 1.0298 / 140.49 | 1.0206 / 135.36 | 1.0687 / 42.28 |
| LNR no refresh | 1.1564 / 17.63 | 1.1564 / 17.63 | 1.1817 / 15.61 | 1.0428 / 136.74 | 1.1088 / 25.82 | 1.1576 / 17.48 |
| DDM25 refresh | 1.0397 / 81.15 | 1.0397 / 81.15 | 1.0412 / 80.68 | 1.0407 / 79.61 | 1.0101 / 506.65 | 1.0330 / 102.01 |
| DDM25 no refresh | 1.0168 / 224.29 | 1.0176 / 224.29 | 1.0216 / 217.70 | 1.0107 / 402.94 | 1.0063 / 271.47 | 1.0104 / 349.04 |

LNR refresh remains limited by `kmat:t0_Eneutral` (Rhat 1.06870 / ESS 42.28).
Its selected refresh rate is four per sweep at `kmat`, two at `vf1t`, one at
`kd6t`, and smaller rates at six other levels; scalar and Hamiltonian menu rates
are one and population location is off. The no-refresh arm keeps all three
hierarchy menu rates at one and is limited by
`local_log_variance:t0_Eneutral` (Rhat 1.18166 / ESS 15.61). Both allocation
proxies declare their movement constraint infeasible. Local direction learning
and additional work improve this seed's diagnostics but do not solve the
remaining individual and collective scale dependence.

DDM refresh selects population location at 1/16, scalar transport at one,
refresh at levels 8 and 20 at one each, and no Hamiltonian move. It is limited
by `conditional_mu:log_sv` (ESS 79.61), although its individual family passes.
Without refresh, population location and scalar transport each have rate 1/2;
all families pass, with worst ESS 217.70 at `local_log_variance:v_effect`.
Both proxies report feasible coverage. The refresh arm's false prediction of
sufficient movement, and its changed hierarchy schedule, prevent attributing
the loss simply to an ineffective slice at the selected sites.

Gaussian easy has Rhat 1.00064 / ESS 6155.82, limited by `hierarchy:A:log_sd_0`;
funnel has Rhat 1.02095 / ESS 311.65, with smallest ESS at
`hierarchy:B:log_sd_1`. Both keep only the interaction's joint fixed/random
update at one per sweep and turn other optional moves off. Their V3 controls
cost 6.44112 million observations each, so V4's exploratory refresh work adds
4.1–4.9% without a demonstrated diagnostic advantage.

V3 unary controls cost 2230.65436 million LNR observations (Rhat 1.13890 /
ESS 22.79) and 433.9 million DDM observations (1.02321 / 241.63). V4 without
refresh does not establish a controller improvement over them. The LNR results
are insufficiently mixed for a stationary ESS-per-row efficiency claim.
The failed result is specific to this learned linear slice and this controller;
it does not rule out a normalized learned proposal, a better measured scheduling
feature, or another local geometry mechanism.

## V5: one-endpoint empirical Student refresh

V5 replaces the active directional slice with an exact independence-MH update
from a normalized Student reference fitted to paid warm-up predictor
coordinates. Fixed repeated endpoints are batched together and replayed as
ordinary MH steps. It also adds an identifiable local-cloud-mean feature and a
lag-based first-activation gate. These changes were derived and audited before
the fresh tests; they are not individually isolated by the V4/V5 comparison.
All unary and Gaussian seed, draw, warm-up and prior settings remain as above.
No retained samples, starts or fits were transferred between versions.

The five completed V5 runs add **2,940,871,704 observation rows**, **32,235,264
factor rows**, and **1,107,224 physical callbacks**. Source and execution details
are in [results-v5.json](../output/lmm-adaptive-study/results-v5.json) and
[execution-v5.json](../output/lmm-adaptive-study/execution-v5.json).
The [V5 source archive](../output/lmm-adaptive-study/source-adaptive-v5.zip) has
SHA256 `52a19521cd2c30ccae4f620319f457c2a9244b887c6f7fa52266e4a811b6270a`,
and unary source digest
`4b107fd7b6339a6681e9e409c11544ffaa622e2e4bb865e2cd2542cd06443ce6`.
The Gaussian runner is unchanged and verified against its earlier addendum.
No sampler process remains from these five runs.

| V5 run | Total observation M | Warm-up M | Production M | Factor rows | Physical callbacks | Mean rows / same-factor call | Callback / wall seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| lnr-v5-refresh | 2142.257016 | 953.807808 | 1167.000000 | 2,570,580 | 596,242 | 4.3113 | 71.279 / 262.225 |
| ddm25-v5-refresh | 394.159200 | 234.579200 | 157.000000 | 1,970,796 | 459,524 | 4.2888 | 88.606 / 188.206 |
| gaussian-easy-v5 | 6.441120 | 1.639680 | 4.800000 | 1,610,280 | 13,418 | 4.0003 | 0.247 / 20.853 |
| gaussian-funnel-v5 | 6.441120 | 1.639680 | 4.800000 | 1,610,280 | 13,418 | 4.0003 | 0.243 / 20.777 |
| crossed-balanced-v5 | 391.573248 | 84.584448 | 306.355200 | 24,473,328 | 24,622 | 4.1277 | 70.286 / 150.533 |

All five group **100%** of rows within factors. Initialization plus construction
remains 21.449208 million observations for LNR, 2.58 million for DDM, and 1440
for each Gaussian check; crossed DDM uses 633,600. Each Gaussian run has 402,540 logical same-factor
calls. Refresh alone costs 273,518,496 LNR observations at 7.857 rows per
same-factor call, and 34,819,200 DDM observations at 12.873 rows per call.
Thus batching works as designed. Neither grouping nor a lower row bill implies
an efficiency improvement when the chains fail the mixing criteria.

| V5 run | Native | Reporting | Raw | Conditional | Density | Individual |
|---|---:|---:|---:|---:|---:|---:|
| LNR | 1.0913 / 34.10 | 1.1034 / 29.28 | 1.1147 / 26.89 | 1.0372 / 98.83 | 1.0360 / 92.47 | 1.0785 / 42.93 |
| DDM25 | 1.1755 / 16.46 | 1.1755 / 16.46 | 1.1774 / 16.30 | 1.1811 / 16.04 | 1.0202 / 221.69 | 1.1419 / 19.43 |

LNR's worst coordinate becomes `local_fisher_corr:12,6` (Rhat 1.11468 / ESS
26.89). Its individual minimum ESS is 42.93, close to V4 slice's 42.28, while
the complete row bill falls 25.5%. The selected schedule keeps scalar and
Hamiltonian menu rates at one, population location off, and refresh at levels
0, 4, 8, 10, 18 with rates 1, 2, 4, 4, 2 respectively. The proxy declares
infeasibility. This is a cost/geometry tradeoff with persistent hierarchy
dependence, not a successful LNR result.

DDM is again limited by `conditional_mu:log_sv`, now with Rhat 1.18109 / ESS
16.04. The controller selects no population-location or Hamiltonian move,
scalar rate 1/4, and refresh at levels 2 and 18 at four each. It claims feasible
coverage, but the retained chains contradict that prediction. The extra
cloud-mean feature alone did not make this allocation reliable. Warm-up
discovery, the empirical proposal and the changed allocation are confounded;
the experiment does not by itself assign their separate causal contributions.

Both Gaussian cases have **zero fitted refresh references, zero refresh
events and zero paid refresh rows**, not merely zero production refreshes.
Their saved coefficient, predictor and likelihood arrays are bitwise equal to
their matched V3 runs. Easy gives Rhat 1.00089 / ESS 6118.45; funnel gives
1.01658 / 317.86. This is direct evidence that the activation gate avoids the
263,716 / 316,660 unnecessary observation rows paid by their V4 checks while
preserving their successful baseline trajectories. It does not validate the
gate or allocation on all nonlinear targets.

## Crossed V5 verification

The additional `crossed-balanced-v5` run uses the same immutable 25-by-12
balanced data as V3: four chains, warm-up 1000, retained 5000, seed 20260905,
`quadratic`, automatic interweaving, term coupling, and ordinary noncentered
scale updates (`covariance_transport=none`). It reuses neither fitted guides nor
states. [crossed-results-v5.json](../output/lmm-adaptive-study/crossed-results-v5.json)
verifies exact data arrays, target identity and graph fingerprint against V3,
and archives the unchanged crossed runner/model in the
[source addendum](../output/lmm-adaptive-study/source-crossed-driver-v5.zip).

The run fails at fixed `log_sv` (Rhat 1.07882 / ESS 75.64). All other diagnostic
families pass. It retains `log_sv` location at 1/32, participant scale at one,
and four refreshes at participant 22 per sweep; all other optional rates are
zero. The proxy declares infeasibility. Its reference refresh costs 15,406,848
observations, with 15.855 rows per same-factor call. The full run has 5,929,032
logical same-factor calls; cross-factor batching explains the much smaller
24,622 physical-callback count. The matching V3 run passed at Rhat 1.04620 /
ESS 106.70 using 490.5984 million observations. V5's 20.2% lower bill comes with
failed convergence, so this is not a successful efficiency result.

| Crossed V5 family | Maximum Rhat | Minimum bulk ESS |
|---|---:|---:|
| fixed:log_v | 1.0006 | 3147.38 |
| fixed:v_effect | 1.0011 | 4779.98 |
| fixed:log_a | 1.0012 | 2268.03 |
| fixed:a_effect | 1.0016 | 2623.04 |
| fixed:log_t0 | 1.0006 | 3744.51 |
| fixed:t0_effect | 1.0005 | 2388.36 |
| fixed:probit_z | 1.0038 | 1455.53 |
| fixed:log_sv | 1.0788 | 75.64 |
| effects:participant | 1.0314 | 151.60 |
| log_scales:participant | 1.0133 | 439.10 |
| correlations:participant | 1.0361 | 127.88 |
| effects:item | 1.0033 | 1432.41 |
| log_scales:item | 1.0016 | 3140.94 |
| correlations:item | 1.0012 | 2656.85 |
| factor_log_likelihood | 1.0148 | 441.33 |
| total_log_likelihood | 1.0075 | 921.09 |

## V6: state-responsive local query counts

The fresh V6 pair retains the same C4 / warm-up 6000 / retained 5000 / seed
20260905 unary settings. It fits local references from already-paid warm-up
states and uses an auxiliary state-responsive count from zero to four per
chain, with the cheap M=128 identity guard. The mathematical correction and
limitations are in [RESEARCH_ADAPTIVE.md](RESEARCH_ADAPTIVE.md). There is no
additional warm-up phase and no paid refresh fitting query.

The pair adds **2,742,248,374 observation rows**, **5,316,577 factor rows**, and
**1,322,914 physical callbacks**. The
[V6 results](../output/lmm-adaptive-study/results-v6.json) retain nullable online
rates and all per-level costs. The
[source archive](../output/lmm-adaptive-study/source-adaptive-v6.zip) has SHA256
`eff2ab5d9e7d69da773b115252c3fcee64e5cf3114d55a2eb63178983b97f5da`;
unary source digest is
`31b770d21c1b5dd3f0bc7bc461257c89074e3557d176023eaeb26619eac381be`.
Archived likelihood/prior-factory and shared model/covariance sources are
byte-identical to V5, and immutable data hashes match the V4 study manifest.

Both actual final warm-up checkpoints were observed before production. Their
kernel ledgers contain **zero refresh queries**, recorded in the
[warm-up cost audit](../output/lmm-adaptive-study/warmup-cost-audit-v6.json).
The collector checks these warm-up totals against the completed-run summaries;
the audit itself reads metadata only and performs zero likelihood evaluations.

| V6 run | Total observation M | Warm-up M | Production M | Init + construction M | Factor rows | Physical callbacks |
|---|---:|---:|---:|---:|---:|---:|
| lnr-v6-refresh | 2209.748374 | 913.394592 | 1274.904574 | 21.449208 | 2,654,077 | 660,464 |
| ddm25-v6-refresh | 532.500000 | 217.420000 | 312.500000 | 2.580000 | 2,662,500 | 662,450 |

LNR groups 99.8825% of complete rows, averaging 4.0185 rows per same-factor
call; callback / wall time is 74.205 / 237.598 seconds. DDM groups 100%,
averaging 4.0192, with 120.245 / 240.615 seconds. Timing includes concurrent
execution. Every paid refresh query occurs in production.

| V6 run | Native | Reporting | Raw | Conditional | Density | Individual |
|---|---:|---:|---:|---:|---:|---:|
| LNR | 1.1322 / 23.48 | 1.1322 / 23.48 | 1.1532 / 21.19 | 1.0384 / 178.84 | 1.1372 / 20.84 | 1.1667 / 18.98 |
| DDM25 | 1.0265 / 129.28 | 1.0265 / 129.28 | 1.0293 / 127.41 | 1.0290 / 126.70 | 1.0103 / 676.61 | 1.0210 / 164.89 |

Only LNR `kmat` and `na1t` activate the online refresh. Their serialized rates
are `null`, meaning state-dependent counts, not zero or a frozen cadence.
Actual paid rows per chain per production sweep average 0.33805 and 0.22080.
`kmat` uses 6761 factor / 5,719,806 observation rows; `na1t` uses 4416 /
3,744,768. Refresh totals 9,464,574 observations, with 72.10% grouped rows
and 1.820 rows per same-factor call. Variable per-chain counts therefore reduce
grouping within this small extra workload.

LNR keeps population-location, scalar and Hamiltonian menu rates at one and
its proxy declares infeasibility. Its warm-up bill and selected hierarchy rates
equal V4's no-refresh arm. Minimum ESS rises from that arm's 15.61 to 18.98
with 0.43% more complete rows, but `kmat:t0_Eneutral` still fails at Rhat
1.16666. This does not demonstrate that the low local query budget resolves
the measured slow direction, and the failed chains cannot support a stationary
ESS-per-row efficiency claim.

All DDM refresh rates are numeric zero and its complete run has no paid local
refresh queries. The selected population-location rate is 1/8, scalar and
Hamiltonian menu rates are one, and the proxy declares feasibility. All families
pass; minimum ESS is 126.70 at `conditional_mu:log_sv`. The passing V4
no-refresh control costs 435.54 million observations with ESS 217.70, versus
532.5 million / 126.70 here. Thus the current DDM run succeeds as a convergence
check but does not establish a more efficient allocation.

## V7: restore the V3 global allocator and retain online local work

This consolidation restores V3's full spectral global allocator and original
global feature prefix, while retaining V6's exact online auxiliary local budget.
Global and local histories have their own 256 / 512 limits. The same generic
algorithm and flags run both benchmarks: C4, warm-up 6000, retained 5000,
seed 20260905. Both actual warm-up ledgers again verify zero paid refresh queries.
No starts, fitted geometry or retained draws were reused.

The pair adds **2,701,645,512 observation rows**, **4,893,562 factor rows**, and
**1,225,843 physical callbacks**. Full results and provenance are in
[results-v7.json](../output/lmm-adaptive-study/results-v7.json) and
[execution-v7.json](../output/lmm-adaptive-study/execution-v7.json).
The [V7 source archive](../output/lmm-adaptive-study/source-adaptive-v7.zip) has
SHA256 `2bbbd7ee51f8a968efc8a7d84e86f1e77bc8e238626c9560bd2d8e187de7f73a`;
unary source digest is
`5ce6f19965bdce0d629dd3f0e75f36049c132910da668420846762c3daf7f74a`.
Both original V3 control source digests are verified against their archive.
Likelihood/prior/model sources and immutable data remain unchanged.

| V7 run | Total observation M | Warm-up M | Production M | Init + construction M | Factor rows | Physical callbacks |
|---|---:|---:|---:|---:|---:|---:|
| lnr-v7-refresh | 2267.745512 | 943.765152 | 1302.531152 | 21.449208 | 2,724,062 | 686,643 |
| ddm25-v7-refresh | 433.900000 | 206.320000 | 225.000000 | 2.580000 | 2,169,500 | 539,200 |

LNR groups 99.5666% of complete rows, averaging 3.9672 rows per same-factor
call, with callback / wall time 74.604 / 243.247 seconds. DDM groups 100%,
averaging 4.0236, with 97.657 / 189.162 seconds. All refresh queries occur in
production. Times reflect concurrent execution and are not claimed identical
to historical controls.

| V7 run | Native | Reporting | Raw | Conditional | Density | Individual |
|---|---:|---:|---:|---:|---:|---:|
| LNR | 1.0949 / 27.77 | 1.1248 / 21.04 | 1.1574 / 17.37 | 1.0479 / 104.01 | 1.0566 / 48.63 | 1.0938 / 35.93 |
| DDM25 | 1.0225 / 249.98 | 1.0225 / 249.98 | 1.0232 / 241.82 | 1.0230 / 241.63 | 1.0057 / 473.34 | 1.0200 / 281.14 |

DDM selects population location at 1/4, scalar transport at one, Hamiltonian
off, and all local refresh rates zero. The
[exact saved-artifact comparison](../output/lmm-adaptive-study/ddm-v7-v3-exact-comparison.json)
passes for **every saved draw and log-likelihood array, final state/cache,
predictor moments, RNG state, frozen proposal scale/tuning, movement statistic,
and non-time cost counter**. Its complete `draws.npz` SHA is identical to V3.
All diagnostic values also match. This is direct evidence of no trajectory or
likelihood-work impact in this zero-refresh case, not merely similar Rhat/ESS.
The fresh V7 run's full 433.9 million observations are still charged again.

LNR keeps all three hierarchy menu rates at one and activates online refresh
at ten levels. Actual paid rows per chain per sweep range from 0.01735 to
0.58920; the full per-level map is in JSON. Refresh costs 44,682 factor rows /
37,091,152 observation rows, with 73.58% grouped and 1.926 rows per same-factor
call. Its total cost is exactly the V3 bill plus that refresh work; the warm-up
bill and selected hierarchy rates match V3.

The individual minimum ESS rises from V3's 22.79 to 35.93, but the overall
minimum falls to 17.37 at `local_fisher_corr:11,6` (Rhat 1.15743). The proxy
still declares global infeasibility. This one-seed result does not establish
an overall efficiency gain or resolve the remaining collective dependence.
No longer chains or additional paid replication were run after this result.
