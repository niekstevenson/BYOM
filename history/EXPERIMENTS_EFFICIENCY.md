# Fixed-effect absorption and scheduling: fixed-horizon evidence

Historical research record. The automatic allocator, local repair and experimental fixed/random coupling described here have been removed from the active sampler. Their source archives preserve the tested implementations; see [README.md](README.md) for the retained baseline.

Across **28 fresh benchmark runs**, final v3 meets **rank Rhat < 1.05 and bulk ESS > 100 in every declared family** on both Gaussian fixtures and on unary DDM25 under both tested seeds, using fewer observations than their manual controls. Crossed balanced DDM passes seed one but narrowly fails seed two at ESS 97.39; its fresh manual seed-two control also fails at ESS 89.99. **LNR remains unresolved:** v3 gives Rhat 1.1389 / ESS 22.79 with separate updates and 1.2196 / 12.87 with optional term coupling. The earlier v1/v2 tables below are historical development evidence, not recommendations. These results do not establish a universally reliable default, and no unsuccessful chain was extended beyond 5,000 retained draws.

The tables emphasize **observation rows**, including construction, initialization, warm-up, rejected proposals and production. A Gaussian factor contains four two-dimensional observations; a DDM25 factor contains 200 trials; LNR factor sizes vary. Factor rows are callback-level likelihood vectors, not equal amounts of observation work. Even observation counts are not interchangeable hardware costs across likelihood families. Timings were collected with other benchmark processes active.

## Crossed Gaussian fixtures

[The thin runner](../output/lmm-refinement-study/baseline-cleanup/run_lmm_efficiency.py) constructs 6 A levels crossed with 5 B levels, 30 occupied cells, two response channels and 120 observations. Both random terms have full 2×2 Huang–Wand covariance priors. A group-constant covariate is absorbed through a certified level-dependent map. A within-cell pattern `z_A*z_B + 0.8*z_A + 0.6*z_B` increases the combined random-design rank from 10 to 11 and remains a genuinely unabsorbed fixed effect. There are 32 free parameters; diagnostics also include native covariances, raw-cloud summaries, predictors, factor likelihoods and joint density.

The easy case has observation standard deviations `(0.35, 0.35)`. The funnel case uses `(0.35, 3)` and much smaller second-channel random-effect scales and HW calibration. These are two distinct declared targets, not a controlled single-change explanation of a funnel. Each case's four runs have bitwise identical data, target and graph fingerprints and identical source hashes.

Every run has four chains, 1,000 warm-up sweeps, 5,000 retained draws, sampler/data seed **20260905**, one worker, `proposal="quadratic"` and auxiliary Gaussian scalar-slice transport. Starts and guides are freshly constructed. Routes below are `interweave/fixed_coupling`; `scale` coupling is a tested, subsequently removed option. Construction is **960 observation rows** and initialization **480** per run; add those to warm-up and production to recover the total.

| Case | Route | Total observations (M) | Warm-up / production (M) | Max Rhat / min ESS | Physical callbacks | Callback / wall seconds |
|---|---|---:|---:|---:|---:|---:|
| easy | both/separate | 16.321440 | 2.720160 / 13.599840 | 1.00092 / 3684.69 | 34,002 | 0.61 / 34.20 |
| easy | auto/separate | 8.913120 | 1.711680 / 7.200000 | 1.00123 / 3433.63 | 18,568 | 0.34 / 22.11 |
| easy | auto/term | 6.257760 | 1.456320 / 4.800000 | 1.00125 / 5489.57 | 13,036 | 0.24 / 18.30 |
| easy | auto/scale, removed | 8.822880 | 1.621440 / 7.200000 | 1.00128 / 3223.58 | 18,380 | 0.34 / 22.17 |
| funnel | both/separate | 16.321440 | 2.720160 / 13.599840 | 1.00425 / 1942.38 | 34,002 | 0.64 / 35.83 |
| funnel | auto/separate | 11.788800 | 1.887360 / 9.900000 | 1.00642 / 1399.42 | 24,559 | 0.46 / 28.72 |
| funnel | auto/term | 8.716320 | 1.514880 / 7.200000 | 1.00305 / 1291.20 | 18,158 | 0.33 / 24.63 |
| funnel | auto/scale, removed | 8.822880 | 1.621440 / 7.200000 | 1.00977 / 325.87 | 18,380 | 0.35 / 22.36 |

All rows are evaluated in same-factor batches larger than one; mean rows per same-factor callback range from **4.00012 to 4.00031**. Callback time is small, so these fixtures discriminate mixing and paid-row accounting rather than model expensive-likelihood wall time.

In the easy case, automatic term coupling uses 61.7% fewer observations and raises minimum ESS, giving 3.89 times the observed minimum ESS per row. In the funnel case it saves 46.6% of observations with lower minimum ESS, giving 1.24 times the observed minimum ESS per row. These are one-seed comparisons of converged diagnostics, not an accuracy proof or a universal rate. Funnel scale coupling loses most of that advantage: its limiting population mean has ESS 325.87, and its minimum ESS per row is only 31% of the manual baseline.

The frozen easy auto/separate schedule omits optional population/group locations and both scales. Easy auto/term keeps population coupling at rate 0.5, replacing a term-B local wave, and omits the other optional moves. Funnel auto/separate keeps population location at 0.125 and both scales at 0.5; auto/term uses population coupling at 0.25 and scales at 0.5. The removed auto/scale route prunes both scale hosts and has no separate population-location option, illustrating a lost mixing job despite valid mandatory centered/local transitions. Full cadence, named limiting coordinates and all family results are in [gaussian-summary.json](../output/lmm-efficiency-study/gaussian-summary.json).

## Unary DDM25 and LNR

These runs use four chains, **6,000 warm-up sweeps and 5,000 retained draws**, seed **20260905**, and one worker. Their common starting configuration uses local Student proposals, four independent-jump charts, calibrated diagonal discovery for the first half of warm-up, frozen warm-up scale selection, one centered HW covariance scan, auxiliary Gaussian scalar slices and likelihood-marginal covariance HMC. Manual `both/separate` performs scalar moves every released sweep and supplemental HMC on alternate sweeps. Automatic scheduling can reduce optional move frequencies. All runs start and fit independently; posterior states and guides are not reused.

The two historical manual controls below come from [the prior study](EXPERIMENTS_LNR.md), not new executions. Benchmark loader/likelihood/calibration source hashes match the new v1 archive: DDM `ac35a4f8a36b…`, LNR `a9bb0c1e2d8f…`; the immutable datasets and declared full-HW targets are unchanged. Historical unary summaries do not provide a separate saved-data hash, so this is source/data-loader verification rather than a byte comparison of serialized data. Earlier LNR results using a lower-time floor are different-target evidence and are excluded.

DDM25 construction costs **2.560000 million observations** and initialization **0.020000 million** per run. All rows are grouped; mean same-factor batch sizes in table order are 4.01494, 4.02645, 4.01954, 4.01954 and 4.03308.

| DDM25 route | Total observations (M) | Warm-up / production (M) | Max Rhat / min ESS | Physical callbacks | Callback / wall seconds | Limiting quantity |
|---|---:|---:|---:|---:|---:|---|
| both/separate, historical | 682.580000 | 330.000000 / 350.000000 | 1.02930 / 297.70 | 850,050 | 154.61 / 261.53 | raw correlation `(7,5)` |
| auto/separate, v1 | 386.700000 | 184.120000 / 200.000000 | 1.05018 / 70.47 | 480,200 | 91.02 / 184.25 | conditional mean `log_sv` |
| both/term, v1 | 522.580000 | 270.000000 / 250.000000 | 1.12381 / 23.94 | 650,050 | 122.89 / 191.11 | raw log variance `v_effect` |
| both/scale, removed | 522.580000 | 270.000000 / 250.000000 | 1.06562 / 57.90 | 650,050 | 126.60 / 243.47 | conditional mean `log_sv` |
| auto/separate, spectral v2 | 309.640000 | 169.560000 / 137.500000 | 1.04402 / 98.66 | 383,875 | 73.19 / 156.81 | conditional mean `log_sv` (ESS) |

LNR construction costs **21.385936 million observations** and initialization **0.063272 million** per run. All rows are grouped; mean same-factor batch sizes in table order are 4.03964, 4.11286, 4.05184, 4.05184 and 4.11004.

| LNR route | Total observations (M) | Warm-up / production (M) | Max Rhat / min ESS | Physical callbacks | Callback / wall seconds | Limiting ESS quantity |
|---|---:|---:|---:|---:|---:|---|
| both/separate, historical | 2172.697208 | 1043.988000 / 1107.260000 | 1.09846 / 37.21 | 646,038 | 72.57 / 186.50 | individual `kd6t:t0` |
| auto/separate, v1 | 777.043432 | 439.234224 / 316.360000 | 1.42219 / 8.39 | 226,936 | 28.42 / 104.25 | individual `kmat:t0_Eneutral` |
| both/term, v1 | 1666.521208 | 854.172000 / 790.900000 | 2.09451 / 5.29 | 494,038 | 59.73 / 153.84 | raw correlation `(6,5)` |
| both/scale, removed | 1666.521208 | 854.172000 / 790.900000 | 1.12772 / 23.13 | 494,038 | 61.50 / 194.62 | individual `kd6t:t0` |
| auto/separate, spectral v2 | 796.404664 | 458.595456 / 316.360000 | 1.38943 / 8.85 | 232,750 | 29.47 / 108.49 | raw log variance `t0_Eaccuracy` |

The reported extrema cover native hierarchy, reporting covariance, raw cloud, conditional means, density and individual-effect families. Every new v1/v2 unary run in these tables fails at least one threshold. LNR's historical control also fails. Lower row counts therefore do **not** establish stationary ESS-per-row improvements.

The removed scale attachment draws an associated fixed block jointly with a scalar transport, sharing the endpoint evaluation and acceptance. Manual DDM/LNR fixed acceptance is 0.3498/0.2745, but neither comparison passes; this did not justify retaining another coupling mechanism. Spectral v2 DDM retains location at 0.125 and scalar transport at 0.25, omits HMC, and narrowly misses ESS 100 in the conditional-mean family (98.66); the other five families pass. LNR again omits all three optional events, despite eight fresh attempts of each in its final warm-up window, and fails every family. The refreshed full-matrix proxy therefore does not repair the LNR failure.

The v1 automatic controller uses diagonal standardized displacement per paid observation, accumulated during changing warm-up geometry. LNR ultimately disables all three optional events after only 64 observed attempts of each. DDM disables population location and HMC after 96 and 64 attempts, retaining scalar transport. Pruned events receive no fresh forced trial, so their estimates become stale; diagonal displacement also omits correlated slow directions and is not asymptotic ESS. These are identified design weaknesses, not an isolated causal demonstration of the observed failures. Spectral v2 adds a covariance-aware displacement comparison and fresh warm-up probes; its initial crossed results are recorded below.

Term coupling draws the fixed block and all levels of its selected term jointly under a chart-zero Gaussian reference, using block-Schur algebra and one union-factor evaluation. It then makes **one accept/reject decision per chain** using the summed likelihood-minus-quadratic change. In a unary model this couples the population with every site. Its shared production acceptance is **0.33495 on DDM25 and 0.27160 on LNR**, yet mixing is worse. Acceptance alone does not measure useful motion. This also replaces the ordinary local Student/chart-jump transition on attached waves with a Gaussian joint transition, so the experiment does not separately identify global rejection versus reference-tail geometry as the cause. It does not rule out other exact ways of making fixed-effect movement inexpensive.

## Reproduction and accounting

The Gaussian execution record is [gaussian-execution.json](../output/lmm-efficiency-study/gaussian-execution.json), with fresh-run commands and per-run summaries under `output/lmm-efficiency-study/gaussian-{easy,funnel}-{both,auto}-{separate,term,scale}/`. The eight-run [source archive](../output/lmm-efficiency-study/gaussian-source-snapshot.tar.gz) has SHA256 `fa49c9add8452b9d8ed2a3da480401baad42bdfed6aadc3238a16260b08d524a`; its members reproduce all eight recorded source fingerprints `3594fce75904…`. The read-only collector verifies stage sums, observation multiplicities and within-case target/data/source parity.

New unary summaries are [DDM auto](../output/lmm-efficiency-study/ddm25-auto-separate/summary.json), [DDM term](../output/lmm-efficiency-study/ddm25-both-term/summary.json), [LNR auto](../output/lmm-efficiency-study/lnr-auto-separate/summary.json) and [LNR term](../output/lmm-efficiency-study/lnr-both-term/summary.json). They record source fingerprint `e243bec28305…`; [source-diagonal-v1.zip](../output/lmm-efficiency-study/source-diagonal-v1.zip) has SHA256 `0b795341d591a59ef60f19f75a2bfb91a8f6c0e1280fb298b33ef670e2c81773`. Historical controls use the prior study's [489257b53170 manifest](../output/lmm-lnr-study/source-489257b53170.json) and matching archive, with benchmark source fingerprint `f04a82779531…`.

The four additional unary comparisons have [a full family/cost index](../output/lmm-efficiency-study/unary-followup-summary.json). Manual-scale results use [source-manual-scale.zip](../output/lmm-efficiency-study/source-manual-scale.zip), which preserves every executed dependency but excludes the unused scheduler. Their whole-tree source fingerprint `0f9e790aee5a…` included a transient scheduler source that manual modes never imported; it is not a claim of identity with the final v1/v2 scheduler archive. Spectral unary results use the v2 archive and fingerprint `d561874aa745…`. These four runs add **3,295,145,872 observation rows**, **7,119,476 factor rows** and **1,760,713 callbacks**, all validated against their stage and kernel ledgers.

These **12 new runs** total **3,438,809,280 observation rows**, **28,972,680 factor rows** and **2,030,309 physical callbacks**. This total excludes the historical controls, separately recorded development tests/probes and subsequent manual-scale/v2 results; it is not an all-session bill. No run in this twelve-run snapshot was extended beyond its specified horizon. Scale coupling was subsequently removed from the active API after its wider comparisons failed to justify retention; the executed implementations and their results remain archived.

## Spectral v2: three fresh crossed comparisons

These runs retain four chains, warm-up 1,000, retention 5,000, seed 20260905, one worker and quadratic proposals. The Gaussian cases retain auxiliary scalar transport; crossed balanced DDM uses the original conditional-prior noncentered scale kernel (`covariance_transport="none"`). Every run uses `auto/term`. V2 also makes unmatched fixed/term coupling an optional replacement for its separate fixed and local passes, so this tests scheduling geometry, refresh and coupling selection together. It is not an isolated change to the optimization objective.

| Benchmark / route | Total observations (M) | Warm-up / production (M) | Max Rhat / min ESS | Physical callbacks | Callback / wall seconds |
|---|---:|---:|---:|---:|---:|
| Gaussian easy, v2 auto/term | 6.365280 | 1.563840 / 4.800000 | 1.00073 / 6081.00 | 13,260 | 0.25 / 19.67 |
| Gaussian funnel, v2 auto/term | 8.874720 | 1.673280 / 7.200000 | 1.00559 / 1471.63 | 18,488 | 0.34 / 25.15 |
| Crossed balanced DDM, historical both/separate | 576.633600 | 96.000000 / 480.000000 | 1.05781 / 102.41 | 30,002 | 109.87 / 188.01 |
| Crossed balanced DDM, v2 auto/term | 242.745600 | 50.112000 / 192.000000 | 1.37781 / 9.34 | 12,612 | 47.02 / 126.34 |

Gaussian construction/initialization remain 960/480 observation rows; crossed DDM uses 614,400/19,200. The Gaussian minimum ESS quantities are A's first log scale (easy) and second log scale (funnel); all families pass. Easy selects the unmatched interaction/term-A joint every sweep, ordinary term-B, and no optional locations or scales. Funnel selects the interaction joint every sweep, population/term-B coupling at 0.5 and both scales at 0.5. The v2 Gaussian results use slightly more warm-up work than v1 auto/term and have larger minimum ESS; both remain one-seed results.

Crossed DDM selects zero for every optional fixed/term, location and scale event, leaving two ordinary random-term passes per production sweep. It saves **57.9%** of total observation work but loses mixing: fixed `log_sv` has Rhat 1.37781 / ESS 9.34, participant scales 1.11517 / 34.39, and participant effects Rhat 1.06149. Participant correlations pass at 1.02986 / 123.79, as do the item and likelihood families. Thus the old limiting correlation improves while the mean/scale job becomes inadequate. The controller has fresh late-window probes (8 attempts per location, 11 per scale), so this failure remains after repairing v1's wholly stale estimates. Short-horizon displacement per cost does not reliably predict long-run exploration here. No stationary ESS-per-row gain is claimed. All crossed-DDM fixed blocks are already absorbable, so this particular result tests scheduling of matched effects rather than the genuinely unmatched fixed effect in the Gaussian fixtures.

All three runs record 100% grouped rows, with mean rows per same-factor callback **4.00030, 4.00022 and 4.00983**. The historical crossed baseline reports 4.00413, but predates the evaluator-packing repair described in [EXPERIMENTS_CROSSED.md](EXPERIMENTS_CROSSED.md); its ledger grouping is not a verification of adjacency inside the backend's smaller chunks. Its timing comparison also includes subsequent implementation changes.

The [spectral execution record](../output/lmm-efficiency-study/spectral-execution.json) and [spectral summary](../output/lmm-efficiency-study/spectral-summary.json) preserve commands, all diagnostic families, named extrema, full stage/kernel costs, frozen rates and input hashes. The [frozen archive](../output/lmm-efficiency-study/source-spectral-v2.zip) has SHA256 `74925186ddd1e575a3e64f12ac93e89579868feab2a657edb8d8735af04e3d68`; all three source fingerprints reproduce from its members. Saved data compare bitwise equal to each historical control. Gaussian model-builder and likelihood ASTs also match v1 exactly. Target IDs change because they hash entire benchmark files, including CLI additions; declared target fields agree, with crossed DDM adding only empty fixed-decoder metadata. Exact whole-source identity with the historical crossed baseline is not asserted.

These three additional runs cost **257,985,600 observations**, **18,981,600 factor rows** and **44,360 physical callbacks**. Together with the initial twelve, the explicitly covered new runs cost **3,696,794,880 observations**, **47,954,280 factor rows** and **2,074,669 callbacks**. Historical controls are not charged again; these sums still exclude later unary/manual-scale runs and separately recorded tests/probes.

## Final v3: minimum movement at a fixed horizon

V3 minimizes estimated observation work subject to a minimum generalized feature movement, rather than maximizing movement divided by cost. The threshold is `400/(chains*retained_draws + 100)`, or **0.0199005** here. If the continuous allocation cannot attain that threshold, it instead seeks movement near the largest attainable proxy value. This is a finite-feature warm-up heuristic, not a theorem connecting the systematic sampler's movement to ESS. In particular, crossed DDM passes despite the proxy declaring its requested threshold infeasible. V3 retains warm-up refresh, freezes all choices before retention and adds a fail-fast check against losing certified fixed directions. [RESEARCH_EFFICIENCY.md](RESEARCH_EFFICIENCY.md) records the mathematical scope.

All six first-seed final runs use four chains, seed 20260905, one worker and 5,000 retained draws. Gaussian/crossed warm-up is 1,000 and unary warm-up 6,000, with the respective proposal settings described above. Construction and initialization remain the same as their prior tables. These are fresh runs under the frozen [v3 archive](../output/lmm-efficiency-study/source-budget-v3.zip), SHA256 `8044e63e34b3815af871bdc34091f057effb20e442ad8c3e32b6f35a05493ccf`.

| Benchmark / route | Total observations (M) | Warm-up / production (M) | Max Rhat / min ESS | Physical callbacks | Callback / wall seconds |
|---|---:|---:|---:|---:|---:|
| Gaussian easy, auto/term | 6.441120 | 1.639680 / 4.800000 | 1.00089 / 6118.45 | 13,418 | 0.23 / 18.81 |
| Gaussian funnel, auto/term | 6.441120 | 1.639680 / 4.800000 | 1.01658 / 317.86 | 13,418 | 0.23 / 18.83 |
| Crossed balanced DDM, auto/term | 490.598400 | 90.969600 / 398.995200 | 1.04620 / 106.70 | 25,521 | 93.22 / 177.23 |
| DDM25, auto/separate | 433.900000 | 206.320000 / 225.000000 | 1.02321 / 241.63 | 539,200 | 100.29 / 193.02 |
| LNR, auto/separate | 2230.654360 | 943.765152 / 1265.440000 | 1.13890 / 22.79 | 663,442 | 77.39 / 237.13 |
| LNR, auto/term | 1742.067976 | 771.538768 / 949.080000 | 1.21960 / 12.87 | 516,724 | 60.36 / 213.03 |

The Gaussian schedules select the unmatched interaction/term-A joint every sweep and omit the optional population/group and scale moves. Both save 60.5% of total observations against manual controls while passing; the funnel case has much lower ESS than v2 and is limited by B's second log scale. DDM25 selects population location at 0.25 and scalar transport every sweep, with HMC off: it saves 36.4% of observations and passes, limited by the conditional `log_sv` mean. Crossed DDM retains participant scale every sweep, location `a_effect` every sweep, `log_sv` at 0.125 and `log_t0` at 0.03125. All other optional rates, including both fixed/term joint options, are zero. It saves 14.9% of observations and narrowly passes, with participant correlations limiting Rhat/ESS. That result supports allocating the location/scale jobs; it supplies no evidence for joint correction because those options are off in production.

Both LNR allocations report the proxy threshold infeasible. Separate updates select location, scalar and HMC every sweep; term coupling selects scalar and HMC every sweep but switches its joint population option off. The former spends 2.7% more observations than the historical manual control and still mixes worse; the latter's lower cost also fails. Individual `kmat:t0` and `kmat:t0_Eneutral` respectively limit their diagnostics. The term-labelled run's production transition contains no joint move, so its result also includes different warm-up selection/trajectories rather than measuring retained joint proposals. No more LNR runs or horizon extensions are part of this comparison.

All six record 100% same-factor grouped rows. Their mean rows per same-factor callback in table order are **4.00030, 4.00030, 4.00486, 4.02355, 4.03860 and 4.04957**. [budget-summary.json](../output/lmm-efficiency-study/budget-summary.json) records the three crossed runs and their source/data checks. [all-results.json](../output/lmm-efficiency-study/all-results.json) records every family and named extremum, exact stage/kernel costs, frozen schedules and summary hashes, including the replications below. The final unary source hashes reproduce from the v3 archive, and both benchmark callback hashes match the historical control manifest. The initial 25-run subtotal is **11,902,043,728 observation rows**, **95,898,104 factor rows** and **5,607,105 physical callbacks**.

## Second-seed verification

These three additional fresh runs use seed **20260906** with unchanged data, warm-up lengths and 5,000 retained draws. They verify the promising DDM settings; no additional LNR runs were launched. The crossed comparison includes a fresh manual control under the same v3 source. Unary DDM25 uses its existing second-seed historical manual control, charged in the earlier study. Construction/initialization costs are unchanged.

| Benchmark / route | Total observations (M) | Warm-up / production (M) | Max Rhat / min ESS | Physical callbacks | Callback / wall seconds |
|---|---:|---:|---:|---:|---:|
| DDM25, historical both/separate | 682.580000 | 330.000000 / 350.000000 | 1.01493 / 347.15 | 850,050 | 154.86 / 261.97 |
| DDM25, v3 auto/separate | 356.740000 | 191.660000 / 162.500000 | 1.02105 / 158.93 | 442,750 | 79.75 / 162.58 |
| Crossed balanced DDM, fresh both/separate | 576.633600 | 96.000000 / 480.000000 | 1.04561 / 89.99 | 30,002 | 108.12 / 190.13 |
| Crossed balanced DDM, v3 auto/term | 302.188800 | 97.536000 / 204.019200 | 1.03700 / 97.39 | 15,708 | 55.61 / 132.34 |

DDM25 selects location at 0.125, scalar transport at 0.5 and HMC off. It again passes every family, with the conditional `log_sv` mean limiting ESS. Across its two seeds the automatic schedule saves **36.4% and 47.7%** of observations, while minimum ESS is lower than the manual controls: 241.63/158.93 versus 297.70/347.15. This is a replicated reduction in rows while meeting the thresholds, not dominance on every mixing metric.

Crossed DDM selects `log_sv` location and participant scale each at 0.0625, with all other optional rates zero. It saves **47.6%** of observations versus the fresh manual control, but participant 022's `log_sv` effect has ESS 97.39, so the run fails the unchanged rule. The manual control is limited by the participant `log_sv:probit_z` correlation at ESS 89.99. Every Rhat is below 1.05 in both runs; neither result is relabelled a pass or extended. The first-seed crossed pass has therefore **not** replicated under the full rule.

All replication rows are grouped, with mean same-factor batches **4.02868** for unary automatic, **4.00413** for crossed manual and **4.00789** for crossed automatic. The crossed saved arrays, target IDs, graph fingerprints and archived source hashes match exactly between the fresh manual and automatic runs and the first-seed v3 run. [The execution record](../output/lmm-efficiency-study/crossed-replication-execution.json) preserves both commands; the full index verifies every cost sum and final source hash.

The complete **28-run** study costs **13,137,606,128 observation rows**, **152,608,204 factor rows** and **6,095,565 physical callbacks**. This includes all construction, initialization, warm-up and production for these fresh runs, including failed methods and the fresh manual replication. Historical controls and separately scored tests/probes are excluded, so this remains a benchmark-study total, **not an all-session bill**. Rebuild the read-only index with `.venv/bin/python output/lmm-efficiency-study/collect_all.py`; collection makes no likelihood calls.


## Final numerical guards

After the benchmark source was frozen, an extreme absorption example exposed a second numerical failure: ordinary Gaussian precision formation could erase prior information instead of raising. The final code consolidates duplicated Gaussian draw helpers and checks scale-normalized Cholesky pivots before drawing randomness. The nullspace error now recommends coherent rescaling or disabling both structural routes and joint nullspace updates. These changes fail safely on ill-conditioned inputs and preserve successful arithmetic/RNG order bitwise; they do not introduce a different covariance or target.

The final LMM suite passes **61 tests**. A [zero-likelihood audit](../output/lmm-efficiency-study/precision-pivot-audit.json) checked **80,000 retained conditional precisions** from both final DDM25 runs and both final LNR variants: none would trigger the new guard. Their minimum normalized pivots are 0.002855–0.01571, versus rejection thresholds below 7.4e-13. Unsaved warm-up states were not checked, and the 28 benchmarks were not rerun after this assertion-only delta. [source-final-guards.zip](../output/lmm-efficiency-study/source-final-guards.zip) preserves the final Python source; the earlier v3 archive remains the exact benchmark source.
