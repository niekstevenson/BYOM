# LNR follow-up: fixed-horizon comparisons

This snapshot records **55 completed LMM runs**, one paid standard-sampler lineage and four paid endpoint/curvature probes. **There is still no reliable 5,000-draw LNR solution across the tested seeds.** DDM25 meets the declared all-family diagnostic thresholds under several configurations. The detailed record below preserves unsuccessful alternatives as evidence, rather than presenting any pipeline as a universal winner. [README.md](README.md) gives the short cross-benchmark comparison and current commands. Research is on hold; pretest proposals below are historical, not a schedule for additional runs.

The old successful standard-sampler runs used a different LNR likelihood: `t0 < 0.05` replaced the whole trial density with `1e-10`. Current LMM and standard comparisons both use the current 1% contaminant mixture without that cutoff. The old success therefore cannot establish that the present target should mix equally well.

The latest replicated combination uses local Student proposals and chart jumps, an auxiliary Gaussian scalar slice on every sweep, and supplementary likelihood-marginal covariance HMC on alternate sweeps:

| Benchmark | Seed 20260905: max Rhat / min ESS | Seed 20260906: max Rhat / min ESS | Complete rows per run |
|---|---:|---:|---:|
| LNR | 1.0985 / 37.21 | 1.0564 / 68.35 | 2,609,764 |
| DDM25 | 1.0293 / 297.70 | 1.0149 / 347.15 | 3,412,900 |

LNR's original gross contaminant basin is no longer the main observed failure. Remaining discrepancies concern population scales, local-cloud correlations and some individual nondecision times. More accepted covariance movement has not reliably removed them: the combination improves seed two, but seed one is worse than its earlier, cheaper scalar-only control. These incompletely mixed chains do not support stationary ESS-per-row rankings.

**Latest completed test:** replacing the incumbent-data scalar reference by a projected fixed-quadratic marginal reference gives second-seed LNR **1.1195 / 28.90** and DDM25 **1.0112 / 322.04**, at the same budgets as the table. LNR is worse than its matched auxiliary-reference control; DDM25 still passes, with lower minimum ESS. The favorable terminal-state probe did not establish a fresh-pipeline gain. This scalar replacement has not been independently replicated and was retired from active code; the auxiliary scalar route was restored.

All LMM comparisons use four chains, **6,000 warm-up sweeps**, **5,000 retained draws per chain**, one worker, and both location/scale interweaves except the two explicitly marked scales-only ablations. The seed is **20260905** except the explicitly marked **20260906** replications. There is one centered covariance scan per sweep except the explicitly marked four-scan variant. Every run is fresh: 35 use their own prior initialization, while the twenty diagonal-discovery runs initialize covariance deterministically at its declared calibration and draw effects conditionally. Those twenty are **from scratch, not full-prior draws**. Runs sharing a seed are not independent-seed replications. The follow-up comparisons were capped at 5,000 retained draws and were not extended to reach diagnostic thresholds. Guides have one component except the twenty explicitly marked four-chart comparisons.

Rebuild the compact machine-readable record with:

```sh
.venv/bin/python output/lmm-lnr-study/collect-results.py
```

[results.json](../output/lmm-lnr-study/results.json) preserves commands, input-summary hashes, source archives/manifests, configurations including guide component count, mixture-kernel, Hamiltonian-kernel, Hamiltonian-schedule and scalar-transport-kernel identities, all stage costs, callbacks, grouping, timings, transport telemetry and all six diagnostic families. It also groups identical configurations across seeds without selecting a best run. Collection evaluates no likelihoods. Earlier 3,000-draw experiments remain in [EXPERIMENTS_CROSSED.md](EXPERIMENTS_CROSSED.md); they are not charged again here.

## Target and proposal differences

The current LNR likelihood uses a fixed 1% contaminant mixture over RT `[0.25, 1.5]` and has no lower nondecision-time cutoff. Historic successful standard-sampler runs used a different floored likelihood: `t0 < 0.05` set the entire trial density to `1e-10`, rather than excluding that parameter state. They are not same-target evidence or free reference fits. Current LMM and standard runs share the current callback hash `a9bb0c1e…`; the hierarchy remains the full Huang–Wand model on unconstrained coordinates.

`quadratic` uses a frozen local quadratic, the live Gaussian hierarchy, and exact likelihood-residual correction. `quadratic_rw` uses the same curvature for a symmetric random walk, with the true likelihood and Gaussian prior ratio; it removes attraction toward the fitted anchor. The historical scale transport uses an auxiliary Gaussian reconstruction of all term effects while proposing one conditional-prior marginal scale. Its exact correction includes the auxiliary normalizer. Bartlett transport changes one precision-Cholesky row; Gibbs transport draws virtual effects and a conjugate full covariance under the Gaussian auxiliary law, followed by a true-likelihood correction. Each replaces the ordinary scale move after guide construction, retaining the same row budget. [RESEARCH_LNR.md](RESEARCH_LNR.md) gives the mathematics and pretest rationale.

`quadratic_t` retains the same conditional center and curvature but uses a normalized Student-t reference with five degrees of freedom. Its gamma-augmented proposal receives the full true-likelihood, Gaussian-prior and Student-t reference-density correction. This tests reference tails while preserving the same likelihood-row budget.

Both four-chart variants build a likelihood quadratic at each of the four first-half warm-up endpoints and retain chart zero for scale transport. The retired local-mixture variant selected a chart by its responsibility at the current point and made a local Student step, using the full normalized mixture correction. Its replacement selects the original chart-zero local Student step on 80% of attempts and a uniform-chart independent marginal Student draw on 20%. Each branch uses its own exact reference-density correction: chart zero for the local branch, the complete normalized mixture for the independent branch. All four new jump runs also use diagonal discovery and warm-up-frozen scale selection. Construction rows are batched in the same single callback per factor. Diagonal discovery starts at `Sigma=diag(A^2)` and holds covariance for the first 3,000 warm-up sweeps, omitting covariance updates and scale passes during that phase. It then releases the complete HW hierarchy before retention; the production target remains unchanged. Its calibrated start and temporary hold are a combined initialization intervention, not separately isolated causes.

The cached-regression experiment replaced finite differences with a likelihood quadratic fitted to the last 512 paid first-half warm-up snapshots. It fitted raw factor log likelihoods using whitened linear/quadratic features and an SVD rank guard, transformed back before PSD projection, and froze the guide halfway through warm-up. It added no likelihood calls. Warm-up scale selection is a separate change: it assigns coordinate probabilities proportional to inverse rank bulk ESS over the last 512 warm-up log-scale snapshots, mixed with 20% uniform selection. These probabilities freeze before retention; the positive fixed coordinate probabilities cancel in each reverse transition. Uniform selection remains in force during warm-up itself. Cached regression, Bartlett and Gibbs transport have since been removed from active code; their immutable source archives and results remain part of this evidence record.

The tested `hamiltonian_kernel="incumbent_auxiliary"` alternates the existing scalar transport with three leapfrog steps on all packed covariance coordinates. It draws incumbent-centered Gaussian data and HW auxiliaries, holds them and the standardized actual effects fixed through the trajectory, and uses analytic Gaussian/IW forces with identity mass. Its single endpoint correction includes the cheap-density and kinetic-energy changes plus the true likelihood change. Step size starts at 0.05, adapts toward 0.65 outer acceptance only during discarded warm-up, then freezes. No real likelihood gradients are used. [RESEARCH_COVARIANCE_HMC.md](RESEARCH_COVARIANCE_HMC.md) gives the derivation and limitations. The tested replacement `hamiltonian_kernel="likelihood_marginal"` removes both auxiliary draws: its force uses the marginal HW prior and integrated frozen likelihood quadratic, and its exact endpoint residual is the true likelihood minus that quadratic. It retains the same three-step trajectory and scalar alternation. The collector labels historical Hamiltonian summaries lacking this field as `incumbent_auxiliary`, keeping the two mechanisms separate. Both completed pairs use `hamiltonian_schedule="replace_scalar"`: HMC replaces half the active scalar sweeps. The subsequently tested `supplement_scalar` schedule keeps scalar transport on every active sweep and adds HMC on alternate sweeps. This composes two exact kernels and increases rows. Historical summaries without a schedule field default to `replace_scalar`; non-HMC runs use `none`.

The five initial runs use source archive [5b971b30be5c](../output/lmm-lnr-study/source-5b971b30be5c.json); four scale-transport runs use [0f8172013582](../output/lmm-lnr-study/source-0f8172013582.json); three Bartlett runs use [67060b3ece45](../output/lmm-lnr-study/source-67060b3ece45.json); three Gibbs runs use [d33836189032](../output/lmm-lnr-study/source-d33836189032.json); five Student-t runs use [bbdbfbe19147](../output/lmm-lnr-study/source-bbdbfbe19147.json); three regression runs use [44caba1b3612](../output/lmm-lnr-study/source-44caba1b3612.json); two first-seed scale-selection runs and six second-seed replications use [8f32e871c0de](../output/lmm-lnr-study/source-8f32e871c0de.json); the four chart/discovery runs use [faba5fed2181](../output/lmm-lnr-study/source-faba5fed2181.json); the two scales-only ablations use [38b444250b7a](../output/lmm-lnr-study/source-38b444250b7a.json); the four independent-jump runs use [ed1d4e923009](../output/lmm-lnr-study/source-ed1d4e923009.json). The latter archives also capture the unchanged framework modules because scale selection imports the public bulk-ESS helper. All preserve the benchmark callbacks. Full archive and summary hashes are in the collector output. The six first-seed LNR quadratic/RW baseline, scalar and Bartlett runs have bitwise identical frozen guide arrays, although later seeded trajectories differ.

The two incumbent-auxiliary HMC runs use source archive [14e51c16bcd6](../output/lmm-lnr-study/source-14e51c16bcd6.json) and benchmark source hash `0c83c630374c…`. Their immutable summaries and archived implementation remain the authority if the active Hamiltonian implementation changes.

The two likelihood-marginal HMC runs with scalar replacement use source archive [df897d77e257](../output/lmm-lnr-study/source-df897d77e257.json) and benchmark source hash `2cb1b1ccb7cd…`. Their metadata explicitly distinguishes this construction from the earlier auxiliary version.

The supplementary-scalar pair uses source archive [bb6cde993e74](../output/lmm-lnr-study/source-bb6cde993e74.json) and benchmark source hash `c0c54b255fb3…`. All 44 archive members were verified against the manifest. Its summaries identify `hamiltonian_schedule="supplement_scalar"`.

The two fresh scalar-slice-only runs and four scalar-slice-plus-HMC runs use source archive [489257b53170](../output/lmm-lnr-study/source-489257b53170.json) and benchmark source hash `f04a82779531…`. All 44 archive members match the manifest. The scalar-only pair holds the remaining second-seed discovery and local-proposal settings fixed. The combined configuration is then run under both seeds without changing source between replications.

The projected marginal-scalar pair uses source archive [6982ef343c7c](../output/lmm-lnr-study/source-6982ef343c7c.json) and benchmark source hash `75cbf2699b6e…`. All 44 archive members match the manifest. It identifies the scalar kernel as `gaussian_marginal_slice`, while keeping `likelihood_marginal` HMC with `supplement_scalar` scheduling.

## Observed mixing

The entries are rank-normalized split/folded Rhat and bulk ESS over all retained draws. The development reference is Rhat < 1.05 and ESS > 100 for every family. These measurements do not establish target accuracy or justify stationary ESS-per-row rankings while chains remain separated.

| Benchmark | Proposal | Auxiliary transport | Max Rhat | Min ESS | Limiting family and quantity |
|---|---|---|---:|---:|---|
| LNR | prior | none | 2.4029 | 4.92 | raw correlation `(11,2)` |
| LNR | quadratic | none | 1.2729 | 11.43 | raw log variance `t0_Eneutral` |
| LNR | quadratic RW | none | 1.1729 | 18.98 | raw log variance `t0_Eneutral` |
| LNR | quadratic | scale | 1.5809 | 6.91 | individual `ku4t:t0` |
| LNR | quadratic RW | scale | 1.3552 | 9.43 | raw correlations `(12,5)` / `(12,2)` |
| LNR | quadratic | Bartlett | 1.2721 | 11.35 | raw log variance `t0_Eneutral` |
| LNR | quadratic RW | Bartlett | 2.0933 | 5.24 | raw log variance `t0_Eaccuracy` |
| LNR | quadratic | Gibbs | 1.4903 | 7.61 | individual `kd6t:t0` |
| LNR | quadratic RW | Gibbs | 1.5641 | 6.97 | Gaussian hierarchy density |
| LNR | Student-t | none | 1.4614 | 7.99 | Gaussian hierarchy density |
| LNR | Student-t | scale | 1.1426 | 29.43 | raw log variance `t0_Eaccuracy` |
| LNR | Student-t, 4 covariance scans | scale | 1.1755 | 15.80 | individual `zk1t:t0_Eneutral` |
| LNR | quadratic, regression | none | 1.2356 | 12.66 | raw correlation `(12,7)` |
| LNR | Student-t, regression | scale | 1.2719 | 12.89 | raw log variance `t0_Eaccuracy` |
| LNR | Student-t, warm-up selection | scale | 1.1753 | 15.52 | individual `na1t:m_lMTRUE` / `na1t:s` |
| LNR | Student-t, seed 20260906 | scale | 1.7791 | 6.06 | individual `rt3t:t0` |
| LNR | quadratic, seed 20260906 | none | 1.9032 | 5.67 | raw log variance `t0_Eaccuracy` |
| LNR | Student-t, warm-up selection, seed 20260906 | scale | 1.7744 | 6.02 | raw correlation `(12,5)` |
| LNR | Student-t, 4-chart local mixture (retired), warm-up selection | scale | 1.1677 | 17.50 | raw correlation `(12,3)` |
| LNR | Student-t, diagonal discovery, warm-up selection, seed 20260906 | scale | 1.6458 | 6.67 | raw log variance `t0_Eaccuracy` |
| LNR | Student-t, warm-up selection, scales-only interweaving | scale | 3.2491 | 4.49 | individual `zk1t:t0_Eaccuracy` / `rmbt:m_Eneutral` |
| LNR | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection | scale | 1.0773 | 42.41 | raw correlation `(12,6)` / individual `kd6t:t0` |
| LNR | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | scale | 1.1760 | 18.87 | raw correlations `(12,2)` / `(12,6)` |
| LNR | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | scalar / incumbent-auxiliary HMC | 1.2330 | 13.05 | raw log variance `t0_Eneutral` |
| LNR | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | scalar / likelihood-marginal HMC | 1.2102 | 14.37 | raw log variance `t0_Eneutral` |
| LNR | Same configuration, full scalar frequency | scalar + supplementary marginal HMC | 1.1664 | 17.38 | raw log variance `t0_Eneutral` |
| LNR | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | Gaussian-reference scalar slice | 1.1279 | 21.46 | Gaussian hierarchy density |
| LNR | Same discovery and jumps, seed 20260905 | Gaussian slice + supplementary marginal HMC | 1.0985 | 37.21 | raw correlation `(12,7)` / individual `kd6t:t0` |
| LNR | Same discovery and jumps, seed 20260906 | Gaussian slice + supplementary marginal HMC | 1.0564 | 68.35 | raw correlation `(12,11)` |
| LNR | Same discovery and jumps, seed 20260906 | Projected marginal scalar slice + supplementary marginal HMC | 1.1195 | 28.90 | individual `kd6t:t0` |
| DDM25 | quadratic | none | 1.0278 | 167.15 | individual `site_003:log_t0` |
| DDM25 | quadratic RW | none | 1.0580 | 71.97 | raw correlations `(1,0)` / `(6,1)` |
| DDM25 | quadratic | scale | 1.0240 | 166.80 | individual `site_067:t0_effect` |
| DDM25 | quadratic RW | scale | 1.1063 | 31.00 | raw correlation `(7,6)` |
| DDM25 | quadratic | Bartlett | 1.1062 | 25.11 | raw variance `v_effect` / individual `site_003:log_t0` |
| DDM25 | quadratic | Gibbs | 1.1555 | 18.07 | individual `site_088:log_t0` |
| DDM25 | Student-t | none | 1.0164 | 260.03 | raw log variance `log_v` |
| DDM25 | Student-t | scale | 1.0159 | 301.91 | raw correlation `(7,4)` / log variance `log_v` |
| DDM25 | Student-t, regression | scale | 1.0154 | 305.14 | raw log variance `v_effect` |
| DDM25 | Student-t, warm-up selection | scale | 1.0149 | 348.48 | raw log variance `probit_z` / `v_effect` |
| DDM25 | Student-t, seed 20260906 | scale | 1.0490 | 74.31 | individual `site_020:t0_effect` |
| DDM25 | quadratic, seed 20260906 | none | 1.0784 | 49.51 | individual `site_020:t0_effect` |
| DDM25 | Student-t, warm-up selection, seed 20260906 | scale | 1.0247 | 187.96 | individual `site_020:t0_effect` / raw log variance `v_effect` |
| DDM25 | Student-t, 4-chart local mixture (retired), warm-up selection | scale | 1.0292 | 292.17 | raw log variance `log_v` |
| DDM25 | Student-t, diagonal discovery, warm-up selection, seed 20260906 | scale | 1.0247 | 221.92 | raw log variance `v_effect` / correlation `(7,5)` |
| DDM25 | Student-t, warm-up selection, scales-only interweaving | scale | 1.0484 | 59.85 | individual `site_088:log_sv` / conditional mean `log_sv` |
| DDM25 | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection | scale | 1.0165 | 238.79 | individual `site_020:v_effect` / raw log variance `log_v` |
| DDM25 | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | scale | 1.0360 | 149.08 | individual `site_038:log_t0` / `site_038:t0_effect` |
| DDM25 | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | scalar / incumbent-auxiliary HMC | 1.0167 | 259.52 | raw log variance `log_v` |
| DDM25 | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | scalar / likelihood-marginal HMC | 1.0164 | 233.16 | native log scale `v_effect` |
| DDM25 | Same configuration, full scalar frequency | scalar + supplementary marginal HMC | 1.0110 | 311.77 | raw correlations `(5,1)` / `(7,5)` |
| DDM25 | Student-t, 4-chart independent jumps, diagonal discovery, warm-up selection, seed 20260906 | Gaussian-reference scalar slice | 1.0259 | 289.43 | reporting covariance `(7,1)` / raw correlation `(7,6)` |
| DDM25 | Same discovery and jumps, seed 20260905 | Gaussian slice + supplementary marginal HMC | 1.0293 | 297.70 | raw correlation `(7,5)` |
| DDM25 | Same discovery and jumps, seed 20260906 | Gaussian slice + supplementary marginal HMC | 1.0149 | 347.15 | raw correlations `(7,6)` / `(7,5)` |
| DDM25 | Same discovery and jumps, seed 20260906 | Projected marginal scalar slice + supplementary marginal HMC | 1.0112 | 322.04 | raw correlations `(5,0)` / `(7,5)` |

Where two quantities are listed, they limit Rhat and ESS respectively. Correlation indices use the benchmark's declared coordinate order; full named family results are linked in the index.

Removing the quadratic drift improves the initial LNR diagnostics, but covariance and nondecision-time variation still mix slowly. Neither Bartlett nor conjugate Gibbs transport improves the full diagnostic picture at these equal row budgets. Student-t plus scale transport gives LNR Rhat 1.1426 / ESS 29.43; the four-scan variant has weaker diagnostics, so it supplies no reason to increase centered covariance scans. DDM25's diagnostic minima rise from 167 under the Gaussian reference to 260 under Student-t and 302 with Student-t plus scale transport, at equal row cost. These are one-seed observations, not a generic sampler ranking.

Cached regression saves 6,422 construction rows on LNR and 3,200 on DDM25. It leaves DDM25 diagnostics similar, but reduces LNR Student-t/scale ESS from 29.43 to 12.89; Gaussian-reference LNR remains slow at ESS 12.66. This tested constructor does not resolve the LNR bottleneck. Warm-up scale selection improves first-seed LNR's native family to Rhat 1.0242 / ESS 127.61, while individual effects still limit the full result to ESS 15.52. In the second seed, selection leaves LNR's full result at Rhat 1.7744 / ESS 6.02. Neither the native-family improvement nor favorable local acceptance establishes adequate exploration of the complete hierarchy and local cloud.

The direct two-seed comparison below uses the same complete row budget within each benchmark: **2,514,498 rows per LNR run**, **3,303,300 per DDM25 run**. Each cell is maximum Rhat / minimum ESS across all families.

| Benchmark and pipeline | Seed 20260905 | Seed 20260906 |
|---|---:|---:|
| LNR Gaussian reference | 1.2729 / 11.43 | 1.9032 / 5.67 |
| LNR Student-t + scale | 1.1426 / 29.43 | 1.7791 / 6.06 |
| LNR Student-t + scale + warm-up selection | 1.1753 / 15.52 | 1.7744 / 6.02 |
| DDM25 Gaussian reference | 1.0278 / 167.15 | 1.0784 / 49.51 |
| DDM25 Student-t + scale | 1.0159 / 301.91 | 1.0490 / 74.31 |
| DDM25 Student-t + scale + warm-up selection | 1.0149 / 348.48 | 1.0247 / 187.96 |

Thus warm-up selection improves the observed DDM25 diagnostic minima in both seeds, and its combined Student-t/scale pipeline meets both thresholds twice. The Gaussian baseline and uniform Student-t/scale pipeline meet both thresholds only in the first seed. These two seeds support the measured DDM25 improvement; they do not establish a generic nonregression guarantee. No compared LNR pipeline meets every family threshold at the 5,000-draw horizon.

The retired four-chart local mixture changes first-seed LNR's minimum ESS from 15.52 to 17.50, while the limiting family shifts from individuals to correlations. This does not resolve its mixing failure. DDM25's minimum falls from 348.48 to 292.17. The extra 19,266 LNR construction rows and 9,600 DDM25 rows are modest, but repeated conditional-mixture algebra raises recorded sampler times from 142.56 to 360.85 seconds and 215.52 to 461.20 seconds respectively. These overlapping runs are not isolated timing experiments. The observed benefit did not justify retaining that tested local-mixture transition as an efficiency improvement. It has been replaced by the separately tested independent-jump mixture below; the negative result does not rule out reusing four-chart construction with a different transition.

The [zero-query Bartlett diagnosis](../output/lmm-lnr-study/bartlett-diagnosis.json) separates movement from convergence. DDM25's accepted mean squared log-scale change falls from 0.04278 to 0.001355 under Bartlett, while local acceptance and local jump sizes are similar. LNR quadratic's scale movement grows 4.8-fold, and conditional-mean ESS grows from 62 to 149, yet variance ESS remains near 11. LNR RW's larger scale movement also leaves worse variance diagnostics. Transport acceptance and correlation-movement counts were not saved; pooled accepted jump sizes cannot distinguish small proposals from rejected proposals.

A [saved-state reference probe](../output/lmm-lnr-study/conditional-geometry-diagnosis.json) whitens every fiftieth retained local value using its live Gaussian conditional. LNR's typical empirical covariance eigenvalue range is approximately 0.61–2.08, versus DDM25's 0.76–1.27; typical radial displacements are not extreme. These correlated, incompletely mixed states do not establish stationary covariance or broad nonlinearity. They motivated the cached-log-likelihood regression experiment above; its result limits the tested constructor, without ruling out other representations of site geometry.

The later [local-bottleneck diagnosis](../output/lmm-lnr-study/local-bottleneck-diagnosis.json) distinguishes two failures using cached draws and densities. First-seed selected LNR has a coupled `na1t` ridge excursion in `s`, `m_lMTRUE`, and `t0` that one quadratic represents poorly. Second-seed uniform Student-t/scale LNR has an entire chain near total log likelihood -23,751 while the other chains are near 8,739. Substituting good cached `rt3t` vectors into the bad hierarchy gains about 1,451 likelihood units but loses a median 1.71 million Gaussian-prior units. All 1,500 tested substitutions lower that conditional target. In a [separate covariance algebra probe](../output/lmm-lnr-study/probe-diagonal-barrier.json), replacing that covariance by `diag(A^2)` reverses this endpoint barrier, motivating the calibrated diagonal discovery test. Neither algebraic probe evaluates proposal acceptance, supplies free starts, or establishes the posterior mass of the competing regions.

The completed second-seed diagonal test removes that gross LNR discrepancy, but chain two retains a roughly 50-unit total likelihood deficit and the full result remains Rhat 1.6458 / ESS 6.67. A [new cached substitution decomposition](../output/lmm-lnr-study/probe-diagonal-residual-barrier.json) finds median conditional-target gains of +24.50 at `rt2t` and -1.50 at `kd9t`, with 87% and 45.4% of the 1,500 substitutions positive under the actual hierarchy. Thus the residual `rt2t` region is usually conditionally accessible if a proposal reaches it; `kd9t` still has appreciable correlation constraints. Diagonal discovery saves 228,000 LNR warm-up rows, but has not supplied a reliable LNR pipeline. On second-seed DDM25 it saves 300,000 rows and changes ESS from 187.96 to 221.92 with essentially unchanged maximum Rhat. This single-seed discovery intervention is encouraging for cost, not a general initialization guarantee.

The paid scales-only ablation removes the extra noncentered fixed-block pass during both warm-up and retention, while retaining the exact zero-row centered association update, local proposals and scalar transport. It saves **836,000 LNR rows** and **1,100,000 DDM25 rows**, roughly one third of each complete budget. Mixing degrades: LNR changes from Rhat 1.1753 / ESS 15.52 to **3.2491 / 4.49**, and DDM25 from 1.0149 / 348.48 to **1.0484 / 59.85**. LNR's native mean `m_Eaccuracy` also fails at Rhat 2.8266 / ESS 4.59. DDM25's population `log_sv` mean has ESS 61.50, its local average ESS 60.98, and its conditional mean ESS 59.85; its individual family has ESS 79.75. Thus DDM25 satisfies the Rhat threshold but fails ESS in five families; LNR fails both thresholds in every family. Lower cost does not make either a successful pipeline.

The zero-row centered update changes the population mean while counter-shifting deviations, leaving the actual local parameters unchanged. The omitted pass instead shifts all local parameters together. The ablation is consistent with that collective movement being useful, despite the centered update's low conditional lag at a fixed local cloud. Because omission also changes discovery, fitted geometry and later random streams, this experiment does not isolate a production-only benefit or establish that the pass is necessary for every model.

A subsequent [independent-Student counterfactual](../output/lmm-lnr-study/local-independence-counterfactual.json) is **offline analysis, not a paid sampler run**. For 1,500 supplied cached endpoint contrasts at each of `rt2t` and `kd9t`, it adds the exact normalized one-chart Student proposal-density correction to the likelihood/prior difference. Median log-MH ratios become **-16.58** and **-33.44**, with no positive ratios in these contrasts. The endpoints came from other saved chains, not draws from that proposal; these figures are neither a measured production acceptance rate nor proof about other independence references. This rejected the particular existing-reference independence idea as the next paid experiment, using zero new likelihood rows.

The subsequent [known-basin curvature probe](../output/lmm-lnr-study/known-basin-curvature-probe/summary.json) paid **2,704 new likelihood rows in two callbacks of 1,352 rows**, fitting four charts at already-paid terminal states for the two sites. On those same supplied endpoint contrasts, the new four-chart correction gives median log-MH **+26.48** and **+9.04**, while refitting only chart zero gives **-23.01** and **-26.59**. Thus the repair depends on added reference coverage, not merely the later chart-zero anchor. These remain supplied-endpoint comparisons, not actual jump acceptance measurements. The probe motivated the 80/20 replacement; its cost is added separately to research expenditure, and none of its fitted charts or posterior states initializes the four fresh runs.

The completed independent-jump pipeline includes its own calibrated diagonal discovery, four-chart construction and all warm-up work: **2,305,764 rows per LNR run** and **3,012,900 per DDM25 run**. Relative to the ordinary one-chart selected pipeline, full LNR diagnostics change from **1.1753 / 15.52 to 1.0773 / 42.41** in seed 20260905 and **1.7744 / 6.02 to 1.1760 / 18.87** in seed 20260906. Against the existing second-seed diagonal one-chart control, the latter changes from **1.6458 / 6.67**. These are diagnostic changes in incompletely mixed chains, not stationary ESS-per-row estimates. Both seeds still fail the declared all-family criterion; conditional population-mean diagnostics alone pass in both.

DDM25 passes all six families in both jump runs, but its minimum ESS falls from the ordinary selected one-chart pipeline's **348.48 / 187.96** to **238.79 / 149.08**, at lower complete row cost. The existing second-seed diagonal one-chart control has ESS **221.92** at 3,003,300 rows, so adding four-chart jumps there costs 9,600 construction rows and reduces the measured ESS. The jump mechanism is not a DDM25 efficiency improvement in these observations. The first-seed comparisons also change initialization and covariance hold; they do not isolate the jump kernel from discovery.

All-family maximum Rhat / minimum bulk ESS for the four independent-jump runs:

| Family | LNR 20260905 | LNR 20260906 | DDM25 20260905 | DDM25 20260906 |
|---|---:|---:|---:|---:|
| Native hierarchy | 1.0530 / 65.38 | 1.1425 / 22.64 | 1.0137 / 251.04 | 1.0108 / 332.20 |
| Reporting hierarchy | 1.0644 / 54.99 | 1.1559 / 20.46 | 1.0137 / 251.04 | 1.0160 / 332.20 |
| Local-cloud summaries | 1.0773 / 42.74 | 1.1760 / 18.87 | 1.0152 / 238.79 | 1.0177 / 308.63 |
| Conditional population mean | 1.0301 / 156.98 | 1.0266 / 218.97 | 1.0079 / 686.59 | 1.0059 / 671.79 |
| Densities | 1.0403 / 73.37 | 1.0976 / 40.90 | 1.0109 / 328.73 | 1.0073 / 483.79 |
| Individual parameters | 1.0545 / 42.41 | 1.0742 / 42.90 | 1.0165 / 369.47 | 1.0360 / 149.08 |

The subsequent incumbent-auxiliary HMC comparison retains the same second-seed diagonal discovery, chart jumps and scale selection. [LNR](../output/lmm-lnr-study/lnr-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps/summary.json) worsens from **Rhat 1.1760 / ESS 18.87 to 1.2330 / 13.05**, now limited by local-cloud log variance `t0_Eneutral`. Its native and reporting families reach Rhat 1.2152 / ESS 13.81, and individual `zk1t:t0_Eneutral` reaches 1.2163 / 13.58; only the conditional-mean family passes both thresholds. [DDM25](../output/lmm-lnr-study/ddm25-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps/summary.json) improves from **1.0360 / 149.08 to 1.0167 / 259.52** and passes all six families. Each comparison has exactly the same complete likelihood rows as its scalar-only control.

| Incumbent-auxiliary HMC telemetry | LNR | DDM25 |
|---|---:|---:|
| Frozen step size | 0.00609453 | 0.01677385 |
| Production attempts across chains | 10,000 | 10,000 |
| Production acceptance | 0.6490 | 0.6397 |
| Invalid paths, warm-up / production | 0 / 0 | 0 / 0 |
| Analytic gradient evaluations, warm-up / production | 24,000 / 40,000 | 24,000 / 40,000 |
| Accepted squared log-scale displacement per attempt, summed over coordinates | 0.00277113 | 0.01269569 |
| Accepted squared partial-correlation-coordinate displacement per attempt, summed over coordinates | 0.01252435 | 0.03529846 |

There are 1,500 warm-up and 2,500 production HMC updates, each proposing for all four chains. The gradient evaluations above are Gaussian/covariance algebra and add **zero black-box rows**; each valid endpoint still pays the ordinary factor panel. No invalid-path savings occurred. Scalar moves occupy the other half of active sweeps. Acceptance close to the chosen target does not imply sufficient displacement: LNR settles on a smaller step and remains slow. The saved telemetry does not separate cheap Hamiltonian error from true-likelihood mismatch, so it does not identify why the step shrank. These one-seed observations test this three-step, identity-mass, incumbent-auxiliary construction and its 50/50 alternation; they do not reject better-preconditioned trajectories or the distinct likelihood-marginal transport. Alternation also changes scalar frequency, warm-up trajectories and fitted selection weights, preventing attribution to covariance orientation alone.

The likelihood-marginal replacement gives [LNR Rhat 1.2102 / ESS 14.37](../output/lmm-lnr-study/lnr-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal/summary.json), a small change from auxiliary HMC's 1.2330 / 13.05 and still worse than the scalar control's 1.1760 / 18.87. Every LNR family fails both thresholds, including the conditional mean at 1.0575 / 66.51. Accepted squared covariance-coordinate movement increases about 1.8-fold, but does not resolve the limiting local-cloud variance. [DDM25 reaches 1.0164 / 233.16](../output/lmm-lnr-study/ddm25-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal/summary.json) and passes all six families. Its minimum ESS is above the matched scalar control's 149.08 and below auxiliary HMC's 259.52. Both replacements preserve the same complete row and grouping costs as those controls.

The marginal version records the cheap energy contribution `E=Delta F-Delta kinetic` and the residual `R=Delta true likelihood-Delta quadratic` for every scored proposal. The following probability averages describe the **same endpoints**, not three executed acceptance stages. The realized accept/reject frequency differs because each endpoint also uses a uniform draw.

| Likelihood-marginal HMC production telemetry | LNR | DDM25 |
|---|---:|---:|
| Frozen step size | 0.00825092 | 0.03336426 |
| Scored endpoints across chains | 10,000 | 10,000 |
| Invalid / unsupported endpoints | 0 / 0 | 0 / 0 |
| Mean absolute cheap energy contribution | 0.015711 | 0.020218 |
| Mean proxy-only acceptance probability | 0.992280 | 0.990980 |
| Mean residual-only acceptance probability | 0.649513 | 0.625331 |
| Mean fully corrected acceptance probability | 0.649457 | 0.625719 |
| Realized acceptance frequency | 0.6458 | 0.6238 |
| Accepted squared log-scale displacement per attempt, summed over coordinates | 0.00509145 | 0.04822678 |
| Accepted squared partial-correlation-coordinate displacement per attempt, summed over coordinates | 0.02276595 | 0.13613517 |

Each run again uses 24,000 analytic gradient evaluations in warm-up and 40,000 in production, with no invalid or unsupported warm-up endpoints. At these frozen steps, residual correction accounts for most rejection; integration error contributes little. This does not establish that larger proxy trajectories would remain numerically stable, that covariance-basis rotation causes the residual, or that more accepted covariance displacement improves the joint chain. The runs also change warm-up paths and final scale-selection weights. Thus the result does not isolate production-only improvement from marginalizing the auxiliaries. A subsequent paid, matched-endpoint alignment probe is recorded below; it is conditional proposal evidence, not another retained sampler comparison.

The [cached scalar-versus-marginal diagnosis](../output/lmm-lnr-study/probe-marginal-residual.json) shows a change of bottleneck. The three previously limiting accuracy-shift cloud correlations improve from Rhat approximately 1.175 / ESS 19–20 to **Rhat 1.041–1.045 / ESS 79–86**. The new neutral-shift variance failure is collective: deleting any one site leaves **Rhat at least 1.205 / ESS at most 14.78**. Although `zk1t` has the worst individual shift diagnostics, its best-chart squared-radius 99th percentiles are only 30–37 across chains, and removing it leaves variance Rhat 1.206. Total cached likelihood means are 8736.55, 8737.67, 8741.85 and 8735.60; these do not resemble the earlier contaminant-basin deficit. The old `rt2t` and `kd9t` individual families now pass. These saved-state facts support shared shrinkage variation rather than a single newly isolated tail as the limiting explanation.

Scalar-move frequency is a material confound. Neutral-scale selection probability falls from **0.32072 to 0.17975**, while the number of scalar updates halves. Expected neutral-scale attempts across the four retained chains therefore fall from **6,414 to 1,798**; these are expectations from frozen weights, not recorded coordinate counts. Multiplying the checkpoint's structural mean-jump sums by four gives total accepted squared log-scale movement **248.46** under scalar-only transport versus **151.14** under the alternating pipeline. The latter contains 50.91 from HMC and 100.22 from scalar moves. More HMC movement than the earlier auxiliary HMC does not compensate for the lost scalar movement in this aggregate. Neither these squared movements nor the leave-one-site-out diagnostics prove causation or a generic improvement from restoring scalar frequency. This analysis evaluates no likelihoods and leaves the recorded expenditure unchanged.

## Restoring full scalar frequency alongside HMC

The fresh second-seed supplementary runs retain scalar transport on all 5,000 production sweeps and add HMC on alternate sweeps. [LNR](../output/lmm-lnr-study/lnr-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale/summary.json) reaches **Rhat 1.1664 / ESS 17.38** at **2,609,764 rows**, compared with 1.2102 / 14.37 for replacement HMC and 1.1760 / 18.87 for scalar-only transport. Neutral-shift cloud variance remains the worst feature. Native and reporting neutral-scale diagnostics reach 1.1507 / 18.78, and individual `zk1t:t0_Eneutral` reaches 1.1521 / 18.01; only the conditional-mean family passes both thresholds. This is still not a reliable 5,000-draw solution.

The missing scalar activity is now restored in the measured aggregate. The frozen neutral-scale probability is **0.33242**, close to scalar-only control's 0.32072, with 20,000 scalar production attempts across chains. Total accepted squared log-scale movement is **360.20**, comprising **50.57 HMC + 309.63 scalar**. The scalar component alone exceeds the control's **248.46**. Nevertheless, the minimum ESS remains below that control's 18.87. Scalar frequency and total squared displacement therefore do not explain the remaining failure by themselves. The runs also have distinct warm-up paths and fixed allocation weights; the comparison does not isolate cadence as the cause or establish that larger accepted movement improves LNR mixing.

[DDM25](../output/lmm-lnr-study/ddm25-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale/summary.json) reaches **Rhat 1.0110 / ESS 311.77** at **3,412,900 rows**, and all six families pass. Its minimum ESS rises from replacement HMC's 233.16 by approximately 33.7%, while complete rows rise 13.3% and production rows rise 16.7%. The limiting features become local-cloud correlations. This is one seed's fixed-horizon observation, with no replicate establishing generic efficiency.

| Supplementary marginal-HMC production telemetry | LNR | DDM25 |
|---|---:|---:|
| Frozen step size | 0.00826721 | 0.03194964 |
| HMC attempts / accepted | 10,000 / 6,438 | 10,000 / 6,429 |
| Mean absolute cheap energy contribution | 0.016379 | 0.018427 |
| Mean proxy-only acceptance probability | 0.991751 | 0.991643 |
| Mean residual-only acceptance probability | 0.645208 | 0.645931 |
| Mean fully corrected acceptance probability | 0.645140 | 0.646419 |

Both runs again use 24,000 analytic gradient evaluations during warm-up and 40,000 in production, with zero invalid or unsupported endpoints. Relative to replacement HMC, the added full scalar frequency costs **304,000 LNR / 400,000 DDM25 rows** over the complete run, including **190,000 / 250,000** in production. All are grouped in four-row factor calls. No additional paid mathematical probe is hidden in these totals.

## Paired Gaussian-alignment probe

The [matched-endpoint probe](../output/lmm-lnr-study/gaussian-alignment-endpoint-probe/summary.json) reuses the four paid terminal states from each likelihood-marginal HMC run. Eight fixed momenta per chain at step multipliers 1, 2 and 4 give 96 covariance trajectories per benchmark. Each trajectory scores both its existing precision-Cholesky transport and a Gaussian transport aligned in the fixed prior-calibration metric. The two endpoints share covariance, momentum, cheap energy and the cached starting likelihood. Their true corrections are evaluated together in **192-row same-factor callbacks**. This adds **8,448 likelihood rows, 44 callbacks and 3,997,056 observation rows**; the parent-run expenditure is already counted.

| Endpoint statistic at each run's frozen step | LNR canonical | LNR aligned | DDM25 canonical | DDM25 aligned |
|---|---:|---:|---:|---:|
| Mean full MH acceptance probability | 0.69632 | 0.67459 | 0.62880 | 0.70696 |
| Aligned / canonical probability-weighted squared log-scale displacement | — | 0.98431 | — | 1.10696 |
| Aligned / canonical probability-weighted squared partial-correlation displacement | — | 0.97220 | — | 1.11898 |

These are calculated acceptance probabilities, not realized accept decisions or stationary ESS. LNR's aligned scale/partial displacement ratios also fall to approximately **0.933 / 0.934** at twice the frozen step. The earlier zero-query probe found lower expected Gaussian displacement, but that objective does not ensure greater true-target acceptance. This conditional sample does not motivate a full LNR alignment run; no alignment change is implemented. DDM25's endpoint improvement remains a scoped observation, not generic mixing evidence. Independent saved-array checks reproduce both full corrections from the parent caches and verify every factor bill without further likelihood queries.

## Paired Gaussian-reference scalar-slice probe

The [scalar-slice endpoint probe](../output/lmm-lnr-study/scalar-slice-endpoint-probe/summary.json) compares the existing HW conditional-prior draw with one scalar slice transition under the prior times the Gaussian auxiliary marginal. Each pair shares the auxiliary data, selected coordinate, current effects and Gaussian standardized residual. The prior branch uses `Delta true likelihood + Delta log Z`; the slice branch uses `Delta true likelihood` only because the fixed-reference slice kernel is reversible. [RESEARCH_SCALAR_SLICE.md](RESEARCH_SCALAR_SLICE.md) derives this cancellation and the randomized finite-expansion construction. Slice brackets use Gaussian algebra, without true-likelihood queries.

There are eight pairs per chain at the four paid terminal states from each of the scalar-only and replacement marginal-HMC parents, separately for LNR and DDM25. Combining both parents gives **128 rows per factor callback**, adding **5,632 rows, 44 callbacks and 2,664,704 observation rows**. The four parent bills are already counted. No new sampler draws are produced.

| Paid parent | Prior / slice mean full acceptance probability | Slice / prior weighted squared log-scale movement | Weighted calibrated cloud-variance movement ratio | Weighted cloud-correlation movement ratio |
|---|---:|---:|---:|---:|
| lnr-scalar | 0.0357 / 0.6589 | 16.21 | 16.31 | 5.76 |
| lnr-marginal | 0.0737 / 0.6991 | 1.40 | 9.52 | 5.37 |
| ddm25-scalar | 0.3558 / 0.6607 | 1.04 | 1.34 | 0.95 |
| ddm25-marginal | 0.3857 / 0.6691 | 1.24 | 1.29 | 1.32 |

All quantities use calculated, fully corrected endpoint probabilities. LNR's improvement in this conditional sample motivates a fresh comparison, but its small prior-branch acceptance and only 32 pairs per parent make ratios noisy. The DDM25 scalar parent's cloud-correlation movement ratio is below one, so even these selected one-step criteria are not uniformly improved. This is not stationary ESJD, a convergence result, or evidence that the original initialization would discover the same regions. Independent replay verifies the parent-cache differences and both corrections bitwise; separate direct Gaussian solves reproduce normalizer changes within 1.9e-11 and predictors within 5.8e-13, without more true evaluations.

The collector labels historical configured scalar/HMC transports `scale_transport_kernel="prior_independence"`; the tested auxiliary scalar slice is `gaussian_slice`, its subsequently tested fixed-quadratic marginal replacement is `gaussian_marginal_slice`, and other transports use `none` for this component. This separates configurations when grouping seeds. The first fresh Gaussian-slice pair, recorded next, uses scalar transport without HMC at the existing likelihood-row budget.

## Fresh scalar-slice comparison

Both second-seed runs replace the scalar prior-independence endpoint with one Gaussian-reference slice endpoint. The likelihood callback, diagonal discovery, four-chart local/jump mixture, frozen scale selection and full scalar cadence use the same declared settings. Warm-up trajectories and final coordinate probabilities can still differ. Each proposal makes one true endpoint pass after cheap slice construction; the complete row counts, physical callbacks and same-factor grouping equal the corresponding prior-independence controls.

| Benchmark | Prior-independence Rhat / ESS | Gaussian-slice Rhat / ESS | Complete rows | Callbacks | Grouped fraction / mean rows per callback |
|---|---:|---:|---:|---:|---:|
| [LNR](../output/lmm-lnr-study/lnr-quadratic_t-w6000-s20260906-transport-scale-components4-selection-warmup-diagonal-jumps-slice/summary.json) | 1.1760 / 18.87 | 1.1279 / 21.46 | 2,305,764 | 570,038 | 1.000 / 4.0449 |
| [DDM25](../output/lmm-lnr-study/ddm25-quadratic_t-w6000-s20260906-transport-scale-components4-selection-warmup-diagonal-jumps-slice/summary.json) | 1.0360 / 149.08 | 1.0259 / 289.43 | 3,012,900 | 750,050 | 1.000 / 4.0169 |

LNR's limiting family becomes Gaussian hierarchy density. Neutral-shift cloud variance still reaches **Rhat 1.1253 / ESS 23.26**, while individual `zk1t:t0_Eneutral` reaches **1.1058 / 27.09**. Only the conditional-mean family passes both thresholds; native, reporting, cloud, density and individual families fail both. This result is a modest diagnostic change, not successful convergence or a stationary ESS-per-row improvement. It also does not reproduce the large relative one-step gains from the terminal-state probe. DDM25 passes all six families: reporting covariance `(7,1)` gives the largest Rhat and cloud correlation `(7,6)` the smallest ESS. Its increased minimum ESS at the same complete budget is one seed's observation; an independent-seed comparison is still needed before a general claim.

| Scalar-slice telemetry across four chains | LNR | DDM25 |
|---|---:|---:|
| Warm-up attempts / accepted | 12,000 / 8,452 | 12,000 / 8,173 |
| Warm-up Gaussian density evaluations | 74,105 | 72,748 |
| Production attempts / accepted | 20,000 / 13,055 | 20,000 / 13,016 |
| Production acceptance frequency | 0.65275 | 0.65080 |
| Production Gaussian density evaluations | 122,179 | 124,694 |
| Mean Gaussian evaluations per production attempt | 6.10895 | 6.23470 |

These density evaluations use only analytic Gaussian/prior calculations and add zero likelihood rows. Warm-up scalar telemetry begins after the first 3,000-sweep covariance hold. The saved counters include all slice stepping-out and shrinkage density work. Sampler wall times are **154.11 seconds LNR / 224.71 DDM25**, versus the controls' 155.99 / 228.02; likelihood-callback times also differ and runs overlapped on the machine, so this is not an isolated speed measurement. Gaussian work is reported separately from true-likelihood expenditure.

## Replicated scalar slice plus supplementary marginal HMC

Four fresh runs combine the Gaussian-reference scalar slice on every active sweep with likelihood-marginal HMC on alternate sweeps. The two seeds use the same source archive, each with its own charged initialization, discarded warm-up and frozen guide. Both true endpoint passes are counted. Complete costs are **2,609,764 rows LNR / 3,412,900 DDM25**, versus scalar-only costs of 2,305,764 / 3,012,900: approximately 13.2% / 13.3% more complete rows and 16.7% more production rows. Grouping remains four rows per factor during transitions.

| Benchmark / seed | Prior-independence scalar-only control Rhat / ESS | Slice + supplementary HMC Rhat / ESS |
|---|---:|---:|
| [lnr / 20260905](../output/lmm-lnr-study/lnr-quadratic_t-w6000-s20260905-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale-slice/summary.json) | 1.0773 / 42.41 | 1.0985 / 37.21 |
| [lnr / 20260906](../output/lmm-lnr-study/lnr-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale-slice/summary.json) | 1.1760 / 18.87 | 1.0564 / 68.35 |
| [ddm25 / 20260905](../output/lmm-lnr-study/ddm25-quadratic_t-w6000-s20260905-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale-slice/summary.json) | 1.0165 / 238.79 | 1.0293 / 297.70 |
| [ddm25 / 20260906](../output/lmm-lnr-study/ddm25-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale-slice/summary.json) | 1.0360 / 149.08 | 1.0149 / 347.15 |

The LNR second-seed improvement is substantial in these diagnostics, but does not establish the declared all-family thresholds. Its neutral/accuracy correlation now limits the cloud family at **1.0564 / 68.35**; native accuracy scale gives **1.0459 / 79.63**, density **1.0423 / 89.83**, and the individual family **1.0470 / 92.10**. Only the conditional-mean family passes both thresholds. The first-seed replication is worse than its earlier prior-independence scalar-only control despite the larger budget. Its maximum Rhat comes from cloud correlation `(12,7)`, while individual `kd6t:t0` gives ESS **37.21**. Conditional mean and density pass; the other four families do not. A first-seed scalar-slice-only arm is absent, so that comparison does not isolate HMC's contribution.

At the second seed, the slice-plus-HMC result can also be compared with **scalar slice alone** (LNR 1.1279 / 21.46, DDM25 1.0259 / 289.43) and **prior-independence scalar plus HMC** (LNR 1.1664 / 17.38, DDM25 1.0110 / 311.77). The latter has the same complete row budget; the former is cheaper. These comparisons change warm-up paths and final selection weights, not only the retained transition. LNR's inconsistent seed comparison prevents a stationary ESS-per-row ranking or a claim that this combination solves the model. DDM25 passes all six families under the combination in both seeds; this establishes the recorded diagnostic behavior, not generic optimality.

| Production telemetry | LNR 20260905 | LNR 20260906 | DDM25 20260905 | DDM25 20260906 |
|---|---:|---:|---:|---:|
| Scalar acceptance frequency | 0.650800 | 0.640500 | 0.652250 | 0.652450 |
| HMC acceptance frequency | 0.646100 | 0.646200 | 0.659700 | 0.650400 |
| Frozen HMC step size | 0.008953 | 0.008180 | 0.030009 | 0.030576 |
| Warm-up Gaussian scalar density evaluations | 74,492 | 74,374 | 73,512 | 73,138 |
| Production Gaussian scalar density evaluations | 121,035 | 121,017 | 123,978 | 123,318 |

Each run has 12,000 scalar warm-up attempts and 20,000 production attempts, plus 6,000 / 10,000 HMC attempts across chains. HMC contributes 24,000 / 40,000 analytic gradient evaluations. Every HMC endpoint is finite and supported; no row saving arises from invalid paths. All these Gaussian calculations are separate from the charged true endpoint passes. Scalar bracket work remains approximately six cheap density calls per attempted move. The marginal-scalar comparison below is a distinct paid endpoint diagnostic; it is not another retained result of these replicated runs.

## Paired marginal-scalar endpoint probe

The [marginal-scalar probe](../output/lmm-lnr-study/scalar-marginal-endpoint-probe/summary.json) compares one incumbent-data Gaussian slice with one fixed-quadratic marginal slice. The branches share each selected coordinate and slice random seed, and each holds its own coherent Gaussian residual. They use 32 pairs per benchmark from the already-paid second-seed scalar-slice terminal states. The auxiliary branch corrects by `Delta true likelihood`; the marginal branch by `Delta true likelihood - Delta reference quadratic`. It adds **2,816 true rows, 44 callbacks and 1,332,352 observation rows**, all in 64-row same-factor batches. Parent costs are not repeated.

| Benchmark | Auxiliary / marginal full acceptance probability | Marginal / auxiliary weighted squared log-scale movement | Calibrated cloud-variance movement ratio | Cloud-correlation movement ratio |
|---|---:|---:|---:|---:|
| lnr | 0.5280 / 0.6156 | 1.7206 | 2.2361 | 1.7307 |
| ddm25 | 0.6776 / 0.9072 | 1.5572 | 3.0793 | 3.5300 |

These calculated, fully corrected probabilities support a bounded fresh comparison of the reference change; they do not establish an ESS gain or discovery from scratch. In LNR the acceptance advantage does not hold in every terminal chain. The immutable prototype used the original fitted natural vector after a range-reconstruction check. The tested implementation explicitly defines `t_ref=N y` using its fixed numerical column range and uses that same vector in the scalar density, Gaussian mean and reference-quadratic correction. This changes the proposal reference when projection is nontrivial; exact residual correction preserves the declared target. [RESEARCH_SCALAR_SLICE.md](RESEARCH_SCALAR_SLICE.md) records the distinction and properness argument. The fresh bounded comparison of that marginal-scalar replacement follows below.

Independent audit reproduces the old-cache differences and both full corrected probabilities bitwise. Direct reconstruction of the quadratic differences agrees within 1.3e-12. Each of the 44 factor bills is exactly 64 rows. Preparation costs 0.3640 seconds without likelihood calls; subsequent scoring takes 0.1471 seconds, including 0.0781 callback seconds. These timings and the terminal-parent reuse do not define fresh-sampler efficiency.

## Fresh projected marginal-scalar comparison

The second-seed pair replaces only the auxiliary scalar reference within the declared slice-plus-supplementary-HMC configuration. The new reference uses `t_ref=N y` consistently in its Gaussian marginal, conditional mean and quadratic correction. The true target, complete transition schedule, retained horizon and likelihood bills remain the same; the changed warm-up dynamics can produce different frozen guide/selection outcomes. Both pipelines are fresh and fully charged.

| Benchmark | Auxiliary scalar + HMC Rhat / ESS | Projected marginal scalar + HMC Rhat / ESS | Complete rows / callbacks |
|---|---:|---:|---:|
| [LNR](../output/lmm-lnr-study/lnr-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale-marginal-slice/summary.json) | 1.0564 / 68.35 | 1.1195 / 28.90 | 2,609,764 / 646,038 |
| [DDM25](../output/lmm-lnr-study/ddm25-quadratic_t-w6000-s20260906-transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale-marginal-slice/summary.json) | 1.0149 / 347.15 | 1.0112 / 322.04 | 3,412,900 / 850,050 |

LNR is now limited by individual `kd6t:t0`. Cloud correlation `(11,7)` reaches **1.0797 / 43.37**; native and reporting families also fail both thresholds. Conditional mean (**1.0266 / 192.76**) and density (**1.0266 / 106.39**) pass. This single-seed result does not improve the complete LNR pipeline and does not confirm the conditional endpoint probe's apparent advantage. It does not rule out other fitted references or establish whether changed warm-up geometry or retained dynamics caused the discrepancy. DDM25 passes all six families; its minimum ESS decreases despite the scalar acceptance rate increasing substantially. Higher scalar acceptance therefore is not sufficient evidence of better overall mixing.

| Projected marginal-scalar telemetry across four chains | LNR | DDM25 |
|---|---:|---:|
| Warm-up scalar attempts / accepted | 12,000 / 8,941 | 12,000 / 9,991 |
| Warm-up scalar Gaussian density evaluations | 74,101 | 72,856 |
| Production scalar attempts / accepted | 20,000 / 13,114 | 20,000 / 16,980 |
| Production scalar acceptance frequency | 0.6557 | 0.8490 |
| Production scalar Gaussian density evaluations | 121,793 | 123,043 |
| Mean scalar density evaluations per production attempt | 6.08965 | 6.15215 |
| Production HMC accepted / attempted | 6,256 / 10,000 | 6,570 / 10,000 |
| Frozen HMC step size | 0.00859772 | 0.03091263 |

HMC again uses 24,000 analytic gradients in warm-up and 40,000 in production, with zero invalid or unsupported endpoints. Scalar and HMC algebra add no unrecorded likelihood calls. All true rows are grouped; transition callbacks have four rows. Sampler wall times are **195.55 seconds LNR / 270.45 DDM25**, compared with 187.74 / 261.97 for the matched auxiliary-reference controls. Concurrent timing and differing callback seconds prevent treating these as isolated speed measurements. No first-seed marginal-scalar replication is present. The active scalar path was restored to the earlier auxiliary slice after this result. The archived projected-marginal implementation remains evidence for this tested construction, not a rejection of all marginal or nonlinear transports.

## Complete row and runtime accounting

Every LMM likelihood row was evaluated in a same-site batch larger than one. Production batches have four rows; one-time finite-difference construction slightly raises the overall mean.

| Runs sharing this cost | Initialization | Warm-up | Construction | Production | Total rows | Callbacks | Mean rows/call |
|---|---:|---:|---:|---:|---:|---:|---:|
| LNR prior and each LNR regression | 76 | 1,368,000 | 0 | 1,140,000 | 2,508,076 | 627,019 | 4.0000 |
| Each ordinary LNR one-chart guide | 76 | 1,368,000 | 6,422 | 1,140,000 | 2,514,498 | 627,038 | 4.0101 |
| Each ordinary DDM25 one-chart guide | 100 | 1,800,000 | 3,200 | 1,500,000 | 3,303,300 | 825,050 | 4.0038 |
| DDM25 regression | 100 | 1,800,000 | 0 | 1,500,000 | 3,300,100 | 825,025 | 4.0000 |
| LNR retired four-chart local mixture | 76 | 1,368,000 | 25,688 | 1,140,000 | 2,533,764 | 627,038 | 4.0408 |
| DDM25 retired four-chart local mixture | 100 | 1,800,000 | 12,800 | 1,500,000 | 3,312,900 | 825,050 | 4.0154 |
| LNR diagonal discovery | 76 | 1,140,000 | 6,422 | 1,140,000 | 2,286,498 | 570,038 | 4.0111 |
| DDM25 diagonal discovery | 100 | 1,500,000 | 3,200 | 1,500,000 | 3,003,300 | 750,050 | 4.0041 |
| LNR scales-only interweaving | 76 | 912,000 | 6,422 | 760,000 | 1,678,498 | 418,038 | 4.0152 |
| DDM25 scales-only interweaving | 100 | 1,200,000 | 3,200 | 1,000,000 | 2,203,300 | 550,050 | 4.0056 |
| Each LNR diagonal discovery + four-chart independent jumps, prior/slice scalar or either HMC construction with scalar replacement | 76 | 1,140,000 | 25,688 | 1,140,000 | 2,305,764 | 570,038 | 4.0449 |
| Each DDM25 diagonal discovery + four-chart independent jumps, prior/slice scalar or either HMC construction with scalar replacement | 100 | 1,500,000 | 12,800 | 1,500,000 | 3,012,900 | 750,050 | 4.0169 |
| Each LNR supplementary marginal HMC, prior/auxiliary/marginal scalar | 76 | 1,254,000 | 25,688 | 1,330,000 | 2,609,764 | 646,038 | 4.0396 |
| Each DDM25 supplementary marginal HMC, prior/auxiliary/marginal scalar | 100 | 1,650,000 | 12,800 | 1,750,000 | 3,412,900 | 850,050 | 4.0149 |
| Two-site known-basin curvature probe (incremental) | 0 | 0 | 2,704 | 0 | 2,704 | 2 | 1,352.0000 |
| Paired alignment endpoint probe (separate research phase) | — | — | — | — | 8,448 | 44 | 192.0000 |
| Paired scalar-slice endpoint probe (separate research phase) | — | — | — | — | 5,632 | 44 | 128.0000 |
| Paired marginal-scalar endpoint probe (separate research phase) | — | — | — | — | 2,816 | 44 | 64.0000 |

These are local likelihood rows. DDM25 and LNR rows contain different numbers of observations and have different evaluation costs. Scheduled observation rows and stage-specific callback seconds are retained in the index. All rejections, guide construction and warm-up work are included.

| Benchmark / proposal / transport | Callback seconds | Sampler wall seconds | Launcher wall seconds |
|---|---:|---:|---:|
| LNR prior / no | 76.33 | 118.50 | 133.16 |
| LNR quadratic / no | 77.85 | 140.08 | 154.53 |
| LNR quadratic RW / no | 71.57 | 120.65 | 134.76 |
| LNR quadratic / yes | 76.03 | 144.94 | 160.12 |
| LNR quadratic RW / yes | 79.20 | 142.89 | 157.95 |
| DDM25 quadratic / no | 154.77 | 213.17 | 222.11 |
| DDM25 quadratic RW / no | 150.95 | 195.14 | 203.24 |
| DDM25 quadratic / yes | 154.48 | 218.63 | 227.60 |
| DDM25 quadratic RW / yes | 156.91 | 212.74 | 221.45 |
| LNR quadratic / Bartlett | 79.55 | 154.38 | 169.85 |
| LNR quadratic RW / Bartlett | 81.24 | 149.84 | 165.37 |
| DDM25 quadratic / Bartlett | 161.78 | 230.81 | 240.16 |
| LNR quadratic / Gibbs | 73.32 | 142.79 | 157.17 |
| LNR quadratic RW / Gibbs | 73.30 | 135.15 | 149.51 |
| DDM25 quadratic / Gibbs | 152.98 | 214.81 | 223.18 |
| LNR Student-t / none | 69.68 | 128.61 | 142.65 |
| LNR Student-t / scale | 70.20 | 138.37 | 152.57 |
| LNR Student-t / scale / 4 scans | 67.51 | 142.34 | 157.28 |
| DDM25 Student-t / none | 148.55 | 204.01 | 211.84 |
| DDM25 Student-t / scale | 152.21 | 217.88 | 226.34 |
| LNR quadratic / regression / none | 73.48 | 133.10 | 147.46 |
| LNR Student-t / regression / scale | 73.42 | 145.07 | 159.28 |
| DDM25 Student-t / regression / scale | 151.52 | 215.65 | 223.77 |
| LNR Student-t / warm-up selection / scale | 72.44 | 142.56 | 156.96 |
| DDM25 Student-t / warm-up selection / scale | 151.33 | 215.52 | 223.72 |
| LNR Student-t / seed 20260906 / scale | 73.22 | 143.09 | 157.32 |
| DDM25 Student-t / seed 20260906 / scale | 150.30 | 214.22 | 222.50 |
| LNR quadratic / seed 20260906 / none | 73.30 | 130.85 | 145.03 |
| DDM25 quadratic / seed 20260906 / none | 151.87 | 205.32 | 213.60 |
| LNR Student-t / seed 20260906 / warm-up selection / scale | 73.06 | 143.36 | 157.67 |
| DDM25 Student-t / seed 20260906 / warm-up selection / scale | 153.70 | 218.42 | 226.65 |
| LNR Student-t / retired 4-chart local mixture / warm-up selection / scale | 114.73 | 360.85 | 379.79 |
| DDM25 Student-t / retired 4-chart local mixture / warm-up selection / scale | 208.06 | 461.20 | 471.68 |
| LNR Student-t / diagonal discovery / seed 20260906 / warm-up selection / scale | 107.50 | 212.15 | 233.41 |
| DDM25 Student-t / diagonal discovery / seed 20260906 / warm-up selection / scale | 195.03 | 288.75 | 300.08 |
| LNR Student-t / warm-up selection / scales-only interweaving | 47.54 | 109.43 | 122.89 |
| DDM25 Student-t / warm-up selection / scales-only interweaving | 96.16 | 151.66 | 159.32 |
| LNR Student-t / 4-chart independent jumps / diagonal discovery / warm-up selection / scale | 67.81 | 156.23 | 170.68 |
| LNR Student-t / 4-chart independent jumps / diagonal discovery / seed 20260906 / warm-up selection / scale | 67.74 | 155.99 | 170.47 |
| DDM25 Student-t / 4-chart independent jumps / diagonal discovery / warm-up selection / scale | 139.01 | 227.51 | 235.91 |
| DDM25 Student-t / 4-chart independent jumps / diagonal discovery / seed 20260906 / warm-up selection / scale | 139.78 | 228.02 | 236.37 |
| LNR Student-t / 4-chart independent jumps / diagonal discovery / seed 20260906 / warm-up selection / scalar + incumbent-auxiliary HMC | 66.31 | 167.94 | 182.40 |
| DDM25 Student-t / 4-chart independent jumps / diagonal discovery / seed 20260906 / warm-up selection / scalar + incumbent-auxiliary HMC | 137.80 | 234.87 | 243.18 |
| LNR Student-t / 4-chart independent jumps / diagonal discovery / seed 20260906 / warm-up selection / scalar + likelihood-marginal HMC | 66.08 | 167.28 | 181.67 |
| DDM25 Student-t / 4-chart independent jumps / diagonal discovery / seed 20260906 / warm-up selection / scalar + likelihood-marginal HMC | 137.04 | 234.31 | 242.63 |
| LNR Student-t / same discovery and jumps / seed 20260906 / full scalar + supplementary marginal HMC | 74.55 | 182.81 | 197.21 |
| DDM25 Student-t / same discovery and jumps / seed 20260906 / full scalar + supplementary marginal HMC | 155.06 | 257.26 | 265.52 |
| LNR Student-t / same discovery and jumps / seed 20260906 / Gaussian-reference scalar slice | 64.08 | 154.11 | 168.53 |
| DDM25 Student-t / same discovery and jumps / seed 20260906 / Gaussian-reference scalar slice | 135.73 | 224.71 | 232.81 |
| lnr Student-t / same discovery and jumps / seed 20260905 / Gaussian slice + supplementary marginal HMC | 72.57 | 186.50 | 200.96 |
| lnr Student-t / same discovery and jumps / seed 20260906 / Gaussian slice + supplementary marginal HMC | 72.89 | 187.74 | 202.31 |
| ddm25 Student-t / same discovery and jumps / seed 20260905 / Gaussian slice + supplementary marginal HMC | 154.61 | 261.53 | 269.80 |
| ddm25 Student-t / same discovery and jumps / seed 20260906 / Gaussian slice + supplementary marginal HMC | 154.86 | 261.97 | 270.28 |
| LNR Student-t / same discovery and jumps / seed 20260906 / projected marginal scalar + supplementary HMC | 75.19 | 195.55 | 210.15 |
| DDM25 Student-t / same discovery and jumps / seed 20260906 / projected marginal scalar + supplementary HMC | 157.06 | 270.45 | 279.00 |

The two-site curvature probe used 0.0294 callback seconds and 0.2534 wall seconds; the paired alignment probe used 0.2223 callback seconds and 0.9630 wall seconds, separately from sampler timing. Scalar-slice endpoint preparation took 0.7634 seconds without real queries; scoring took 0.6918 seconds, including 0.1533 callback seconds. Launcher timing includes result materialization absent from sampler timing. Runs overlapped on the same computer; these are not isolated speed comparisons. The [environment record](../output/lmm-lnr-study/environment.json) gives versions and thread settings.

## Standard sampler: one nested paid lineage

The fresh automatic standard framework terminated during portfolio validation, before retaining any draws. At participant `ta5t`, chain 1, the selected surrogate's movement relative to its earlier qPCN audition was **0.692734**, below the controller's **0.70** fallback threshold. An earlier fallback round had already occurred. Every route retained positive movement; the abort does not establish that the base static-qPCN kernel could not continue. The [failure summary](../output/lmm-lnr-study/lnr-standard/failure-summary.json) records the exact trigger.

An explicitly authorized continuation retained the coherent state, RNGs, calibrated scales and frozen Student-t references from that paid warm-up. It used static qPCN at every site plus four centered Huang–Wand scans, without the portfolio controller. The later 20,000-total-draw horizon was declared after inspecting 5,000 draws and **completed before the subsequent user limit on new comparisons**. It is historical evidence, not a candidate direction or independent replication.

| Nested endpoint | Newly charged rows | Cumulative rows | Max Rhat | Min ESS | Limiting quantity |
|---|---:|---:|---:|---:|---|
| Automatic warm-up termination | 595,425 | 595,425 | — | — | No retained draws |
| [Static qPCN, 5,000 draws](../output/lmm-lnr-study/lnr-standard-static-continuation/summary.json) | 380,076 | 975,501 | 1.4631 | 7.91 | individual `kd9t:m_lMTRUE:Eneutral` |
| [Static qPCN, 20,000 total draws](../output/lmm-lnr-study/lnr-standard-static-20k/summary.json) | 1,140,076 | 2,115,577 | 1.0529 | 65.12 | raw log variance `t0_Eneutral` |

Each continuation includes its 76-row cache verification. The first 5,000-draw comparison has a smaller complete row budget than LMM's 5,000-draw pipelines. Comparing iteration counts alone would conceal the different construction and per-sweep work. The 20,000-draw result uses the complete retained history and still shows slow nondecision-time variation.

The final cumulative lineage used **459,753 callbacks**, **99.63% grouped rows**, mean batch **4.6016**, and **126.91 likelihood-callback seconds**. Its retained-production calls all had four rows. The failed prefix additionally used **1,909,239 surrogate rows**, **770,788 surrogate callbacks**, and **20.66 surrogate-callback seconds**, counted separately from true likelihood rows. The 5,000-draw continuation took 80.91 seconds and the later extension 245.07 seconds; exact wall time of the failed prefix was not captured, so no complete pipeline wall time is invented.

## Unique recorded study expenditure

The **55 fresh LMM runs** used **153,883,634** local likelihood rows and **38,337,308 callbacks**. Adding the standard lineage's final cumulative **2,115,577** once and the separate **2,704-row curvature**, **8,448-row alignment**, **5,632-row scalar-slice** and **2,816-row marginal-scalar** probes gives **156,018,811 rows**, **38,797,195 callbacks**, and **156,010,978 grouped rows**. Each of the two scalar-replacement HMC pairs contributes **5,318,664 rows** and **1,320,088 callbacks**. The supplementary pair adds **6,022,664 rows** and **1,496,088 callbacks**; the fresh scalar-slice pair adds **5,318,664 rows** and **1,320,088 callbacks**. The two replicated auxiliary-slice-plus-HMC pairs add **12,045,328 rows** and **2,992,176 callbacks**; the projected marginal-scalar pair adds **6,022,664 rows** and **1,496,088 callbacks**. Combined likelihood-callback time is **6,160.63 seconds**; these concurrently measured times do not provide a complete isolated wall-time total. The failed warm-up and 5,000-draw endpoint are already included in that lineage and must not be added again. Surrogate work remains separate.

This total covers the completed artifacts indexed here, not all historical repository research. Earlier crossed-study runs and analytic mathematical tests are excluded. Pure cached-state diagnostic probes add zero likelihood rows and do not charge their already-included inputs again. All four paid endpoint/curvature probes make new calls and are explicitly included above. The collector identifies unfinished run records whose costs are not yet represented by a completed summary. It automatically includes later completed 5,000-draw variants when rerun. This prose snapshot covers 55 runs through the second-seed projected marginal-scalar pair, plus the four incremental paid probes. The paid conditional diagnostics and fresh sampler comparisons are distinct records; the earlier one-chart independence counterfactual remains an unpaid diagnostic.

The regression fit's SVD rank guard, original-coordinate PSD projection, Gaussian recovery and interrupted-history continuation were audited before sampler runs. A separate five-point quartic probe recovered the known fitted curvature `62/7`. The scale-selection audit confirmed fixed positive weights in both scalar kernels, complete warm-up-history and frozen-probability checkpointing, and no retained adaptation. Before the independent-jump runs, branch-specific detailed balance, unequal separated-Student region masses, Gaussian joint stationarity, RNG replay, rejection caches and checkpoint continuation were checked. The incumbent-auxiliary HMC derivation and zero-query gradient/Jacobian checks are recorded in [RESEARCH_COVARIANCE_HMC.md](RESEARCH_COVARIANCE_HMC.md); its archived tests cover the implemented transition and continuation. These algebra and checkpoint checks establish the tested transition boundaries; they do not establish adequate finite-run exploration of either benchmark.
