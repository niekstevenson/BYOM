# Efficiency audit and experiments, 24–25 September 2026

The useful improvement is to update the likelihood geometry after warm-up has
moved beyond the construction population. A single paid midpoint refit improves
LNR and full crossed DDM, but reduces DDM25 efficiency. Combining that refit
with a tuned local subspace slice transition makes LNR pass every declared
diagnostic family within 5,000 warm-up plus retained sweeps. This is one seeded
development comparison, not evidence of a universal replacement sampler.

The implementation change is deliberately small: opt-in `refresh_guide=True`
in `sample_mcmc`, exposed as `--refresh-guide` by both benchmark runners. It
reuses `fit_quadratic` once at the midpoint of discarded warm-up, charges every
probe, and stores the actual guide in checkpoints. Default behavior is retained
because the DDM25 regression is substantial. The alternative local slice kernel
and unsuccessful variants remain isolated, reproducible research code under
[the study directory](../output/lmm-efficiency-20260924/).

**Scope and execution.** This audits `LMM/`, the implementation used by
`benchmarks.run_lmm` and `benchmarks.run_lmm_crossed`. The separate `framework/`
implementation was not replaced. The existing working-tree changes were
preserved. All inference runs use four chains and seed **20260924**; no seed
replications were bought. All arms construct their own populations and guides.
The small pilots use 50 construction sweeps, 500 warm-up and 1,500 retained
sweeps. Mature LNR comparisons use 100 construction sweeps; mature DDM25 uses
50. The construction population has 64 members and is separately charged.
Crossed comparisons reuse immutable data with data seed 20260905, not posterior
states or fitted proposals. There is no crossed-LNR adapter in this repository;
the LNR results below concern the existing 19-participant unary model.

**Primary results.** Rows include initialization, population construction,
finite-difference charts and refits, warm-up, rejected candidates, retained
sampling and charged checkpoint-cache verification. ESS is the minimum rank
bulk ESS across all declared families; Rhat is the maximum rank-normalized
split/folded Rhat. The development thresholds are ESS > 100 and Rhat < 1.05.
Ratios for failing runs are diagnostic tuning statistics, not established
stationary efficiency estimates. Different models' ESS-per-row values are not
compared against one another.

| Model / change | Warm-up + retained | Total likelihood rows | Min ESS | Max Rhat | Min ESS / million rows |
|---|---:|---:|---:|---:|---:|
| DDM25 baseline | 1000 + 4000 | 2,059,022 | 397.87 | 1.01274 | 193.23 |
| DDM25 midpoint refit | 1000 + 4000 | 2,071,822 | 305.92 | 1.00942 | 147.66 |
| LNR baseline | 1000 + 4000 | 2,062,131 | 49.95 | 1.06485 | 24.22 |
| LNR midpoint refit | 1000 + 4000 | 2,087,819 | 93.95 | 1.04422 | 45.00 |
| LNR six-coordinate slice | 1000 + 4000 | 2,455,114 | 62.78 | 1.06433 | 25.57 |
| LNR refit + six-coordinate slice | 1000 + 4000 | 2,541,708 | 110.65 | 1.04418 | 43.53 |
| Crossed 25×12 baseline | 500 + 4500 | 41,502,080 | 147.91 | 1.03007 | 3.56 |
| Crossed 25×12 midpoint refit | 500 + 4500 | 41,655,680 | 169.83 | 1.01086 | 4.08 |
| Confounded 8×5 baseline | 500 + 1500 | 1,978,076 | 125.82 | 1.04483 | 63.61 |
| Confounded 8×5 midpoint refit | 500 + 1500 | 1,990,876 | 126.85 | 1.03289 | 63.72 |

For LNR, midpoint refitting adds **25,688 rows (1.25%)** and raises minimum ESS
from 49.95 to 93.95: **85.8% more diagnostic ESS per row**. It meets Rhat but
narrowly misses ESS 100. Six-coordinate slice alone raises ESS to 62.78 but
costs 19.1% more rows; its longer-run ESS/row gain is only 5.6%, much smaller
than its pilot gain. Their combination reaches **110.65 / 1.04418**, with
**23.3% more total rows and 79.7% more minimum ESS per row than baseline**.
Every family passes: native/reporting ESS 115.14, raw 110.65, conditional 332.37,
density 134.09 and individual 118.77. The combination has slightly lower ESS
per row than refitting alone; it buys the passing result within the iteration
limit. This is not a claim that it dominates refitting on every metric.

At the full crossed 25×12 horizon, refitting raises minimum ESS from 147.91 to
169.83 at 153,600 extra rows: **14.4% more ESS per row**, with both versions
passing. The earlier 1,500-draw comparison looked stronger (+33.9%), so the
longer comparison matters. The small confounded comparison is almost neutral
in minimum ESS per row (+0.17%), with improved maximum Rhat and both versions
passing. DDM25's matched long-run ESS per row falls **23.6%** despite improved
Rhat. These are different, observed effects; there is no benchmark-blind refit
selection rule established by this study.

**What the code audit found.**

1. **Cross-chain sharing is already substantial.** Discovery fits robust
   Student references from the held half of a shared 64-member population;
   chart selection uses the whole population; warm-up scale and HMC tuning
   pool chain acceptances. References combine their frozen likelihood charts
   with the live hierarchy and held neighboring contributions. The code is not
   freezing every part of the conditional geometry. See
   [graph_discovery.py](graph_discovery.py),
   [graph_quadratic.py](graph_quadratic.py), and
   [graph_sampler.py](graph_sampler.py).
2. **The early chart freeze is consequential.** `fit_quadratic` originally
   ran before all subsequent warm-up. It fitted four charts around endpoints
   chosen by highest factor likelihood, not later typical posterior states.
   A refit after the chain has settled can improve local ridge geometry. It
   costs `8 * factor_count * response_dimension**2` rows with four charts:
   12,800 for DDM25, 25,688 for LNR, and 153,600 for the full crossed model.
   The observed LNR gain occurs while accepted covariance-HMC movement becomes
   smaller, so larger covariance jumps are not its explanation.
3. **Extra cheap trajectory work is not automatically useful.** The
   [covariance HMC](graph_hamiltonian.py) has three identity-mass steps, but
   cheap integrator acceptance is already about 99%; true-minus-chart residual
   error limits the move. Ten steps shrink the tuned step size almost in
   inverse proportion, reproducing the same distance. Lowering the target
   acceptance from .65 to .4 doubles accepted covariance displacement but
   worsens unary limiting ESS.
4. **Factorization saves level-update rows, but global moves still cost full
   passes.** Each local level scores only its incident factors. One complete
   term scan is one factor pass, not one pass per level. With all terms and
   the selected fixed block touching all factors, retained work is
   `chains * factors * (1 + 2.5 * terms)` rows per sweep: 3.5 passes for unary,
   six for the two-term crossed example. The scalar and covariance transports
   add whole-graph passes. Thinning them based only on fast covariance ESS can
   harm effects in the other term, even when the thinned hierarchy still mixes
   well. Factorized storage alone does not guarantee scalable ESS.
5. **Two narrower issues remain.** Local scale tuning pools pCN acceptance
   with the 20% independent branch although the independent proposal ignores
   that scale. Branch-specific tuning is a real audit opportunity, but was not
   separately implemented here. `_leave_one_out` in
   [graph_collapsed.py](graph_collapsed.py) rebuilds a QR over all other levels
   for every level, giving quadratic algebraic cost in the number of levels.
   It does not multiply likelihood rows; stable incremental factorizations
   become relevant when this supposedly free work is extremely large.

**A: adaptation and better use of existing machinery.**

Continuing pooled local-scale/HMC adaptation during retention with gain
`n**-0.6` changed LNR's short-run ESS/Rhat from 10.82/1.2929 to 12.98/1.2378 at
identical rows. Density ESS improved more, but a local nondecision-time ridge
remained. Each fixed-tuning transition retains its exact correction; the
adaptive process needs further conditions for asymptotic validity, and shared
retained tuning couples chains. This experiment does not justify requiring
permanent freezing, nor does it show that merely removing the freeze solves
the problem.

One refit and then three refits were tested on cheap LNR before the long run:
minimum ESS 10.82 → 15.55 → 18.15, with total rows 888,222 → 913,910 → 965,286.
The improving trend earned the longer comparison above. By contrast,
eight extra free association/shift/covariance scans helped small crossed DDM
but worsened DDM25 and full crossed DDM. Transport-cadence caps 2, 4 and 8 were
also tested. Cap 2 saved 5.9% of small-crossed rows and improved minimum ESS,
but its full-crossed test saved 6.8% of rows while reducing ESS per row 10.5%.
Caps 4 and 8 lost more mixing. These negatives concern the measured schedules,
not the general possibility of adaptive allocation.

**B: changed local algorithms.**

- Antithetic Student proposals were tested with persistence −.5 and −.9, an
  adaptively tuned persistence, a 25% negative-move mixture, and a single-axis
  reflection. Forced large moves drove LNR fixed-block acceptance almost to
  zero. Tuning restored acceptance but gave no convincing common gain. The
  failure of the first setting was not used to reject the whole family.
- Responsibility-selected use of all four charts retained an exact mixture
  correction and the independent-jump branch. It did not improve the pilots.
  Jointly moving all fixed coefficients for the same crossed factor pass
  improved some fixed coordinates but worsened the overall minimum ESS.
- Exact two-stage delayed acceptance used the existing quadratic for cheap
  screening. It saved 4.8% of LNR rows but made mixing markedly worse. Four
  and twelve cheap reversible surrogate-MH steps before one true endpoint
  correction were also tested. More cheap exploration of the fixed quadratic
  did not fix its mismatch; twelve was worse than four on LNR. This does not
  reject better surrogates, online training, or localized proposal models.
- Subspace elliptical slice updates tested 1, 3, 6 and 13 coordinates. At fixed
  held complement, augment the Student reference by its conditional gamma
  precision, rotate a uniformly chosen subset of whitened Gaussian coordinates,
  and slice on `log true conditional - log Student reference`. The collapsed
  Huang–Wand prior remains exact; the same auxiliary variables are held through
  the level scan and covariance is restored afterward. Every failed bracket
  scores through the normal factor scorer. Six coordinates worked best on
  LNR; one moved too few coordinates and thirteen paid too many brackets.
  The generic half-dimension transfer passed DDM25 and small crossed diagnostics
  but lowered their ESS per row, so it remains an experiment. Adding midpoint
  refitting produced the passing LNR result above.

The LNR combination also pays a batching cost: **91.28%** of rows are in
same-factor batches larger than one, mean **3.489** rows per same-factor call,
versus baseline **97.75%** and **4.708**. The true slice averaged 2.212 production
bracket endpoints per level update. This is a real tradeoff, not a free
acceptance-rate improvement. Every experiment's grouping, callbacks, callback
seconds, wall time, stage costs and diagnostic families are retained in the
[complete ledger](../output/lmm-efficiency-20260924/LEDGER.md) and its linked
summaries. No timing ranking was used.

The complete study used **55 runs and 219,904,753 factor likelihood rows**,
including construction, all unsuccessful variants and the supplemental
continuation below. This corresponds to 27,434,256,572 elementary observation
rows and 10,147,619 physical callbacks. Resumed prefixes are counted once.

**Literature and mathematical scope.** Current primary sources were searched
before selecting the experiments; historical experiments were also inspected.

| Primary source | Oracle, guarantee, costs and relevance |
|---|---|
| [Parallel Affine Transformation Tuning, 2024](https://proceedings.mlr.press/v235/schar24a.html) | Learns shared affine geometry from paid chains; base value-only slice queries remain variable. Its convergence assumptions do not grant unrestricted self-fitting at each retained move. Supports sharing and conditional geometry learning, not a crossed-model row-efficiency guarantee. |
| [AIR limit theory, revised 2025/published 2026](https://arxiv.org/abs/2402.12122) | Kernel-agnostic increasingly rare adaptation under stated contraction/ergodicity conditions; no likelihood-query or batching advantage by itself. Permanent freezing is a design choice, but dropping it is not automatically safe. |
| [Adaptive GESS, 2026](https://arxiv.org/abs/2605.21659) and [GESS, 2014](https://www.jmlr.org/papers/v15/nishihara14a.html) | Value-only Gaussian/Student augmentation with exact slice correction and conditional adaptation theory. Brackets consume variable rows and can batch unresolved chains. The tested subspace construction is a conditional extension; the papers do not establish its optimum dimension here. |
| [DART, 2026](https://arxiv.org/abs/2606.27564) | Uses target/surrogate values and localized, regularized, tempered proposals; warm-start mixing results require strong log concavity. Motivates spending free surrogate work carefully. The simple quadratic subchains tested here are not a full DART implementation. |
| [Delayed Acceptance Slice Sampling, revised September 2026](https://arxiv.org/abs/2512.17868) | Exact value-based slice methods exploiting deterministic cheap approximations; expensive query savings depend on proxy quality. The present two-stage MH and true-slice arms isolate that quality issue; they do not test the whole paper. |
| [Normalizing Flow Regression, 2025](https://proceedings.mlr.press/v289/li25a.html) | Learns an approximate posterior from offline density values; training rows are paid and the published approximation is not an exact sampler. Would need correction and adequate ridge coverage here; not implemented or rejected by this study. |
| [Divide-and-Conquer SMC, 2017](https://arxiv.org/abs/1406.4993) | Value-based weighted particle populations over auxiliary graph decompositions, including loopy graphs; targets posterior/normalizer accuracy as particle count grows. Leaf/merge mutations and genealogy are paid. Crossed shared separators prevent treating sites as independent leaves for free. No new particle implementation was tested. |
| [Scalable crossed-effects inference, 2020](https://arxiv.org/abs/1803.09460) | Exact Gaussian conditional/collapsed Gibbs theory under specified balance/design assumptions. Supports using structural centering, already present; its scaling theorem does not directly cover arbitrary DDM/LNR likelihoods. |

**Reproduce the useful change.** From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m benchmarks.run_lmm lnr \
  --population-sweeps 100 --warmup 1000 --iterations 4000 --seed 20260924 \
  --refresh-guide --output output/lmm-refit-new
```

The passing combined LNR research configuration is separate from the public
sampler default:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python output/lmm-efficiency-20260924/run_experiment.py \
  --source-dir output/lmm-efficiency-20260924/source/baseline --benchmark lnr \
  --variant-file output/lmm-efficiency-20260924/variants/subspace_refresh.py \
  --population-sweeps 100 --warmup 1000 --iterations 4000 --seed 20260924 \
  --output output/lmm-subspace-refit-new
```

The exact tested sources, configurations and named draws are preserved.
Primary comparisons use at most 5,000 warm-up plus retained sweeps per chain.
One supplemental LNR continuation went to 1,000 warm-up + 5,000 retained
(6,000 total); that exceeds the intended primary cap and is **not** used to
claim success within 5,000. Its rows remain in the research bill, with the
4,000-draw primary summary and exact draw prefix preserved. This was an
execution overrun, not a matched replication. The full-crossed continuations
stop at 500 + 4,500 and count their original prefixes once.

No unchanged run was repeated merely for checking. Compile checks preceded
experimental runs; mathematical balance/reversal checks used no real benchmark
likelihood evaluations. The implementation's focused synthetic tests are
separate from the benchmark research bill. Convergence diagnostics do not prove
target accuracy; the retained experimental kernels keep their explicit
corrections, with the continuing-adaptation arm separately qualified above.

The new public option passed a focused Gaussian cost-and-checkpoint test with
interruptions before and after the refit. On a tiny model, its retained arrays
matched the measured experimental helper bit for bit, at identical 264-row
costs per arm. With the option off, the original checkpoint fingerprint is
preserved.
