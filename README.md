# Mixed-model sampler and benchmark results

`LMM.sample_mcmc` samples continuous additive factor graphs with arbitrary,
value-only likelihoods and a separate full Huang–Wand covariance for each
Gaussian random-effect family. Unary, crossed and supported nested models use
one graph engine. `framework/` remains the standard sampler; LMM shares its
model and utility definitions without importing benchmark-specific behavior.

The retained development configuration combines frozen Student-t local
references, occasional independent chart jumps, centered/noncentered updates,
an auxiliary Gaussian scalar slice, and supplementary covariance HMC. Every
proposal receives its exact target correction. HMC differentiates Gaussian
reference algebra, never the black-box likelihood. Construction and adaptation
use each run's own discarded warm-up and freeze before retention.

**This is not a reliable general-purpose solution yet.** DDM25 passes the
declared diagnostic thresholds in both replications of that configuration;
LNR does not. The crossed experiments used the earlier conditional Gaussian
reference with both interweaves, not this newer combination. No default was
changed: the API still defaults to the prior-pCN baseline.

## Run a benchmark

From the repository root, run the retained unary configuration with:

```sh
.venv/bin/python -m benchmarks.run_lmm ddm25 --chains 4 --warmup 6000 --iterations 5000 --seed 20260905 --workers 1 --proposal quadratic_t --guide-components 4 --interweave both --covariance-transport hamiltonian --scale-selection warmup --diagonal-warmup --output output/ddm25-current
```

Replace `ddm25` with `lnr` for the same sampler configuration, or change the seed
to `20260906` for the second replication. Diagonal warm-up starts covariance
at its declared calibration and holds it for half the warm-up: this is a fresh
fit, **not a full-prior initialization**. It does not change the retained target.

Run the configuration actually evaluated on crossed DDM with:

```sh
.venv/bin/python -m benchmarks.run_lmm_crossed balanced --chains 4 --warmup 1000 --iterations 5000 --seed 20260905 --workers 1 --proposal quadratic --interweave both --data output/lmm-crossed-study/balanced-both-5000/data.npz --output output/crossed-balanced-current
```

The saved data hold the comparison dataset fixed. For a new dataset, omit
`--data`; choose `core`, `sparse` or `confounded` for the other designs. The
[crossed specification](../benchmarks/CROSSED_DDM.md) explains their effect maps,
simulation and likelihood conventions. Use a new output directory. Outputs
include named draws, diagnostics, full cost records and a resumable checkpoint;
`--resume` requests the total retained length with the original configuration.
These commands are instructions for future use; consolidation ran no new fits.

## What the completed benchmarks show

Each entry is **maximum rank Rhat / minimum rank bulk ESS over every declared
diagnostic family**. Passing requires Rhat < 1.05 and ESS > 100 throughout.
Seeds one and two are `20260905` and `20260906`. A dash means no replication
of that configuration. All runs use four chains; rows include initialization,
construction, discarded warm-up, rejected proposals and retained sampling.

| Benchmark | Tested configuration | Draws/chain | Seed one | Seed two | Complete factor rows/run | All families pass? |
|---|---|---:|---:|---:|---:|---|
| Crossed core | Quadratic + both interweaves | 3,000 | 1.0060 / 727.8 | — | 24,006,600 | Yes, one seed |
| Crossed balanced | Quadratic + both interweaves | 5,000 | 1.0578 / 102.4 | — | 36,039,600 | No |
| Crossed sparse | Quadratic + both interweaves | 5,000 | 1.0255 / 183.6 | 1.0300 / 126.7 | 15,016,500 | Yes, both seeds |
| Crossed confounded | Quadratic + both interweaves | 5,000 | 1.0678 / 51.7 | — | 21,623,760 | No |
| DDM25 | Retained unary combination above | 5,000 | 1.0293 / 297.70 | 1.0149 / 347.15 | 3,412,900 | Yes, both seeds |
| LNR | Retained unary combination above | 5,000 | 1.0985 / 37.21 | 1.0564 / 68.35 | 2,609,764 | No, either seed |

The core fixes five DDM nuisance channels, so its pass does not establish a
pass for the full DDM. Balanced and confounded remain limited by weak DDM
channels and population dependence. LNR's early gross contaminant basin was
repaired, but population scales, local-cloud correlations and some individual
nondecision times still mix slowly. Its older successful standard-sampler
results used a different likelihood floor and are not same-target controls.

The newer combination also costs more than the earlier scalar-only transport
with the same discovery and chart jumps:

| Earlier scalar control | Seed one | Seed two | Complete rows/run |
|---|---:|---:|---:|
| DDM25 | 1.0165 / 238.79 | 1.0360 / 149.08 | 3,012,900 |
| LNR | 1.0773 / 42.41 | 1.1760 / 18.87 | 2,305,764 |

The retained combination spends about 13% more rows. DDM25's minimum ESS rises
in both seeds, but LNR improves only in seed two. The old control used a
conditional-prior scalar proposal; current `covariance_transport="scale"` uses
the auxiliary slice, so this historical control is reproducible from its source
archive, not by switching one current option. No uniformly best configuration
or stationary ESS-per-row ranking for the incompletely mixed LNR runs follows.

All table runs report 100% grouped rows at the declared factor callback
boundary, with mean same-factor batch size 4.0007–4.0396. **Historical crossed
packing separated same-cell candidates inside the Wiener routine's chunks:**
declared grouping did not imply internal grouping. The later packing replay
verified identical values and internal grouping from one to four candidates;
the full sampler results were not rerun after that fix.

| Headline configuration | Physical callbacks | Callback seconds | Sampler wall seconds |
|---|---:|---:|---:|
| Core | 20,002 | 72.54 | 105.85 |
| Balanced | 30,002 | 109.87 | 188.01 |
| Sparse | 30,002 | 100.15–102.96 | 159.08–166.03 |
| Confounded | 30,002 | 67.99 | 155.63 |
| DDM25 | 850,050 | 154.61–154.86 | 261.53–261.97 |
| LNR | 646,038 | 72.57–72.89 | 186.50–187.74 |

Crossed callbacks pack multiple factors. **Raw factor rows are not comparable
units across these benchmarks:** DDM25 has 25 participant factors of 200 trials;
balanced has 300 participant–item cell factors of 16 trials. One full data pass
therefore counts 12 times as many factor rows in balanced, while requesting
4,800 rather than 5,000 trial contributions. Core/confounded also have 16 trials
per factor; sparse has varying counts.

Updating all A levels conditional on B touches each occupied cell once, then
updating all B levels conditional on the updated A touches each cell once more.
Those two local waves cost 9,600 trial contributions per chain and sweep in
balanced, versus 5,000 for the single local wave in DDM25: the expected roughly
twofold cost. The reported balanced configuration additionally pays for one
fixed-effect block and one scale/effect transport per random term, making five
full data passes per sweep. Thus its complete factor-row count is
`4 chains × 300 factors × 5 passes × (1,000 warm-up + 5,000 retained)` plus
39,600 initialization/construction rows, or 36,039,600. The extra three passes
are mixing moves, not an unavoidable consequence of crossing.

| Cost at the actual tested schedules | DDM25 | Crossed balanced |
|---|---:|---:|
| Full data passes per retained sweep | 3.5 on average | 5 |
| Retained sampling factor rows, four chains × 5,000 draws | 1,750,000 | 30,000,000 |
| Retained sampling trial contributions | 350,000,000 | 480,000,000 |
| Warm-up sweeps/chain | 6,000 | 1,000 |
| Complete run trial contributions | 682,580,000 | 576,633,600 |

Trial contributions count requested observation rows, including support-screened
rows; they are not a count of executed Wiener density evaluations. Different
update schedules and warm-up lengths preclude a controlled efficiency ranking,
and concurrent runs prevent interpreting wall times as isolated speed comparisons.
Stage costs remain in the detailed records.

## Detailed records and implementation

The consolidation removed 457 lines of runtime Python code: duplicated model,
covariance and archive utilities, unused proposal wrappers, and the redundant
`MCMCResult` alias. The public result type is `GraphMCMCResult`. Supported
formula, community and structural-update paths remain in the common engine.
The retained transition, adaptation schedule and likelihood budgets were not
changed.

All 75 tests passed; the final covariance boundary checks also passed after
restoring the original rejection of nonfinite values. Eight Gaussian, quartic,
crossed and unary cases reproduce the pre-cleanup draws, covariance views,
costs and transport counters bitwise. All eight pre-cleanup checkpoints also
continue identically under the consolidated implementation. A further 48
single/batch covariance comparisons include the DDM/LNR dimensions and large
partial coordinates. These are implementation checks, not new benchmark fits;
the [replay artifacts](../output/lmm-lnr-study/consolidation-check/continuation-audit.json)
and [check script](../output/lmm-lnr-study/check-consolidation.py) record them.

- [DESIGN.md](DESIGN.md): current target, proposals, exact corrections, batching and checkpoints.
- [RESEARCH_CROSSED.md](RESEARCH_CROSSED.md#fixed-effects-inside-local-updates-audit-of-2026-09-06): fixed-effect absorption audit, proposals that share a likelihood pass, and their literature and correctness boundaries.
- [extensions.md](extensions.md): implemented model scope and explicit boundaries.
- [EXPERIMENTS_CROSSED.md](EXPERIMENTS_CROSSED.md): crossed comparisons, prior controls and complete artifacts.
- [EXPERIMENTS_LNR.md](EXPERIMENTS_LNR.md): all 55 follow-up runs, failed alternatives, four paid probes and the standard lineage.

The follow-up ledger records 156,018,811 unique likelihood rows including its
standard lineage and probes. The earlier crossed study is separate; its early
uncheckpointed probe costs are incomplete. Neither ledger is a complete
all-session total. Research is on hold; historical proposed directions are not
an active experiment schedule. Passing chain diagnostics is not a proof of
posterior accuracy or mode coverage.
