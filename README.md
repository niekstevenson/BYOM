# LMM

Standalone MCMC with true-likelihood corrections for continuous additive mixed models with
value-only black-box likelihoods. `LMM/` imports only itself, NumPy and SciPy.
The separate `framework/` sampler is not used.

There is one production algorithm: shared covariance-collapsed population
construction, followed by Student proposals and covariance transports. An
optional controller learns guide charts and local slice choices throughout
sampling, or freezes after warm-up when requested.

## Use

Install just this sampler with `python -m pip install ./LMM`, or import it from
the repository. Only NumPy and SciPy are runtime dependencies.

```python
import numpy as np
from LMM import HuangWandModel, Site, sample_mcmc

model = HuangWandModel(
    sites=(
        Site("a", lambda u: -0.5 * (u[:, 0] - 1.0) ** 2),
        Site("b", lambda u: -0.5 * (u[:, 0] + 0.5) ** 2),
    ),
    parameter_names=("location",),
    mean_prior_mean=np.zeros(1),
    mean_prior_covariance=np.eye(1),
)
result = sample_mcmc(model, 4000, warmup=1000, adapt_mechanisms=True, seed=123)
```

Defaults: four chains, automatic population construction, 1,000 subsequent
warm-up sweeps, then the requested retained draws. `population_sweeps=N`
specifies a fixed construction budget; zero skips the population. A shorter
`warmup` is an explicit user choice, not a convergence guarantee.

`refresh_guide=True` (benchmark flag `--refresh-guide`) refits the likelihood
charts once halfway through warm-up, provided `warmup >= 2`, then freezes them
for retention. For response dimension `p`, this adds `2 * min(4, chains) * p**2`
likelihood rows per factor, grouped in one same-factor callback. It is off by
default: the measured refit improved LNR and the larger crossed DDM example but
reduced ESS per row on unary DDM. Resume with the same option.
See the [efficiency audit](EFFICIENCY_AUDIT.md) for matched costs, diagnostics,
alternative-kernel experiments and reproduction commands.

`adapt_mechanisms=True` (or `"online"`, benchmark flag `--adapt-mechanisms`)
continues learning during retained sampling. It fits guide corrections to paid
proposals, including rejections, with data-selected regularization and no extra
likelihood queries. New charts are scored on later proposals before promotion;
a persistent factor-level archive informs retention of older charts. It selects
among Metropolis and every local slice dimension using uncertainty in movement
per likelihood row. Each window contributes one chain-averaged log reward;
within-method residuals across levels and methods regularize sparse variance
estimates. A fitted reward-drift model lets old evidence become uncertain as
guides change. Repeated windows update the choices; proposal scales and
transport tuning also continue
learning. `adapt_mechanisms="warmup"` (`--adapt-mechanisms warmup`) freezes before
retention. Do not combine either mode with the manual `refresh_guide` option.

The controller remains opt-in. Each fixed transition retains its true-likelihood
correction; general convergence of the online history-dependent process is not
proved. It needs no benchmark labels or likelihood derivatives, and a weak
window does not permanently exclude a mechanism. See
[controller design and evidence](CONTROLLER.md). Decisions and actual method
costs are available in `result.mechanism_diagnostics`.

For crossed effects, nested effects, covariates and multiple likelihood
channels, use `factor_graph_from_formula` or `FactorGraphModel`. The model has
Gaussian fixed-block priors and the full Huang–Wand covariance prior for each
random-effect term. Formula compilation recognizes exact fixed/random maps,
including maps that vary between levels. The hierarchy lives on the supplied
unconstrained coordinates; decoding a likelihood does not add a Jacobian.

`FactorEvaluator` receives factor indices and a matrix of predictor rows and
returns one deterministic log likelihood per row. Results must be unchanged
by batching. `LikelihoodFactor.observation_count` records the elementary rows
represented by a factor evaluation.

Checkpoint with `checkpoint="run.npz"` and a stable `model.target_id` or
`checkpoint_target_id`. Resume using the same settings and `resume=True`;
`iterations` then means the total retained horizon. Resumption verifies and
charges the current likelihood cache. Old experimental checkpoint schemas
require their original frozen sampler; there is no migration layer.

Named results include `fixed_draws`, `effect_draws`, `hierarchy_draws`, factor
log likelihoods, acceptance summaries and cost by stage, factor, evaluator and
kernel. Unary models also expose `global_draws` and `local_draws` for
`LMM.diagnostics.diagnose`. `store_predictors=True` retains predictor draws.

## Benchmarks and checks

From the repository root:

```sh
.venv/bin/python -m benchmarks.run_lmm ddm25 --iterations 5000 --output output/ddm
.venv/bin/python -m benchmarks.run_lmm lnr --iterations 5000 --output output/lnr
.venv/bin/python -m benchmarks.run_lmm_crossed balanced --iterations 5000 --output output/crossed
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s LMM/tests -v
```

The benchmark adapters supply data and likelihoods; the sampler has no
benchmark-specific switches. The LNR adapter enforces the requested native
`t0 >= 0.05` likelihood boundary.

## Evidence

The adopted adaptive-construction baseline, seed 20260910, four chains and
5,000 retained draws per chain:

| Benchmark | Population sweeps | Warm-up | Minimum ESS | Maximum Rhat | Total site rows | Total observation rows |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 50 | 1,000 | 382.50 | 1.0106 | 2,392,063 | 478,412,600 |
| LNR | 100 | 1,000 | 86.23 | 1.0483 | 2,287,639 | 1,905,478,747 |

Totals include initialization, population construction, chart probes, warm-up
and production. These are the completed frozen experiments, not newly measured
5,000-draw cleanup runs. DDM met the declared diagnostic targets. LNR still
missed minimum ESS 100; the baseline improves it without establishing that its
convergence problem is solved. Auto construction has only this one fresh paired
seed; the fixed-duration construction studies provide additional evidence.

See [DESIGN.md](DESIGN.md) for the transition and its mathematical guarantees,
[BENCHMARKS.md](BENCHMARKS.md) for cost details and cleanup verification, and
[history/](history/) for the earlier research record. Historical settings are
not the current API.
