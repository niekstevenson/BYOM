# EMC2, BYOM and AccumulatR

| Package | Responsibility |
|---|---|
| EMC2 | Cognitive-model specifications, observation preparation, likelihood providers, posterior predictive simulation and plotting. |
| BYOM | Mixed-model designs, Huang–Wand hierarchy, C++ sampling, compiled parameter mapping, prior/posterior draws and population moments. |
| AccumulatR | Race-model accumulator expansion and distribution calculations. |

EMC2 passes prepared native likelihood providers and model declarations to BYOM.
Likelihood callbacks use BYOM's compiled observation mapping. Reporting uses the
retained designs and supported transformations; population moments integrate over
new population units, separately for each random level. Individual draws describe
fitted units. No new-data interface is required.

EMC2 supplies trend kernels and bases as native BYOM mapping operations.
BYOM resolves their dependencies once, builds designs for ordinary and trend
parameters, and executes the same mapping for likelihoods and individual draws.
Ordered kernels retain trial histories; row-wise operations can reuse identical
inputs. Population summaries retain the baseline and trend parameters rather
than integrate over nonlinear trajectories.

EMC2 also owns the sequential simulation loop and native feedback callbacks.
BYOM exposes incremental mapping with private state, using the retained designs
and links. EMC2 predicts each trial, generates its response, then advances the
same trend kernel used for likelihood mapping. AccumulatR supplies reusable
native race simulation workspaces.

The current integration and deferred features are listed in
[examples/emc2/STATUS.md](examples/emc2/STATUS.md). The detailed original roadmap
is preserved in commit `9021a48`.
