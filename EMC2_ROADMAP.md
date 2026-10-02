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

BYOM's mapping operations have premap, pretransform and posttransform stages.
Executing EMC2 trends and reporting arbitrary nonlinear operations remain separate
work; neither should be silently treated as an affine Gaussian transformation.

The current integration and deferred features are listed in
[examples/emc2/STATUS.md](examples/emc2/STATUS.md). The detailed original roadmap
is preserved in commit `9021a48`.
