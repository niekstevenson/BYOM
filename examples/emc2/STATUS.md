# EMC2 integration status

The EMC2 `BYOM` branch replaces estimation and parameter mapping with BYOM.
`lba.R` is the user's original Forstmann example, moved out of EMC2's `R/`
package-source directory. This list records incomplete integration work; it is
not a claim of feature parity with original EMC2.

## Remaining work

- **LBA mixing:** the adopted sampler reaches minimum bulk ESS 98.87 and maximum
  Rhat 1.041 in the 19-participant benchmark. The 114-label scaling case reaches
  ESS 81.17 and Rhat 1.044. Individual-coordinate ESS still needs improvement.
  See [BYOM's benchmark record](../../BENCHMARKS.md).
- **Joint multiple-task models:** deferred by request (2026-09-30).
- **Observation models:** native replacements for the removed `DDMGNG()` and
  `multinomial_probit()` likelihoods. These are separate from the intentionally
  excluded SEM and individual-fitting group models.
- **Custom likelihoods:** BYOM currently accepts compiled providers; old EMC2
  custom R likelihood callbacks have no equivalent adapter.
- **Model comparison and calibration:** bridge evidence/Bayes factors, subject
  comparison, SBC and recovery helpers need implementations using the new draw
  representation. Their old implementations were removed.
- **User documentation:** migrate the supported specification, estimation and
  predictive workflows from the removed EMC2 vignettes. Restore useful design
  profiling through the current API.
- **Mapping extensions:** trend likelihoods and individual trajectories use
  BYOM's native mapping executor. Population integration through nonlinear
  trajectories and nonidentity coefficient pretransforms remain separate work.
  Behavioral feedback uses EMC2's native simulation loop and the same trend
  kernels as fitting. Custom ordered kernels still need incremental callbacks;
  their full-history callbacks support fitting and observed-history mapping.
- **Design construction:** observation `design_matrix()` supports standard R
  formulas at setup. The separate `byom_model()` native mixed-formula grammar
  remains restricted.
- **Compression precision:** inherited string-based duplicate keys can merge
  numerically distinct covariates at extreme precision; replace those keys with
  exact row identities without changing ordinary compression semantics.

Intentionally outside the current baseline: SEM, standalone individual fitting,
group priors other than full Huang–Wand, and EMC2 crossed-group front-end support.
