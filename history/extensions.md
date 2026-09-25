# Implemented mixed-model scope

This page replaces the original implementation checklist. The graph extension
is implemented; it is not a schedule for further research. See
[README.md](README.md) for commands and measured results, and
[DESIGN.md](DESIGN.md) for the current transition and its exact corrections.

## Model and representation

The predictor for factor f is

\[
\eta_f=X_f\beta+\sum_k Z_{kf}u_{k,g_k(f)},\qquad
u_{k,g}\mid\Sigma_k\sim N(0,\Sigma_k).
\]

Each random-effect term has an independent full Huang–Wand covariance prior;
fixed blocks have proper Gaussian priors. Within-level coefficients may be
correlated. Levels are conditionally independent within each term. The model
permits any number of response-parameter channels and random-effect families,
including crossed, partially crossed and nested incidence, fixed-only effects,
random intercepts/slopes, and unequal information across factors.

A factor selects **at most one level from each random-effect term**. Different
levels of one term therefore have disjoint likelihood neighborhoods and can be
updated in a single wave. Terms commit sequentially, so later terms see earlier
accepted changes. Independently accepting two crossed terms proposed from the
same stale state would not preserve the target.

The callback receives complete predictor rows and fixed data indices. It must
be deterministic and batch-coherent; negative infinity is allowed, while NaN
and positive infinity are rejected. No likelihood gradient or conditional
Gaussian likelihood is required. The hierarchy is on unconstrained coefficients,
so decoding native parameters introduces no Jacobian unless a different
native-scale prior is explicitly declared. A discrete component already
marginalized inside a deterministic likelihood may fit this continuous interface.

## One graph engine

| Component | Responsibility |
|---|---|
| factor_graph.py | Graph declarations, incidence, validated identities, unary adaptation, batched scoring and complete likelihood costs. |
| formula.py | Compile the supported formula subset into the same inspectable graph. |
| graph_kernel.py | Coherent initialization, fixed updates, sequential term waves and centered HW scans. |
| graph_quadratic.py | Frozen value-only references and correctly normalized local/independent Student proposals. |
| graph_scale.py, graph_transport.py, graph_hamiltonian.py | Exact covariance-scale and Gaussian-reference transports. |
| graph_structure.py, graph_nullspace.py, graph_blocks.py | Certified predictor-preserving updates, nesting and optional joint graph communities. |
| graph_sampler.py, graph_checkpoint.py | Warm-up/frozen retention, results, full state/RNG persistence and resume checks. |
| graph_density.py | Exact target components in packed covariance coordinates for mathematical checks. |
| Shared framework/model.py, framework/covariance.py, framework/archive.py, framework/diagnostics.py | Common model declarations, covariance algebra, safe array archives and rank-ESS utility. |

LMM.Site adds observation multiplicity to the shared site declaration. The
standard framework sampler and this graph engine remain separate; unary
LMM inputs compile into the graph engine rather than a second local sampler.
The two benchmark runners are thin entry points. Active code does not import
archived implementations.

The formula frontend supports fixed interactions, correlated | and
independent || random terms, grouping interactions, a/b nesting expansion,
and multiple response-parameter formulas. Unsupported transformations and
ambiguous categorical interaction contrasts fail explicitly. It does not
implement the full lme4 or brms language.

## Exactness and accounting boundaries

There is one population coefficient and mean-zero random deviations. Centered
associations use alpha = H beta + u only as temporary coordinates and
counter-shift deviations when beta changes. The compiler verifies the predictor
identity; a fixed mean must not be counted in both the fixed and random terms.

Centered associations, crossed invariant shifts and strict aligned two-level
nesting use exact Gaussian algebra along certified identities. General deeper
nesting can be represented when it meets single membership, but the special
two-level kernel requires its stronger identities. A numerical near-nullspace
is not treated as a likelihood invariance. Optional communities score the
union of incident factors; cut factors can be charged again in another block.

Gaussian quadratics and dense/sparse factorizations may define proposals with
the complete exact correction. They do not replace the arbitrary likelihood
or introduce a Laplace posterior target. A sparse graph alone does not establish
that its Gaussian approximation is accurate, cheap or effective.

Accepted coefficients, predictors and incident factor scores commit together;
rejected and nonincident entries remain unchanged. Ordinary proposals reuse
the incumbent scores. Resume rebuilds predictors, evaluates stored endpoints,
checks the caches, charges the verification and restores random streams.

The scorer counts initialization, construction, warm-up, rejected endpoints,
retention and resume verification. It records factor rows, scheduled underlying
observation rows, physical callbacks, logical same-factor calls, grouped rows,
callback time and stage/kernel attribution. Cross-factor packing is not
same-factor grouping. Callback-boundary grouping also does not establish
grouping inside an evaluator's own chunks; the crossed DDM report documents
the measured distinction. Warm-up geometry and selection probabilities freeze
before retained sampling. Invariance does not establish adequate finite-run
mixing or posterior coverage.

## Not represented by the current interface

The present engine does not provide same-term multiple membership, covariance
across levels (GP/CAR/pedigree structures), residual dependence spanning factors,
explicit discrete latent allocations, non-Gaussian random-effect plates,
constrained plate variables, rank-deficient smooth penalties, or nonlinear
interactions among separate random-effect blocks. Missing-data and measurement
error latent models and broader formula semantics also need additional
representation work. These are scope limits, not conclusions that the models
or algorithms are intrinsically unsuitable. SMC generalization is separate.

## References and their scope

[Papaspiliopoulos, Stumpf-Fétizon and Zanella](https://doi.org/10.1214/23-EJS2172)
derive local centering and nested Gaussian calculations;
[Ceriani and Zanella](https://arxiv.org/abs/2410.08939) study coupled crossed
Metropolis-within-Gibbs methods. Their scaling or unbiased-estimation results
do not establish this engine's value-only likelihood-row efficiency.
[Gonzalez et al.](https://proceedings.mlr.press/v15/gonzalez11a.html) justify
conditionally independent schedules, not rapid mixing.

[Elliptical slice sampling](https://proceedings.mlr.press/v9/murray10a.html)
provides exact value-only Gaussian-prior updates, with every bracket likelihood
evaluation charged. The [lme4](https://doi.org/10.18637/jss.v067.i01) and
[brms](https://doi.org/10.18637/jss.v080.i01) papers describe larger modeling
interfaces. [TMB](https://doi.org/10.18637/jss.v070.i05) uses a different
derivative oracle and Laplace approximation. The more detailed literature,
oracle assumptions and proofs remain in [RESEARCH_CROSSED.md](RESEARCH_CROSSED.md)
and the linked follow-up research notes; those notes are historical research,
not active implementation instructions.
