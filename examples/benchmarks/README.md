# Native sampler benchmarks

These adapters run DDM25, the 19-participant LNR model, and the balanced crossed
DDM with eight participants and five items. Sampling, parameter decoding and
likelihood evaluation run entirely in C++. The checked-in data and reference
likelihood values make execution independent of Python, EMC2, AccumulatR, and
other directories in the repository.

From the BYOM package directory:

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --target byom_benchmark -j 4
mkdir -p build/native-benchmarks
build/native/byom_benchmark examples/benchmarks/data/ddm25.dat build/native-benchmarks/ddm25 4000 1000
build/native/byom_benchmark examples/benchmarks/data/lnr.dat build/native-benchmarks/lnr 4000 1000
build/native/byom_benchmark examples/benchmarks/data/crossed.dat build/native-benchmarks/crossed 1500 500
```

The arguments are fixture, output prefix, retained iterations and the warmup limit.
All runs use four chains and seed 20260924, with automatic population discovery
and up to 1,000 discarded adaptation sweeps after warmup. Both learning phases
can stop early. Guides and tuning remain frozen
during retained sampling. The run writes a checkpoint, diagnostics/cost JSON and a
separate parity record. Passing only the fixture runs the likelihood comparison.
Appending `--summarize` regenerates diagnostics from the saved checkpoint without
sampling or likelihood evaluation. It leaves the separate parity record intact.
The committed fixtures are self-contained and need no Python environment.

## Target and provenance

`ddm25.dat` contains the established 25 participants in their original ordering,
200 signed RTs each, the eight unconstrained coefficients, Gaussian population
mean prior and full Huang–Wand covariance prior. The native Wiener implementation
uses the Navarro–Fuss series and analytic Gaussian drift integration, matching the
`sz=st=0` path of `hddm-wfpt==0.1.7`. It preserves the original per-trial density
floor of 1e-10 and the whole-condition floor when nondecision time exceeds the
smallest RT. This is the original floored likelihood, including its approximation.

`lnr.dat` contains the original compressed Forstmann trial table, all multiplicities
and 13-column accumulator designs. The likelihood preserves lognormal race
survival terms, links, the 0.05-second lower shift bound, and the fixed 1%
contamination component. The Gaussian mean prior is N(0,I); Huang–Wand has df=2
and scale=0.3. Repeated observations are multiplied by their original counts.

`crossed.dat` reuses only immutable data from the existing balanced 8-by-5 fixture
(data seed 20260905). It retains eight separate fixed blocks, seven-dimensional
participant effects and two-dimensional item effects, their original priors,
incidence, and common drift shift. No simulated true parameter or posterior draw
is used to initialize any run.

Fixtures originate from `benchmarks/ddm.py`, `benchmarks/lnr.py` and
`benchmarks/ddm_crossed.py` in the original development repository. The original exporter
records the source paths and the immutable crossed-data path. Reference values
are used exclusively for likelihood parity, never as guides or initialization.
The HDDM distribution's license and author attribution are retained in
`HDDM_LICENSE.txt`; its source also carries a historical GPLv3 comment.

## Recorded validation

The first native runs used 24 candidate vectors per factor, spanning ordinary
parameters and support boundaries. Maximum absolute differences from the
original Python/native likelihoods were 6.37e-12 (DDM25), 2.82e-11 (LNR), and
5.68e-14 (crossed DDM). Actual parity values and row counts are in the run's
separate parity JSON; sampler costs exclude those validation evaluations.

Unary diagnostics include all six original families: native hierarchy coordinates,
reported means/variances/covariances/correlations, participant-cloud features,
conditional population means, log densities, and every participant parameter.
Crossed diagnostics include each fixed block, each effect family, all log scales
and correlations, and each factor's and total log likelihood. The native runner
also reports some additional families, identified by name in the JSON.

Likelihood factor rows include discovery, construction, warmup, rejected proposals
and retained sampling. Observation rows follow the historical contract: DDM trial
counts and LNR multiplicity-weighted trial counts. The first LNR run originally
counted compressed trial rows; its total weighted count was recovered exactly
from per-factor counters and immutable multiplicities, without another sampling
run. Its per-stage counts remain explicitly labelled `compressed_trial_rows`,
because a stage-by-factor table was not recorded. Factor rows and all batching
and callback statistics are unaffected. Future runs use weighted observation
counts directly. Checkpoints of that first run preserve its original counters.

The full-run table and interpretation are in `BENCHMARKS.md`. Source and fixture
SHA-256 hashes are saved with the development artifacts in
`build/native-benchmarks/source-sha256.json`.
