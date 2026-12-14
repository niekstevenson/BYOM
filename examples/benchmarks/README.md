# Running the sampler benchmarks

The three examples fit a drift diffusion model (DDM) with 25 participants,
a lognormal race model (LNR) with 19 participants, and a crossed DDM with
eight participants and five items. The datasets include reference log
likelihoods for checking the C++ calculations.

Run these commands from the BYOM package directory.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --target byom_benchmark -j 4
mkdir -p build/native-benchmarks
build/native/byom_benchmark examples/benchmarks/data/ddm25.dat build/native-benchmarks/ddm25 4000 1000
build/native/byom_benchmark examples/benchmarks/data/lnr.dat build/native-benchmarks/lnr 4000 1000
build/native/byom_benchmark examples/benchmarks/data/crossed.dat build/native-benchmarks/crossed 1500 500
```

The arguments specify the data file, output prefix, number of posterior
draws per chain and warmup limit. Each fit uses four chains, seed 20260924
and up to 4,096 adaptation sweeps after warmup. Both phases can finish early.

## Reading the results

Each run saves a checkpoint, a JSON file with diagnostics and costs, and a
separate comparison against reference likelihoods. Supply just the data
file to check likelihoods. Append `--summarize` to the full command to
calculate diagnostics from a checkpoint.

Inspect Rhat and effective sample size for population parameters, random
effects and log likelihoods. Factor rows count proposed parameter vectors
evaluated for each likelihood factor, including construction, warmup,
adaptation, rejected proposals and sampling. Observation rows count the
trials represented by those evaluations, including the multiplicities of
compressed LNR trials. The reference comparisons have separate counters.

## Data and priors

`ddm25.dat` contains 200 signed response times per participant, eight
coefficients, a Gaussian prior on population means and a Huang–Wand
covariance prior. The Wiener density uses the Navarro–Fuss series with
analytic integration over Gaussian drift variability, corresponding to
`sz=st=0` in `hddm-wfpt==0.1.7`. A density floor of 1e-10 applies per
trial and to the whole condition when nondecision time exceeds the
shortest response time.

`lnr.dat` contains the compressed Forstmann trials, multiplicities and
13-column accumulator designs. The likelihood includes lognormal
survival terms, a 0.05-second lower bound on the shift and a fixed 1%
contamination component. Population means have a standard multivariate
normal prior. The Huang–Wand prior has two degrees of freedom and scale 0.3.

`crossed.dat` contains a balanced design simulated with seed 20260905.
It has eight fixed-effects blocks, seven participant coefficients, two
item coefficients and a common drift shift.

The data come from `benchmarks/ddm.py`, `benchmarks/lnr.py` and
`benchmarks/ddm_crossed.py` in the development repository. See
[HDDM_LICENSE.txt](HDDM_LICENSE.txt) for licensing and attribution.
