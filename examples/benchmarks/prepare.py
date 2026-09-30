"""Export immutable development data and reference likelihood values.

Run once with the original benchmark environment. The resulting fixtures are
self-contained: native sampling does not import Python or the old framework.
"""
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from benchmarks.ddm import build_problem as ddm_problem
from benchmarks.lnr import build_problem as lnr_problem

output = Path(__file__).parent / 'data'
output.mkdir(exist_ok=True)
rng = np.random.default_rng(20260928)

def numbers(handle, values):
    handle.write(' '.join(format(float(x), '.17g') for x in np.asarray(values).ravel()) + '\n')

for name, problem in [('ddm25', ddm_problem(25)), ('lnr', lnr_problem())]:
    dimension = len(problem.parameter_names)
    count = len(problem.sites)
    with (output / f'{name}.dat').open('w') as handle:
        handle.write(f'{name} {dimension} {count}\n')
        handle.write(' '.join(problem.parameter_names) + '\n')
        numbers(handle, problem.mean_prior_mean)
        numbers(handle, problem.mean_prior_covariance)
        numbers(handle, [problem.huang_wand_df])
        numbers(handle, problem.huang_wand_scale)
        for site in problem.sites:
            ll = site.log_likelihood
            handle.write(site.name + '\n')
            if name == 'ddm25':
                numbers(handle, [ll.error, *ll.signed_rt.shape])
                numbers(handle, ll.signed_rt)
            else:
                numbers(handle, [len(ll.rt)])
                for rt, winner, mult, design in zip(ll.rt, ll.winner, ll.multiplicity, ll.design):
                    numbers(handle, [rt, winner, mult, *design.ravel()])
        if name == 'ddm25':
            center = problem.mean_prior_mean
            rows = center + rng.normal(size=(24, dimension)) * .35
            rows[0] = center
            rows[-3:, 4] = [0., -50., 50.]
        else:
            center = np.zeros(dimension)
            center[[0, 7, 10]] = [-1., -1., -1.8]
            rows = center + rng.normal(size=(24, dimension)) * .2
            rows[0] = center
            rows[-3:, 10] = [-4., 0., 50.]
        handle.write(f'{len(rows)}\n')
        numbers(handle, rows)
        for site in problem.sites:
            numbers(handle, site.log_likelihood(rows))
    print(name, output / f'{name}.dat')

# Reuse only the established immutable 8 x 5 fixture; no posterior states.
from benchmarks.ddm_crossed import CrossedDDMData, build_problem as crossed_problem
crossed_data = CrossedDDMData.load(root / 'output/lmm-lnr-repair-20260928/runs/crossed-small/data.npz')
crossed = crossed_problem(crossed_data)
with (output / 'crossed.dat').open('w') as handle:
    dimension = len(crossed.response_names)
    count = len(crossed.factors)
    handle.write(f'crossed {dimension} {count}\n')
    handle.write(' '.join(crossed.response_names) + '\n')
    numbers(handle, np.concatenate([block.prior_mean for block in crossed.fixed_blocks]))
    numbers(handle, np.diag([block.prior_covariance[0, 0] for block in crossed.fixed_blocks]))
    # Unary header fields unused in the explicit two-family graph below.
    numbers(handle, [2.])
    numbers(handle, np.ones(dimension))
    for f, factor in enumerate(crossed.factors):
        handle.write(factor.name + '\n')
        counts = crossed_data.counts[f]
        if counts[0] != counts[1]:
            raise ValueError('This fixture exporter requires equal condition counts')
        numbers(handle, [1e-6, 2, counts[0]])
        numbers(handle, crossed_data.signed_rt[f, :, :counts[0]])
    handle.write(f'{len(crossed.random_effect_terms)}\n')
    for term in crossed.random_effect_terms:
        columns = [crossed.response_names.index(name) for name in term.coefficient_names]
        handle.write(f'{term.name} {len(term.level_names)} {len(columns)}\n')
        handle.write(' '.join(term.level_names) + '\n')
        numbers(handle, columns)
        numbers(handle, [term.huang_wand_df])
        numbers(handle, term.huang_wand_scale)
        numbers(handle, term.factor_levels)
    rows = np.concatenate([block.prior_mean for block in crossed.fixed_blocks]) + rng.normal(size=(24, dimension)) * .2
    rows[-2:, 4] = [0., -50.]
    handle.write(f'{len(rows)}\n')
    numbers(handle, rows)
    for f in range(count):
        numbers(handle, crossed.evaluators[0].log_likelihood(np.full(len(rows), f), rows))
print('crossed', output / 'crossed.dat')
