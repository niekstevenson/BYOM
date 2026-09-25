"""Construction-only geometry stability relative to empirical fitting noise.

The separate RNG and whole-member bootstrap never query a site likelihood.
This is a proposal-stability heuristic, not a posterior convergence certificate.
"""

from copy import deepcopy
from time import perf_counter

import numpy as np

from .graph_discovery import _fitting_blocks, fit_population_references, subset_state
from .graph_kernel import GraphState

FIELDS = (
    "fixed_values",
    "effect_values",
    "covariance_parameters",
    "predictors",
    "factor_log_likelihood",
)


def initial(seed):
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 70231]))
    return dict(
        rng_state=rng.bit_generator.state,
        comparison_state=None,
        comparison_sweep=None,
        history=[],
        stopped=False,
        check_interval=50,
        lookback=25,
        bootstrap_pairs=199,
        tail_threshold=0.05,
        reference_fits=0,
        reference_density_rows=0,
        seconds=0.0,
    )


def _fit(compiled, state):
    return fit_population_references(compiled, state), {
        k: x for k, x, _ in _fitting_blocks(compiled, state)
    }


def _regret(left, right):
    a, x = left
    b, y = right
    return max(
        (
            max(
                0.0,
                float(np.mean(a[k].logpdf(x[k]) - b[k].logpdf(x[k]))),
                float(np.mean(b[k].logpdf(y[k]) - a[k].logpdf(y[k]))),
            )
            for k in a
        ),
        default=0.0,
    )


def observe(compiled, state, record, completed):
    interval, lookback = record["check_interval"], record["lookback"]
    if completed % interval == interval - lookback:
        record["comparison_state"] = {
            name: getattr(state, name).copy() for name in FIELDS
        }
        record["comparison_sweep"] = completed
    if completed % interval:
        return
    if (
        record["comparison_sweep"] != completed - lookback
        or record["comparison_state"] is None
    ):
        raise ValueError("population stability is missing its earlier context")
    started = perf_counter()
    previous = GraphState._from_owned(
        *(record["comparison_state"][name] for name in FIELDS)
    )
    left, right = _fit(compiled, previous), _fit(compiled, state)
    observed = _regret(left, right)
    rng = np.random.default_rng()
    rng.bit_generator.state = deepcopy(record["rng_state"])
    members = len(state.fixed_values)
    null = []
    for _ in range(record["bootstrap_pairs"]):
        a, b = [
            subset_state(state, rng.integers(members, size=members)) for _ in range(2)
        ]
        null.append(_regret(_fit(compiled, a), _fit(compiled, b)))
    if not np.isfinite(observed) or not np.all(np.isfinite(null)):
        raise FloatingPointError("population reference regret is nonfinite")
    tail = (1 + sum(v >= observed for v in null)) / (len(null) + 1)
    record["stopped"] = tail > record["tail_threshold"]
    record["history"].append(
        dict(
            after_sweeps=completed,
            observed_regret=observed,
            bootstrap_regrets=null,
            bootstrap_tail_fraction=tail,
            stop=record["stopped"],
        )
    )
    record["rng_state"] = rng.bit_generator.state
    record["reference_fits"] += 2 * (len(null) + 1) * len(right[0])
    record["reference_density_rows"] += 4 * members * (len(null) + 1) * len(right[0])
    record["seconds"] += perf_counter() - started
    record["comparison_state"] = None


def diagnostics(discovery):
    if discovery is None:
        return {}
    result = dict(discovery)
    if "stability" in result:
        result["stability"] = {
            k: v
            for k, v in result["stability"].items()
            if k not in ("rng_state", "comparison_state", "comparison_sweep")
        }
    return result
