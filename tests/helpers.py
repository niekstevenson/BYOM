import numpy as np

from LMM import (
    FactorEvaluator,
    FactorGraphModel,
    FixedBlock,
    LikelihoodFactor,
    RandomEffectTerm,
)


def model_and_calls():
    targets = np.array([[0.2, -0.1], [-0.3, 0.4], [0.5, 0.3], [0.1, -0.2]])
    observations = np.array([2, 3, 5, 7])
    calls = []

    def evaluate(indices, predictors):
        counts = np.unique(indices, return_counts=True)[1]
        calls.append(
            {
                "factor_rows": len(indices),
                "observation_rows": int(observations[indices].sum()),
                "physical_callbacks": 1,
                "logical_factor_calls": len(counts),
                "same_factor_grouped_rows": int(counts[counts > 1].sum()),
            }
        )
        residual = predictors - targets[indices]
        # Ordinary smooth non-Gaussian factor; no benchmark import or oracle.
        return -0.5 * np.sum(residual**2, axis=1) - 0.025 * residual[:, 0] ** 4

    design = np.tile(np.eye(2), (4, 1, 1))
    model = FactorGraphModel(
        ("x", "y"),
        tuple(
            LikelihoodFactor(f"f{i}", "synthetic", i, int(n))
            for i, n in enumerate(observations)
        ),
        (FactorEvaluator("synthetic", evaluate),),
        (
            FixedBlock(
                "fixed",
                ("x", "y"),
                design,
                np.zeros(2),
                np.array([[1.0, 0.2], [0.2, 0.8]]),
            ),
        ),
        (
            RandomEffectTerm("A", ("a0", "a1"), ("x", "y"), (0, 0, 1, 1), design),
            RandomEffectTerm("B", ("b0", "b1"), ("x", "y"), (0, 1, 0, 1), design),
        ),
        target_id="five-arm-checkpoint-crossed-quartic-v1",
    )
    return model, calls, targets


from LMM.graph_kernel import GraphState, _pack_covariance


def _gaussian_model():
    observations = np.asarray([[0.8, -0.5], [-0.3, 1.2], [1.1, 0.4]])
    precision = np.asarray(
        [[[4.0, 0.8], [0.8, 2.0]], [[2.0, -0.5], [-0.5, 3.0]], [[1.0, 0.2], [0.2, 2.0]]]
    )

    def evaluate(indices, predictors):
        delta = predictors - observations[indices]
        return -0.5 * np.einsum("bi,bij,bj->b", delta, precision[indices], delta)

    fixed_design = np.asarray(
        [[[1.0, 0.3], [0.2, 1.0]], [[1.0, -0.4], [0.1, 0.8]], [[0.5, 0.1], [-0.2, 1.0]]]
    )
    term_design = np.asarray(
        [[[0.8, 0.2], [-0.1, 1.1]], [[1.0, -0.3], [0.2, 0.7]], [[0.0, 0.0], [0.0, 0.0]]]
    )
    model = FactorGraphModel(
        ("x", "y"),
        tuple(
            LikelihoodFactor(f"f{i}", "gaussian", i, n) for i, n in enumerate((2, 3, 5))
        ),
        (FactorEvaluator("gaussian", evaluate),),
        (
            FixedBlock(
                "fixed",
                ("b0", "b1"),
                fixed_design,
                np.asarray([0.1, -0.2]),
                np.asarray([[1.5, 0.4], [0.4, 0.9]]),
            ),
        ),
        (RandomEffectTerm("A", ("a0", "a1"), ("u0", "u1"), (0, 1, None), term_design),),
        target_id="quadratic-boundary-v1",
    )
    return model, observations, precision


def _state(compiled, scorer, chains):
    fixed = np.tile([0.25, -0.15], (chains, 1))
    effects = np.tile([0.2, -0.4, -0.1, 0.3], (chains, 1))
    covariance = np.asarray([[0.8, 0.35], [0.35, 1.2]])
    packed = _pack_covariance(np.linalg.cholesky(covariance))
    predictors = compiled.build_predictors(fixed, effects)
    logs = scorer.score_factors(np.arange(3), predictors, kernel="test", stage="test")
    return GraphState(fixed, effects, np.tile(packed, (chains, 1)), predictors, logs)
