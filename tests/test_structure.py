from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from LMM import (
    CenteredAssociation,
    FactorEvaluator,
    FactorGraphModel,
    FactorGraphScorer,
    FixedBlock,
    InvariantShift,
    LikelihoodFactor,
    RandomEffectTerm,
    compile_factor_graph,
)
from LMM.graph_kernel import GraphState, _pack_covariance, initialize
from LMM.graph_structure import (
    centered_association_update,
    invariant_shift_update,
)


def _factors(count: int) -> tuple[LikelihoodFactor, ...]:
    return tuple(LikelihoodFactor(f"f{index}", "flat", index) for index in range(count))


def _flat(_indices: np.ndarray, predictors: np.ndarray) -> np.ndarray:
    return np.zeros(predictors.shape[0])


class StructuralKernelTests(unittest.TestCase):
    def test_level_dependent_absorption_gaussian_law_and_cache(self) -> None:
        count, chains = 7, 1024
        design = np.broadcast_to(np.eye(2), (count, 2, 2)).copy()
        partial_design = design.copy()
        partial_design[-1] = 0.0
        membership = np.asarray([0, 0, 1, 1, 2, 2, -1])
        maps = np.asarray(
            [
                [[1.0, 0.3], [-0.2, 0.8]],
                [[0.4, -1.0], [0.7, 0.2]],
                [[-0.5, 0.1], [0.2, 1.2]],
            ]
        )
        fixed_design = maps[membership].copy()
        fixed_design[-1] = 0.0
        calls = []

        def likelihood(_indices, predictors):
            calls.append(len(predictors))
            return -np.sum(predictors**4 + 0.3 * predictors**2, axis=1)

        model = FactorGraphModel(
            ("eta", "scale"),
            tuple(LikelihoodFactor(f"f{i}", "quartic", i) for i in range(count)),
            (FactorEvaluator("quartic", likelihood),),
            (
                FixedBlock(
                    "fixed",
                    ("x", "z"),
                    fixed_design,
                    np.asarray([0.3, -0.4]),
                    np.asarray([[1.5, 0.3], [0.3, 0.8]]),
                ),
            ),
            (
                RandomEffectTerm(
                    "A",
                    ("a0", "a1", "a2"),
                    ("u", "v"),
                    (0, 0, 1, 1, 2, 2, None),
                    partial_design,
                ),
                RandomEffectTerm(
                    "B", ("b0", "b1"), ("u", "v"), (0, 1, 0, 1, 0, 1, 1), design
                ),
            ),
            centered_associations=(CenteredAssociation("fixed", "A", maps),),
            target_id="level-absorption-v1",
        )
        compiled = compile_factor_graph(model)
        with self.assertRaisesRegex(ValueError, "distinct fixed/term pairs"):
            compile_factor_graph(replace(model, centered_associations=(
                model.centered_associations[0],
                CenteredAssociation("fixed", "A", maps, "duplicate"),
            )))
        automatic = compile_factor_graph(replace(model, centered_associations=()))
        self.assertEqual(len(automatic.centered_associations), 1)
        np.testing.assert_allclose(
            automatic.centered_associations[0].declaration.coefficient_map,
            maps,
            atol=2e-15,
        )
        self.assertEqual(
            automatic.fingerprint(),
            compile_factor_graph(
                replace(model, centered_associations=())
            ).fingerprint(),
        )
        invalid = maps.copy()
        invalid[1, 0, 0] += 1e-10
        with self.assertRaisesRegex(ValueError, "fails predictor identity"):
            compile_factor_graph(
                replace(
                    model,
                    centered_associations=(CenteredAssociation("fixed", "A", invalid),),
                )
            )

        beta = np.asarray([0.2, -0.1])
        effects = np.linspace(-0.4, 0.6, compiled.effect_dimension)
        covariance = np.asarray([[0.8, 0.4], [0.4, 1.1]])
        packed = _pack_covariance(np.linalg.cholesky(covariance))
        fixed = np.broadcast_to(beta, (chains, 2))
        random = np.broadcast_to(effects, (chains, compiled.effect_dimension))
        predictors = compiled.build_predictors(fixed, random)
        scorer = FactorGraphScorer(compiled)
        logs = scorer.score_factors(
            np.arange(count), predictors, kernel="test", stage="initialization"
        )
        state = GraphState(
            fixed,
            random,
            np.tile(np.concatenate((packed, packed)), (chains, 1)),
            predictors,
            logs,
        )
        before, calls_before = scorer.cost, tuple(calls)

        # Independent dense Gaussian conditioning includes unequal maps, full
        # correlations and the held crossed term in the likelihood predictor.
        mapping = maps.reshape(6, 2)
        prior_precision = np.linalg.inv(model.fixed_blocks[0].prior_covariance)
        local_precision = np.kron(np.eye(3), np.linalg.inv(covariance))
        alpha = effects[:6] + mapping @ beta
        precision = prior_precision + mapping.T @ local_precision @ mapping
        mean = np.linalg.solve(
            precision,
            prior_precision @ model.fixed_blocks[0].prior_mean
            + mapping.T @ local_precision @ alpha,
        )
        rngs = tuple(np.random.default_rng(6900 + i) for i in range(chains))
        updated, stats = centered_association_update(compiled, state, rngs, 0)
        expected_first = mean + np.linalg.solve(
            np.linalg.cholesky(precision).T, np.random.default_rng(6900).normal(size=2)
        )
        np.testing.assert_allclose(updated.fixed_values[0], expected_first, atol=2e-15)
        standardized = (updated.fixed_values - mean) @ np.linalg.cholesky(precision)
        np.testing.assert_allclose(standardized.mean(axis=0), 0.0, atol=0.09)
        np.testing.assert_allclose(np.cov(standardized.T), np.eye(2), atol=0.13)
        np.testing.assert_allclose(
            updated.effect_values[:, :6] + updated.fixed_values @ mapping.T,
            alpha[None] + np.zeros((chains, 6)),
            atol=2e-15,
        )
        np.testing.assert_array_equal(
            updated.effect_values[:, 6:], state.effect_values[:, 6:]
        )
        self.assertIs(updated.predictors, state.predictors)
        self.assertIs(updated.factor_log_likelihood, state.factor_log_likelihood)
        self.assertEqual(scorer.cost, before)
        self.assertEqual(tuple(calls), calls_before)
        self.assertEqual(stats.cost.factor_rows, 0)
        np.testing.assert_allclose(
            compiled.build_predictors(updated.fixed_values, updated.effect_values),
            state.predictors,
            atol=2e-15,
        )

    def test_centered_and_crossed_shift_are_likelihood_free(self) -> None:
        count = 4
        design = np.ones((count, 1, 1))
        model = FactorGraphModel(
            ("eta",),
            _factors(count),
            (FactorEvaluator("flat", _flat),),
            (FixedBlock("population", ("intercept",), design, np.zeros(1), np.eye(1)),),
            (
                RandomEffectTerm(
                    "A", ("a0", "a1"), ("intercept",), (0, 0, 1, 1), design
                ),
                RandomEffectTerm(
                    "B", ("b0", "b1"), ("intercept",), (0, 1, 0, 1), design
                ),
            ),
            centered_associations=(
                CenteredAssociation("population", "A", np.ones((1, 1))),
            ),
            invariant_shifts=(InvariantShift("A-B", "A", np.ones(1), "B", np.ones(1)),),
            target_id="structural-v1",
        )
        compiled = compile_factor_graph(model)
        invalid = replace(
            model,
            centered_associations=(
                CenteredAssociation("population", "A", np.asarray([[1.0 + 1e-10]])),
            ),
        )
        with self.assertRaisesRegex(ValueError, "fails predictor identity"):
            compile_factor_graph(invalid)
        scorer = FactorGraphScorer(compiled)
        rngs = (np.random.default_rng(1), np.random.default_rng(2))
        state = initialize(compiled, scorer, rngs)
        before = scorer.cost
        centered, centered_stats = centered_association_update(
            compiled, state, rngs, "population|A"
        )
        shifted, shift_stats = invariant_shift_update(compiled, centered, rngs, "A-B")
        self.assertEqual(scorer.cost, before)
        self.assertTrue(shifted.predictors is centered.predictors)
        self.assertTrue(shifted.factor_log_likelihood is centered.factor_log_likelihood)
        self.assertLess(centered_stats.maximum_predictor_error, 1e-12)
        self.assertLess(shift_stats.maximum_predictor_error, 1e-12)
        np.testing.assert_allclose(
            compiled.build_predictors(shifted.fixed_values, shifted.effect_values),
            shifted.predictors,
            rtol=0.0,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
