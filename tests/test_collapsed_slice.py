"""Student augmentation, rejected-cache accounting, and optional local routes."""

import unittest

import numpy as np

from LMM import (
    FactorEvaluator,
    FactorGraphModel,
    FactorGraphScorer,
    LikelihoodFactor,
    RandomEffectTerm,
    compile_factor_graph,
)
from LMM.graph_collapsed import _subspace_slice, collapsed_random_term
from LMM.graph_kernel import _unpack_covariance
from LMM.graph_quadratic import fit_quadratic
from LMM.tests.helpers import _gaussian_model, _state


class _RecordedRng:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def gamma(self, shape, *, scale):
        self.gamma_parameters = shape, scale
        return self.rng.gamma(shape, scale=scale)

    def choice(self, *args, **kwargs):
        self.selected = self.rng.choice(*args, **kwargs)
        return self.selected

    def __getattr__(self, name):
        return getattr(self.rng, name)


def _scorer(dimension, evaluate):
    return FactorGraphScorer(
        compile_factor_graph(
            FactorGraphModel(
                tuple(f"x{i}" for i in range(dimension)),
                (LikelihoodFactor("f", "test", 0, 2),),
                (FactorEvaluator("test", evaluate),),
                random_effect_terms=(
                    RandomEffectTerm(
                        "A",
                        ("a",),
                        tuple(f"x{i}" for i in range(dimension)),
                        (0,),
                        np.eye(dimension)[None],
                    ),
                ),
            )
        )
    )


class CollapsedSliceTests(unittest.TestCase):
    def test_student_reference_augments_full_dimension_and_holds_complement(self):
        dimension, chains = 3, 4
        scorer = _scorer(dimension, lambda indices, values: np.zeros(len(indices)))
        current = np.array(
            [[1.0, -1.0, 2.0], [-0.5, 0.2, 1.1], [0.3, -0.4, -0.8], [2.0, 0.7, -0.3]]
        )
        mean = np.array([0.1, -0.4, 0.2])
        chol = np.array([[1.2, 0.0, 0.0], [0.3, 0.9, 0.0], [0.2, -0.1, 1.4]])

        def prior(value):
            white = chol.T @ (value - mean)
            return -0.5 * (5 + dimension) * np.log1p(float(white @ white) / 5)

        rngs = tuple(_RecordedRng(21 + i) for i in range(chains))
        predictors = current[:, None, :].copy()
        logs = scorer.score_factors(
            np.array([0]), predictors, kernel="initial", stage="test"
        )
        before = scorer.cost
        updated, actual_predictors, actual_logs = _subspace_slice(
            scorer,
            rngs,
            current,
            [(mean, chol)] * chains,
            [prior] * chains,
            1,
            np.array([0]),
            np.eye(dimension)[None],
            predictors,
            logs,
            kernel="slice",
            stage="test",
            executor=None,
        )
        # pi=q makes the residual constant: the first bracket always accepts.
        self.assertEqual((scorer.cost - before).factor_rows, chains)
        self.assertEqual((scorer.cost - before).same_factor_grouped_rows, chains)
        for chain, rng in enumerate(rngs):
            white = chol.T @ (current[chain] - mean)
            self.assertEqual(
                rng.gamma_parameters, (4.0, 2 / (5 + float(white @ white)))
            )
            other = np.setdiff1d(np.arange(dimension), rng.selected)
            np.testing.assert_allclose(
                (chol.T @ (updated[chain] - current[chain]))[other], 0.0, atol=1e-14
            )
        np.testing.assert_allclose(actual_predictors[:, 0], updated, atol=1e-14)
        np.testing.assert_array_equal(actual_logs, 0.0)

    def test_rejected_bracket_is_paid_and_unchanged_endpoint_reuses_cache(self):
        class Rng:
            angle_calls = 0

            def gamma(self, *args, **kwargs):
                return 1.0

            def choice(self, *args, **kwargs):
                return np.array([0])

            def normal(self, *, size):
                return np.full(size, 10.0)

            def exponential(self):
                return 1.0

            def uniform(self, *args):
                self.angle_calls += 1
                return np.pi / 2 if self.angle_calls == 1 else 0.0

        scorer = _scorer(
            2, lambda indices, values: -50 * np.sum(values * values, axis=1)
        )
        current = np.zeros((4, 2))
        predictors, logs = current[:, None, :], np.zeros((4, 1))
        prior = lambda x: -3.5 * np.log1p(float(x @ x) / 5)
        rngs = tuple(Rng() for _ in range(4))
        updated, actual_predictors, actual_logs = _subspace_slice(
            scorer,
            rngs,
            current,
            [(np.zeros(2), np.eye(2))] * 4,
            [prior] * 4,
            1,
            np.array([0]),
            np.eye(2)[None],
            predictors,
            logs,
            kernel="slice",
            stage="test",
            executor=None,
        )
        self.assertEqual(scorer.cost.factor_rows, 4)
        self.assertEqual(scorer.cost.observation_rows, 8)
        self.assertTrue(all(rng.angle_calls == 2 for rng in rngs))
        np.testing.assert_array_equal(updated, current)
        np.testing.assert_array_equal(actual_predictors, predictors)
        np.testing.assert_array_equal(actual_logs, logs)

    def test_mixed_routes_report_actual_cost_and_preserve_cache(self):
        model, _, _ = _gaussian_model()
        compiled = compile_factor_graph(model)
        scorer = FactorGraphScorer(compiled)
        state = _state(compiled, scorer, 4)
        guide = fit_quadratic(compiled, scorer, state)
        rows, dimensions = [], np.array([1, 0])

        def observe(term, level, dimension, old, new, factor_rows):
            rows.append((term, level, dimension, factor_rows))
            self.assertEqual(old.shape, new.shape)
            # Choices were fixed at sweep entry, even if the controller changes.
            dimensions[:] = 2

        updated, stats = collapsed_random_term(
            compiled,
            scorer,
            state,
            tuple(np.random.default_rng(i + 811) for i in range(4)),
            0,
            [0.3, 0.7],
            guide=guide,
            slice_dimensions=dimensions,
            observe_level=observe,
        )
        self.assertEqual([row[2] for row in rows], [1, 0])
        self.assertEqual(sum(row[3] for row in rows), stats.cost.factor_rows)
        self.assertTrue(np.all(stats.accepted[:, 0]))
        rebuilt = compiled.build_predictors(updated.fixed_values, updated.effect_values)
        np.testing.assert_allclose(updated.predictors, rebuilt, atol=1e-14)
        actual_logs = scorer.score_factors(
            np.arange(3), rebuilt, kernel="check", stage="test"
        )
        np.testing.assert_allclose(
            updated.factor_log_likelihood, actual_logs, atol=1e-13
        )
        chol = _unpack_covariance(updated.covariance_parameters, 2)
        self.assertTrue(np.all(np.linalg.eigvalsh(chol @ chol.swapaxes(-1, -2)) > 0))


if __name__ == "__main__":
    unittest.main()
