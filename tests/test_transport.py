from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from LMM import (
    FactorEvaluator,
    FactorGraphModel,
    FactorGraphScorer,
    LikelihoodFactor,
    RandomEffectTerm,
    compile_factor_graph,
)
from LMM.graph_kernel import (
    GraphState,
    _pack_covariance,
    _score_panel,
)
from LMM.graph_quadratic import QuadraticGuide
from LMM.graph_transport import (
    _conditioned_effects,
    _gaussian_conditional,
    _scalar_reference,
    _slice_scale,
    surrogate_scale_update,
)


def _transport_effects(current, natural, curvature, old_factor, new_factor):
    """Check the production transport against its Gaussian normalizer identity."""
    old = _gaussian_conditional(natural, curvature, old_factor)
    new = _gaussian_conditional(natural, curvature, new_factor)
    log_normalizer_ratio = 0.5 * (
        current.shape[0] * (new[2] - old[2])
        - (new[3] - old[3])
        + np.einsum("li,li->", natural, new[1] - old[1])
    )
    return _conditioned_effects(current, old, new), float(log_normalizer_ratio)


def _gaussian_model():
    def evaluate(indices, predictors):
        return -2.0 * predictors[:, 0] ** 2

    return FactorGraphModel(
        ("x",),
        tuple(
            LikelihoodFactor(f"f{i}", "gaussian", i, count)
            for i, count in enumerate((2, 3, 7))
        ),
        (FactorEvaluator("gaussian", evaluate),),
        (),
        (
            RandomEffectTerm(
                "A",
                ("a0", "a1"),
                ("u",),
                (0, 1, None),
                np.asarray([[[1.0]], [[1.0]], [[0.0]]]),
                huang_wand_df=2.3,
                huang_wand_scale=np.asarray([0.7]),
            ),
        ),
        target_id="surrogate-scale-gaussian-v1",
    )


class SurrogateScaleTests(unittest.TestCase):
    def test_scalar_reference_against_gaussian_marginal_and_hw_prior(self):
        rng = np.random.default_rng(3037)
        degrees = 2.7
        calibration = 0.7
        for dimension in (1, 2, 13):
            raw = rng.normal(size=(dimension, dimension))
            covariance = raw @ raw.T + 0.3 * np.eye(dimension)
            factor = np.linalg.cholesky(covariance)
            scales = np.sqrt(np.diag(covariance))
            correlation_factor = factor / scales[:, None]
            coordinate = dimension // 2
            for rank in (0, max(1, dimension // 2), dimension):
                # Keep at least one latent ancillary for H=0.
                noise = rng.normal(size=(2, dimension, max(1, rank)))
                if rank == 0:
                    noise[:] = 0.0
                observation = rng.normal(size=(2, noise.shape[-1]))
                reference = _scalar_reference(
                    noise,
                    observation,
                    factor,
                    correlation_factor,
                    coordinate,
                    calibration,
                    degrees,
                )
                inverse_diagonal = np.linalg.inv(
                    correlation_factor @ correlation_factor.T
                )[coordinate, coordinate]
                prior_scale = degrees * inverse_diagonal * calibration**2

                def dense(
                    log_scale,
                    factor=factor,
                    coordinate=coordinate,
                    scales=scales,
                    dimension=dimension,
                    prior_scale=prior_scale,
                    noise=noise,
                    observation=observation,
                ):
                    candidate = factor.copy()
                    candidate[coordinate] *= np.exp(log_scale) / scales[coordinate]
                    result = log_scale - 0.5 * (degrees + dimension) * np.logaddexp(
                        0.0, 2.0 * log_scale - np.log(prior_scale)
                    )
                    # QR of [I; (N'L)'] computes the dense Gaussian covariance
                    # root without forming a potentially ill-conditioned Gram.
                    for n, y in zip(noise, observation, strict=True):
                        product = n.T @ candidate
                        triangular = np.linalg.qr(
                            np.vstack((np.eye(n.shape[1]), product.T)), mode="r"
                        )
                        residual = np.linalg.solve(triangular.T, y)
                        result -= np.log(np.abs(np.diag(triangular))).sum()
                        result -= 0.5 * (residual @ residual)
                    return result

                old = np.log(scales[coordinate])
                for change in (-10.0, -0.01, 0.01, 10.0):
                    self.assertAlmostEqual(
                        reference(old + change) - reference(old),
                        dense(old + change) - dense(old),
                        delta=2e-8,
                    )
                if rank == 0:
                    # No 0*exp(1000) or scale-dependent ancillary contribution.
                    self.assertTrue(np.isfinite(reference(1000.0)))
                    self.assertTrue(np.isfinite(reference(-1000.0)))

    def test_slice_reference_invariance_and_uncapped_shrinkage_accounting(self):
        rng = np.random.default_rng(71209)
        chains = 4096
        # A d=3 conditional HW scale law; compare exact stationary starting
        # draws to one finite-expansion slice transition, with H=0.
        prior_shape = 2.35
        start = 0.5 * np.log(
            rng.gamma(0.5, size=chains) / rng.gamma(prior_shape, size=chains)
        )
        end = np.empty(chains)
        calls = 0

        def reference(x):
            nonlocal calls
            calls += 1
            return x - (0.5 + prior_shape) * np.logaddexp(0.0, 2.0 * x)

        reported = 0
        for chain, current in enumerate(start):
            end[chain], count = _slice_scale(rng, current, reference)
            reported += count
        self.assertEqual(reported, calls)
        self.assertGreater(reported, 2 * chains)
        for threshold in (-3.0, -1.0, 0.0):
            self.assertAlmostEqual(
                np.mean(start < threshold), np.mean(end < threshold), delta=0.025
            )

        class RejectMany:
            def __init__(self):
                self.trials = 0

            def exponential(self):
                return 1.0

            def random(self):
                return 0.5

            def integers(self, high):
                return 0

            def uniform(self, left, right):
                self.trials += 1
                return right * 0.9 if self.trials <= 40 else 0.0

        scripted = RejectMany()
        position, count = _slice_scale(
            scripted, 0.0, lambda x: 0.0 if x == 0.0 else -np.inf
        )
        self.assertEqual(position, 0.0)
        self.assertEqual(scripted.trials, 41)
        self.assertEqual(count, 43)  # incumbent, right endpoint, all trials

    def test_gaussian_posterior_invariance_atomic_cache_and_cost(self):
        compiled = compile_factor_graph(_gaussian_model())
        scorer = FactorGraphScorer(compiled)
        chains = 4096
        rng = np.random.default_rng(7751)
        # Exact independent starting draws: accept the marginal zero-observation
        # likelihood under the half-t prior, then draw effects conditionally.
        accepted_scales = []
        while sum(values.size for values in accepted_scales) < chains:
            tau = 0.7 * np.sqrt(
                2.3 * rng.gamma(0.5, size=chains) / rng.gamma(1.15, size=chains)
            )
            accepted_scales.append(tau[rng.random(chains) < 1.0 / (1 + 4.0 * tau**2)])
        tau = np.concatenate(accepted_scales)[:chains]
        effects = rng.normal(size=(chains, 2)) / np.sqrt(1 / tau[:, None] ** 2 + 4.0)
        fixed = np.empty((chains, 0))
        predictors = compiled.build_predictors(fixed, effects)
        logs = scorer.score_factors(
            np.arange(3), predictors, kernel="test", stage="test"
        )
        state = GraphState(fixed, effects, np.log(tau)[:, None], predictors, logs)
        # Anchors/gradients are intentionally wrong and must never enter transport.
        guide = QuadraticGuide(
            np.full((3, 1), 100.0), np.full((3, 1), -50.0), np.full((3, 1, 1), 4.0)
        )
        before = scorer.cost
        updated, stats = surrogate_scale_update(
            compiled,
            scorer,
            state,
            tuple(np.random.default_rng(seed) for seed in range(chains)),
            "A",
            guide=guide,
        )
        self.assertTrue(np.any(stats.accepted) and np.any(~stats.accepted))
        new_tau = np.exp(updated.covariance_parameters[:, 0])
        for threshold in (0.1, 0.25, 0.5):
            self.assertAlmostEqual(
                float(np.mean(tau < threshold)),
                float(np.mean(new_tau < threshold)),
                delta=0.025,
            )
        standardized = updated.effect_values * np.sqrt(1 / new_tau[:, None] ** 2 + 4.0)
        np.testing.assert_allclose(standardized.mean(axis=0), 0.0, atol=0.05)
        np.testing.assert_allclose(np.cov(standardized.T), np.eye(2), atol=0.06)
        np.testing.assert_allclose(
            updated.predictors,
            compiled.build_predictors(updated.fixed_values, updated.effect_values),
            atol=2e-14,
        )
        np.testing.assert_allclose(
            updated.factor_log_likelihood, -2.0 * updated.predictors[..., 0] ** 2
        )
        for field in (
            "effect_values",
            "covariance_parameters",
            "predictors",
            "factor_log_likelihood",
        ):
            np.testing.assert_array_equal(
                getattr(updated, field)[~stats.accepted],
                getattr(state, field)[~stats.accepted],
            )
        np.testing.assert_array_equal(updated.predictors[:, 2], state.predictors[:, 2])
        self.assertTrue(np.all(stats.squared_log_scale_jump[~stats.accepted] == 0))
        self.assertEqual(stats.cost, scorer.cost - before)
        self.assertEqual(stats.cost.factor_rows, chains * 2)
        self.assertEqual(stats.cost.observation_rows, chains * 5)
        self.assertEqual(stats.cost.physical_callbacks, 1)
        self.assertEqual(stats.cost.logical_factor_calls, 2)
        self.assertEqual(stats.cost.same_factor_grouped_rows, chains * 2)
        self.assertGreater(stats.cheap_evaluations, 2 * chains)

    def test_nonquadratic_cache_rejection_and_cost(self):
        def evaluate(indices, predictors):
            return -np.sum(predictors**4, axis=1)

        compiled = compile_factor_graph(
            FactorGraphModel(
                ("x", "y"),
                tuple(
                    LikelihoodFactor(f"f{i}", "quartic", i, n)
                    for i, n in enumerate((2, 3, 7))
                ),
                (FactorEvaluator("quartic", evaluate),),
                (),
                (
                    RandomEffectTerm(
                        "A",
                        ("a0", "a1"),
                        ("u0", "u1"),
                        (0, 1, None),
                        np.asarray([np.eye(2), np.eye(2), np.zeros((2, 2))]),
                        huang_wand_df=2.7,
                        huang_wand_scale=np.asarray([0.7, 1.2]),
                    ),
                ),
                target_id="scalar-transport-quartic-cache-v1",
            )
        )
        scorer = FactorGraphScorer(compiled)
        chains = 128
        fixed = np.empty((chains, 0))
        effects = np.tile([0.3, -0.2, 1.5, -1.1], (chains, 1))
        packed = _pack_covariance(
            np.linalg.cholesky(np.asarray([[0.8, 0.35], [0.35, 1.2]]))
        )
        predictors = compiled.build_predictors(fixed, effects)
        logs = scorer.score_factors(
            np.arange(3), predictors, kernel="test", stage="test"
        )
        state = GraphState(
            fixed, effects, np.tile(packed, (chains, 1)), predictors, logs
        )
        guide = QuadraticGuide(
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.tile(np.asarray([[2.0, 0.4], [0.4, 1.0]]), (3, 1, 1)),
        )
        before = scorer.cost
        rngs = tuple(np.random.default_rng(seed + 9981) for seed in range(chains))
        next_uniforms = []
        scored_logs = []
        density_calls = []

        def make_reference(*args, **kwargs):
            reference = _scalar_reference(*args, **kwargs)

            def counted(position):
                density_calls.append(position)
                return reference(position)

            return counted

        def score(*args, **kwargs):
            # Observe, without advancing, each chain's next MH uniform at the
            # paid endpoint. The reversible reference slice already accounts
            # for the Gaussian marginal: only true likelihood remains here.
            for rng in rngs:
                replica = np.random.default_rng()
                replica.bit_generator.state = rng.bit_generator.state
                next_uniforms.append(np.log(replica.random()))
            logs = _score_panel(*args, **kwargs)
            scored_logs.append(logs)
            return logs

        with (
            patch("LMM.graph_transport._score_panel", side_effect=score),
            patch("LMM.graph_transport._scalar_reference", side_effect=make_reference),
        ):
            updated, stats = surrogate_scale_update(
                compiled,
                scorer,
                state,
                rngs,
                "A",
                guide=guide,
                probabilities=np.asarray([0.8, 0.2]),
            )
        self.assertEqual(len(scored_logs), 1)
        self.assertEqual(stats.cheap_evaluations, len(density_calls))
        ratio = (scored_logs[0] - state.factor_log_likelihood[:, :2]).sum(axis=1)
        np.testing.assert_array_equal(
            stats.accepted, np.asarray(next_uniforms) < np.minimum(0.0, ratio)
        )
        self.assertTrue(np.any(stats.accepted) and np.any(~stats.accepted))
        np.testing.assert_array_equal(
            updated.covariance_parameters[:, 2], state.covariance_parameters[:, 2]
        )
        np.testing.assert_allclose(
            updated.predictors,
            compiled.build_predictors(updated.fixed_values, updated.effect_values),
            atol=2e-14,
        )
        np.testing.assert_allclose(
            updated.factor_log_likelihood, -np.sum(updated.predictors**4, axis=-1)
        )
        for field in (
            "effect_values",
            "covariance_parameters",
            "predictors",
            "factor_log_likelihood",
        ):
            np.testing.assert_array_equal(
                getattr(updated, field)[~stats.accepted],
                getattr(state, field)[~stats.accepted],
            )
        np.testing.assert_array_equal(updated.predictors[:, 2], state.predictors[:, 2])
        expected_jump = np.sum(
            (updated.covariance_parameters[:, :2] - state.covariance_parameters[:, :2])
            ** 2,
            axis=1,
        )
        np.testing.assert_allclose(stats.squared_log_scale_jump, expected_jump)
        self.assertEqual(stats.cost, scorer.cost - before)
        self.assertEqual(stats.cost.factor_rows, chains * 2)
        self.assertEqual(stats.cost.observation_rows, chains * 5)
        self.assertEqual(stats.cost.physical_callbacks, 1)
        self.assertEqual(stats.cost.logical_factor_calls, 2)
        self.assertEqual(stats.cost.same_factor_grouped_rows, chains * 2)
        before_invalid = scorer.cost
        with (
            patch(
                "LMM.graph_transport._scalar_reference", return_value=lambda x: np.nan
            ),
            self.assertRaisesRegex(FloatingPointError, "density is invalid"),
        ):
            surrogate_scale_update(compiled, scorer, state, rngs, "A", guide=guide)
        self.assertEqual(scorer.cost, before_invalid)


if __name__ == "__main__":
    unittest.main()
