from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from LMM import (
    FactorEvaluator,
    FactorGraphModel,
    FactorGraphScorer,
    FixedBlock,
    LikelihoodFactor,
    RandomEffectTerm,
    compile_factor_graph,
)
from LMM.graph_density import _effect_log_density, _huang_wand_log_density
from LMM.graph_hamiltonian import (
    _collapsed_value_gradient,
    _leapfrog,
    _term_reference_natural,
    surrogate_hamiltonian_update,
)
from LMM.graph_kernel import (
    GraphState,
    _pack_covariance,
    _sample_prior_covariance,
    _score_panel,
    _unpack_covariance,
)
from LMM.graph_quadratic import MixtureGuide, QuadraticGuide
from LMM.graph_transport import _gaussian_conditional
from LMM.tests.test_transport import _transport_effects


def _model(flat=False):
    def evaluate(indices, values):
        return np.zeros(len(values)) if flat else -np.sum(values**4, axis=1)

    return FactorGraphModel(
        ("x", "y"),
        tuple(LikelihoodFactor(f"f{i}", "toy", i, n) for i, n in enumerate((2, 3, 7))),
        (FactorEvaluator("toy", evaluate),),
        (),
        (
            RandomEffectTerm(
                "A",
                ("a0", "a1"),
                ("u0", "u1"),
                (0, 1, None),
                np.asarray([np.eye(2), np.eye(2), np.zeros((2, 2))]),
                huang_wand_df=3.7,
                huang_wand_scale=np.asarray([0.7, 1.2]),
            ),
        ),
        target_id=f"hamiltonian-toy-flat-{flat}",
    )


def _guide():
    return QuadraticGuide(
        np.asarray([[0.2, -0.1], [-0.3, 0.4], [0.0, 0.0]]),
        np.asarray([[0.1, 0.2], [-0.2, 0.1], [0.0, 0.0]]),
        np.tile(np.asarray([[2.0, 0.4], [0.4, 1.0]]), (3, 1, 1)),
    )


class HamiltonianTransportTests(unittest.TestCase):
    def test_marginal_hw_gradient_reversal_and_transport_density(self):
        rng = np.random.default_rng(6402)
        for dimension in (1, 2, 3):
            with self.subTest(dimension=dimension):
                packed = np.r_[
                    rng.normal(0, 0.3, dimension),
                    rng.normal(0, 0.4, dimension * (dimension - 1) // 2),
                ]
                noise = rng.normal(size=(4, dimension, max(1, dimension - 1)))
                noise[0] = 0.0
                curvature = noise @ noise.swapaxes(-1, -2)
                effects = rng.normal(size=(4, dimension))
                natural = np.einsum("lij,lj->li", curvature, effects)
                natural += np.einsum(
                    "lij,lj->li", noise, rng.normal(size=(4, noise.shape[-1]))
                )
                prior_scale, degrees = rng.lognormal(size=dimension), 3.7

                def evaluate(
                    value,
                    natural=natural,
                    curvature=curvature,
                    prior_scale=prior_scale,
                    degrees=degrees,
                ):
                    return _collapsed_value_gradient(
                        value, natural, curvature, prior_scale, degrees
                    )

                def direct(
                    value,
                    natural=natural,
                    curvature=curvature,
                    prior_scale=prior_scale,
                    degrees=degrees,
                    dimension=dimension,
                ):
                    factor = _unpack_covariance(value, dimension)
                    covariance = factor @ factor.T
                    precision = np.linalg.inv(covariance)
                    total = _huang_wand_log_density(
                        value, dimension, degrees, prior_scale
                    )
                    for h, b in zip(curvature, natural, strict=True):
                        q = precision + h
                        total += 0.5 * (
                            np.linalg.slogdet(precision)[1]
                            - np.linalg.slogdet(q)[1]
                            + b @ np.linalg.solve(q, b)
                        )
                    return total

                step = 1e-5
                eye = np.eye(packed.size)
                _, gradient = evaluate(packed)
                finite_difference = np.asarray(
                    [
                        (direct(packed + step * e) - direct(packed - step * e))
                        / (2 * step)
                        for e in eye
                    ]
                )
                np.testing.assert_allclose(
                    gradient, finite_difference, atol=2e-7, rtol=1e-7
                )
                momentum = rng.normal(size=packed.size)
                proposed, velocity, old_value, new_value = _leapfrog(
                    packed, momentum, 0.025, evaluate
                )
                restored, restored_momentum, _, _ = _leapfrog(
                    proposed, velocity, 0.025, evaluate
                )
                np.testing.assert_allclose(restored, packed, atol=2e-13)
                np.testing.assert_allclose(restored_momentum, momentum, atol=2e-13)
                self.assertAlmostEqual(
                    new_value - old_value, direct(proposed) - direct(packed), places=11
                )
                old_factor = _unpack_covariance(packed, dimension)
                new_factor = _unpack_covariance(proposed, dimension)
                candidate, _ = _transport_effects(
                    effects, natural, curvature, old_factor, new_factor
                )

                def joint(
                    u,
                    q,
                    factor,
                    prior_scale=prior_scale,
                    degrees=degrees,
                    dimension=dimension,
                ):
                    return _huang_wand_log_density(
                        q, dimension, degrees, prior_scale
                    ) + _effect_log_density(u, factor)

                old = _gaussian_conditional(natural, curvature, old_factor)
                new = _gaussian_conditional(natural, curvature, new_factor)
                log_transport_jacobian = 0.5 * (old[3] - new[3])
                explicit = (
                    joint(candidate, proposed, new_factor)
                    - joint(effects, packed, old_factor)
                    + log_transport_jacobian
                )
                quadratic_change = np.sum(natural * (candidate - effects))
                quadratic_change -= 0.5 * np.einsum(
                    "li,lij,lj->", candidate - effects, curvature, candidate + effects
                )
                self.assertAlmostEqual(
                    new_value - old_value - quadratic_change, explicit, places=10
                )
                zero = np.zeros_like(curvature)
                no_b = np.zeros_like(natural)
                self.assertAlmostEqual(
                    _collapsed_value_gradient(
                        proposed, no_b, zero, prior_scale, degrees
                    )[0]
                    - _collapsed_value_gradient(
                        packed, no_b, zero, prior_scale, degrees
                    )[0],
                    _huang_wand_log_density(proposed, dimension, degrees, prior_scale)
                    - _huang_wand_log_density(packed, dimension, degrees, prior_scale),
                    places=11,
                )

    def test_live_crossed_natural_and_exact_gaussian_residual(self):
        rng = np.random.default_rng(64391)
        anchors = rng.normal(size=(4, 2))
        gradients = rng.normal(size=(4, 2)) * 0.2
        matrices = rng.normal(size=(4, 2, 2))
        precision = matrices @ matrices.swapaxes(-1, -2) + np.eye(2)
        design_a = np.tile(np.asarray([[1.0, 0.2], [-0.1, 0.8]]), (4, 1, 1))
        design_b = rng.normal(size=(4, 2, 1))
        fixed_design = rng.normal(size=(4, 2, 1))

        def evaluate(indices, predictors):
            delta = predictors - anchors[indices]
            return np.sum(gradients[indices] * delta, axis=1) - 0.5 * np.einsum(
                "fi,fij,fj->f", delta, precision[indices], delta
            )

        compiled = compile_factor_graph(
            FactorGraphModel(
                ("x", "y"),
                tuple(
                    LikelihoodFactor(f"f{i}", "gaussian", i, n)
                    for i, n in enumerate((2, 3, 5, 7))
                ),
                (FactorEvaluator("gaussian", evaluate),),
                (FixedBlock("fixed", ("b",), fixed_design, [0.0], [[1.0]]),),
                (
                    RandomEffectTerm(
                        "A", ("a0", "a1"), ("u0", "u1"), (0, 0, 1, 1), design_a
                    ),
                    RandomEffectTerm("B", ("b0", "b1"), ("v",), (0, 1, 0, 1), design_b),
                ),
                target_id="hamiltonian-crossed-gaussian-v1",
            )
        )
        scorer = FactorGraphScorer(compiled)
        chains = 64
        fixed, effects = rng.normal(size=(chains, 1)), rng.normal(size=(chains, 6))
        packed = np.r_[_pack_covariance(np.asarray([[0.8, 0.0], [0.3, 0.9]])), -0.2]
        covariance = np.tile(packed, (chains, 1))
        predictors = compiled.build_predictors(fixed, effects)
        logs = scorer.score_factors(
            np.arange(4), predictors, kernel="test", stage="test"
        )
        state = GraphState(fixed, effects, covariance, predictors, logs)
        chart = QuadraticGuide(anchors, gradients, precision)
        other = QuadraticGuide(anchors + 10, gradients - 2, precision * 0.3)
        guide = MixtureGuide((chart, other))
        term = compiled._term("A")
        natural = _term_reference_natural(compiled, state, term, guide)
        held_effects = effects.copy()
        held_effects[:, :4] = 0
        complement = compiled.build_predictors(fixed, held_effects)
        expected = np.empty_like(natural)
        for level, factors in enumerate(term.level_factors):
            slopes = gradients[factors] - np.einsum(
                "fij,cfj->cfi",
                precision[factors],
                complement[:, factors] - anchors[factors],
            )
            expected[:, level] = np.einsum("fpi,cfp->ci", design_a[factors], slopes)
        np.testing.assert_allclose(natural, expected, atol=2e-14)
        changed_effects = effects.copy()
        changed_effects[:, :4] += rng.normal(size=(chains, 4))
        changed = GraphState(
            fixed,
            changed_effects,
            covariance,
            compiled.build_predictors(fixed, changed_effects),
            logs,
        )
        np.testing.assert_allclose(
            _term_reference_natural(compiled, changed, term, guide), natural, atol=2e-14
        )
        changed_effects[:, 4:] += 0.25
        changed = GraphState(
            fixed,
            changed_effects,
            covariance,
            compiled.build_predictors(fixed, changed_effects),
            logs,
        )
        self.assertGreater(
            np.max(
                abs(_term_reference_natural(compiled, changed, term, guide) - natural)
            ),
            0.1,
        )
        rngs = tuple(np.random.default_rng(i + 841) for i in range(chains))
        uniforms = []

        def score(*args, **kwargs):
            for generator in rngs:
                replica = np.random.default_rng()
                replica.bit_generator.state = generator.bit_generator.state
                uniforms.append(np.log(replica.random()))
            return _score_panel(*args, **kwargs)

        with patch("LMM.graph_hamiltonian._score_panel", side_effect=score):
            updated, stats = surrogate_hamiltonian_update(
                compiled, scorer, state, rngs, "A", guide=guide, step_size=0.12
            )
        self.assertFalse(np.any(stats.invalid))
        np.testing.assert_allclose(stats.residual_change, 0, atol=1e-12)
        np.testing.assert_array_equal(
            stats.accepted, np.asarray(uniforms) < np.minimum(0, stats.energy_defect)
        )
        self.assertGreater(np.max(abs(stats.energy_defect)), 1e-6)
        np.testing.assert_array_equal(
            updated.effect_values[:, 4:], state.effect_values[:, 4:]
        )
        np.testing.assert_array_equal(
            updated.covariance_parameters[:, 3:], state.covariance_parameters[:, 3:]
        )
        self.assertEqual(stats.cost.factor_rows, 4 * chains)
        self.assertEqual(stats.cost.observation_rows, 17 * chains)
        self.assertEqual(stats.cost.same_factor_grouped_rows, 4 * chains)

    def test_quartic_mh_cache_cost_and_invalid_subset(self):
        compiled = compile_factor_graph(_model())
        scorer = FactorGraphScorer(compiled)
        chains = 96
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
        guide = _guide()
        corrections, uniforms, scored, endpoints = [], [], [], []
        rngs = tuple(np.random.default_rng(i + 9918) for i in range(chains))

        def trajectory(position, momentum, step_size, evaluate):
            result = _leapfrog(position, momentum, step_size, evaluate)
            corrections.append(
                result[3]
                - result[2]
                - 0.5 * (result[1] @ result[1] - momentum @ momentum)
            )
            return result

        def score(*args, **kwargs):
            for rng in rngs:
                replica = np.random.default_rng()
                replica.bit_generator.state = rng.bit_generator.state
                uniforms.append(np.log(replica.random()))
            endpoints.append(args[2].copy())
            result = _score_panel(*args, **kwargs)
            scored.append(result)
            return result

        before = scorer.cost
        with (
            patch("LMM.graph_hamiltonian._leapfrog", side_effect=trajectory),
            patch("LMM.graph_hamiltonian._score_panel", side_effect=score),
        ):
            updated, stats = surrogate_hamiltonian_update(
                compiled, scorer, state, rngs, "A", guide=guide, step_size=0.11
            )
        self.assertFalse(np.any(stats.invalid))
        delta_quadratic = (
            guide.values(endpoints[0], np.arange(2))
            - guide.values(predictors[:, :2], np.arange(2))
        ).sum(axis=1)
        residual = (scored[0] - logs[:, :2]).sum(axis=1) - delta_quadratic
        ratio = np.asarray(corrections) + residual
        np.testing.assert_allclose(stats.energy_defect, corrections)
        np.testing.assert_allclose(stats.residual_change, residual, atol=3e-13)
        self.assertGreater(np.max(np.abs(residual)), 0.01)
        np.testing.assert_array_equal(stats.accepted, uniforms < np.minimum(0, ratio))
        self.assertTrue(np.any(stats.accepted) and np.any(~stats.accepted))
        np.testing.assert_allclose(
            updated.predictors,
            compiled.build_predictors(updated.fixed_values, updated.effect_values),
            atol=2e-14,
        )
        np.testing.assert_allclose(
            updated.factor_log_likelihood, -np.sum(updated.predictors**4, axis=-1)
        )
        for name in (
            "effect_values",
            "covariance_parameters",
            "predictors",
            "factor_log_likelihood",
        ):
            np.testing.assert_array_equal(
                getattr(updated, name)[~stats.accepted],
                getattr(state, name)[~stats.accepted],
            )
        np.testing.assert_array_equal(updated.predictors[:, 2], state.predictors[:, 2])
        np.testing.assert_allclose(
            stats.squared_log_scale_jump,
            np.sum(
                (
                    updated.covariance_parameters[:, :2]
                    - state.covariance_parameters[:, :2]
                )
                ** 2,
                axis=1,
            ),
        )
        np.testing.assert_allclose(
            stats.squared_partial_correlation_jump,
            (
                np.tanh(updated.covariance_parameters[:, 2])
                - np.tanh(state.covariance_parameters[:, 2])
            )
            ** 2,
        )
        self.assertEqual(stats.gradient_evaluations, 4 * chains)
        self.assertEqual(stats.cost, scorer.cost - before)
        self.assertEqual(stats.cost.factor_rows, 2 * chains)
        self.assertEqual(stats.cost.observation_rows, 5 * chains)
        self.assertEqual(stats.cost.physical_callbacks, 1)
        self.assertEqual(stats.cost.same_factor_grouped_rows, 2 * chains)
        attempts = 0

        def fail_first(*args):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise FloatingPointError("forced incumbent proxy failure")
            return _collapsed_value_gradient(*args)

        with patch(
            "LMM.graph_hamiltonian._collapsed_value_gradient", side_effect=fail_first
        ):
            partial, failed = surrogate_hamiltonian_update(
                compiled,
                scorer,
                state,
                tuple(np.random.default_rng(i + 9918) for i in range(chains)),
                "A",
                guide=guide,
                step_size=0.11,
            )
        np.testing.assert_array_equal(failed.invalid, np.arange(chains) == 0)
        self.assertFalse(failed.accepted[0])
        self.assertTrue(np.isnan(failed.energy_defect[0]))
        self.assertTrue(np.isnan(failed.residual_change[0]))
        self.assertEqual(failed.gradient_evaluations, 4 * (chains - 1) + 1)
        self.assertEqual(failed.cost.factor_rows, 2 * (chains - 1))
        self.assertEqual(failed.cost.observation_rows, 5 * (chains - 1))
        self.assertEqual(failed.cost.same_factor_grouped_rows, 2 * (chains - 1))
        for name in (
            "effect_values",
            "covariance_parameters",
            "predictors",
            "factor_log_likelihood",
        ):
            np.testing.assert_array_equal(
                getattr(partial, name)[0], getattr(state, name)[0]
            )
            np.testing.assert_array_equal(
                getattr(partial, name)[1:], getattr(updated, name)[1:]
            )

        def unsupported(*args, **kwargs):
            values = _score_panel(*args, **kwargs)
            values[0, 0] = -np.inf
            return values

        with patch("LMM.graph_hamiltonian._score_panel", side_effect=unsupported):
            rejected, support = surrogate_hamiltonian_update(
                compiled,
                scorer,
                state,
                tuple(np.random.default_rng(i + 9918) for i in range(chains)),
                "A",
                guide=guide,
                step_size=0.11,
            )
        self.assertFalse(support.invalid[0])
        self.assertFalse(support.accepted[0])
        self.assertTrue(np.isfinite(support.energy_defect[0]))
        self.assertEqual(support.residual_change[0], -np.inf)
        self.assertEqual(support.cost.factor_rows, 2 * chains)
        np.testing.assert_array_equal(rejected.effect_values[0], state.effect_values[0])
        with patch(
            "LMM.graph_hamiltonian._collapsed_value_gradient",
            side_effect=FloatingPointError("invalid"),
        ):
            unchanged, failed = surrogate_hamiltonian_update(
                compiled, scorer, state, rngs, "A", guide=guide, step_size=0.11
            )
        self.assertTrue(np.all(failed.invalid))
        self.assertTrue(np.all(np.isnan(failed.energy_defect)))
        self.assertTrue(np.all(np.isnan(failed.residual_change)))
        self.assertEqual(failed.cost.factor_rows, 0)
        np.testing.assert_array_equal(unchanged.effect_values, state.effect_values)
        # A real divergent numerical path must use the same zero-query rejection.
        divergent, failed = surrogate_hamiltonian_update(
            compiled, scorer, state, rngs, "A", guide=guide, step_size=1e100
        )
        self.assertTrue(np.all(failed.invalid))
        self.assertTrue(np.all(np.isnan(failed.energy_defect)))
        self.assertTrue(np.all(np.isnan(failed.residual_change)))
        self.assertEqual(failed.cost.factor_rows, 0)
        for name in (
            "effect_values",
            "covariance_parameters",
            "predictors",
            "factor_log_likelihood",
        ):
            np.testing.assert_array_equal(
                getattr(divergent, name), getattr(state, name)
            )
        before = scorer.cost
        for value in (0, -1, np.nan, [0.1, 0.1]):
            with self.assertRaises(ValueError):
                surrogate_hamiltonian_update(
                    compiled, scorer, state, rngs, "A", guide=guide, step_size=value
                )
        self.assertEqual(before, scorer.cost)

    def test_full_hw_prior_and_conditional_effect_stationarity(self):
        compiled = compile_factor_graph(_model(flat=True))
        scorer = FactorGraphScorer(compiled)
        rng = np.random.default_rng(82101)
        chains = 4096
        factors = np.asarray(
            [
                _sample_prior_covariance(rng, 2, 3.7, np.asarray([0.7, 1.2]))
                for _ in range(chains)
            ]
        )
        covariance = np.asarray([_pack_covariance(factor) for factor in factors])
        effects = np.einsum(
            "cij,clj->cli", factors, rng.normal(size=(chains, 2, 2))
        ).reshape(chains, 4)
        fixed = np.empty((chains, 0))
        predictors = compiled.build_predictors(fixed, effects)
        logs = scorer.score_factors(
            np.arange(3), predictors, kernel="test", stage="test"
        )
        state = GraphState(fixed, effects, covariance, predictors, logs)
        updated, stats = surrogate_hamiltonian_update(
            compiled,
            scorer,
            state,
            tuple(np.random.default_rng(i + 50201) for i in range(chains)),
            "A",
            guide=_guide(),
            step_size=0.07,
        )
        self.assertGreater(stats.accepted.mean(), 0.5)
        self.assertGreater(stats.squared_partial_correlation_jump.mean(), 0.001)
        for index in range(3):
            for probability in (0.25, 0.5, 0.75):
                boundary = np.quantile(covariance[:, index], probability)
                self.assertAlmostEqual(
                    float(np.mean(updated.covariance_parameters[:, index] < boundary)),
                    probability,
                    delta=0.025,
                )
        new_factors = np.asarray(
            [_unpack_covariance(q, 2) for q in updated.covariance_parameters]
        )
        standardized = np.linalg.solve(
            new_factors[:, None], updated.effect_values.reshape(chains, 2, 2)[..., None]
        )[..., 0].reshape(chains, 4)
        np.testing.assert_allclose(standardized.mean(axis=0), 0, atol=0.055)
        np.testing.assert_allclose(np.cov(standardized.T), np.eye(4), atol=0.07)
        self.assertEqual(stats.cost.factor_rows, 2 * np.count_nonzero(~stats.invalid))
        np.testing.assert_array_equal(
            updated.factor_log_likelihood, np.zeros((chains, 3))
        )


if __name__ == "__main__":
    unittest.main()
