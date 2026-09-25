from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_t, t

from LMM import (
    FactorEvaluator,
    FactorGraphModel,
    FactorGraphScorer,
    FixedBlock,
    LikelihoodFactor,
    compile_factor_graph,
)
from LMM.graph_kernel import GraphState, fixed_block_pcn
from LMM.graph_quadratic import (
    MixtureGuide,
    QuadraticGuide,
    fit_quadratic,
)
from LMM.tests.helpers import _gaussian_model, _state


def _charts():
    precisions = np.asarray(
        [
            [[2.0, 0.8], [0.8, 1.0]],
            [[0.3, -0.1], [-0.1, 0.7]],
            [[4.0, -1.2], [-1.2, 1.3]],
            [[0.7, 0.2], [0.2, 3.0]],
        ]
    )
    anchors = np.asarray([[0.8, -0.5], [-0.7, 0.4], [0.3, 0.9], [-0.4, -0.6]])
    gradients = np.asarray([[0.1, -0.2], [0.3, 0.1], [-0.4, 0.2], [0.2, 0.3]])
    return tuple(
        QuadraticGuide(anchor[None], gradient[None], precision[None])
        for anchor, gradient, precision in zip(
            anchors, gradients, precisions, strict=True
        )
    )


def _references(charts, prior_mean, prior_covariance):
    prior_precision = np.linalg.inv(prior_covariance)
    references = []
    for chart in charts:
        precision = prior_precision + chart.precisions[0]
        mean = np.linalg.solve(
            precision,
            prior_precision @ prior_mean
            + chart.gradients[0]
            + chart.precisions[0] @ chart.anchors[0],
        )
        references.append((mean, precision))
    return references


def _log_densities(value, references):
    return np.asarray(
        [
            multivariate_t.logpdf(value, loc=mean, shape=np.linalg.inv(precision), df=5)
            for mean, precision in references
        ]
    )


class StudentMixtureTests(unittest.TestCase):
    def test_branch_specific_corrected_transition_reversibility(self):
        references = _references(
            _charts(), np.asarray([-0.3, 0.2]), np.asarray([[1.7, 0.4], [0.4, 0.9]])
        )
        conditionals = tuple(
            (mean, np.linalg.cholesky(precision)) for mean, precision in references
        )
        scale = 0.83

        def local_transition(old, new):
            mean, precision = references[0]
            radius = (old - mean) @ precision @ (old - mean)
            return multivariate_t.logpdf(
                new,
                loc=mean + np.sqrt(1 - scale**2) * (old - mean),
                shape=scale**2 * (5 + radius) / 7 * np.linalg.inv(precision),
                df=7,
            )

        def target(value):
            return -np.sum((value - [0.7, -0.2]) ** 4) - 0.3 * (value @ value)

        for old, new in (
            ([0.2, -0.4], [1.5, 0.7]),
            ([-2.0, 1.0], [0.1, -0.2]),
            ([0.8, -0.6], [-0.8, 0.6]),
        ):
            old, new = np.asarray(old), np.asarray(new)
            old_densities, new_densities = (
                _log_densities(value, references) for value in (old, new)
            )
            old_log, new_log = logsumexp(old_densities), logsumexp(new_densities)
            implemented = logsumexp(
                MixtureGuide._log_components(old, conditionals)
            ) - logsumexp(MixtureGuide._log_components(new, conditionals))
            self.assertAlmostEqual(implemented, old_log - new_log, places=12)
            forward, reverse = [], []
            for weight, correction, proposal_forward, proposal_reverse in (
                (
                    0.8,
                    old_densities[0] - new_densities[0],
                    local_transition(old, new),
                    local_transition(new, old),
                ),
                (0.2, implemented, new_log - np.log(4), old_log - np.log(4)),
            ):
                ratio = target(new) - target(old) + correction
                forward.append(
                    np.log(weight) + target(old) + proposal_forward + min(0, ratio)
                )
                reverse.append(
                    np.log(weight) + target(new) + proposal_reverse + min(0, -ratio)
                )
                self.assertAlmostEqual(forward[-1], reverse[-1], places=12)
            self.assertAlmostEqual(logsumexp(forward), logsumexp(reverse), places=12)

        # Dropping the component normalizers changes the actual correction.
        normalizers = np.asarray(
            [np.log(np.diag(chol)).sum() for _, chol in conditionals]
        )
        wrong = logsumexp(MixtureGuide._log_components(old, conditionals) - normalizers)
        wrong -= logsumexp(
            MixtureGuide._log_components(new, conditionals) - normalizers
        )
        self.assertGreater(abs(wrong - implemented), 0.02)

    def test_quartic_mh_matches_independent_mixture_and_rng_replay(self):
        captured = []

        def evaluate(indices, predictors):
            captured.append(predictors.copy())
            return -np.sum((predictors - [0.7, -0.2]) ** 4, axis=1)

        prior_mean = np.asarray([-0.3, 0.2])
        prior_covariance = np.asarray([[1.7, 0.4], [0.4, 0.9]])
        model = FactorGraphModel(
            ("x", "y"),
            (LikelihoodFactor("f", "quartic", 0, 5),),
            (FactorEvaluator("quartic", evaluate),),
            (
                FixedBlock(
                    "fixed", ("x", "y"), np.eye(2)[None], prior_mean, prior_covariance
                ),
            ),
            (),
            target_id="student-mixture-quartic-v1",
        )
        compiled = compile_factor_graph(model)
        scorer = FactorGraphScorer(compiled)
        chains, step = 96, 0.9
        current = np.tile([0.2, -0.1], (chains, 1))
        predictors = current[:, None]
        logs = scorer.score_factors(
            np.asarray([0]), predictors, kernel="test", stage="test"
        )
        state = GraphState(
            current, np.empty((chains, 0)), np.empty((chains, 0)), predictors, logs
        )
        guide = MixtureGuide(_charts())
        references = _references(guide.components, prior_mean, prior_covariance)
        old_logs = _log_densities(current[0], references)
        candidates, uniforms, labels, independent, replicas = [], [], [], [], []
        seeds = range(300, 300 + chains)
        for seed in seeds:
            replica = np.random.default_rng(seed)
            jump = replica.random() >= 0.8
            independent.append(jump)
            label = replica.integers(4) if jump else 0
            if jump:
                labels.append(label)
            mean, precision = references[label]
            radius = (current[0] - mean) @ precision @ (current[0] - mean)
            mixture_precision = (
                replica.gamma(2.5, scale=0.4)
                if jump
                else replica.gamma(3.5, scale=2 / (5 + radius))
            )
            innovation = np.linalg.solve(
                np.linalg.cholesky(precision).T, replica.normal(size=2)
            ) / np.sqrt(mixture_precision)
            candidates.append(
                mean + innovation
                if jump
                else mean
                + np.sqrt(1 - step**2) * (current[0] - mean)
                + step * innovation
            )
            uniforms.append(np.log(replica.random()))
            replicas.append(replica)
        candidates = np.asarray(candidates)
        self.assertEqual(len(set(labels)), 4)
        before = scorer.cost
        rngs = tuple(np.random.default_rng(seed) for seed in seeds)
        updated, stats = fixed_block_pcn(
            compiled,
            scorer,
            state,
            rngs,
            "fixed",
            step,
            guide=guide,
        )
        np.testing.assert_allclose(captured[-1], candidates, rtol=0, atol=2e-14)
        prior_precision = np.linalg.inv(prior_covariance)

        def target(value):
            delta = value - prior_mean
            return (
                -np.sum((value - [0.7, -0.2]) ** 4)
                - 0.5 * delta @ prior_precision @ delta
            )

        ratio = np.asarray(
            [
                target(value)
                - target(current[0])
                + (
                    logsumexp(old_logs) - logsumexp(_log_densities(value, references))
                    if jump
                    else old_logs[0] - _log_densities(value, references)[0]
                )
                for value, jump in zip(candidates, independent, strict=True)
            ]
        )
        accepted = np.asarray(uniforms) < np.minimum(0, ratio)
        np.testing.assert_array_equal(stats.accepted, accepted)
        self.assertTrue(np.any(accepted) and np.any(~accepted))
        for jump in (False, True):
            branch = np.asarray(independent) == jump
            self.assertTrue(np.any(accepted[branch]) and np.any(~accepted[branch]))
        for rng, replica in zip(rngs, replicas, strict=True):
            np.testing.assert_array_equal(rng.random(4), replica.random(4))
        np.testing.assert_allclose(
            updated.fixed_values,
            np.where(accepted[:, None], candidates, current),
            atol=2e-14,
        )
        np.testing.assert_array_equal(
            updated.predictors[~accepted], state.predictors[~accepted]
        )
        np.testing.assert_array_equal(
            updated.factor_log_likelihood[~accepted],
            state.factor_log_likelihood[~accepted],
        )
        self.assertEqual(stats.cost, scorer.cost - before)
        self.assertEqual(stats.cost.factor_rows, chains)
        self.assertEqual(stats.cost.observation_rows, 5 * chains)
        self.assertEqual(stats.cost.physical_callbacks, 1)
        self.assertEqual(stats.cost.same_factor_grouped_rows, chains)

    def test_separated_unequal_student_target_preserves_region_mass(self):
        # One transition from independent exact target starts: two separated
        # modes, unequal masses and a 27-fold difference in scale determinants.
        # The four proposal charts duplicate the two shapes with equal weights.
        means = np.asarray([[-8.0, 0.0], [8.0, 1.0]])
        shapes = np.asarray([[[0.4, 0.12], [0.12, 0.25]], [[2.0, 0.7], [0.7, 1.4]]])
        weights = np.asarray([0.3, 0.7])
        prior_precision = 0.01 * np.eye(2)
        charts = tuple(
            QuadraticGuide(
                means[index, None],
                (prior_precision @ means[index])[None],
                (np.linalg.inv(shapes[index]) - prior_precision)[None],
            )
            for index in (0, 0, 1, 1)
        )
        guide = MixtureGuide(charts)
        rng = np.random.default_rng(99182)
        count = 16384
        labels = rng.choice(2, size=count, p=weights)
        starts = (
            means[labels]
            + np.einsum(
                "nij,nj->ni",
                np.linalg.cholesky(shapes)[labels],
                rng.normal(size=(count, 2)),
            )
            / np.sqrt(rng.gamma(2.5, scale=0.4, size=count))[:, None]
        )
        candidates, correction = np.empty_like(starts), np.empty(count)
        for index, current in enumerate(starts):
            candidates[index], correction[index] = guide._candidate(
                rng,
                current,
                0.65,
                prior_precision,
                np.zeros(2),
                np.eye(2)[None],
                np.asarray([0]),
                current[None],
                "separated",
            )

        def target(values):
            return logsumexp(
                np.asarray(
                    [
                        np.log(weight)
                        + multivariate_t.logpdf(values, loc=mean, shape=shape, df=5)
                        for weight, mean, shape in zip(
                            weights, means, shapes, strict=True
                        )
                    ]
                ),
                axis=0,
            )

        ratio = target(candidates) - target(starts) + correction
        accepted = np.log(rng.random(count)) < np.minimum(0, ratio)
        final = np.where(accepted[:, None], candidates, starts)
        old_region, new_region = starts[:, 0] > 0, final[:, 0] > 0
        exact_mass = float(
            weights @ t.sf(-means[:, 0] / np.sqrt(shapes[:, 0, 0]), df=5)
        )
        # Use the exact half-plane probability; latent component mass differs
        # slightly because each Student component has support in both regions.
        self.assertAlmostEqual(float(old_region.mean()), exact_mass, delta=0.012)
        self.assertAlmostEqual(float(new_region.mean()), exact_mass, delta=0.012)
        self.assertLess(abs(float(new_region.mean() - old_region.mean())), 0.007)
        self.assertGreater(np.count_nonzero(~old_region & new_region), 200)
        self.assertGreater(np.count_nonzero(old_region & ~new_region), 200)

    def test_four_chart_construction_batches_all_probes_and_preserves_chart_zero(self):
        model, _, _ = _gaussian_model()
        compiled = compile_factor_graph(model)
        scorer = FactorGraphScorer(compiled)
        state = _state(compiled, scorer, 4)
        fixed = state.fixed_values + np.asarray(
            [[0.0, 0.0], [0.6, 0.9], [-0.9, 0.5], [0.3, -0.8]]
        )
        predictors = compiled.build_predictors(fixed, state.effect_values)
        logs = scorer.score_factors(
            np.arange(3), predictors, kernel="test", stage="test"
        )
        state = replace(
            state, fixed_values=fixed, predictors=predictors, factor_log_likelihood=logs
        )
        single = fit_quadratic(compiled, scorer, state, components=1)
        before = scorer.cost
        guide = fit_quadratic(compiled, scorer, state, components=4)
        cost = scorer.cost - before
        for field in ("anchors", "gradients", "precisions"):
            np.testing.assert_array_equal(
                getattr(guide.components[0], field), getattr(single, field)
            )
        order = np.argsort(-logs, axis=0, kind="stable")
        for index, chart in enumerate(guide.components):
            np.testing.assert_array_equal(
                chart.anchors, predictors[order[index], np.arange(3)]
            )
        self.assertIs(guide.precisions, guide.components[0].precisions)
        self.assertIs(guide._blocks, guide.components[0]._blocks)
        self.assertEqual(cost.factor_rows, 4 * 3 * 2 * 2**2)
        self.assertEqual(cost.observation_rows, 4 * 10 * 2 * 2**2)
        self.assertEqual(cost.physical_callbacks, 1)
        self.assertEqual(cost.logical_factor_calls, 3)
        self.assertEqual(cost.same_factor_grouped_rows, cost.factor_rows)


if __name__ == "__main__":
    unittest.main()
