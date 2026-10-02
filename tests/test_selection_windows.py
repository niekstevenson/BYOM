"""Shared-window uncertainty without invoking a likelihood oracle."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.stats import multivariate_normal

from LMM.graph_selection import (
    LocalController,
    _filter_rewards,
    _innovation_loss,
    _reward_uncertainty,
)


class SelectionWindowTests(unittest.TestCase):
    def test_irregular_reward_filter_matches_gaussian_difference_likelihood(self):
        cells = (
            (np.array([0.5, 2.5, 5.5, 10.0]), np.array([0.4, 1.3, 0.8, 1.7])),
            (np.array([1.0, 4.0, 9.0]), np.array([-1.1, -0.2, 0.6])),
        )
        observations = sorted(
            (time, np.array([cell]), np.array([reward]))
            for cell, (times, rewards) in enumerate(cells)
            for time, reward in zip(times, rewards)
        )
        stationary = _filter_rewards(observations, (1, 2), drift=0.0)
        np.testing.assert_array_equal(stationary["count"][0], [len(y) for _, y in cells])
        np.testing.assert_allclose(stationary["location"][0], [y.mean() for _, y in cells], atol=1e-14)
        np.testing.assert_allclose(stationary["scatter"][0], [np.sum((y - y.mean()) ** 2) for _, y in cells], atol=1e-14)
        np.testing.assert_allclose(stationary["variance"][0], [1 / len(y) for _, y in cells], atol=1e-14)

        drift, variance_scale = 0.37, 1.8
        filtered = _filter_rewards(observations, (1, 2), drift)
        direct_log_density, dimensions = 0.0, 0
        for cell, (times, rewards) in enumerate(cells):
            differences = np.diff(rewards)
            size = len(differences)
            noise = (2 * np.eye(size) - np.eye(size, k=1) - np.eye(size, k=-1))
            covariance = drift * np.diag(np.diff(times)) + (1 - drift) * noise
            np.testing.assert_allclose(filtered["scatter"][0, cell], differences @ np.linalg.solve(covariance, differences), atol=1e-14)
            np.testing.assert_allclose(filtered["log_determinant"][0, cell], np.linalg.slogdet(covariance)[1], atol=1e-14)
            direct_log_density += multivariate_normal.logpdf(differences, mean=np.zeros(size), cov=variance_scale * covariance)
            dimensions += size
        # A common fixed variance is the infinite-df prior limit. The diffuse
        # initial means have been integrated out; restore omitted constants.
        filtered_log_density = -_innovation_loss(filtered, (np.inf, variance_scale)) - 0.5 * dimensions * np.log(2 * np.pi)
        self.assertAlmostEqual(filtered_log_density, direct_log_density, places=12)

    def test_sparse_window_variance_borrows_residual_evidence(self):
        # Cells have different reward locations, but most show material
        # between-window variation. Two almost identical rewards should not
        # make the first cell appear known precisely.
        samples = (
            (0.0, 1e-5), (-2.0, 0.0, 1.0, 3.0), (7.0, 9.0, 10.0),
            (-5.0, -3.0, -1.0, 1.0, 2.0), (0.0, 2.0, 4.0), (4.0,),
        )
        counts = np.array([len(cell) for cell in samples]).reshape(2, 3)
        means = np.array([np.mean(cell) for cell in samples]).reshape(2, 3)
        m2 = np.array([np.sum((np.asarray(cell) - np.mean(cell)) ** 2)
                       for cell in samples]).reshape(2, 3)
        locations, errors, degrees, prior = _reward_uncertainty(counts, means, m2)
        self.assertIsNotNone(prior)
        self.assertTrue(np.all(np.isfinite(errors)))
        self.assertGreater(errors[0, 0], 100 * np.std(samples[0], ddof=1)
                           / np.sqrt(len(samples[0])))
        np.testing.assert_array_equal(locations, means)

        # Shifting each cell separately changes between-cell dispersion
        # drastically, while leaving its repeated-window evidence untouched.
        shifts = np.array([[100.0, -200.0, 500.0], [-700.0, 30.0, 900.0]])
        shifted = _reward_uncertainty(counts, means + shifts, m2)
        np.testing.assert_array_equal(shifted[0], means + shifts)
        np.testing.assert_array_equal(shifted[1], errors)
        np.testing.assert_array_equal(shifted[2], degrees)
        self.assertEqual(shifted[3], prior)

        # An exactly repeated sparse pair is also possible after no movement;
        # it must still produce a finite, positive moderated uncertainty.
        repeated_m2 = m2.copy()
        repeated_m2[0, 0] = 0.0
        repeated = _reward_uncertainty(counts, means, repeated_m2)
        self.assertTrue(np.all(np.isfinite(repeated[1])))
        self.assertGreater(repeated[1][0, 0], 0.0)

    def test_duplicated_chains_do_not_create_more_window_evidence(self):
        term = SimpleNamespace(name="group", dimension=2, levels=1,
                               design=np.eye(2)[None], level_factors=((0,),))
        compiled = SimpleNamespace(terms=(term,))
        original = LocalController(compiled, 2, seed=83)
        duplicated = LocalController(compiled, 4, seed=83)
        individual = [LocalController(compiled, 1, seed=83) for _ in range(2)]
        rng = np.random.default_rng(179)

        def score(controller, trace, rows_per_chain_step, window):
            record = controller.terms[0]
            controller.sweeps = len(trace)
            controller.completed_windows = window
            record["trace"] = list(trace)
            record["rows"][:] = len(trace) * controller.chains * rows_per_chain_step
            controller._score_window(term, record)
            return controller._allocation(record)

        for windows, persistence in enumerate((0.0, 0.6, 0.9), start=1):
            trace = rng.normal(size=(64, 2, 1, 2))
            for time in range(1, len(trace)):
                trace[time] += persistence * trace[time - 1]
            allocation = score(original, trace, rows_per_chain_step=windows, window=windows)
            cloned_allocation = score(duplicated, np.repeat(trace, 2, axis=1),
                                      rows_per_chain_step=windows, window=windows)
            a, b = original.terms[0], duplicated.terms[0]

            # Evaluate each original chain separately in the SAME feature
            # coordinates. Their average checks that grouping uncertainty
            # changes no reward mean; no copy of the reward formula is needed.
            for chain, controller in enumerate(individual):
                record = controller.terms[0]
                for name in ("centers", "choleskies", "feature_variance"):
                    record[name] = a[name].copy()
                score(controller, trace[:, chain:chain + 1],
                      rows_per_chain_step=windows, window=windows)
            expected_mean = np.mean([
                np.log(controller.terms[0]["scores"][0, 0]) for controller in individual
            ])
            self.assertAlmostEqual(np.log(a["scores"][0, 0]), expected_mean, places=12)
            self.assertEqual(a["visits"][0, 0], windows)
            for name in ("visits", "scores", "current_scores"):
                np.testing.assert_allclose(a[name], b[name], rtol=1e-12, atol=1e-12)

            np.testing.assert_allclose(a["uncertainty"], b["uncertainty"],
                                       rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(allocation, cloned_allocation)

        observations = original.terms[0]["reward_observations"]
        self.assertEqual(len(observations), windows)
        self.assertGreater(np.var([rewards[0] for _, _, rewards in observations]), 0.0)
        self.assertGreater(original.terms[0]["uncertainty"][0, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
