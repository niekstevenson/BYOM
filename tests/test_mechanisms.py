"""Selection rewards and exact continuation across an adaptation window."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from LMM import graph_sampler
from LMM.graph_checkpoint import load_record, record_digest
from LMM.graph_guidance import GuideController
from LMM.graph_quadratic import QuadraticGuide
from LMM.graph_selection import LocalController
from LMM.tests.helpers import model_and_calls


class MechanismTests(unittest.TestCase):
    def test_guide_must_predict_future_pairs_before_promotion(self):
        compiled = SimpleNamespace(factor_count=1, response_dimension=1)
        guide = QuadraticGuide(np.zeros((1, 1)), np.zeros((1, 1)),
                               np.full((1, 1, 1), 9.0))
        controller = GuideController(compiled, guide, 2, seed=19)

        def observe(points):
            # One deterministic likelihood with different curvature on either
            # side of zero. No likelihood oracle is invoked by this check.
            for pair in np.asarray(points).reshape(-1, 2):
                old = pair[:, None, None]
                new = old + 0.125
                left = -0.5 * np.where(old[..., 0] < 0, 1.0, 9.0) * old[..., 0] ** 2
                right = -0.5 * np.where(new[..., 0] < 0, 1.0, 9.0) * new[..., 0] ** 2
                controller.observe(np.array([0]), old, new, left, right)

        observe(np.linspace(-3.0, -1.0, 256))
        first = controller.update(compiled, None, None, None, 64)
        self.assertEqual(sum(controller.accepted), 0)
        self.assertTrue(controller.pending_ready[0])
        self.assertEqual(controller.prospective_rows[0], 0)
        np.testing.assert_array_equal(first.precisions, guide.precisions)

        # The new chart fits the negative training region perfectly, but fails
        # on later positive proposals. Its training rows cannot rescue it.
        observe(np.linspace(1.0, 3.0, 512))
        second = controller.update(compiled, None, None, None, 128)
        self.assertEqual(sum(controller.accepted), 0)
        self.assertGreater(controller.prospective_rows[0], 0)
        np.testing.assert_array_equal(second.precisions, guide.precisions)
        archive = controller.archive_predictors[0, :controller.archive_count[0]]
        self.assertTrue(np.any(archive[:, 0, 0] < 0.0))
        self.assertTrue(np.any(archive[:, 0, 0] > 0.0))
        self.assertTrue(np.all(controller._pairs(0)[0][:, 0, 0] > 0.0))

    def test_reflections_do_not_win_through_large_jumps(self):
        def window_reward(trace):
            sweeps, chains, dimension = trace.shape
            term = SimpleNamespace(name="group", dimension=dimension, levels=1,
                                   design=np.eye(dimension)[None], level_factors=((0,),))
            controller = LocalController(SimpleNamespace(terms=(term,)), chains, seed=73)
            controller.sweeps = sweeps
            controller.completed_windows = 1
            record = controller.terms[0]
            record["trace"] = list(trace[:, :, None, :])
            record["rows"].fill(sweeps * chains)
            controller._score_window(term, record)
            return np.exp(record["reward_observations"][-1][2][0])

        rng = np.random.default_rng(73)
        independent = rng.normal(size=(64, 4, 3))
        reflected = np.repeat(independent[:1], 64, axis=0)
        reflected[1::2] *= -1
        self.assertGreater(window_reward(independent), 0.05)
        self.assertLess(window_reward(reflected), 1e-8)

    def test_controller_checkpoint_midwindow_and_rows(self):
        model, calls, _ = model_and_calls()
        settings = dict(
            chains=2,
            warmup=144,
            population_sweeps=0,
            adaptation="warmup",
            workers=1,
            seed=39,
            checkpoint_every=32,
        )
        original = graph_sampler._checkpoint

        class Stop(Exception):
            pass

        def checkpoint(path, **record):
            original(path, **record)
            if record["phase"] == "warmup" and record["warmup_completed"] == 96:
                raise Stop()

        with tempfile.TemporaryDirectory() as folder:
            full, split = Path(folder) / "full.npz", Path(folder) / "split.npz"
            reference = graph_sampler.sample_mcmc(model, 8, checkpoint=full, **settings)
            self.assertEqual(
                reference.cost.factor_rows, sum(c["factor_rows"] for c in calls)
            )
            with (
                patch.object(graph_sampler, "_checkpoint", checkpoint),
                self.assertRaises(Stop),
            ):
                graph_sampler.sample_mcmc(model, 8, checkpoint=split, **settings)
            resumed = graph_sampler.sample_mcmc(
                model, 8, checkpoint=split, resume=True, **settings
            )
            a, b = load_record(full), load_record(split)
            for name in (
                "state",
                "draws",
                "rng_states",
                "quadratic_guide",
                "mechanisms",
                "term_scales",
            ):
                self.assertEqual(
                    record_digest({"x": a[name]}), record_digest({"x": b[name]}), name
                )
            self.assertEqual(resumed.cost.factor_rows - reference.cost.factor_rows, 8)
            self.assertTrue(reference.mechanism_diagnostics["local"]["frozen"])
            self.assertGreater(
                sum(reference.mechanism_diagnostics["guidance"]["paid_pair_rows"]), 0
            )

    def test_online_continuation_keeps_learning_after_retention_starts(self):
        model, calls, _ = model_and_calls()
        settings = dict(chains=2, warmup=80, population_sweeps=0,
                        adaptation="online", workers=1, seed=39,
                        checkpoint_every=16)
        with tempfile.TemporaryDirectory() as folder:
            full, split = Path(folder) / "full.npz", Path(folder) / "split.npz"
            reference = graph_sampler.sample_mcmc(model, 192, checkpoint=full, **settings)
            self.assertEqual(reference.cost.factor_rows, sum(c["factor_rows"] for c in calls))
            prefix = graph_sampler.sample_mcmc(model, 96, checkpoint=split, **settings)
            resumed = graph_sampler.sample_mcmc(model, 192, checkpoint=split,
                                              resume=True, **settings)
            a, b = load_record(full), load_record(split)
            for name in ("state", "draws", "rng_states", "quadratic_guide", "mechanisms",
                         "term_scales", "fixed_scales", "transport_tuning",
                         "scale_probabilities", "scale_history"):
                self.assertEqual(record_digest({"x": a[name]}),
                                 record_digest({"x": b[name]}), name)
            self.assertEqual(resumed.cost.factor_rows - reference.cost.factor_rows, 8)
            local = reference.mechanism_diagnostics["local"]
            self.assertFalse(local["frozen"])
            self.assertGreater(local["windows"], prefix.mechanism_diagnostics["local"]["windows"])
            self.assertTrue(any(event["stage"] == "production" for event in local["history"]))
            self.assertTrue(any(event["stage"] == "production" for event in
                                reference.mechanism_diagnostics["guidance"]["events"]))


if __name__ == "__main__":
    unittest.main()
