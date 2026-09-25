"""Selection rewards and exact continuation across an adaptation window."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from LMM import graph_sampler
from LMM.graph_checkpoint import load_record, record_digest
from LMM.graph_selection import _mixing_rate
from LMM.tests.helpers import model_and_calls


class MechanismTests(unittest.TestCase):
    def test_reflections_do_not_win_through_large_jumps(self):
        rng = np.random.default_rng(73)
        independent = rng.normal(size=(64, 4, 3))
        reflected = np.repeat(independent[:1], 64, axis=0)
        reflected[1::2] *= -1
        self.assertGreater(_mixing_rate(independent), 0.05)
        self.assertLess(_mixing_rate(reflected), 1e-8)

    def test_controller_checkpoint_midwindow_and_rows(self):
        model, calls, _ = model_and_calls()
        settings = dict(
            chains=2,
            warmup=144,
            population_sweeps=0,
            adapt_mechanisms="warmup",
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
                        adapt_mechanisms=True, workers=1, seed=39,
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
