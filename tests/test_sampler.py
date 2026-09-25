"""Target, cache, cost and continuation checks for the single production sampler."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import multivariate_t

from LMM import graph_sampler
from LMM.graph_checkpoint import load_record, record_digest
from LMM.graph_collapsed import _collapsed_prior, _leave_one_out
from LMM.tests.helpers import _gaussian_model, model_and_calls


def untimed(value):
    if isinstance(value, dict):
        return {k: untimed(v) for k, v in value.items() if "seconds" not in k}
    if isinstance(value, (list, tuple)):
        return [untimed(v) for v in value]
    return value


class SamplerTests(unittest.TestCase):
    def test_midpoint_guide_refresh_cost_and_resume(self):
        model, _, _ = _gaussian_model()
        settings = dict(
            chains=2,
            warmup=4,
            population_sweeps=0,
            refresh_guide=True,
            seed=392,
            workers=1,
            checkpoint_every=2,
        )
        baseline = graph_sampler.sample_mcmc(
            model, 4, **{**settings, "refresh_guide": False}
        )
        original = graph_sampler._checkpoint
        boundary = [2]

        class Stop(Exception):
            pass

        def checkpoint(path, **record):
            original(path, **record)
            if (
                record["phase"] == "warmup"
                and record["warmup_completed"] == boundary[0]
            ):
                raise Stop()

        with tempfile.TemporaryDirectory() as folder:
            full, split = Path(folder) / "full.npz", Path(folder) / "split.npz"
            reference = graph_sampler.sample_mcmc(model, 4, checkpoint=full, **settings)
            # Two charts, two response coordinates, three factors: 48 paid rows.
            self.assertEqual(
                reference.stage_cost["construction"].factor_rows
                - baseline.stage_cost["construction"].factor_rows,
                2 * 2 * 2**2 * 3,
            )
            guide_records = []
            for completed, resume in ((2, False), (4, True)):
                boundary[0] = completed
                with (
                    patch.object(graph_sampler, "_checkpoint", checkpoint),
                    self.assertRaises(Stop),
                ):
                    graph_sampler.sample_mcmc(
                        model, 4, checkpoint=split, resume=resume, **settings
                    )
                guide_records.append(load_record(split)["quadratic_guide"])
            self.assertNotEqual(
                record_digest(guide_records[0]), record_digest(guide_records[1])
            )
            resumed = graph_sampler.sample_mcmc(
                model, 4, checkpoint=split, resume=True, **settings
            )
            a, b = load_record(full), load_record(split)
            for field in (
                "state", "draws", "rng_states", "quadratic_guide",
                "transport_tuning", "fixed_scales", "term_scales",
            ):
                self.assertEqual(
                    record_digest({"x": untimed(a[field])}),
                    record_digest({"x": untimed(b[field])}),
                    field,
                )
            self.assertEqual(resumed.cost.factor_rows - reference.cost.factor_rows, 12)
            with self.assertRaisesRegex(ValueError, "settings do not match"):
                graph_sampler.sample_mcmc(
                    model, 4, checkpoint=split, resume=True,
                    **{**settings, "refresh_guide": False},
                )

    def test_standalone_import(self):
        code = """import sys
class BlockFramework:
    def find_spec(self, fullname, *args):
        if fullname == 'framework' or fullname.startswith('framework.'):
            raise AssertionError('LMM imported framework')
sys.meta_path.insert(0, BlockFramework())
import LMM
from LMM.diagnostics import diagnose
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_collapsed_hw_predictive_density(self):
        rng = np.random.default_rng(930)
        effects = rng.normal(size=(5, 3))
        auxiliary = np.array([0.4, 1.2, 2.1])
        nu = 3.7
        chol = _leave_one_out(effects, 2, auxiliary, nu)
        scatter = np.diag(2 * nu / auxiliary) + np.delete(
            effects, 2, axis=0
        ).T @ np.delete(effects, 2, axis=0)
        np.testing.assert_allclose(chol @ chol.T, scatter, atol=1e-14)
        df = nu + len(effects) - 1
        value = _collapsed_prior(chol, df)
        x, y = rng.normal(size=(2, 3))
        reference = multivariate_t(shape=scatter / df, df=df)
        self.assertAlmostEqual(
            value(y) - value(x), reference.logpdf(y) - reference.logpdf(x), places=13
        )

    def test_construction_warmup_and_production_resume_cache_and_cost(self):
        model, calls, targets = model_and_calls()
        settings = dict(
            chains=4,
            warmup=24,
            population_sweeps=None,
            seed=392,
            store_predictors=True,
            workers=1,
            checkpoint_every=8,
        )
        original = graph_sampler._checkpoint

        class Stop(Exception):
            pass

        boundary = ["construction", 25]

        def checkpoint(path, **record):
            original(path, **record)
            value = (
                record["discovery"]["sweeps"]
                if record["phase"] == "construction"
                else record["warmup_completed"]
                if record["phase"] == "warmup"
                else record["draws"]["fixed"].shape[1]
            )
            if record["phase"] == boundary[0] and value == boundary[1]:
                raise Stop()

        with tempfile.TemporaryDirectory() as folder:
            full, split = Path(folder) / "full.npz", Path(folder) / "split.npz"
            reference = graph_sampler.sample_mcmc(
                model, 10, checkpoint=full, **settings
            )
            for phase, iteration, resume in [
                ("construction", 25, False),
                ("warmup", 8, True),
                ("production", 8, True),
            ]:
                boundary[:] = [phase, iteration]
                with (
                    patch.object(graph_sampler, "_checkpoint", checkpoint),
                    self.assertRaises(Stop),
                ):
                    graph_sampler.sample_mcmc(
                        model, 10, checkpoint=split, resume=resume, **settings
                    )
            resumed = graph_sampler.sample_mcmc(
                model, 10, checkpoint=split, resume=True, **settings
            )
            a, b = load_record(full), load_record(split)
            for field in (
                "state",
                "draws",
                "rng_states",
                "quadratic_guide",
                "discovery",
                "transport_tuning",
                "fixed_scales",
                "term_scales",
                "scale_probabilities",
            ):
                self.assertEqual(
                    record_digest({"x": untimed(a[field])}),
                    record_digest({"x": untimed(b[field])}),
                    field,
                )
            self.assertEqual(
                resumed.cost.factor_rows - reference.cost.factor_rows, (64 + 4 + 4) * 4
            )
            self.assertTrue(reference.discovery_diagnostics["stability"]["stopped"])
            expected = (
                -0.5 * np.sum((reference.predictor_draws - targets) ** 2, axis=-1)
                - 0.025 * (reference.predictor_draws[..., 0] - targets[:, 0]) ** 4
            )
            np.testing.assert_array_equal(reference.factor_log_likelihood, expected)
            for family in ("factor", "evaluator", "kernel", "stage"):
                self.assertEqual(
                    sum(
                        c.factor_rows
                        for c in getattr(resumed, f"{family}_cost").values()
                    ),
                    resumed.cost.factor_rows,
                )
            json.dumps(reference.discovery_diagnostics)
            # A changed callback with the same declared identity must fail the paid cache check.
            from dataclasses import replace

            original_likelihood = model.evaluators[0].log_likelihood
            changed = replace(
                model,
                evaluators=(
                    replace(
                        model.evaluators[0],
                        log_likelihood=lambda i, x: original_likelihood(i, x) + 0.01,
                    ),
                ),
            )
            with self.assertRaisesRegex(ValueError, "likelihood cache"):
                graph_sampler.sample_mcmc(
                    changed, 10, checkpoint=split, resume=True, **settings
                )
        self.assertGreater(
            sum(c["factor_rows"] for c in calls), reference.cost.factor_rows
        )


if __name__ == "__main__":
    unittest.main()
