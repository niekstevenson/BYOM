from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from LMM import (
    FactorEvaluator,
    FactorGraphModel,
    FactorGraphScorer,
    FixedBlock,
    HuangWandModel,
    LikelihoodFactor,
    RandomEffectTerm,
    Site,
    compile_factor_graph,
    sample_mcmc,
)


@dataclass(frozen=True)
class _DigestLikelihood:
    data: np.ndarray
    scale: float = 1.0

    def __call__(self, parameters: np.ndarray) -> np.ndarray:
        return -self.scale * np.sum(np.square(parameters - self.data), axis=1)


from LMM.formula import factor_graph_from_formula
from LMM.graph_density import graph_density
from LMM.graph_kernel import (
    GraphState,
    initialize,
    update_covariances,
)


def _crossed_model(
    *, flat: bool = False, callbacks: list[int] | None = None
) -> FactorGraphModel:
    observations = np.asarray([0.1, -0.2, 0.4, 0.3])

    def evaluate(indices: np.ndarray, predictors: np.ndarray) -> np.ndarray:
        if callbacks is not None:
            callbacks.append(len(indices))
        if flat:
            return np.zeros(len(indices))
        return -0.5 * np.square(observations[indices] - predictors[:, 0])

    factors = tuple(
        LikelihoodFactor(f"f{index}", "observations", index, index + 1)
        for index in range(4)
    )
    design = np.ones((4, 1, 1))
    return FactorGraphModel(
        response_names=("location",),
        factors=factors,
        evaluators=(FactorEvaluator("observations", evaluate),),
        fixed_blocks=(
            FixedBlock(
                "fixed",
                ("intercept",),
                design,
                np.zeros(1),
                np.eye(1),
                0.25,
            ),
        ),
        random_effect_terms=(
            RandomEffectTerm(
                "A",
                ("a0", "a1"),
                ("intercept",),
                (0, 0, 1, 1),
                design,
            ),
            RandomEffectTerm(
                "B",
                ("b0", "b1", "b2"),
                ("intercept",),
                (0, 1, 1, 2),
                design,
            ),
        ),
        target_id="tiny-crossed-v1",
    )


class FactorGraphTests(unittest.TestCase):
    def test_same_factor_candidates_are_contiguous_and_panel_is_preserved(self):
        calls = []

        def evaluate(indices, predictors):
            calls.append((indices.copy(), predictors.copy()))
            return 100 * indices + predictors[:, 0]

        model = compile_factor_graph(
            FactorGraphModel(
                response_names=("x",),
                factors=(
                    LikelihoodFactor("first", "shared", 7),
                    LikelihoodFactor("second", "shared", 2),
                ),
                evaluators=(FactorEvaluator("shared", evaluate),),
            )
        )
        panel = np.array([[[10.0], [20.0]], [[11.0], [21.0]], [[12.0], [22.0]]])
        scorer = FactorGraphScorer(model)
        values = scorer.score_factors(
            np.array([1, 0]),
            panel,
            kernel="packing",
            stage="test",
        )
        np.testing.assert_array_equal(calls[0][0], [2, 2, 2, 7, 7, 7])
        np.testing.assert_array_equal(calls[0][1][:, 0], [10, 11, 12, 20, 21, 22])
        np.testing.assert_array_equal(values, [[210, 720], [211, 721], [212, 722]])
        self.assertEqual(scorer.cost.factor_rows, 6)
        self.assertEqual(scorer.cost.physical_callbacks, 1)

    def test_crossed_predictor_and_grouped_cost(self) -> None:
        compiled = compile_factor_graph(_crossed_model())
        fixed = np.asarray([[0.5], [-0.25]])
        effects = np.asarray(
            [
                [1.0, 2.0, 10.0, 20.0, 30.0],
                [-1.0, -2.0, -10.0, -20.0, -30.0],
            ]
        )
        predictors = compiled.build_predictors(fixed, effects)
        expected = np.asarray(
            [
                [11.5, 21.5, 22.5, 32.5],
                [-11.25, -21.25, -22.25, -32.25],
            ]
        )
        np.testing.assert_allclose(predictors[:, :, 0], expected)

        scorer = FactorGraphScorer(compiled)
        scores = scorer.score_factors(
            np.arange(4), predictors, kernel="test", stage="test"
        )
        self.assertEqual(scores.shape, (2, 4))
        self.assertEqual(scorer.cost.factor_rows, 8)
        self.assertEqual(scorer.cost.observation_rows, 20)
        self.assertEqual(scorer.cost.physical_callbacks, 1)
        self.assertEqual(scorer.cost.logical_factor_calls, 4)
        self.assertEqual(scorer.cost.same_factor_grouped_rows, 8)
        self.assertEqual(
            sum(item.physical_callbacks for item in scorer.cost_by_factor.values()),
            scorer.cost.physical_callbacks,
        )
        self.assertEqual(scorer.cost_by_factor["f0"].physical_callbacks, 1)

    def test_covariance_families_do_not_touch_likelihood_cache(self) -> None:
        compiled = compile_factor_graph(_crossed_model())
        scorer = FactorGraphScorer(compiled)
        rngs = tuple(np.random.default_rng(seed) for seed in (21, 22))
        state = initialize(compiled, scorer, rngs)
        before = scorer.cost
        updated = update_covariances(compiled, state, rngs, scans=2)
        self.assertEqual(scorer.cost, before)
        self.assertTrue(np.array_equal(updated.predictors, state.predictors))
        self.assertTrue(
            np.array_equal(updated.factor_log_likelihood, state.factor_log_likelihood)
        )
        for term in compiled.terms:
            for chain in range(2):
                packed = updated.covariance_parameters[chain, term.covariance_slice]
                self.assertTrue(np.all(np.isfinite(packed)))

    def test_unary_compilation_has_same_target_density(self) -> None:
        sites = (
            Site(
                "s0",
                lambda rows: -0.5 * np.sum(np.square(rows), axis=1),
                observation_count=3,
            ),
            Site(
                "s1",
                lambda rows: -0.5 * np.sum(np.square(rows - 0.5), axis=1),
                observation_count=5,
            ),
        )
        model = HuangWandModel(
            sites,
            ("x", "y"),
            np.asarray([0.2, -0.1]),
            np.asarray([[1.5, 0.2], [0.2, 0.8]]),
            huang_wand_scale=np.asarray([1.2, 0.7]),
        )
        compiled = compile_factor_graph(model)
        np.testing.assert_array_equal(
            compiled.factor_observation_counts, np.asarray([3, 5])
        )
        scorer = FactorGraphScorer(compiled)
        state = initialize(compiled, scorer, (np.random.default_rng(31),))
        density = graph_density(compiled, state).total[0]
        theta = np.concatenate((state.fixed_values[0], state.covariance_parameters[0]))
        cholesky = model.geometry.unpack(theta)[2]
        deviations = compiled.effect_view(state.effect_values, "site")[0]
        standardized = solve_triangular(
            cholesky, deviations.T, lower=True, check_finite=False
        ).T
        levels, dimension = deviations.shape
        local_prior = -0.5 * np.sum(np.square(standardized)) - levels * (
            0.5 * dimension * np.log(2.0 * np.pi) + np.log(np.diag(cholesky)).sum()
        )
        unary_reference = (
            model.prior.logpdf(theta) + local_prior + state.factor_log_likelihood.sum()
        )
        self.assertAlmostEqual(density, unary_reference, places=11)

        invalid = GraphState(
            state.fixed_values,
            state.effect_values,
            state.covariance_parameters,
            np.zeros((1, compiled.factor_count, compiled.response_count + 1)),
            state.factor_log_likelihood,
        )
        with self.assertRaisesRegex(ValueError, "predictor dimensions"):
            graph_density(compiled, invalid)

    def test_formula_term_aware_categorical_columns(self) -> None:
        base = _crossed_model(flat=True)
        data = {
            "a": np.asarray(["A", "B", "A", "B"]),
            "b": np.asarray(["C", "C", "D", "D"]),
            "x": np.arange(4.0),
        }

        def names(formula: str) -> tuple[str, ...]:
            graph = factor_graph_from_formula(
                formula,
                data,
                factors=base.factors,
                evaluators=base.evaluators,
            )
            return graph.fixed_blocks[0].coefficient_names

        self.assertEqual(names("eta ~ a:x"), ("(Intercept)", "a[A]:x", "a[B]:x"))
        self.assertEqual(names("eta ~ 0 + a + b"), ("a[A]", "a[B]", "b[T.D]"))
        self.assertEqual(
            names("eta ~ a:x + x"),
            names("eta ~ x + a:x"),
        )

    def test_formula_wires_only_exact_crossed_structure(self) -> None:
        base = _crossed_model(flat=True)
        graph = factor_graph_from_formula(
            "eta ~ x + z + w + (1 + x | participant) + (1 + x | item)",
            {
                "x": np.asarray([0.0, 1.0, 0.0, 1.0]),
                "z": np.asarray([1.0, 2.0, 3.0, 4.0]),
                "w": np.asarray([2.0, 3.0, 5.0, 7.0]),
                "participant": np.asarray(["p0", "p0", "p1", "p1"]),
                "item": np.asarray(["i0", "i1", "i0", "i1"]),
            },
            factors=base.factors,
            evaluators=base.evaluators,
        )
        self.assertEqual(
            [block.coefficient_names for block in graph.fixed_blocks],
            [("(Intercept)", "x"), ("z", "w")],
        )
        self.assertEqual(len(graph.centered_associations), 3)
        for association in graph.centered_associations[:2]:
            np.testing.assert_array_equal(association.coefficient_map, np.eye(2))
        # Both previously unmatched columns fit participant-specific lines at
        # x=0,1; the item design cannot represent their between-participant change.
        self.assertEqual(
            graph.centered_associations[2].coefficient_map.shape, (2, 2, 2)
        )
        self.assertEqual(len(graph.invariant_shifts), 2)
        compile_factor_graph(graph)

        partial = factor_graph_from_formula(
            "eta ~ x + (1 + x | participant) + (1 + x | item)",
            {
                "x": np.asarray([0.0, 1.0, 0.0, 1.0]),
                "participant": np.asarray(["p0", "p0", "p1", "p1"]),
                "item": np.asarray(["i0", None, "i0", "i1"], dtype=object),
            },
            factors=base.factors,
            evaluators=base.evaluators,
        )
        self.assertFalse(partial.invariant_shifts)
        self.assertEqual(len(partial.centered_associations), 1)
        compile_factor_graph(partial)

        matching_partial = factor_graph_from_formula(
            "eta ~ 1 + (1 | participant) + (1 | item)",
            {
                "participant": np.asarray(["p0", None, "p1", "p1"], dtype=object),
                "item": np.asarray(["i0", None, "i0", "i1"], dtype=object),
            },
            factors=base.factors,
            evaluators=base.evaluators,
        )
        self.assertEqual(len(matching_partial.invariant_shifts), 1)
        compile_factor_graph(matching_partial)

        outside = factor_graph_from_formula(
            "eta ~ x + z + w + tiny + (1 + x | participant) + (1 + x | item)",
            {
                "x": np.tile([0.0, 1.0, 2.0], 2),
                "z": np.repeat([2.0, -1.0], 3),
                "w": np.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                "tiny": np.asarray([0.0, 0.0, 1e-20, 0.0, 0.0, 0.0]),
                "participant": np.repeat(["p0", "p1"], 3),
                "item": np.tile(["i0", "i1", "i2"], 2),
            },
            factors=tuple(
                LikelihoodFactor(f"f{i}", "observations", i) for i in range(6)
            ),
            evaluators=base.evaluators,
        )
        self.assertEqual(
            [block.coefficient_names for block in outside.fixed_blocks],
            [("(Intercept)", "x"), ("z",), ("w", "tiny")],
        )
        compiled = compile_factor_graph(outside)
        self.assertFalse(
            any(item.fixed_index == 2 for item in compiled.centered_associations)
        )
        # Unlike the old saturated four-cell fixture, this w is outside even
        # the combined random-effect span. Its tiny rescaling must also fail.
        random_design = np.stack(
            [
                compiled.build_predictors(
                    np.zeros(compiled.fixed_dimension), row
                ).ravel()
                for row in np.eye(compiled.effect_dimension)
            ],
            axis=1,
        )
        self.assertEqual(
            np.linalg.matrix_rank(
                np.column_stack(
                    (random_design, outside.fixed_blocks[2].design[:, 0, 0])
                )
            ),
            np.linalg.matrix_rank(random_design) + 1,
        )

        partial_covariate = factor_graph_from_formula(
            "eta ~ 0 + z + (1 | group)",
            {
                "z": np.asarray([2.0, 2.0, 0.0, -1.0]),
                "group": np.asarray(["a", "a", None, "b"], dtype=object),
            },
            factors=base.factors,
            evaluators=base.evaluators,
        )
        self.assertEqual(len(partial_covariate.centered_associations), 1)
        np.testing.assert_allclose(
            partial_covariate.centered_associations[0].coefficient_map[:, 0, 0],
            [2.0, -1.0],
        )
        compile_factor_graph(partial_covariate)

    def test_formula_wires_two_level_nesting(self) -> None:
        base = _crossed_model(flat=True)
        data = {
            "x": np.asarray([0.0, 1.0, 0.0, 1.0]),
            "z": np.asarray([1.0, 2.0, 3.0, 4.0]),
            "school": np.asarray(["s0", "s0", "s1", "s1"]),
            "classroom": np.asarray(["c0", "c1", "c2", "c3"]),
        }
        graph = factor_graph_from_formula(
            "eta ~ x + z + (1 + x | school/classroom)",
            data,
            factors=base.factors,
            evaluators=base.evaluators,
        )
        self.assertEqual(
            [block.coefficient_names for block in graph.fixed_blocks],
            [("(Intercept)", "x"), ("z",)],
        )
        self.assertEqual(len(graph.random_effect_terms), 2)
        self.assertFalse(graph.invariant_shifts)
        compile_factor_graph(graph)
        sampled = sample_mcmc(
            graph, 1, chains=1, warmup=0, population_sweeps=0, seed=73
        )
        self.assertEqual(len(sampled.term_acceptance), 2)
        self.assertTrue(
            all(draws.dimension == 2 for draws in sampled.hierarchy_draws.values())
        )

        independent = factor_graph_from_formula(
            "eta ~ x + z + (1 + x || school/classroom)",
            data,
            factors=base.factors,
            evaluators=base.evaluators,
        )
        self.assertEqual(len(independent.random_effect_terms), 4)
        compile_factor_graph(independent)

    def test_formula_recognizes_pandas_na_group_membership(self) -> None:
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas is not installed")
        base = _crossed_model(flat=True)
        graph = factor_graph_from_formula(
            "eta ~ 1 + (1 | participant)",
            {
                "participant": np.asarray(
                    pd.array(["p0", pd.NA, "p1", "p1"], dtype="string")
                )
            },
            factors=base.factors,
            evaluators=base.evaluators,
        )
        self.assertEqual(graph.random_effect_terms[0].factor_levels[1], None)
        self.assertFalse(graph.centered_associations)
        compile_factor_graph(graph)

    def test_formula_jointly_blocks_fixed_only_response_channels(self) -> None:
        factors = tuple(
            LikelihoodFactor(f"f{index}", "joint", index) for index in range(4)
        )

        def evaluate(_indices: np.ndarray, predictors: np.ndarray) -> np.ndarray:
            return -np.logaddexp(0.0, -predictors[:, 0]) - 0.5 * np.square(
                predictors[:, 1]
            )

        graph = factor_graph_from_formula(
            {"mean": "~ x", "scale": "~ z"},
            {
                "x": np.asarray([1.0, 2.0, 3.0, 4.0]),
                "z": np.asarray([2.0, 3.0, 4.0, 5.0]),
            },
            factors=factors,
            evaluators=(FactorEvaluator("joint", evaluate),),
            target_id="fixed-only-multiresponse-v1",
        )
        self.assertEqual(len(graph.fixed_blocks), 1)
        self.assertEqual(
            graph.fixed_blocks[0].coefficient_names,
            ("mean:(Intercept)", "mean:x", "scale:(Intercept)", "scale:z"),
        )
        result = sample_mcmc(graph, 1, chains=2, warmup=0, population_sweeps=0, seed=75)
        self.assertEqual(result.stage_cost["production"].factor_rows, 2 * 4)
        self.assertEqual(
            result.stage_cost["construction"].factor_rows, 2 * 4 * 2 * 2**2
        )
        self.assertEqual(result.factor_log_likelihood.shape, (2, 1, 4))


if __name__ == "__main__":
    unittest.main()
