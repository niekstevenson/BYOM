"""Standalone, exactly corrected MCMC with shared population construction."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.special import expit

from .factor_graph import (
    CompiledFactorGraph,
    FactorGraphModel,
    FactorGraphScorer,
    GraphLikelihoodCost,
    compile_factor_graph,
)
from .graph_checkpoint import load_record, record_digest, save_record
from .graph_collapsed import collapsed_random_term
from .graph_discovery import population_size, population_sweep, reduce_population
from .graph_hamiltonian import surrogate_hamiltonian_update
from .graph_guidance import GuideController
from .graph_kernel import (
    FixedBlockStats,
    GraphState,
    RandomTermStats,
    _validate_state,
    fixed_block_pcn,
    initialize,
)
from .graph_quadratic import MixtureGuide, QuadraticGuide, fit_quadratic
from .graph_result import (
    AcceptanceSummary,
    GraphMCMCResult,
    StructuralMovementSummary,
    TermHierarchyDraws,
)
from .graph_selection import LocalController
from .graph_stability import (
    diagnostics as discovery_report,
)
from .graph_stability import (
    initial as stability_initial,
)
from .graph_stability import (
    observe as stability_observe,
)
from .graph_structure import centered_association_update, invariant_shift_update
from .graph_transport import scale_selection_probabilities, surrogate_scale_update
from .model import HuangWandModel

Array = np.ndarray
_CHECKPOINT_SCHEMA = 4


@dataclass
class _SweepStats:
    fixed_blocks: tuple[FixedBlockStats, ...]
    random_terms: tuple[RandomTermStats, ...]
    structural: tuple[tuple[str, float, float], ...]


def _spawn_rngs(seed: int, chains: int) -> tuple[np.random.Generator, ...]:
    sequence = np.random.SeedSequence(int(seed))
    return tuple(np.random.default_rng(child) for child in sequence.spawn(chains))


def _restore_rngs(
    states: Sequence[Mapping[str, Any]],
) -> tuple[np.random.Generator, ...]:
    output: list[np.random.Generator] = []
    for state in states:
        kind = state.get("bit_generator")
        constructor = getattr(np.random, str(kind), None)
        if constructor is None:
            raise ValueError(f"unsupported NumPy bit generator {kind!r}")
        bit_generator = constructor()
        bit_generator.state = dict(state)
        output.append(np.random.Generator(bit_generator))
    return tuple(output)


def _adapt_scale(value: Array, rate: Array, target: float, step: float) -> Array:
    clipped = np.clip(np.asarray(value, dtype=float), 1e-12, 1.0 - 1e-12)
    log_odds = np.log(clipped) - np.log1p(-clipped)
    return np.asarray(expit(log_odds + step * (rate - target)), dtype=float)


def _adapt_proposal_scales(stats, fixed, terms, step, controller=None, methods=None):
    for item in stats.fixed_blocks:
        fixed[item.name] = float(
            _adapt_scale(np.asarray([fixed[item.name]]),
                         np.asarray([np.mean(item.accepted)]), 0.35, step)[0]
        )
    for item in stats.random_terms:
        adapted = _adapt_scale(
            terms[item.name], np.mean(item.accepted, axis=0), 0.35,
            step if controller is None else controller.scale_gain(item.name),
        )
        terms[item.name] = (
            adapted if methods is None else
            np.where(methods[item.name] == 0, adapted, terms[item.name])
        )


def _append_scale_history(compiled, state, history):
    history.append(np.concatenate([
        state.covariance_parameters[:, term.covariance_slice][:, :term.dimension]
        for term in compiled.terms
    ], axis=1))


def _scale_probabilities(compiled, history):
    if not history:
        return {}
    cloud, offset, probabilities = np.stack(history, axis=1), 0, {}
    for term in compiled.terms:
        probabilities[term.name] = scale_selection_probabilities(
            cloud[:, :, offset:offset + term.dimension]
        )
        offset += term.dimension
    return probabilities


def _initial_transport_tuning(compiled):
    output = {
        term.name: {
            f"{stage}_scalar_{metric}": 0
            for stage in ("warmup", "production")
            for metric in ("updates", "attempted", "accepted", "density_evaluations")
        }
        for term in compiled.terms
    }
    for values in output.values():
        values.update(
            {
                "step_size": 0.05,
                **{
                    f"{stage}_{metric}": 0
                    for stage in ("warmup", "production")
                    for metric in (
                        "updates",
                        "attempted",
                        "accepted",
                        "invalid",
                        "gradient_evaluations",
                        "scored",
                        "unsupported",
                    )
                },
                **{
                    f"{stage}_{metric}": 0.0
                    for stage in ("warmup", "production")
                    for metric in (
                        "log_scale_jump_sum",
                        "partial_correlation_jump_sum",
                        "energy_defect_abs_sum",
                        "proxy_acceptance_sum",
                        "residual_acceptance_sum",
                        "corrected_acceptance_sum",
                    )
                },
            }
        )
    return output


def _record_hamiltonian(tuning, stats, stage, adapt):
    tuning[f"{stage}_updates"] += 1
    tuning[f"{stage}_attempted"] += stats.accepted.size
    tuning[f"{stage}_accepted"] += int(np.count_nonzero(stats.accepted))
    tuning[f"{stage}_invalid"] += int(np.count_nonzero(stats.invalid))
    tuning[f"{stage}_gradient_evaluations"] += stats.gradient_evaluations
    tuning[f"{stage}_log_scale_jump_sum"] += float(np.sum(stats.squared_log_scale_jump))
    tuning[f"{stage}_partial_correlation_jump_sum"] += float(
        np.sum(stats.squared_partial_correlation_jump)
    )
    scored = np.isfinite(stats.energy_defect) & ~np.isnan(stats.residual_change)
    energy, residual = stats.energy_defect[scored], stats.residual_change[scored]
    tuning[f"{stage}_scored"] += int(np.count_nonzero(scored))
    tuning[f"{stage}_unsupported"] += int(np.count_nonzero(np.isneginf(residual)))
    tuning[f"{stage}_energy_defect_abs_sum"] += float(np.sum(abs(energy)))
    # These are descriptive probabilities for the same endpoint, not separate
    # accept/reject stages. Outside-support endpoints contribute zero.
    for label, ratio in (
        ("proxy", energy),
        ("residual", residual),
        ("corrected", energy + residual),
    ):
        tuning[f"{stage}_{label}_acceptance_sum"] += float(
            np.sum(np.exp(np.minimum(0.0, ratio)))
        )
    if adapt:
        gain = (tuning["warmup_updates"] + tuning["production_updates"]) ** -0.6
        tuning["step_size"] = float(
            np.clip(
                tuning["step_size"] * np.exp(gain * (np.mean(stats.accepted) - 0.65)),
                1e-5,
                0.5,
            )
        )


def _cost_map(record: Mapping[str, Any] | None) -> dict[str, GraphLikelihoodCost]:
    if record is None:
        return {}
    return {
        name: GraphLikelihoodCost.from_record(value) for name, value in record.items()
    }


def _merge_cost_maps(
    left: Mapping[str, GraphLikelihoodCost],
    right: Mapping[str, GraphLikelihoodCost],
) -> dict[str, GraphLikelihoodCost]:
    result: dict[str, GraphLikelihoodCost] = {}
    for name in sorted(set(left) | set(right)):
        if name in left and name in right:
            result[name] = left[name] + right[name]
        elif name in left:
            result[name] = left[name]
        else:
            result[name] = right[name]
    return result


def _cost_records(
    values: Mapping[str, GraphLikelihoodCost],
) -> dict[str, dict[str, int | float]]:
    return {name: value.to_record() for name, value in values.items()}


def _empty_movement(
    compiled: CompiledFactorGraph,
) -> dict[str, dict[str, Array]]:
    fixed = {
        block.name: {
            "accepted": np.zeros(1, dtype=np.int64),
            "attempted": np.zeros(1, dtype=np.int64),
            "jump_sum": np.zeros(1),
        }
        for block in compiled.fixed_blocks
    }
    terms = {
        term.name: {
            "accepted": np.zeros(term.levels, dtype=np.int64),
            "attempted": np.zeros(term.levels, dtype=np.int64),
            "jump_sum": np.zeros(term.levels),
        }
        for term in compiled.terms
    }
    structural_names = (
        *(f"covariance_transport:{term.name}" for term in compiled.terms),
        *(
            f"centered:{item.declaration.name}"
            for item in compiled.centered_associations
        ),
        *(f"shift:{item.declaration.name}" for item in compiled.invariant_shifts),
    )
    structural = {
        name: {
            "updates": np.zeros(1, dtype=np.int64),
            "jump_sum": np.zeros(1),
            "maximum_error": np.zeros(1),
        }
        for name in structural_names
    }
    return {
        "fixed": fixed,
        "terms": terms,
        "structural": structural,
    }


def _accumulate_movement(
    movement: dict[str, dict[str, dict[str, Array]]], stats: _SweepStats
) -> None:
    for item in stats.fixed_blocks:
        destination = movement["fixed"][item.name]
        destination["accepted"] += np.asarray([np.count_nonzero(item.accepted)])
        destination["attempted"] += np.asarray([item.accepted.size])
        destination["jump_sum"] += np.asarray(
            [np.sum(item.prior_standardized_squared_jump)]
        )
    for item in stats.random_terms:
        destination = movement["terms"][item.name]
        destination["accepted"] += np.sum(item.accepted, axis=0, dtype=np.int64)
        destination["attempted"] += item.accepted.shape[0]
        destination["jump_sum"] += np.sum(item.prior_standardized_squared_jump, axis=0)
    for name, squared_jump, predictor_error in stats.structural:
        destination = movement["structural"][name]
        destination["updates"] += 1
        destination["jump_sum"] += squared_jump
        destination["maximum_error"] = np.maximum(
            destination["maximum_error"], predictor_error
        )


def _summaries(
    movement: Mapping[str, Mapping[str, Mapping[str, Array]]],
) -> tuple[
    dict[str, AcceptanceSummary],
    dict[str, AcceptanceSummary],
]:
    families: list[dict[str, AcceptanceSummary]] = []
    for family in ("fixed", "terms"):
        result: dict[str, AcceptanceSummary] = {}
        for name, values in movement[family].items():
            attempted = np.asarray(values["attempted"], dtype=np.int64)
            if not np.any(attempted):
                continue
            result[name] = AcceptanceSummary(
                np.asarray(values["accepted"], dtype=np.int64),
                attempted,
                np.divide(
                    values["jump_sum"],
                    attempted,
                    out=np.zeros_like(values["jump_sum"], dtype=float),
                    where=attempted > 0,
                ),
            )
        families.append(result)
    return families[0], families[1]


def _structural_summaries(
    movement: Mapping[str, Mapping[str, Mapping[str, Array]]],
) -> dict[str, StructuralMovementSummary]:
    result: dict[str, StructuralMovementSummary] = {}
    for name, values in movement["structural"].items():
        updates = int(np.asarray(values["updates"])[0])
        if updates == 0:
            continue
        result[name] = StructuralMovementSummary(
            updates,
            float(np.asarray(values["jump_sum"])[0]) / updates,
            float(np.asarray(values["maximum_error"])[0]),
        )
    return result


def _state_record(state: GraphState) -> dict[str, Array]:
    return {
        "fixed_values": state.fixed_values,
        "effect_values": state.effect_values,
        "covariance_parameters": state.covariance_parameters,
        "predictors": state.predictors,
        "factor_log_likelihood": state.factor_log_likelihood,
    }


def _state_from_record(record: Mapping[str, Any]) -> GraphState:
    return GraphState(
        np.asarray(record["fixed_values"]),
        np.asarray(record["effect_values"]),
        np.asarray(record["covariance_parameters"]),
        np.asarray(record["predictors"]),
        np.asarray(record["factor_log_likelihood"]),
    )


def _named_result(
    compiled: CompiledFactorGraph,
    fixed: Array,
    effects: Array,
    covariance: Array,
) -> tuple[dict[str, Array], dict[str, Array], dict[str, TermHierarchyDraws]]:
    fixed.setflags(write=False)
    effects.setflags(write=False)
    covariance.setflags(write=False)
    fixed_draws = {
        block.name: fixed[..., block.coefficient_slice]
        for block in compiled.fixed_blocks
    }
    effect_draws = {
        term.name: effects[..., term.effect_slice].reshape(
            effects.shape[0], effects.shape[1], term.levels, term.dimension
        )
        for term in compiled.terms
    }
    hierarchy: dict[str, TermHierarchyDraws] = {}
    for term in compiled.terms:
        packed = covariance[..., term.covariance_slice]
        hierarchy[term.name] = TermHierarchyDraws(packed, term.dimension)
    return fixed_draws, effect_draws, hierarchy


def _graph_transition(
    compiled,
    scorer,
    state,
    rngs,
    *,
    fixed_scales,
    term_scales,
    guide,
    transport_tuning,
    stage,
    sweep,
    executor=None,
    scale_probabilities=None,
    local_methods=None,
    observe_level=None,
    adapt_tuning=False,
):
    fixed_stats, term_stats, structural = [], [], []
    for association in compiled.centered_associations:
        state, stats = centered_association_update(compiled, state, rngs, association)
        structural.append(
            (
                f"centered:{stats.name}",
                float(
                    0.5 * np.mean(stats.fixed_squared_jump + stats.effect_squared_jump)
                ),
                stats.maximum_predictor_error,
            )
        )
    associated = {item.fixed_index for item in compiled.centered_associations}
    due = sweep % len(compiled.fixed_blocks) if compiled.fixed_blocks else None
    for block in compiled.fixed_blocks:
        if block.index in associated and block.index != due:
            continue
        state, stats = fixed_block_pcn(
            compiled,
            scorer,
            state,
            rngs,
            block.index,
            fixed_scales[block.name],
            stage=stage,
            executor=executor,
            guide=guide,
        )
        fixed_stats.append(stats)
    for term in compiled.terms:
        state, stats = collapsed_random_term(
            compiled,
            scorer,
            state,
            rngs,
            term.index,
            term_scales[term.name],
            stage=stage,
            executor=executor,
            guide=guide,
            **({"slice_dimensions": local_methods[term.name],
                "observe_level": observe_level} if local_methods is not None else {}),
        )
        term_stats.append(stats)
    for shift in compiled.invariant_shifts:
        state, stats = invariant_shift_update(compiled, state, rngs, shift)
        structural.append(
            (
                f"shift:{stats.name}",
                float(np.mean(stats.effect_squared_jump)),
                stats.maximum_predictor_error,
            )
        )
    for term in compiled.terms:
        tuning = transport_tuning[term.name]
        if sweep % 2 == 0:
            state, stats = surrogate_hamiltonian_update(
                compiled,
                scorer,
                state,
                rngs,
                term.index,
                guide=guide,
                step_size=tuning["step_size"],
                stage=stage,
                executor=executor,
            )
            _record_hamiltonian(tuning, stats, stage, stage == "warmup" or adapt_tuning)
            structural.append(
                (
                    f"covariance_transport:{term.name}",
                    float(np.mean(stats.squared_log_scale_jump)),
                    0.0,
                )
            )
        state, stats = surrogate_scale_update(
            compiled,
            scorer,
            state,
            rngs,
            term.index,
            guide=guide,
            stage=stage,
            executor=executor,
            probabilities=(scale_probabilities or {}).get(term.name),
        )
        tuning[f"{stage}_scalar_updates"] += 1
        tuning[f"{stage}_scalar_attempted"] += stats.accepted.size
        tuning[f"{stage}_scalar_accepted"] += int(np.count_nonzero(stats.accepted))
        tuning[f"{stage}_scalar_density_evaluations"] += stats.cheap_evaluations
        structural.append(
            (
                f"covariance_transport:{term.name}",
                float(np.mean(stats.squared_log_scale_jump)),
                0.0,
            )
        )
    return state, _SweepStats(tuple(fixed_stats), tuple(term_stats), tuple(structural))


def _checkpoint(path, **record):
    if path is not None:
        record["schema"] = _CHECKPOINT_SCHEMA
        record["checkpoint_digest"] = record_digest(record)
        save_record(path, record)


def sample_mcmc(
    model: FactorGraphModel | CompiledFactorGraph | HuangWandModel,
    iterations: int,
    *,
    chains: int = 4,
    warmup: int = 1000,
    seed: int = 20260812,
    population_sweeps: int | None = None,
    refresh_guide: bool = False,
    adapt_mechanisms: bool | str = False,
    workers: int | None = None,
    store_predictors: bool = False,
    checkpoint: str | Path | None = None,
    checkpoint_every: int = 1000,
    checkpoint_target_id: str | None = None,
    resume: bool = False,
) -> GraphMCMCResult:
    """Construct shared proposals and sample with true-likelihood corrections.

    ``population_sweeps=None`` stops construction using the measured stability of
    fitted references. This is a proposal heuristic, not a convergence test.
    An integer supplies a fixed construction budget; zero skips the population.
    ``iterations`` is the total retained horizon on resume.
    ``refresh_guide=True`` refits the paid likelihood charts halfway through
    warm-up when at least two warm-up sweeps are requested.
    ``adapt_mechanisms=True`` (or ``"online"``) learns guides and local slice
    choices through warm-up and retained sampling. ``"warmup"`` freezes learning
    before retention; False keeps the original sampler. Online learning uses
    history-dependent windows: each fixed transition has the declared target,
    but this does not establish generic adaptive-chain convergence.
    """
    for name, value, minimum in (
        ("iterations", iterations, 1),
        ("chains", chains, 1),
        ("warmup", warmup, 0),
        ("seed", seed, 0),
        ("checkpoint_every", checkpoint_every, 1),
        ("population_sweeps", population_sweeps, 0),
        ("workers", workers, 1),
    ):
        if value is None and name in ("population_sweeps", "workers"):
            continue
        if (
            not isinstance(value, Integral)
            or isinstance(value, (bool, np.bool_))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if adapt_mechanisms is True:
        adaptation = "online"
    elif adapt_mechanisms is False:
        adaptation = None
    elif isinstance(adapt_mechanisms, str) and adapt_mechanisms in ("warmup", "online"):
        adaptation = adapt_mechanisms
    else:
        raise ValueError("adapt_mechanisms must be False, True, 'warmup', or 'online'")
    online = adaptation == "online"
    compiled = compile_factor_graph(model)
    if refresh_guide and adapt_mechanisms:
        raise ValueError("choose adapt_mechanisms or the fixed midpoint refresh")
    path = None if checkpoint is None else Path(checkpoint)
    if path is not None and not (compiled.model.target_id or checkpoint_target_id):
        raise ValueError(
            "checkpointing requires model.target_id or checkpoint_target_id"
        )
    if resume and (path is None or not path.is_file()):
        raise FileNotFoundError("resume requires an existing checkpoint")
    if not resume and path is not None and path.exists():
        raise FileExistsError("checkpoint already exists; pass resume=True")
    settings = dict(
        engine="collapsed-student-v1",
        chains=chains,
        warmup=warmup,
        seed=seed,
        population_sweeps=population_sweeps,
        store_predictors=store_predictors,
        checkpoint_target_id=checkpoint_target_id,
    )
    if refresh_guide:
        settings["refresh_guide"] = True
    if adaptation:
        settings["adapt_mechanisms"] = adaptation
        settings["mechanism_version"] = 2
    fingerprint = compiled.fingerprint(settings)
    scorer = FactorGraphScorer(compiled)
    start = perf_counter()
    base_cost, base_wall = GraphLikelihoodCost.zero(), 0.0
    cost_names = ("factor", "evaluator", "kernel", "stage")
    base_maps = {key: {} for key in cost_names}
    movement = _empty_movement(compiled)
    scales_fixed = {block.name: 0.5 for block in compiled.fixed_blocks}
    scales_term = {term.name: np.full(term.levels, 0.5) for term in compiled.terms}
    transport_tuning = _initial_transport_tuning(compiled)
    scale_history = deque(maxlen=512)
    scale_probabilities = {}
    guide = None
    guidance = local_controller = None
    discovery = None
    if population_sweeps is None or population_sweeps > 0:
        discovery = dict(
            members=population_size(compiled, chains),
            sweeps=0,
            completed=False,
            budget=population_sweeps,
            log_likelihood_trace=(),
            reference_fits=0,
            reference_fit_seconds=0.0,
            bracket_steps=0,
        )
        if population_sweeps is None:
            discovery["stability"] = stability_initial(seed)
    warmup_completed = retained_count = 0
    draws = {
        name: np.empty((chains, iterations, dimension))
        for name, dimension in (
            ("fixed", compiled.fixed_dimension),
            ("effects", compiled.effect_dimension),
            ("covariance", compiled.covariance_dimension),
            ("log_likelihood", compiled.factor_count),
        )
    }
    draws["predictors"] = (
        np.empty((chains, iterations, compiled.factor_count, compiled.response_count))
        if store_predictors
        else None
    )
    predictor_sum = np.zeros((chains, compiled.factor_count, compiled.response_count))
    predictor_sumsq = np.zeros_like(predictor_sum)
    worker_count = (
        min(32, len(compiled.model.evaluators)) if workers is None else workers
    )
    with ThreadPoolExecutor(max_workers=max(1, worker_count)) as pool:
        executor = pool if worker_count > 1 else None
        if resume:
            stored = load_record(path)
            if stored.get("schema") != _CHECKPOINT_SCHEMA:
                raise ValueError(
                    "unsupported checkpoint schema; use its original sampler"
                )
            digest = stored.pop("checkpoint_digest", None)
            if digest != record_digest(stored):
                raise ValueError("checkpoint integrity check failed")
            if stored["fingerprint"] != fingerprint:
                raise ValueError("checkpoint target or sampler settings do not match")
            state = _state_from_record(stored["state"])
            _validate_state(compiled, state)
            rngs = _restore_rngs(stored["rng_states"])
            discovery = stored["discovery"]
            warmup_completed = stored["warmup_completed"]
            retained_count = stored["draws"]["fixed"].shape[1]
            members = (
                discovery["members"]
                if discovery is not None and not discovery["completed"]
                else chains
            )
            if (
                len(rngs) != members
                or state.fixed_values.shape[0] != members
                or not 0 <= warmup_completed <= warmup
                or retained_count > iterations
            ):
                raise ValueError(
                    "checkpoint dimensions or requested horizon do not match"
                )
            for name, value in draws.items():
                saved = stored["draws"][name]
                if value is None:
                    if saved is not None:
                        raise ValueError("checkpoint predictor storage does not match")
                else:
                    if saved.shape != value[:, :retained_count].shape:
                        raise ValueError("checkpoint draw dimensions do not match")
                    value[:, :retained_count] = saved
            scales_fixed, scales_term = stored["fixed_scales"], stored["term_scales"]
            transport_tuning = stored["transport_tuning"]
            scale_history.extend(stored["scale_history"])
            scale_probabilities = stored["scale_probabilities"]
            guide_record = stored["quadratic_guide"]
            if guide_record is not None:
                guide = (
                    MixtureGuide(
                        tuple(
                            QuadraticGuide.from_record(c)
                            for c in guide_record["components"]
                        )
                    )
                    if "components" in guide_record
                    else QuadraticGuide.from_record(guide_record)
                )
            mechanism_record = stored.get("mechanisms")
            if mechanism_record is not None:
                guidance = GuideController.from_record(
                    compiled, guide, chains, mechanism_record["guidance"]
                )
                local_controller = LocalController.from_record(
                    compiled, chains, seed, mechanism_record["local"]
                )
            predictor_sum, predictor_sumsq = (
                stored["predictor_sum"],
                stored["predictor_sumsq"],
            )
            movement = stored["movement"]
            base_cost = GraphLikelihoodCost.from_record(stored["cost"])
            base_maps = {key: _cost_map(stored[f"{key}_cost"]) for key in cost_names}
            base_wall = stored["wall_seconds"]
            rebuilt = compiled.build_predictors(state.fixed_values, state.effect_values)
            if not np.allclose(rebuilt, state.predictors, rtol=1e-12, atol=1e-12):
                raise ValueError(
                    "checkpoint predictor cache does not match its parameters"
                )
            rescored = scorer.score_factors(
                np.arange(compiled.factor_count),
                state.predictors,
                kernel="resume_check",
                stage="resume",
                executor=executor,
            )
            if not np.array_equal(rescored, state.factor_log_likelihood):
                raise ValueError(
                    "checkpoint likelihood cache does not match the supplied target"
                )
            del stored
        else:
            rngs = _spawn_rngs(
                seed, chains if discovery is None else discovery["members"]
            )
            state = initialize(compiled, scorer, rngs, executor=executor)

        def costs():
            return {
                key: _merge_cost_maps(base_maps[key], getattr(scorer, f"cost_by_{key}"))
                for key in cost_names
            }

        def save_checkpoint(phase):
            if path is None:
                return
            _checkpoint(
                path,
                fingerprint=fingerprint,
                phase=phase,
                warmup_completed=warmup_completed,
                state=_state_record(state),
                rng_states=tuple(rng.bit_generator.state for rng in rngs),
                fixed_scales=scales_fixed,
                term_scales=scales_term,
                quadratic_guide=None if guide is None else guide.to_record(),
                **({"mechanisms": {
                    "guidance": guidance.to_record(),
                    "local": local_controller.to_record(),
                }} if guidance is not None else {}),
                discovery=discovery,
                scale_history=tuple(scale_history),
                scale_probabilities=scale_probabilities,
                transport_tuning=transport_tuning,
                draws={
                    name: None if value is None else value[:, :retained_count]
                    for name, value in draws.items()
                },
                predictor_sum=predictor_sum,
                predictor_sumsq=predictor_sumsq,
                movement=movement,
                cost=(base_cost + scorer.cost).to_record(),
                **{
                    f"{key}_cost": _cost_records(value)
                    for key, value in costs().items()
                },
                wall_seconds=base_wall + perf_counter() - start,
            )

        if discovery is not None and not discovery["completed"]:
            save_checkpoint("construction")
            try:
                while (
                    not discovery["stability"]["stopped"]
                    if population_sweeps is None
                    else discovery["sweeps"] < population_sweeps
                ):
                    state, stats = population_sweep(
                        compiled, scorer, state, rngs, executor
                    )
                    discovery["sweeps"] += 1
                    discovery["reference_fits"] += stats["reference_fits"]
                    discovery["reference_fit_seconds"] += stats["reference_fit_seconds"]
                    discovery["bracket_steps"] += sum(
                        int(np.sum(v)) for v in stats["bracket_steps"].values()
                    )
                    total_logs = state.factor_log_likelihood.sum(axis=1)
                    discovery["log_likelihood_trace"] += (
                        (
                            float(np.min(total_logs)),
                            float(np.median(total_logs)),
                            float(np.max(total_logs)),
                        ),
                    )
                    if population_sweeps is None:
                        stability_observe(
                            compiled, state, discovery["stability"], discovery["sweeps"]
                        )
                    if discovery["sweeps"] % 25 == 0:
                        save_checkpoint("construction")
                if guide is None:
                    guide = fit_quadratic(
                        compiled, scorer, state, executor, components=4
                    )
                    save_checkpoint("construction")
                state, rngs, selection = reduce_population(
                    compiled, state, rngs, guide, chains
                )
                discovery.update(selection)
                discovery["completed"] = True
                discovery.pop("failure", None)
                save_checkpoint("warmup")
            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as error:
                discovery["failure"] = str(error)
                save_checkpoint("construction")
                raise
        if guide is None:
            guide = fit_quadratic(
                compiled, scorer, state, executor, components=min(4, len(rngs))
            )
            save_checkpoint("warmup")
        if adaptation and guidance is None:
            guidance = GuideController(compiled, guide, chains, seed=seed)
            local_controller = LocalController(compiled, chains, seed)
        if guidance is not None and (warmup_completed < warmup or online):
            scorer.proposal_observer = guidance.observe
        for warmup_index in range(warmup_completed, warmup):
            if refresh_guide and warmup >= 2 and warmup_index == warmup // 2:
                guide = fit_quadratic(
                    compiled, scorer, state, executor, components=min(4, len(rngs))
                )
            methods = None if local_controller is None else local_controller.methods()
            before_rows = scorer.cost.factor_rows
            state, stats = _graph_transition(
                compiled,
                scorer,
                state,
                rngs,
                fixed_scales=scales_fixed,
                term_scales=scales_term,
                guide=guide,
                transport_tuning=transport_tuning,
                stage="warmup",
                sweep=warmup_index,
                executor=executor,
                local_methods=methods,
                observe_level=None if local_controller is None else local_controller.observe_level,
            )
            _adapt_proposal_scales(
                stats, scales_fixed, scales_term, (warmup_index + 1.0) ** -0.6,
                local_controller, methods,
            )
            warmup_completed = warmup_index + 1
            if local_controller is not None:
                local_controller.observe_sweep(state, scorer.cost.factor_rows - before_rows)
                final_window = warmup_completed == warmup and not online
                if local_controller.sweeps >= local_controller.window or final_window:
                    local_controller.update(warmup_completed, final=final_window, stage="warmup")
                    guide = guidance.update(
                        compiled, scorer, state, executor, warmup_completed, stage="warmup"
                    )
            if compiled.terms and warmup >= 6 and chains >= 2:
                _append_scale_history(compiled, state, scale_history)
                if warmup_completed == warmup:
                    scale_probabilities = _scale_probabilities(compiled, scale_history)
                    if not online:
                        scale_history.clear()
            if warmup_completed % checkpoint_every == 0 or warmup_completed == warmup:
                save_checkpoint("warmup")
        if local_controller is not None:
            if not online:
                local_controller.update(warmup_completed, final=True, stage="warmup")
            local_controller.begin_production()
        if not online:
            scorer.proposal_observer = None
        while retained_count < iterations:
            methods = None if local_controller is None else local_controller.methods()
            before_rows = scorer.cost.factor_rows
            state, stats = _graph_transition(
                compiled,
                scorer,
                state,
                rngs,
                fixed_scales=scales_fixed,
                term_scales=scales_term,
                guide=guide,
                transport_tuning=transport_tuning,
                scale_probabilities=scale_probabilities,
                stage="production",
                sweep=warmup + retained_count,
                executor=executor,
                local_methods=methods,
                observe_level=None if local_controller is None else local_controller.observe_level,
                adapt_tuning=online,
            )
            if online:
                _adapt_proposal_scales(
                    stats, scales_fixed, scales_term, (warmup + retained_count + 1.0) ** -0.6,
                    local_controller, methods,
                )
                local_controller.observe_sweep(state, scorer.cost.factor_rows - before_rows)
                if compiled.terms and chains >= 2:
                    _append_scale_history(compiled, state, scale_history)
                if local_controller.sweeps >= local_controller.window:
                    sweep = warmup + retained_count + 1
                    local_controller.update(sweep, stage="production")
                    guide = guidance.update(
                        compiled, scorer, state, executor, sweep, stage="production"
                    )
                    scale_probabilities = _scale_probabilities(compiled, scale_history)
            _accumulate_movement(movement, stats)
            for name, field in (
                ("fixed", "fixed_values"),
                ("effects", "effect_values"),
                ("covariance", "covariance_parameters"),
                ("log_likelihood", "factor_log_likelihood"),
                ("predictors", "predictors"),
            ):
                if draws[name] is not None:
                    draws[name][:, retained_count] = getattr(state, field)
            predictor_sum += state.predictors
            predictor_sumsq += np.square(state.predictors)
            retained_count += 1
            if retained_count < iterations and retained_count % checkpoint_every == 0:
                save_checkpoint("production")
        total_cost, cost_maps = base_cost + scorer.cost, costs()
        wall_seconds = base_wall + perf_counter() - start
        save_checkpoint("complete")
    fixed, effects, hierarchy = _named_result(
        compiled, draws["fixed"], draws["effects"], draws["covariance"]
    )
    predictor_mean = predictor_sum / iterations
    predictor_sd = np.sqrt(
        np.maximum(predictor_sumsq / iterations - np.square(predictor_mean), 0.0)
    )
    fixed_summary, term_summary = _summaries(movement)
    return GraphMCMCResult(
        fixed,
        effects,
        hierarchy,
        draws["log_likelihood"],
        predictor_mean,
        predictor_sd,
        draws["predictors"],
        fixed_summary,
        term_summary,
        _structural_summaries(movement),
        scales_fixed,
        scales_term,
        total_cost,
        **{f"{k}_cost": v for k, v in cost_maps.items()},
        response_names=compiled.model.response_names,
        factor_names=compiled.factor_names,
        warmup_iterations=warmup,
        wall_seconds=wall_seconds,
        checkpoint_path=None if path is None else str(path),
        _unary_model=model if isinstance(model, HuangWandModel) else None,
        transport_diagnostics=transport_tuning,
        discovery_diagnostics=discovery_report(discovery),
        mechanism_diagnostics={} if guidance is None else {
            "mode": adaptation,
            "version": 2,
            "guidance": guidance.diagnostics(),
            "local": local_controller.diagnostics(),
        },
    )
