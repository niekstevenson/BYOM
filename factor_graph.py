"""Compiled factor graph for exact value-only hierarchical MCMC.

The graph separates the declared statistical target from transition kernels.
Every likelihood call receives immutable factor/data identifiers and complete
predictor rows; callbacks never need to inspect mutable sampler state.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from hashlib import sha256
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .model import HuangWandModel

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
EvaluatorFunction = Callable[[IntArray, Array], Array]


def _frozen(values: Any, *, dtype: Any = float) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _same_predictor_map(left: Array, right: Array) -> bool:
    """Compare structural identities at ordinary floating-point roundoff."""

    first = np.asarray(left, dtype=float)
    second = np.asarray(right, dtype=float)
    if (
        first.shape != second.shape
        or not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
    ):
        return False
    error = float(np.max(np.abs(first - second), initial=0.0))
    scale = float(
        max(
            1.0,
            np.max(np.abs(first), initial=0.0),
            np.max(np.abs(second), initial=0.0),
        )
    )
    return error <= 256.0 * np.finfo(float).eps * scale


def _same_fixed_map(left: Array, right: Array) -> bool:
    """Certify each fixed column in its own units, including small columns."""

    scales = np.max(np.abs(left), axis=(0, 1))
    if np.any(right[:, :, scales == 0.0] != 0.0):
        return False
    scales = np.where(scales > 0.0, scales, 1.0)
    return _same_predictor_map(left / scales, right / scales)


def _find_absorption_map(
    fixed: Array, design: Array, membership: IntArray, levels: int
) -> Array | None:
    """Find and certify ``X_f = Z_f H_level(f)`` from design values alone.

    Least squares only constructs a candidate identity. Rank truncation never
    authorizes dropping a predictor residual. Common maps are tried first so
    their representation and subsequent Gaussian update remain inexpensive.
    """

    active = membership >= 0
    if not np.any(fixed) or np.any(fixed[~active] != 0.0):
        return None
    dimension, width = design.shape[2], fixed.shape[2]

    def solve(selected: np.ndarray) -> Array:
        matrix = design[selected].reshape(-1, dimension)
        target = fixed[selected].reshape(-1, width)
        if not matrix.size:
            return np.zeros((dimension, width))
        column_scale = np.max(np.abs(matrix), axis=0)
        column_scale = np.where(column_scale > 0.0, column_scale, 1.0)
        target_scale = np.max(np.abs(target), axis=0)
        target_scale = np.where(target_scale > 0.0, target_scale, 1.0)
        normalized = matrix / column_scale
        weights = np.linalg.lstsq(normalized, target / target_scale, rcond=None)[0]
        return weights * target_scale / column_scale[:, None]

    try:
        common = solve(active)
        represented = np.einsum("fpd,dq->fpq", design, common)
        represented[~active] = 0.0
        if np.all(np.isfinite(common)) and _same_fixed_map(fixed, represented):
            return common
        maps = np.stack([solve(membership == level) for level in range(levels)])
        represented = np.zeros_like(fixed)
        represented[active] = np.einsum(
            "fpd,fdq->fpq", design[active], maps[membership[active]]
        )
        if np.all(np.isfinite(maps)) and _same_fixed_map(fixed, represented):
            return maps
    except (FloatingPointError, np.linalg.LinAlgError):
        pass
    return None


def _names(
    values: Sequence[str], label: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    result = tuple(values)
    if (not allow_empty and not result) or any(
        not isinstance(item, str) or not item for item in result
    ):
        raise ValueError(f"{label} must contain nonempty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must be unique")
    return result


@dataclass(frozen=True, slots=True)
class FactorEvaluator:
    """One vectorized evaluator shared by compatible likelihood factors.

    ``log_likelihood(data_indices, predictor_rows)`` receives one integer and
    one complete predictor vector per submitted endpoint row.  It returns one
    log-likelihood value per row.
    """

    name: str
    log_likelihood: EvaluatorFunction

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("an evaluator needs a nonempty name")
        if not callable(self.log_likelihood):
            raise TypeError("an evaluator needs a callable log_likelihood")


@dataclass(frozen=True, slots=True)
class LikelihoodFactor:
    """One logical likelihood factor and its underlying-work weight."""

    name: str
    evaluator: str
    data_index: int
    observation_count: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a factor needs a nonempty name")
        if not isinstance(self.evaluator, str) or not self.evaluator:
            raise ValueError("a factor needs an evaluator name")
        if int(self.data_index) != self.data_index or self.data_index < 0:
            raise ValueError("factor data_index must be a nonnegative integer")
        if (
            int(self.observation_count) != self.observation_count
            or self.observation_count < 1
        ):
            raise ValueError("factor observation_count must be a positive integer")
        object.__setattr__(self, "data_index", int(self.data_index))
        object.__setattr__(self, "observation_count", int(self.observation_count))


@dataclass(frozen=True, slots=True)
class FixedBlock:
    """A jointly updated coefficient block with a proper Gaussian prior."""

    name: str
    coefficient_names: tuple[str, ...]
    design: Array
    prior_mean: Array
    prior_covariance: Array
    pcn_scale: float = 0.25
    prior_cholesky: Array = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a fixed block needs a nonempty name")
        names = _names(self.coefficient_names, "fixed coefficient_names")
        design = np.asarray(self.design, dtype=float)
        mean = np.asarray(self.prior_mean, dtype=float)
        covariance = np.asarray(self.prior_covariance, dtype=float)
        dimension = len(names)
        if (
            design.ndim != 3
            or design.shape[2] != dimension
            or not np.all(np.isfinite(design))
        ):
            raise ValueError(
                "fixed design must have shape (factors, responses, coefficients)"
            )
        if mean.shape != (dimension,) or not np.all(np.isfinite(mean)):
            raise ValueError("fixed prior_mean has the wrong shape or values")
        if covariance.shape != (dimension, dimension) or not np.all(
            np.isfinite(covariance)
        ):
            raise ValueError("fixed prior_covariance has the wrong shape or values")
        if not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12):
            raise ValueError("fixed prior_covariance must be symmetric")
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "fixed prior_covariance must be positive definite"
            ) from error
        scale = float(self.pcn_scale)
        if not np.isfinite(scale) or not 0.0 < scale <= 1.0:
            raise ValueError("fixed pcn_scale must be in (0, 1]")
        object.__setattr__(self, "coefficient_names", names)
        object.__setattr__(self, "design", _frozen(design))
        object.__setattr__(self, "prior_mean", _frozen(mean))
        object.__setattr__(self, "prior_covariance", _frozen(covariance))
        object.__setattr__(self, "prior_cholesky", _frozen(cholesky))
        object.__setattr__(self, "pcn_scale", scale)


@dataclass(frozen=True, slots=True)
class RandomEffectTerm:
    """One mean-zero Gaussian random-effect family."""

    name: str
    level_names: tuple[str, ...]
    coefficient_names: tuple[str, ...]
    factor_levels: Sequence[int | str | None]
    design: Array
    huang_wand_df: float = 2.0
    huang_wand_scale: Array | float = 1.0
    pcn_scale: float = 0.25

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a random-effect term needs a nonempty name")
        levels = _names(self.level_names, "random-effect level_names")
        coefficients = _names(self.coefficient_names, "random-effect coefficient_names")
        membership = tuple(self.factor_levels)
        design = np.asarray(self.design, dtype=float)
        dimension = len(coefficients)
        if (
            design.ndim != 3
            or design.shape[2] != dimension
            or not np.all(np.isfinite(design))
        ):
            raise ValueError(
                "random design must have shape (factors, responses, coefficients)"
            )
        if len(membership) != design.shape[0]:
            raise ValueError("factor_levels must have one entry per factor")
        degrees = float(self.huang_wand_df)
        if not np.isfinite(degrees) or degrees <= 0.0:
            raise ValueError("huang_wand_df must be positive")
        scale = np.asarray(self.huang_wand_scale, dtype=float)
        if scale.ndim == 0:
            scale = np.full(dimension, float(scale))
        if (
            scale.shape != (dimension,)
            or np.any(scale <= 0.0)
            or not np.all(np.isfinite(scale))
        ):
            raise ValueError("huang_wand_scale must be positive per coefficient")
        pcn_scale = float(self.pcn_scale)
        if not np.isfinite(pcn_scale) or not 0.0 < pcn_scale <= 1.0:
            raise ValueError("random-effect pcn_scale must be in (0, 1]")
        object.__setattr__(self, "level_names", levels)
        object.__setattr__(self, "coefficient_names", coefficients)
        object.__setattr__(self, "factor_levels", membership)
        object.__setattr__(self, "design", _frozen(design))
        object.__setattr__(self, "huang_wand_df", degrees)
        object.__setattr__(self, "huang_wand_scale", _frozen(scale))
        object.__setattr__(self, "pcn_scale", pcn_scale)


@dataclass(frozen=True, slots=True)
class CenteredAssociation:
    """Certified ``X_f = Z_f H_level(f)``; a matrix H is shared by all levels.

    ``coefficient_map`` has shape ``(random, fixed)`` for a common map or
    ``(levels, random, fixed)`` for level-dependent fixed-effect absorption.
    """

    fixed_block: str
    term: str
    coefficient_map: Array
    name: str = ""

    def __post_init__(self) -> None:
        if not self.fixed_block or not self.term:
            raise ValueError("a centered association needs fixed and term names")
        matrix = np.asarray(self.coefficient_map, dtype=float)
        if matrix.ndim not in (2, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("coefficient_map must be a finite matrix or level array")
        object.__setattr__(self, "coefficient_map", _frozen(matrix))
        if not self.name:
            object.__setattr__(self, "name", f"{self.fixed_block}|{self.term}")


@dataclass(frozen=True, slots=True)
class InvariantShift:
    """A certified likelihood-null direction spanning two effect terms."""

    name: str
    positive_term: str
    positive_direction: Array
    negative_term: str
    negative_direction: Array

    def __post_init__(self) -> None:
        if not self.name or not self.positive_term or not self.negative_term:
            raise ValueError("an invariant shift needs nonempty names")
        if self.positive_term == self.negative_term:
            raise ValueError("an invariant shift must span two distinct terms")
        positive = np.asarray(self.positive_direction, dtype=float)
        negative = np.asarray(self.negative_direction, dtype=float)
        if positive.ndim != 1 or negative.ndim != 1:
            raise ValueError("invariant directions must be vectors")
        if not np.all(np.isfinite(positive)) or not np.all(np.isfinite(negative)):
            raise ValueError("invariant directions must be finite")
        if np.linalg.norm(positive) == 0.0 or np.linalg.norm(negative) == 0.0:
            raise ValueError("invariant directions must be nonzero")
        object.__setattr__(self, "positive_direction", _frozen(positive))
        object.__setattr__(self, "negative_direction", _frozen(negative))


@dataclass(frozen=True, slots=True)
class NestedRoute:
    """Strict aligned fixed/parent/leaf parameterization."""

    name: str
    fixed_block: str
    parent_term: str
    child_term: str
    parent_of_child: Sequence[int | str]

    def __post_init__(self) -> None:
        if not all((self.name, self.fixed_block, self.parent_term, self.child_term)):
            raise ValueError("a nested route needs nonempty names")
        if self.parent_term == self.child_term:
            raise ValueError("nested parent and child terms must differ")
        object.__setattr__(self, "parent_of_child", tuple(self.parent_of_child))


@dataclass(frozen=True, slots=True)
class FactorGraphModel:
    """Declarative additive factor graph."""

    response_names: tuple[str, ...]
    factors: tuple[LikelihoodFactor, ...]
    evaluators: tuple[FactorEvaluator, ...]
    fixed_blocks: tuple[FixedBlock, ...] = ()
    random_effect_terms: tuple[RandomEffectTerm, ...] = ()
    centered_associations: tuple[CenteredAssociation, ...] = ()
    invariant_shifts: tuple[InvariantShift, ...] = ()
    nested_routes: tuple[NestedRoute, ...] = ()
    target_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "response_names", _names(self.response_names, "response_names")
        )
        for name in (
            "factors",
            "evaluators",
            "fixed_blocks",
            "random_effect_terms",
            "centered_associations",
            "invariant_shifts",
            "nested_routes",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.factors or not self.evaluators:
            raise ValueError("a factor graph needs factors and evaluators")
        if self.target_id is not None and (
            not isinstance(self.target_id, str) or not self.target_id
        ):
            raise ValueError("target_id must be None or a nonempty string")


@dataclass(frozen=True, slots=True)
class CompiledFixedBlock:
    declaration: FixedBlock
    index: int
    coefficient_slice: slice
    affected_factors: IntArray

    @property
    def name(self) -> str:
        return self.declaration.name

    @property
    def dimension(self) -> int:
        return len(self.declaration.coefficient_names)

    @property
    def coefficient_names(self) -> tuple[str, ...]:
        return self.declaration.coefficient_names

    @property
    def design(self) -> Array:
        return self.declaration.design

    @property
    def prior_mean(self) -> Array:
        return self.declaration.prior_mean

    @property
    def prior_covariance(self) -> Array:
        return self.declaration.prior_covariance

    @property
    def prior_cholesky(self) -> Array:
        return self.declaration.prior_cholesky

    @property
    def pcn_scale(self) -> float:
        return self.declaration.pcn_scale


@dataclass(frozen=True, slots=True)
class CompiledRandomEffectTerm:
    declaration: RandomEffectTerm
    index: int
    effect_slice: slice
    covariance_slice: slice
    factor_levels: IntArray
    level_factors: tuple[IntArray, ...]
    affected_factors: IntArray

    @property
    def name(self) -> str:
        return self.declaration.name

    @property
    def dimension(self) -> int:
        return len(self.declaration.coefficient_names)

    @property
    def levels(self) -> int:
        return len(self.declaration.level_names)

    @property
    def level_names(self) -> tuple[str, ...]:
        return self.declaration.level_names

    @property
    def coefficient_names(self) -> tuple[str, ...]:
        return self.declaration.coefficient_names

    @property
    def design(self) -> Array:
        return self.declaration.design

    @property
    def huang_wand_df(self) -> float:
        return self.declaration.huang_wand_df

    @property
    def huang_wand_scale(self) -> Array:
        return self.declaration.huang_wand_scale

    @property
    def pcn_scale(self) -> float:
        return self.declaration.pcn_scale


@dataclass(frozen=True, slots=True)
class CompiledCenteredAssociation:
    declaration: CenteredAssociation
    fixed_index: int
    term_index: int


@dataclass(frozen=True, slots=True)
class CompiledInvariantShift:
    declaration: InvariantShift
    positive_index: int
    negative_index: int


@dataclass(frozen=True, slots=True)
class CompiledNestedRoute:
    declaration: NestedRoute
    fixed_index: int
    parent_index: int
    child_index: int
    parent_of_child: IntArray
    children_by_parent: tuple[IntArray, ...]


class CompiledFactorGraph:
    """Validated flat layout, incidence, and predictor operations."""

    def __init__(
        self,
        model: FactorGraphModel,
        fixed_blocks: tuple[CompiledFixedBlock, ...],
        terms: tuple[CompiledRandomEffectTerm, ...],
        evaluator_indices: IntArray,
        centered_associations: tuple[CompiledCenteredAssociation, ...],
        invariant_shifts: tuple[CompiledInvariantShift, ...],
        nested_routes: tuple[CompiledNestedRoute, ...],
    ) -> None:
        self.model = model
        self.fixed_blocks = fixed_blocks
        self.terms = terms
        self.evaluator_indices = _frozen(evaluator_indices, dtype=np.int64)
        self.centered_associations = centered_associations
        self.invariant_shifts = invariant_shifts
        self.nested_routes = nested_routes
        self.factor_count = len(model.factors)
        self.response_count = len(model.response_names)
        self.response_dimension = self.response_count
        self.fixed_dimension = sum(item.dimension for item in fixed_blocks)
        self.effect_dimension = sum(item.levels * item.dimension for item in terms)
        self.covariance_dimension = sum(
            item.dimension + item.dimension * (item.dimension - 1) // 2
            for item in terms
        )
        self.factor_names = tuple(item.name for item in model.factors)
        self.factor_data_indices = _frozen(
            [item.data_index for item in model.factors], dtype=np.int64
        )
        self.factor_observation_counts = _frozen(
            [item.observation_count for item in model.factors], dtype=np.int64
        )
        self.fixed_names = tuple(item.name for item in fixed_blocks)
        self.term_names = tuple(item.name for item in terms)
        self.fixed_index = {name: index for index, name in enumerate(self.fixed_names)}
        self.term_index = {name: index for index, name in enumerate(self.term_names)}

    def _fixed(self, block: int | str | CompiledFixedBlock) -> CompiledFixedBlock:
        if isinstance(block, CompiledFixedBlock):
            return block
        index = self.fixed_index[block] if isinstance(block, str) else int(block)
        return self.fixed_blocks[index]

    def _term(
        self, term: int | str | CompiledRandomEffectTerm
    ) -> CompiledRandomEffectTerm:
        if isinstance(term, CompiledRandomEffectTerm):
            return term
        index = self.term_index[term] if isinstance(term, str) else int(term)
        return self.terms[index]

    def _factor_indices(
        self, factor_indices: Sequence[int] | IntArray | None
    ) -> IntArray:
        if factor_indices is None:
            return np.arange(self.factor_count, dtype=np.int64)
        raw = np.asarray(factor_indices)
        if raw.ndim != 1:
            raise IndexError("factor indices are invalid")
        if raw.dtype.kind in "iu" and raw.dtype.kind != "b":
            result = raw.astype(np.int64, copy=False)
        elif (
            raw.dtype.kind == "f"
            and np.all(np.isfinite(raw))
            and np.all(raw == np.floor(raw))
        ):
            result = raw.astype(np.int64)
        else:
            raise TypeError("factor indices must be integer-valued")
        if np.any(result < 0) or np.any(result >= self.factor_count):
            raise IndexError("factor indices are invalid")
        strictly_sorted = result.size < 2 or np.all(result[1:] > result[:-1])
        if not strictly_sorted and len(np.unique(result)) != result.size:
            raise ValueError("factor indices must not contain duplicates")
        return result

    def effect_view(
        self, effect_values: Array, term: int | str | CompiledRandomEffectTerm
    ) -> Array:
        compiled = self._term(term)
        values = np.asarray(effect_values, dtype=float)
        if values.ndim < 1 or values.shape[-1] != self.effect_dimension:
            raise ValueError("effect_values has the wrong final dimension")
        return values[..., compiled.effect_slice].reshape(
            *values.shape[:-1], compiled.levels, compiled.dimension
        )

    def covariance_view(
        self, covariance_values: Array, term: int | str | CompiledRandomEffectTerm
    ) -> Array:
        compiled = self._term(term)
        values = np.asarray(covariance_values, dtype=float)
        if values.ndim < 1 or values.shape[-1] != self.covariance_dimension:
            raise ValueError("covariance_values has the wrong final dimension")
        return values[..., compiled.covariance_slice]

    def build_predictors(self, fixed_values: Array, effect_values: Array) -> Array:
        fixed = np.asarray(fixed_values, dtype=float)
        effects = np.asarray(effect_values, dtype=float)
        if fixed.shape[:-1] != effects.shape[:-1]:
            raise ValueError("fixed and effect values have incompatible leading shapes")
        if fixed.shape[-1:] != (self.fixed_dimension,) or effects.shape[-1:] != (
            self.effect_dimension,
        ):
            raise ValueError("flat coefficient arrays have the wrong dimensions")
        output = np.zeros((*fixed.shape[:-1], self.factor_count, self.response_count))
        for block in self.fixed_blocks:
            output += np.einsum(
                "fpq,...q->...fp",
                block.declaration.design,
                fixed[..., block.coefficient_slice],
                optimize=False,
            )
        for term in self.terms:
            view = self.effect_view(effects, term)
            safe_levels = np.maximum(term.factor_levels, 0)
            selected = view[..., safe_levels, :]
            contribution = np.einsum(
                "fpd,...fd->...fp",
                term.declaration.design,
                selected,
                optimize=False,
            )
            present = term.factor_levels >= 0
            output[..., present, :] += contribution[..., present, :]
        return output

    def fixed_delta(
        self,
        block: int | str | CompiledFixedBlock,
        coefficient_delta: Array,
        factor_indices: Sequence[int] | IntArray | None = None,
    ) -> Array | tuple[IntArray, Array]:
        compiled = self._fixed(block)
        factors = (
            compiled.affected_factors
            if factor_indices is None
            else self._factor_indices(factor_indices)
        )
        delta = np.asarray(coefficient_delta, dtype=float)
        if delta.shape[-1:] != (compiled.dimension,):
            raise ValueError("fixed coefficient delta has the wrong dimension")
        result = np.einsum(
            "fpq,...q->...fp",
            compiled.declaration.design[factors],
            delta,
            optimize=False,
        )
        return (factors, result) if factor_indices is None else result

    def term_delta(
        self,
        term: int | str | CompiledRandomEffectTerm,
        effect_delta: Array,
        factor_indices: Sequence[int] | IntArray | None = None,
    ) -> Array | tuple[IntArray, Array]:
        compiled = self._term(term)
        factors = (
            compiled.affected_factors
            if factor_indices is None
            else self._factor_indices(factor_indices)
        )
        delta = np.asarray(effect_delta, dtype=float)
        if delta.shape[-2:] != (compiled.levels, compiled.dimension):
            raise ValueError("term effect delta has the wrong final dimensions")
        levels = compiled.factor_levels[factors]
        safe_levels = np.maximum(levels, 0)
        selected = delta[..., safe_levels, :]
        result = np.einsum(
            "fpd,...fd->...fp",
            compiled.declaration.design[factors],
            selected,
            optimize=False,
        )
        result[..., levels < 0, :] = 0.0
        return (factors, result) if factor_indices is None else result

    def effect_delta(
        self,
        term: int | str | CompiledRandomEffectTerm,
        level: int,
        coefficient_delta: Array,
    ) -> tuple[IntArray, Array]:
        compiled = self._term(term)
        if level < 0 or level >= compiled.levels:
            raise IndexError("effect level is out of range")
        factors = compiled.level_factors[level]
        delta = np.asarray(coefficient_delta, dtype=float)
        if delta.shape[-1:] != (compiled.dimension,):
            raise ValueError("effect coefficient delta has the wrong dimension")
        return factors, np.einsum(
            "fpd,...d->...fp",
            compiled.declaration.design[factors],
            delta,
            optimize=False,
        )

    def fingerprint(self, settings: Mapping[str, Any] | None = None) -> str:
        payload = {
            "response_names": self.model.response_names,
            "factors": [
                (item.name, item.evaluator, item.data_index, item.observation_count)
                for item in self.model.factors
            ],
            "evaluators": [item.name for item in self.model.evaluators],
            "target_id": self.model.target_id,
            "fixed": [
                (
                    item.name,
                    item.declaration.coefficient_names,
                    item.declaration.pcn_scale,
                )
                for item in self.fixed_blocks
            ],
            "terms": [
                (
                    item.name,
                    item.declaration.level_names,
                    item.declaration.coefficient_names,
                    item.declaration.huang_wand_df,
                    item.declaration.pcn_scale,
                )
                for item in self.terms
            ],
            "centered": [
                (
                    item.declaration.name,
                    item.declaration.fixed_block,
                    item.declaration.term,
                )
                for item in self.centered_associations
            ],
            "shifts": [
                (
                    item.declaration.name,
                    item.declaration.positive_term,
                    item.declaration.negative_term,
                )
                for item in self.invariant_shifts
            ],
            "nested": [
                (
                    item.declaration.name,
                    item.declaration.fixed_block,
                    item.declaration.parent_term,
                    item.declaration.child_term,
                )
                for item in self.nested_routes
            ],
            "settings": dict(settings or {}),
        }
        hasher = sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        )
        arrays: list[np.ndarray] = []
        for block in self.fixed_blocks:
            arrays.extend(
                (
                    block.declaration.design,
                    block.declaration.prior_mean,
                    block.declaration.prior_covariance,
                )
            )
        for term in self.terms:
            arrays.extend(
                (
                    term.declaration.design,
                    term.factor_levels,
                    term.declaration.huang_wand_scale,
                )
            )
        for item in self.centered_associations:
            arrays.append(item.declaration.coefficient_map)
        for item in self.invariant_shifts:
            arrays.extend(
                (
                    item.declaration.positive_direction,
                    item.declaration.negative_direction,
                )
            )
        for item in self.nested_routes:
            arrays.append(item.parent_of_child)
        for value in arrays:
            array = np.ascontiguousarray(value)
            hasher.update(array.dtype.str.encode())
            hasher.update(json.dumps(array.shape).encode())
            hasher.update(array.view(np.uint8))
        return hasher.hexdigest()


def _resolve_membership(term: RandomEffectTerm, factor_count: int) -> IntArray:
    if len(term.factor_levels) != factor_count:
        raise ValueError(f"term {term.name!r} does not have one membership per factor")
    lookup = {name: index for index, name in enumerate(term.level_names)}
    result = np.empty(factor_count, dtype=np.int64)
    for factor, value in enumerate(term.factor_levels):
        if value is None:
            result[factor] = -1
        elif isinstance(value, str):
            if value not in lookup:
                raise ValueError(f"unknown level {value!r} in term {term.name!r}")
            result[factor] = lookup[value]
        else:
            index = int(value)
            if index != value or index < -1 or index >= len(term.level_names):
                raise ValueError(f"invalid factor membership in term {term.name!r}")
            result[factor] = index
    absent_nonzero = (result < 0) & np.any(term.design != 0.0, axis=(1, 2))
    if np.any(absent_nonzero):
        raise ValueError(
            f"term {term.name!r} has nonzero design for an absent factor membership"
        )
    result.setflags(write=False)
    return result


def _resolve_parent_map(
    route: NestedRoute,
    child: CompiledRandomEffectTerm,
    parent: CompiledRandomEffectTerm,
) -> IntArray:
    if len(route.parent_of_child) != child.levels:
        raise ValueError(f"nested route {route.name!r} needs one parent per child")
    lookup = {name: index for index, name in enumerate(parent.declaration.level_names)}
    result = np.empty(child.levels, dtype=np.int64)
    for child_index, value in enumerate(route.parent_of_child):
        if isinstance(value, str):
            if value not in lookup:
                raise ValueError(
                    f"nested route {route.name!r} contains an unknown parent"
                )
            result[child_index] = lookup[value]
        else:
            index = int(value)
            if index != value or index < 0 or index >= parent.levels:
                raise ValueError(
                    f"nested route {route.name!r} contains an invalid parent"
                )
            result[child_index] = index
    result.setflags(write=False)
    return result


def compile_factor_graph(
    model: FactorGraphModel | HuangWandModel | CompiledFactorGraph,
) -> CompiledFactorGraph:
    """Validate and compile a graph declaration or legacy unary model."""

    if isinstance(model, CompiledFactorGraph):
        return model
    if isinstance(model, HuangWandModel):
        model = huang_wand_as_factor_graph(model)
    if not isinstance(model, FactorGraphModel):
        raise TypeError(
            "model must be a FactorGraphModel, CompiledFactorGraph, or HuangWandModel"
        )
    factor_count = len(model.factors)
    response_count = len(model.response_names)
    if len({item.name for item in model.factors}) != factor_count:
        raise ValueError("factor names must be unique")
    evaluator_lookup = {item.name: index for index, item in enumerate(model.evaluators)}
    if len(evaluator_lookup) != len(model.evaluators):
        raise ValueError("evaluator names must be unique")
    try:
        evaluator_indices = np.asarray(
            [evaluator_lookup[item.evaluator] for item in model.factors], dtype=np.int64
        )
    except KeyError as error:
        raise ValueError(
            f"factor references unknown evaluator {error.args[0]!r}"
        ) from error

    block_names = [item.name for item in model.fixed_blocks]
    term_names = [item.name for item in model.random_effect_terms]
    if len(set(block_names)) != len(block_names) or len(set(term_names)) != len(
        term_names
    ):
        raise ValueError("fixed-block and term names must be unique within family")
    if set(block_names) & set(term_names):
        raise ValueError("fixed blocks and random terms must not share names")
    fixed: list[CompiledFixedBlock] = []
    start = 0
    for index, declaration in enumerate(model.fixed_blocks):
        if declaration.design.shape[:2] != (factor_count, response_count):
            raise ValueError(
                f"fixed design {declaration.name!r} has incompatible shape"
            )
        stop = start + len(declaration.coefficient_names)
        affected = np.flatnonzero(
            np.any(declaration.design != 0.0, axis=(1, 2))
        ).astype(np.int64)
        affected.setflags(write=False)
        fixed.append(
            CompiledFixedBlock(declaration, index, slice(start, stop), affected)
        )
        start = stop
    terms: list[CompiledRandomEffectTerm] = []
    effect_start = covariance_start = 0
    for index, declaration in enumerate(model.random_effect_terms):
        if declaration.design.shape[:2] != (factor_count, response_count):
            raise ValueError(
                f"random design {declaration.name!r} has incompatible shape"
            )
        membership = _resolve_membership(declaration, factor_count)
        dimension = len(declaration.coefficient_names)
        levels = len(declaration.level_names)
        effect_stop = effect_start + levels * dimension
        covariance_stop = (
            covariance_start + dimension + dimension * (dimension - 1) // 2
        )
        active_design = np.any(declaration.design != 0.0, axis=(1, 2))
        incidence = tuple(
            _frozen(
                np.flatnonzero((membership == level) & active_design),
                dtype=np.int64,
            )
            for level in range(levels)
        )
        affected = _frozen(
            np.flatnonzero((membership >= 0) & active_design), dtype=np.int64
        )
        terms.append(
            CompiledRandomEffectTerm(
                declaration,
                index,
                slice(effect_start, effect_stop),
                slice(covariance_start, covariance_stop),
                membership,
                incidence,
                affected,
            )
        )
        effect_start, covariance_start = effect_stop, covariance_stop
    fixed_lookup = {item.name: item for item in fixed}
    term_lookup = {item.name: item for item in terms}

    centered: list[CompiledCenteredAssociation] = []
    centered_names: set[str] = set()
    centered_pairs: set[tuple[int, int]] = set()
    for declaration in model.centered_associations:
        if declaration.name in centered_names:
            raise ValueError("centered association names must be unique")
        centered_names.add(declaration.name)
        try:
            block = fixed_lookup[declaration.fixed_block]
            term = term_lookup[declaration.term]
        except KeyError as error:
            raise ValueError(
                f"centered association references unknown block {error.args[0]!r}"
            ) from error
        matrix = declaration.coefficient_map
        if matrix.shape not in (
            (term.dimension, block.dimension),
            (term.levels, term.dimension, block.dimension),
        ):
            raise ValueError(
                f"centered association {declaration.name!r} map has wrong shape"
            )
        if matrix.ndim == 2:
            represented = np.einsum(
                "fpd,dq->fpq", term.declaration.design, matrix, optimize=True
            )
        else:
            represented = np.einsum(
                "fpd,fdq->fpq", term.design, matrix[term.factor_levels]
            )
        represented[term.factor_levels < 0] = 0.0
        if not _same_fixed_map(block.declaration.design, represented):
            raise ValueError(
                f"centered association {declaration.name!r} fails predictor identity"
            )
        centered.append(
            CompiledCenteredAssociation(declaration, block.index, term.index)
        )
        centered_pairs.add((block.index, term.index))

    # Whole low-level blocks retain their declared (possibly correlated) prior.
    # Formula construction can additionally split independently-priorized columns.
    for block in fixed:
        for term in terms:
            if (block.index, term.index) in centered_pairs:
                continue
            mapping = _find_absorption_map(
                block.design, term.design, term.factor_levels, term.levels
            )
            if mapping is None:
                continue
            base = name = f"{block.name}|{term.name}"
            suffix = 2
            while name in centered_names:
                name = f"{base}#{suffix}"
                suffix += 1
            declaration = CenteredAssociation(block.name, term.name, mapping, name)
            centered.append(
                CompiledCenteredAssociation(declaration, block.index, term.index)
            )
            centered_names.add(name)

    shifts: list[CompiledInvariantShift] = []
    shift_names: set[str] = set()
    for declaration in model.invariant_shifts:
        if declaration.name in shift_names:
            raise ValueError("invariant shift names must be unique")
        shift_names.add(declaration.name)
        try:
            positive = term_lookup[declaration.positive_term]
            negative = term_lookup[declaration.negative_term]
        except KeyError as error:
            raise ValueError(
                f"invariant shift references unknown term {error.args[0]!r}"
            ) from error
        if declaration.positive_direction.shape != (
            positive.dimension,
        ) or declaration.negative_direction.shape != (negative.dimension,):
            raise ValueError(
                f"invariant shift {declaration.name!r} direction has wrong shape"
            )
        lhs = np.einsum(
            "fpd,d->fp", positive.declaration.design, declaration.positive_direction
        )
        lhs[positive.factor_levels < 0] = 0.0
        rhs = np.einsum(
            "fpd,d->fp", negative.declaration.design, declaration.negative_direction
        )
        rhs[negative.factor_levels < 0] = 0.0
        if not _same_predictor_map(lhs, rhs):
            raise ValueError(
                f"invariant shift {declaration.name!r} fails predictor identity"
            )
        shifts.append(
            CompiledInvariantShift(declaration, positive.index, negative.index)
        )

    routes: list[CompiledNestedRoute] = []
    used_fixed: set[int] = set()
    used_terms: set[int] = set()
    route_names: set[str] = set()
    for declaration in model.nested_routes:
        if declaration.name in route_names:
            raise ValueError("nested route names must be unique")
        route_names.add(declaration.name)
        try:
            block = fixed_lookup[declaration.fixed_block]
            parent = term_lookup[declaration.parent_term]
            child = term_lookup[declaration.child_term]
        except KeyError as error:
            raise ValueError(
                f"nested route references unknown block {error.args[0]!r}"
            ) from error
        if (
            block.index in used_fixed
            or parent.index in used_terms
            or child.index in used_terms
        ):
            raise ValueError("nested routes must use disjoint fixed and random blocks")
        if not (block.dimension == parent.dimension == child.dimension):
            raise ValueError(
                f"nested route {declaration.name!r} requires aligned dimensions"
            )
        parent_of_child = _resolve_parent_map(declaration, child, parent)
        children_by_parent = tuple(
            _frozen(
                np.flatnonzero(parent_of_child == level),
                dtype=np.int64,
            )
            for level in range(parent.levels)
        )
        if np.any(child.factor_levels < 0) or np.any(parent.factor_levels < 0):
            raise ValueError(
                f"nested route {declaration.name!r} requires leaf membership for every factor"
            )
        expected_parent = parent_of_child[child.factor_levels]
        if not np.array_equal(parent.factor_levels, expected_parent):
            raise ValueError(
                f"nested route {declaration.name!r} has inconsistent parent incidence"
            )
        if not _same_predictor_map(
            block.declaration.design, parent.declaration.design
        ) or not _same_predictor_map(
            block.declaration.design, child.declaration.design
        ):
            raise ValueError(
                f"nested route {declaration.name!r} requires matching designs"
            )
        used_fixed.add(block.index)
        used_terms.update((parent.index, child.index))
        routes.append(
            CompiledNestedRoute(
                declaration,
                block.index,
                parent.index,
                child.index,
                parent_of_child,
                children_by_parent,
            )
        )

    return CompiledFactorGraph(
        model,
        tuple(fixed),
        tuple(terms),
        evaluator_indices,
        tuple(centered),
        tuple(shifts),
        tuple(routes),
    )


def huang_wand_as_factor_graph(model: HuangWandModel) -> FactorGraphModel:
    """Map a unary model exactly to ``beta + mean-zero deviation``."""

    factors = tuple(
        LikelihoodFactor(
            site.name,
            site.name,
            0,
            observation_count=getattr(site, "observation_count", 1),
        )
        for site in model.sites
    )
    evaluators: list[FactorEvaluator] = []
    for site in model.sites:
        function = site.log_likelihood

        def evaluate(
            _indices: IntArray,
            predictors: Array,
            function: Callable[[Array], Array] = function,
        ) -> Array:
            return np.asarray(function(predictors), dtype=float)

        evaluators.append(FactorEvaluator(site.name, evaluate))
    count = len(model.sites)
    dimension = model.local_dimension
    design = np.broadcast_to(np.eye(dimension), (count, dimension, dimension)).copy()
    fixed = FixedBlock(
        "population",
        model.parameter_names,
        design,
        model.mean_prior_mean,
        model.mean_prior_covariance,
    )
    term = RandomEffectTerm(
        "site",
        tuple(site.name for site in model.sites),
        model.parameter_names,
        tuple(range(count)),
        design,
        model.huang_wand_df,
        model.huang_wand_scale,
    )
    return FactorGraphModel(
        response_names=model.parameter_names,
        factors=factors,
        evaluators=tuple(evaluators),
        fixed_blocks=(fixed,),
        random_effect_terms=(term,),
        centered_associations=(
            CenteredAssociation("population", "site", np.eye(dimension)),
        ),
        target_id=None,
    )


@dataclass(frozen=True, slots=True)
class GraphLikelihoodCost:
    """Complete black-box work accounting for the graph likelihood boundary."""

    factor_rows: int = 0
    observation_rows: int = 0
    physical_callbacks: int = 0
    logical_factor_calls: int = 0
    same_factor_grouped_rows: int = 0
    seconds: float = 0.0

    def __post_init__(self) -> None:
        integer_values = (
            self.factor_rows,
            self.observation_rows,
            self.physical_callbacks,
            self.logical_factor_calls,
            self.same_factor_grouped_rows,
        )
        if (
            any(
                isinstance(value, (bool, np.bool_)) or int(value) != value or value < 0
                for value in integer_values
            )
            or not np.isfinite(self.seconds)
            or self.seconds < 0.0
        ):
            raise ValueError("likelihood cost values cannot be negative")
        if self.same_factor_grouped_rows > self.factor_rows:
            raise ValueError("grouped factor rows cannot exceed factor rows")

    @classmethod
    def zero(cls) -> GraphLikelihoodCost:
        return cls()

    def __add__(self, other: object) -> GraphLikelihoodCost:
        if not isinstance(other, GraphLikelihoodCost):
            return NotImplemented
        return GraphLikelihoodCost(
            self.factor_rows + other.factor_rows,
            self.observation_rows + other.observation_rows,
            self.physical_callbacks + other.physical_callbacks,
            self.logical_factor_calls + other.logical_factor_calls,
            self.same_factor_grouped_rows + other.same_factor_grouped_rows,
            self.seconds + other.seconds,
        )

    def __sub__(self, other: object) -> GraphLikelihoodCost:
        if not isinstance(other, GraphLikelihoodCost):
            return NotImplemented
        return GraphLikelihoodCost(
            self.factor_rows - other.factor_rows,
            self.observation_rows - other.observation_rows,
            self.physical_callbacks - other.physical_callbacks,
            self.logical_factor_calls - other.logical_factor_calls,
            self.same_factor_grouped_rows - other.same_factor_grouped_rows,
            self.seconds - other.seconds,
        )

    @property
    def evaluations(self) -> int:
        return self.factor_rows

    @property
    def calls(self) -> int:
        return self.physical_callbacks

    @property
    def grouped_evaluations(self) -> int:
        return self.same_factor_grouped_rows

    @property
    def mean_rows_per_same_factor_call(self) -> float:
        return (
            0.0
            if self.logical_factor_calls == 0
            else self.factor_rows / self.logical_factor_calls
        )

    @property
    def grouped_row_fraction(self) -> float:
        return (
            0.0
            if self.factor_rows == 0
            else self.same_factor_grouped_rows / self.factor_rows
        )

    def to_record(self) -> dict[str, int | float]:
        return {
            "factor_rows": self.factor_rows,
            "observation_rows": self.observation_rows,
            "physical_callbacks": self.physical_callbacks,
            "logical_factor_calls": self.logical_factor_calls,
            "same_factor_grouped_rows": self.same_factor_grouped_rows,
            "seconds": self.seconds,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> GraphLikelihoodCost:
        return cls(
            int(record["factor_rows"]),
            int(record["observation_rows"]),
            int(record["physical_callbacks"]),
            int(record["logical_factor_calls"]),
            int(record["same_factor_grouped_rows"]),
            float(record["seconds"]),
        )


@dataclass(slots=True)
class _MutableCost:
    factor_rows: int = 0
    observation_rows: int = 0
    physical_callbacks: int = 0
    logical_factor_calls: int = 0
    same_factor_grouped_rows: int = 0
    seconds: float = 0.0

    def add(self, cost: GraphLikelihoodCost) -> None:
        self.factor_rows += cost.factor_rows
        self.observation_rows += cost.observation_rows
        self.physical_callbacks += cost.physical_callbacks
        self.logical_factor_calls += cost.logical_factor_calls
        self.same_factor_grouped_rows += cost.same_factor_grouped_rows
        self.seconds += cost.seconds

    def freeze(self) -> GraphLikelihoodCost:
        return GraphLikelihoodCost(
            self.factor_rows,
            self.observation_rows,
            self.physical_callbacks,
            self.logical_factor_calls,
            self.same_factor_grouped_rows,
            self.seconds,
        )


@dataclass(frozen=True, slots=True)
class _EvaluatorResult:
    positions: IntArray
    values: Array | None
    seconds: float
    error: Exception | None


class FactorGraphScorer:
    """Only boundary through which graph likelihood factors are evaluated."""

    def __init__(self, compiled: CompiledFactorGraph):
        self.compiled = compiled
        self._total = _MutableCost()
        self._factor_rows = np.zeros(compiled.factor_count, dtype=np.int64)
        self._factor_observation_rows = np.zeros(compiled.factor_count, dtype=np.int64)
        self._factor_physical_callbacks = np.zeros(
            compiled.factor_count, dtype=np.int64
        )
        self._factor_logical_calls = np.zeros(compiled.factor_count, dtype=np.int64)
        self._factor_grouped_rows = np.zeros(compiled.factor_count, dtype=np.int64)
        self._factor_seconds = np.zeros(compiled.factor_count)
        self._kernel: defaultdict[str, _MutableCost] = defaultdict(_MutableCost)
        self._stage: defaultdict[str, _MutableCost] = defaultdict(_MutableCost)
        self._evaluator: defaultdict[str, _MutableCost] = defaultdict(_MutableCost)
        self._group_cache: dict[bytes, tuple[tuple[int, IntArray], ...]] = {}

    @property
    def cost(self) -> GraphLikelihoodCost:
        return self._total.freeze()

    @property
    def cost_by_factor(self) -> dict[str, GraphLikelihoodCost]:
        """Return additive attribution of all measured likelihood costs.

        When one physical callback contains several factors, its callback
        count is owned by the lowest-index factor.  This convention preserves
        exact reconciliation with the total; ``logical_factor_calls`` records
        every factor that actually participated.
        """

        return {
            name: GraphLikelihoodCost(
                int(self._factor_rows[index]),
                int(self._factor_observation_rows[index]),
                int(self._factor_physical_callbacks[index]),
                int(self._factor_logical_calls[index]),
                int(self._factor_grouped_rows[index]),
                float(self._factor_seconds[index]),
            )
            for index, name in enumerate(self.compiled.factor_names)
        }

    @property
    def cost_by_kernel(self) -> dict[str, GraphLikelihoodCost]:
        return {name: value.freeze() for name, value in self._kernel.items()}

    @property
    def cost_by_stage(self) -> dict[str, GraphLikelihoodCost]:
        return {name: value.freeze() for name, value in self._stage.items()}

    @property
    def cost_by_evaluator(self) -> dict[str, GraphLikelihoodCost]:
        return {name: value.freeze() for name, value in self._evaluator.items()}

    def _run_group(
        self,
        evaluator_index: int,
        positions: IntArray,
        factors: IntArray,
        predictors: Array,
    ) -> _EvaluatorResult:
        evaluator = self.compiled.model.evaluators[evaluator_index]
        # Keep candidates for one factor together through evaluator chunking.
        rows = (
            predictors[:, positions, :]
            .transpose(1, 0, 2)
            .reshape(-1, self.compiled.response_count)
        )
        ids = np.repeat(
            self.compiled.factor_data_indices[factors[positions]],
            predictors.shape[0],
        )
        started = perf_counter()
        try:
            values = np.asarray(evaluator.log_likelihood(ids, rows), dtype=float)
            if values.shape != (rows.shape[0],):
                raise ValueError(
                    f"evaluator {evaluator.name!r} returned the wrong shape"
                )
            if np.any(np.isnan(values)) or np.any(np.isposinf(values)):
                raise ValueError(f"evaluator {evaluator.name!r} returned NaN or +inf")
            return _EvaluatorResult(
                positions,
                values.reshape(len(positions), predictors.shape[0]).T,
                perf_counter() - started,
                None,
            )
        # The boundary must charge every ordinary callback failure before
        # propagating it; process-control exceptions still pass through.
        except Exception as error:  # noqa: BLE001
            return _EvaluatorResult(positions, None, perf_counter() - started, error)

    def _score_groups(self, factors: IntArray) -> tuple[tuple[int, IntArray], ...]:
        """Group selected positions by evaluator without quadratic rescans."""

        key = np.ascontiguousarray(factors).tobytes()
        cached = self._group_cache.get(key)
        if cached is not None:
            return cached
        evaluator_indices = self.compiled.evaluator_indices[factors]
        if evaluator_indices.size == 0:
            groups: tuple[tuple[int, IntArray], ...] = ()
        elif np.all(evaluator_indices == evaluator_indices[0]):
            groups = (
                (
                    int(evaluator_indices[0]),
                    _frozen(np.arange(factors.size), dtype=np.int64),
                ),
            )
        else:
            order = np.argsort(evaluator_indices, kind="stable")
            ordered_evaluators = evaluator_indices[order]
            boundaries = (
                np.flatnonzero(ordered_evaluators[1:] != ordered_evaluators[:-1]) + 1
            )
            groups = tuple(
                (
                    int(ordered_evaluators[start]),
                    _frozen(order[start:stop], dtype=np.int64),
                )
                for start, stop in zip(
                    np.r_[0, boundaries],
                    np.r_[boundaries, order.size],
                    strict=True,
                )
            )
        if len(self._group_cache) >= 256:
            self._group_cache.clear()
        self._group_cache[key] = groups
        return groups

    def score_factors(
        self,
        factor_indices: Sequence[int] | IntArray,
        predictors: Array,
        *,
        kernel: str,
        stage: str,
        executor: Executor | None = None,
    ) -> Array:
        factors = self.compiled._factor_indices(factor_indices)
        values = np.asarray(predictors, dtype=float)
        if values.ndim != 3 or values.shape[1:] != (
            len(factors),
            self.compiled.response_count,
        ):
            raise ValueError(
                "predictors must have shape (candidates, selected_factors, responses)"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("predictor rows must be finite")
        candidate_count = values.shape[0]
        if candidate_count < 1:
            raise ValueError("at least one candidate predictor row is required")
        groups = self._score_groups(factors)
        if executor is None:
            results = [
                self._run_group(index, positions, factors, values)
                for index, positions in groups
            ]
        else:
            futures = [
                executor.submit(self._run_group, index, positions, factors, values)
                for index, positions in groups
            ]
            results = [future.result() for future in futures]
        output = np.empty((candidate_count, len(factors)))
        first_error: BaseException | None = None
        for (evaluator_index, positions), result in zip(groups, results, strict=True):
            selected = factors[positions]
            factor_rows = candidate_count * len(selected)
            group_observations = int(
                np.sum(self.compiled.factor_observation_counts[selected])
            )
            observation_rows = candidate_count * group_observations
            grouped = factor_rows if candidate_count > 1 else 0
            group_cost = GraphLikelihoodCost(
                factor_rows,
                observation_rows,
                1,
                len(selected),
                grouped,
                result.seconds,
            )
            self._total.add(group_cost)
            self._kernel[str(kernel)].add(group_cost)
            self._stage[str(stage)].add(group_cost)
            evaluator_name = self.compiled.model.evaluators[evaluator_index].name
            self._evaluator[evaluator_name].add(group_cost)
            weights = self.compiled.factor_observation_counts[selected]
            self._factor_rows[selected] += candidate_count
            self._factor_observation_rows[selected] += candidate_count * weights
            self._factor_logical_calls[selected] += 1
            if candidate_count > 1:
                self._factor_grouped_rows[selected] += candidate_count
            self._factor_physical_callbacks[int(np.min(selected))] += 1
            self._factor_seconds[selected] += (
                result.seconds * weights / max(1, group_observations)
            )
            if result.values is not None:
                output[:, positions] = result.values
            elif first_error is None:
                first_error = result.error
        if first_error is not None:
            raise first_error
        return output
