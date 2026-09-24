"""Restricted lme4-like formulas for additive factor-graph models.

The supported syntax is intentionally small: additive fixed terms, ``:`` and
``*`` interactions, random intercepts/slopes, ``|`` and ``||``, grouping
interactions, and ``/`` nesting. Categorical contrasts are chosen term by term:
the first span that needs a constant direction uses full indicators and later
spans use the first observed level as their reference. Formula compilation only
constructs the declarative graph. It also records centered, crossed-shift, and
strict two-level nesting routes when their predictor identities can be proved
exactly; failure to prove one leaves the generic graph transition in place.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from numbers import Real
from typing import Any

import numpy as np

from .factor_graph import (
    CenteredAssociation,
    CompiledFactorGraph,
    FactorEvaluator,
    FactorGraphModel,
    FixedBlock,
    InvariantShift,
    LikelihoodFactor,
    NestedRoute,
    RandomEffectTerm,
    _find_absorption_map,
    compile_factor_graph,
)

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class FormulaSyntaxError(ValueError):
    """Raised when a formula uses syntax outside the supported subset."""


@dataclass(frozen=True, slots=True)
class _DesignSpec:
    intercept: bool
    terms: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class _RandomSpec:
    design: _DesignSpec
    groupings: tuple[tuple[str, ...], ...]
    correlated: bool


@dataclass(frozen=True, slots=True)
class _ParsedFormula:
    response: str
    fixed: _DesignSpec
    random: tuple[_RandomSpec, ...]


@dataclass(frozen=True, slots=True)
class _Column:
    name: str
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class _GeneratedFixed:
    response: str
    response_index: int
    coefficient_names: tuple[str, ...]
    matrix: np.ndarray


@dataclass(frozen=True, slots=True)
class _GeneratedRandom:
    declaration: RandomEffectTerm
    source: tuple[int, int]
    grouping_index: int
    grouping_count: int
    grouping: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _GeneratedFixedBlock:
    declaration: FixedBlock
    response_index: int
    source_columns: tuple[int, ...]
    associated_terms: tuple[int, ...]


def _identifier(value: str, label: str) -> str:
    result = value.strip()
    if not _IDENTIFIER.fullmatch(result):
        raise FormulaSyntaxError(
            f"{label} must be an unquoted identifier; got {value!r}"
        )
    return result


def _split_additive(expression: str, label: str) -> tuple[tuple[int, str], ...]:
    """Split signs at depth zero and reject all nested parentheses."""

    text = expression.strip()
    if not text:
        raise FormulaSyntaxError(f"{label} cannot be empty")
    output: list[tuple[int, str]] = []
    depth = 0
    start = 0
    sign = 1
    for position, character in enumerate(text):
        if character == "(":
            if depth:
                raise FormulaSyntaxError("nested parentheses are not supported")
            depth = 1
        elif character == ")":
            if not depth:
                raise FormulaSyntaxError("unmatched ')' in formula")
            depth = 0
        elif depth == 0 and character in "+-":
            token = text[start:position].strip()
            if token:
                output.append((sign, token))
            elif position != 0:
                raise FormulaSyntaxError(f"empty term in {label}")
            sign = 1 if character == "+" else -1
            start = position + 1
    if depth:
        raise FormulaSyntaxError("unmatched '(' in formula")
    token = text[start:].strip()
    if not token:
        raise FormulaSyntaxError(f"empty term in {label}")
    output.append((sign, token))
    return tuple(output)


def _append_term(
    terms: list[tuple[str, ...]],
    seen: set[frozenset[str]],
    variables: Sequence[str],
) -> None:
    value = tuple(variables)
    if len(set(value)) != len(value):
        raise FormulaSyntaxError("an interaction cannot repeat a variable")
    key = frozenset(value)
    if key not in seen:
        seen.add(key)
        terms.append(value)


def _expand_model_term(
    token: str,
    terms: list[tuple[str, ...]],
    seen: set[frozenset[str]],
) -> None:
    if any(character in token for character in "()|~/"):
        raise FormulaSyntaxError(f"unsupported model term {token!r}")
    if "*" in token:
        if ":" in token:
            raise FormulaSyntaxError(
                "mixing '*' and ':' within one term is not supported"
            )
        variables = tuple(
            _identifier(item, "interaction variable") for item in token.split("*")
        )
        if len(variables) < 2:
            raise FormulaSyntaxError(f"malformed '*' interaction {token!r}")
        for size in range(1, len(variables) + 1):
            for selected in combinations(variables, size):
                _append_term(terms, seen, selected)
        return
    variables = tuple(_identifier(item, "model variable") for item in token.split(":"))
    _append_term(terms, seen, variables)


def _parse_design(expression: str, label: str) -> _DesignSpec:
    intercept = True
    terms: list[tuple[str, ...]] = []
    seen: set[frozenset[str]] = set()
    for sign, token in _split_additive(expression, label):
        if token == "0":
            if sign < 0:
                raise FormulaSyntaxError("'-0' is not supported")
            intercept = False
        elif token == "1":
            intercept = sign > 0
        elif sign < 0:
            raise FormulaSyntaxError(
                "subtraction is supported only as '- 1' to remove an intercept"
            )
        else:
            _expand_model_term(token, terms, seen)
    return _DesignSpec(intercept, tuple(terms))


def _expand_grouping(expression: str) -> tuple[tuple[str, ...], ...]:
    if any(character in expression for character in "+-*()|~"):
        raise FormulaSyntaxError(
            "grouping expressions support only identifiers, ':', and '/'"
        )
    pieces = expression.split("/")
    if any(not item.strip() for item in pieces):
        raise FormulaSyntaxError(f"malformed nesting expression {expression!r}")
    prefix: list[str] = []
    output: list[tuple[str, ...]] = []
    for piece in pieces:
        variables = [
            _identifier(item, "grouping variable") for item in piece.split(":")
        ]
        prefix.extend(variables)
        if len(set(prefix)) != len(prefix):
            raise FormulaSyntaxError("a grouping expression repeats a variable")
        output.append(tuple(prefix))
    return tuple(output)


def _parse_random(token: str) -> _RandomSpec:
    if not (token.startswith("(") and token.endswith(")")):
        raise FormulaSyntaxError("parentheses may contain only random-effect terms")
    inside = token[1:-1].strip()
    if "||" in inside:
        if inside.count("||") != 1 or "|" in inside.replace("||", ""):
            raise FormulaSyntaxError(f"malformed random-effect bar in {token!r}")
        left, right = inside.split("||")
        correlated = False
    else:
        if inside.count("|") != 1:
            raise FormulaSyntaxError(f"random term needs exactly one bar: {token!r}")
        left, right = inside.split("|")
        correlated = True
    design = _parse_design(left, "random-effect design")
    groupings = _expand_grouping(right.strip())
    return _RandomSpec(design, groupings, correlated)


def _parse_formula(text: str, expected_response: str | None) -> _ParsedFormula:
    if not isinstance(text, str):
        raise TypeError("each formula must be a string")
    if text.count("~") != 1:
        raise FormulaSyntaxError("each formula must contain exactly one '~'")
    left, right = text.split("~")
    if left.strip():
        response = _identifier(left, "response parameter")
        if expected_response is not None and response != expected_response:
            raise FormulaSyntaxError(
                f"formula response {response!r} does not match mapping key "
                f"{expected_response!r}"
            )
    elif expected_response is not None:
        response = _identifier(expected_response, "response parameter")
    else:
        raise FormulaSyntaxError("a single formula needs a response name before '~'")

    intercept = True
    fixed_terms: list[tuple[str, ...]] = []
    fixed_seen: set[frozenset[str]] = set()
    random: list[_RandomSpec] = []
    for sign, token in _split_additive(right, "formula right-hand side"):
        contains_parenthesis = "(" in token or ")" in token
        if contains_parenthesis:
            if sign < 0:
                raise FormulaSyntaxError("random-effect terms cannot be subtracted")
            random.append(_parse_random(token))
        elif token == "0":
            if sign < 0:
                raise FormulaSyntaxError("'-0' is not supported")
            intercept = False
        elif token == "1":
            intercept = sign > 0
        elif sign < 0:
            raise FormulaSyntaxError(
                "subtraction is supported only as '- 1' to remove an intercept"
            )
        else:
            _expand_model_term(token, fixed_terms, fixed_seen)
    return _ParsedFormula(
        response,
        _DesignSpec(intercept, tuple(fixed_terms)),
        tuple(random),
    )


def _normalise_formulas(
    formulas: str | Mapping[str, str],
) -> tuple[_ParsedFormula, ...]:
    if isinstance(formulas, str):
        return (_parse_formula(formulas, None),)
    if not isinstance(formulas, Mapping) or not formulas:
        raise TypeError("formulas must be a formula string or a nonempty mapping")
    parsed: list[_ParsedFormula] = []
    for name, formula in formulas.items():
        if not isinstance(name, str):
            raise TypeError("formula mapping keys must be strings")
        parsed.append(_parse_formula(formula, _identifier(name, "response parameter")))
    names = [item.response for item in parsed]
    if len(set(names)) != len(names):
        raise FormulaSyntaxError("response parameter names must be unique")
    return tuple(parsed)


def _data_column(data: Mapping[str, Any], name: str, factor_count: int) -> np.ndarray:
    if name not in data:
        raise KeyError(f"formula variable {name!r} is absent from data")
    values = np.asarray(data[name])
    if values.ndim != 1 or values.shape[0] != factor_count:
        raise ValueError(f"data column {name!r} must have one scalar value per factor")
    return values


def _python_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _is_missing(value: Any) -> bool:
    value = _python_scalar(value)
    if value is None:
        return True
    try:
        unequal = np.not_equal(value, value)
    except (TypeError, ValueError):
        return False
    if isinstance(unequal, (bool, np.bool_)):
        return bool(unequal)
    # pandas.NA deliberately propagates through comparisons instead of
    # returning bool.  Detect that scalar sentinel without importing pandas;
    # arrays and arbitrary objects with ambiguous truth remain non-missing and
    # are rejected later as non-scalar data.
    kind = type(value)
    return bool(
        kind.__name__ == "NAType"
        and kind.__module__.startswith("pandas.")
        and unequal is value
    )


def _category_key(value: Any, name: str) -> tuple[type[Any], Any]:
    value = _python_scalar(value)
    try:
        hash(value)
    except TypeError as error:
        raise TypeError(f"data column {name!r} contains a non-scalar value") from error
    return type(value), value


def _level_text(value: Any) -> str:
    value = _python_scalar(value)
    return value if isinstance(value, str) else repr(value)


def _variable_columns(
    data: Mapping[str, Any],
    name: str,
    factor_count: int,
    active: np.ndarray,
    *,
    full_categorical: bool,
) -> tuple[_Column, ...]:
    raw = _data_column(data, name, factor_count)
    active_values = [_python_scalar(raw[index]) for index in np.flatnonzero(active)]
    if any(_is_missing(value) for value in active_values):
        raise ValueError(f"active rows of model variable {name!r} contain missing data")
    numeric = np.issubdtype(raw.dtype, np.number) and not np.issubdtype(
        raw.dtype, np.bool_
    )
    if raw.dtype.kind == "O" and active_values:
        numeric = all(
            isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            for value in active_values
        )
    if numeric:
        if np.issubdtype(raw.dtype, np.complexfloating):
            raise TypeError(f"complex model variable {name!r} is not supported")
        values = np.zeros(factor_count, dtype=float)
        try:
            values[active] = np.asarray(raw[active], dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError(f"model variable {name!r} is not numeric") from error
        if not np.all(np.isfinite(values[active])):
            raise ValueError(f"model variable {name!r} must be finite")
        return (_Column(name, values),)

    levels: dict[tuple[type[Any], Any], Any] = {}
    for value in active_values:
        key = _category_key(value, name)
        levels.setdefault(key, value)
    selected = tuple(levels.items())
    if not full_categorical:
        selected = selected[1:]
    output: list[_Column] = []
    used_names: set[str] = set()
    marker = "" if full_categorical else "T."
    for key, value in selected:
        column_name = f"{name}[{marker}{_level_text(value)}]"
        if column_name in used_names:
            raise ValueError(
                f"categorical labels in data column {name!r} are ambiguous"
            )
        used_names.add(column_name)
        encoded = np.zeros(factor_count, dtype=float)
        for index in np.flatnonzero(active):
            encoded[index] = float(_category_key(raw[index], name) == key)
        output.append(_Column(column_name, encoded))
    return tuple(output)


def _categorical_variable(
    data: Mapping[str, Any], name: str, factor_count: int, active: np.ndarray
) -> bool:
    raw = _data_column(data, name, factor_count)
    active_values = [_python_scalar(raw[index]) for index in np.flatnonzero(active)]
    numeric = np.issubdtype(raw.dtype, np.number) and not np.issubdtype(
        raw.dtype, np.bool_
    )
    if raw.dtype.kind == "O" and active_values:
        numeric = all(
            isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            for value in active_values
        )
    return not numeric


def _design_matrix(
    data: Mapping[str, Any],
    spec: _DesignSpec,
    factor_count: int,
    active: np.ndarray,
) -> tuple[tuple[str, ...], np.ndarray]:
    columns: list[_Column] = []
    if spec.intercept:
        columns.append(_Column("(Intercept)", active.astype(float)))
    cache: dict[tuple[str, bool], tuple[_Column, ...]] = {}
    represented: set[frozenset[str]] = {frozenset()} if spec.intercept else set()
    ordered_terms = tuple(
        term
        for _, term in sorted(
            enumerate(spec.terms), key=lambda item: (len(item[1]), item[0])
        )
    )
    for term in ordered_terms:
        term_set = frozenset(term)
        full_variables = {
            variable
            for variable in term
            if _categorical_variable(data, variable, factor_count, active)
            and frozenset(item for item in term if item != variable) not in represented
        }
        if len(full_variables) > 1:
            raise FormulaSyntaxError(
                "an interaction containing multiple categorical variables "
                "without their lower-order terms is not supported; add the "
                "lower-order terms or construct the design explicitly"
            )
        pieces: list[tuple[_Column, ...]] = []
        for variable in term:
            full = variable in full_variables
            key = (variable, full)
            if key not in cache:
                cache[key] = _variable_columns(
                    data,
                    variable,
                    factor_count,
                    active,
                    full_categorical=full,
                )
            pieces.append(cache[key])
        for selected in product(*pieces):
            values = np.ones(factor_count, dtype=float)
            for column in selected:
                values *= column.values
            columns.append(_Column(":".join(item.name for item in selected), values))
        represented.add(term_set)
        for variable in full_variables:
            represented.add(frozenset(item for item in term if item != variable))
    names = tuple(item.name for item in columns)
    if len(set(names)) != len(names):
        raise ValueError("formula generated duplicate coefficient names")
    if not columns:
        return (), np.empty((factor_count, 0), dtype=float)
    return names, np.column_stack([item.values for item in columns])


def _group_membership(
    data: Mapping[str, Any], variables: tuple[str, ...], factor_count: int
) -> tuple[tuple[str, ...], tuple[int | None, ...], np.ndarray]:
    columns = tuple(_data_column(data, name, factor_count) for name in variables)
    levels: dict[tuple[tuple[type[Any], Any], ...], int] = {}
    level_names: list[str] = []
    memberships: list[int | None] = []
    active = np.ones(factor_count, dtype=bool)
    for row in range(factor_count):
        values = tuple(_python_scalar(column[row]) for column in columns)
        if any(_is_missing(value) for value in values):
            memberships.append(None)
            active[row] = False
            continue
        key = tuple(
            _category_key(value, name)
            for name, value in zip(variables, values, strict=True)
        )
        if key not in levels:
            levels[key] = len(levels)
            if len(variables) == 1:
                label = _level_text(values[0])
            else:
                label = ":".join(
                    f"{name}={_level_text(value)}"
                    for name, value in zip(variables, values, strict=True)
                )
            if label in level_names:
                raise ValueError(
                    "grouping level labels are ambiguous; pre-encode the group"
                )
            level_names.append(label)
        memberships.append(levels[key])
    if not level_names:
        group = ":".join(variables)
        raise ValueError(f"grouping term {group!r} has no observed levels")
    return tuple(level_names), tuple(memberships), active


def _positive_number(value: Any, label: str, *, at_most_one: bool = False) -> float:
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
        or float(value) <= 0.0
        or (at_most_one and float(value) > 1.0)
    ):
        suffix = " in (0, 1]" if at_most_one else " positive and finite"
        raise ValueError(f"{label} must be{suffix}")
    return float(value)


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    occurrence = 2
    while f"{base}#{occurrence}" in used:
        occurrence += 1
    result = f"{base}#{occurrence}"
    used.add(result)
    return result


def _formula_membership(term: _GeneratedRandom) -> np.ndarray:
    """Return formula-generated memberships with missing rows encoded as -1."""

    return np.asarray(
        [
            -1 if value is None else int(value)
            for value in term.declaration.factor_levels
        ],
        dtype=np.int64,
    )


def _effective_random_column(term: _GeneratedRandom, column: int) -> np.ndarray:
    """Return the exact predictor column after applying random-term incidence."""

    values = np.array(term.declaration.design[:, :, column], copy=True)
    values[_formula_membership(term) < 0] = 0.0
    return values


def _matching_random_map(
    fixed_name: str,
    fixed_values: np.ndarray,
    term: _GeneratedRandom,
) -> np.ndarray | None:
    """Keep an existing exact selector, otherwise certify the levelwise span."""

    if fixed_name in term.declaration.coefficient_names:
        column = term.declaration.coefficient_names.index(fixed_name)
        if np.array_equal(fixed_values, _effective_random_column(term, column)):
            return np.eye(len(term.declaration.coefficient_names))[
                :, column : column + 1
            ]
    return _find_absorption_map(
        fixed_values[:, :, None],
        term.declaration.design,
        _formula_membership(term),
        len(term.declaration.level_names),
    )


def _strict_parent_map(
    parent: _GeneratedRandom,
    child: _GeneratedRandom,
) -> tuple[int, ...] | None:
    """Prove that every generated child level belongs to exactly one parent."""

    parent_membership = _formula_membership(parent)
    child_membership = _formula_membership(child)
    if np.any(parent_membership < 0) or np.any(child_membership < 0):
        return None
    output = np.full(len(child.declaration.level_names), -1, dtype=np.int64)
    for parent_level, child_level in zip(
        parent_membership, child_membership, strict=True
    ):
        previous = output[child_level]
        if previous >= 0 and previous != parent_level:
            return None
        output[child_level] = parent_level
    if np.any(output < 0):
        return None
    return tuple(int(value) for value in output)


def _grouping_is_nested(
    left: _GeneratedRandom,
    right: _GeneratedRandom,
) -> bool:
    """Recognize explicit slash nesting or a strict grouping-variable refinement."""

    if left.source == right.source and left.grouping_index != right.grouping_index:
        return True
    left_variables = frozenset(left.grouping)
    right_variables = frozenset(right.grouping)
    return left_variables < right_variables or right_variables < left_variables


def _merge_fixed_only_blocks(
    blocks: list[_GeneratedFixedBlock],
    response_names: tuple[str, ...],
    used_names: set[str],
) -> list[_GeneratedFixedBlock]:
    """Jointly block independent fixed-only columns across response channels."""

    positions = [
        index for index, block in enumerate(blocks) if not block.associated_terms
    ]
    if len(positions) < 2:
        return blocks
    selected = [blocks[index] for index in positions]
    dimension = sum(block.declaration.prior_mean.size for block in selected)
    design = np.concatenate([block.declaration.design for block in selected], axis=2)
    mean = np.concatenate([block.declaration.prior_mean for block in selected])
    covariance = np.zeros((dimension, dimension))
    coefficient_names: list[str] = []
    start = 0
    for block in selected:
        width = block.declaration.prior_mean.size
        stop = start + width
        covariance[start:stop, start:stop] = block.declaration.prior_covariance
        response = response_names[block.response_index]
        coefficient_names.extend(
            f"{response}:{name}" for name in block.declaration.coefficient_names
        )
        start = stop
    declaration = FixedBlock(
        _unique_name("fixed:joint", used_names),
        tuple(coefficient_names),
        design,
        mean,
        covariance,
        selected[0].declaration.pcn_scale,
    )
    merged = _GeneratedFixedBlock(
        declaration,
        -1,
        tuple(range(dimension)),
        (),
    )
    selected_positions = set(positions)
    output: list[_GeneratedFixedBlock] = []
    for index, block in enumerate(blocks):
        if index == positions[0]:
            output.append(merged)
        elif index not in selected_positions:
            output.append(block)
    return output


def factor_graph_from_formula(
    formulas: str | Mapping[str, str],
    data: Mapping[str, Any],
    *,
    factors: Sequence[LikelihoodFactor],
    evaluators: Sequence[FactorEvaluator],
    fixed_prior_mean: float = 0.0,
    fixed_prior_scale: float = 10.0,
    huang_wand_df: float = 2.0,
    huang_wand_scale: float = 1.0,
    fixed_pcn_scale: float = 0.25,
    random_pcn_scale: float = 0.25,
    target_id: str | None = None,
) -> FactorGraphModel:
    """Compile restricted formulas into the declarative graph IR.

    A formula string names one response parameter on its left-hand side.  For
    multiple parameters, pass an insertion-ordered mapping whose values use
    either the matching left-hand side or an empty one, for example
    ``{"drift": "~ x + (1 | participant)", "boundary": "~ 1"}``.

    Missing values in grouping columns mean that the corresponding likelihood
    factor is not incident to that random-effect family.  Missing active fixed
    or slope values are rejected.
    """

    if not isinstance(data, Mapping):
        raise TypeError("data must be a mapping from variable names to columns")
    parsed = _normalise_formulas(formulas)
    factor_values = tuple(factors)
    evaluator_values = tuple(evaluators)
    factor_count = len(factor_values)
    if factor_count == 0:
        raise ValueError("at least one likelihood factor is required")
    if any(not isinstance(item, LikelihoodFactor) for item in factor_values):
        raise TypeError("factors must contain LikelihoodFactor declarations")
    if any(not isinstance(item, FactorEvaluator) for item in evaluator_values):
        raise TypeError("evaluators must contain FactorEvaluator declarations")

    if (
        not isinstance(fixed_prior_mean, Real)
        or isinstance(fixed_prior_mean, (bool, np.bool_))
        or not np.isfinite(fixed_prior_mean)
    ):
        raise ValueError("fixed_prior_mean must be finite")
    prior_mean = float(fixed_prior_mean)
    prior_scale = _positive_number(fixed_prior_scale, "fixed_prior_scale")
    degrees = _positive_number(huang_wand_df, "huang_wand_df")
    random_scale = _positive_number(huang_wand_scale, "huang_wand_scale")
    fixed_step = _positive_number(fixed_pcn_scale, "fixed_pcn_scale", at_most_one=True)
    random_step = _positive_number(
        random_pcn_scale, "random_pcn_scale", at_most_one=True
    )

    response_names = tuple(item.response for item in parsed)
    response_count = len(response_names)
    generated_fixed: list[_GeneratedFixed] = []
    generated_random: list[_GeneratedRandom] = []
    used_names: set[str] = set()
    all_rows = np.ones(factor_count, dtype=bool)

    for response_index, formula in enumerate(parsed):
        fixed_names, fixed_matrix = _design_matrix(
            data, formula.fixed, factor_count, all_rows
        )
        if fixed_names:
            generated_fixed.append(
                _GeneratedFixed(
                    formula.response, response_index, fixed_names, fixed_matrix
                )
            )

        for random_index, random in enumerate(formula.random):
            for grouping_index, grouping in enumerate(random.groupings):
                group_name = ":".join(grouping)
                levels, membership, active = _group_membership(
                    data, grouping, factor_count
                )
                coefficient_names, matrix = _design_matrix(
                    data, random.design, factor_count, active
                )
                if not coefficient_names:
                    raise FormulaSyntaxError(
                        f"random term for {group_name!r} has no coefficients"
                    )
                if random.correlated:
                    dimension = len(coefficient_names)
                    design = np.zeros((factor_count, response_count, dimension))
                    design[:, response_index, :] = matrix
                    base = (
                        f"{formula.response}:"
                        f"({' + '.join(coefficient_names)} | {group_name})"
                    )
                    declaration = RandomEffectTerm(
                        _unique_name(base, used_names),
                        levels,
                        coefficient_names,
                        membership,
                        design,
                        degrees,
                        random_scale,
                        random_step,
                    )
                    generated_random.append(
                        _GeneratedRandom(
                            declaration,
                            (response_index, random_index),
                            grouping_index,
                            len(random.groupings),
                            grouping,
                        )
                    )
                else:
                    for column, coefficient_name in enumerate(coefficient_names):
                        design = np.zeros((factor_count, response_count, 1))
                        design[:, response_index, 0] = matrix[:, column]
                        base = (
                            f"{formula.response}:({coefficient_name} || {group_name})"
                        )
                        declaration = RandomEffectTerm(
                            _unique_name(base, used_names),
                            levels,
                            (coefficient_name,),
                            membership,
                            design,
                            degrees,
                            random_scale,
                            random_step,
                        )
                        generated_random.append(
                            _GeneratedRandom(
                                declaration,
                                (response_index, random_index),
                                grouping_index,
                                len(random.groupings),
                                grouping,
                            )
                        )

    # A centered update needs every column in its fixed block to be represented
    # by the same random-effect terms.  Because the formula API declares an
    # independent equal-variance Gaussian prior, splitting the original block
    # along those exact association sets leaves the target unchanged.  Empty
    # association sets are deliberately kept together as one fixed-only block.
    fixed_blocks: list[_GeneratedFixedBlock] = []
    centered_associations: list[CenteredAssociation] = []
    for fixed in generated_fixed:
        full_design = np.zeros(
            (factor_count, response_count, len(fixed.coefficient_names))
        )
        full_design[:, fixed.response_index, :] = fixed.matrix
        groups: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
        maps: dict[tuple[int, int], np.ndarray] = {}
        for column, coefficient_name in enumerate(fixed.coefficient_names):
            for term_index, term in enumerate(generated_random):
                if term.source[0] != fixed.response_index:
                    continue
                mapping = _matching_random_map(
                    coefficient_name, full_design[:, :, column], term
                )
                if mapping is not None:
                    maps[column, term_index] = mapping
            associated = tuple(
                term_index
                for term_index in range(len(generated_random))
                if (column, term_index) in maps
            )
            # Preserve existing exact selector blocks, particularly the blocks
            # required by strict nested routes. Newly absorbable columns need
            # not share their coefficient names or common maps.
            selectors = tuple(
                term_index
                for term_index in associated
                if coefficient_name
                in generated_random[term_index].declaration.coefficient_names
                and np.array_equal(
                    full_design[:, :, column],
                    _effective_random_column(
                        generated_random[term_index],
                        generated_random[
                            term_index
                        ].declaration.coefficient_names.index(coefficient_name),
                    ),
                )
            )
            groups.setdefault((associated, selectors), []).append(column)

        for (associated, _), source_columns_list in groups.items():
            source_columns = tuple(source_columns_list)
            dimension = len(source_columns)
            declaration = FixedBlock(
                _unique_name(f"fixed:{fixed.response}", used_names),
                tuple(fixed.coefficient_names[index] for index in source_columns),
                full_design[:, :, source_columns],
                np.full(dimension, prior_mean),
                np.eye(dimension) * prior_scale**2,
                fixed_step,
            )
            built = _GeneratedFixedBlock(
                declaration,
                fixed.response_index,
                source_columns,
                associated,
            )
            fixed_blocks.append(built)
            for term_index in associated:
                term = generated_random[term_index]
                selected = [maps[column, term_index] for column in source_columns]
                if any(mapping.ndim == 3 for mapping in selected):
                    selected = [
                        np.broadcast_to(
                            mapping,
                            (
                                len(term.declaration.level_names),
                                len(term.declaration.coefficient_names),
                                1,
                            ),
                        )
                        for mapping in selected
                    ]
                selector = np.concatenate(selected, axis=-1)
                centered_associations.append(
                    CenteredAssociation(
                        declaration.name,
                        term.declaration.name,
                        selector,
                    )
                )

    fixed_blocks = _merge_fixed_only_blocks(fixed_blocks, response_names, used_names)

    # Slash syntax creates prefix groupings.  Wire the strict two-level case to
    # the likelihood-saving nested kernel only when all algebraic and incidence
    # identities are established exactly.  Otherwise the ordinary sequential
    # graph scan remains available without changing the target.
    by_source: dict[tuple[int, int], dict[int, list[int]]] = {}
    for term_index, term in enumerate(generated_random):
        by_source.setdefault(term.source, {}).setdefault(
            term.grouping_index, []
        ).append(term_index)
    nested_routes: list[NestedRoute] = []
    routed_fixed: set[int] = set()
    routed_terms: set[int] = set()
    route_names: set[str] = set()
    for source in sorted(by_source):
        grouped = by_source[source]
        source_terms = [
            generated_random[index] for indices in grouped.values() for index in indices
        ]
        if not source_terms or source_terms[0].grouping_count != 2:
            continue
        if set(grouped) != {0, 1}:
            continue
        for parent_index in grouped[0]:
            parent = generated_random[parent_index]
            children = [
                index
                for index in grouped[1]
                if generated_random[index].declaration.coefficient_names
                == parent.declaration.coefficient_names
            ]
            if len(children) != 1:
                continue
            child_index = children[0]
            child = generated_random[child_index]
            if parent_index in routed_terms or child_index in routed_terms:
                continue
            parent_of_child = _strict_parent_map(parent, child)
            if parent_of_child is None or not np.array_equal(
                parent.declaration.design, child.declaration.design
            ):
                continue
            candidates = [
                index
                for index, block in enumerate(fixed_blocks)
                if index not in routed_fixed
                and block.response_index == source[0]
                and block.declaration.coefficient_names
                == parent.declaration.coefficient_names
                and np.array_equal(block.declaration.design, parent.declaration.design)
            ]
            if len(candidates) != 1:
                continue
            fixed_index = candidates[0]
            name = _unique_name(
                f"{parent.declaration.name}/{child.declaration.name}", route_names
            )
            nested_routes.append(
                NestedRoute(
                    name,
                    fixed_blocks[fixed_index].declaration.name,
                    parent.declaration.name,
                    child.declaration.name,
                    parent_of_child,
                )
            )
            routed_fixed.add(fixed_index)
            routed_terms.update((parent_index, child_index))

    # Non-nested terms have an exact one-dimensional null direction whenever
    # same-named effective design columns agree elementwise, including matching
    # partial-incidence patterns.  Declare those shifts once per term pair and
    # column; no numerical fit is attempted.
    invariant_shifts: list[InvariantShift] = []
    shift_names: set[str] = set()
    for left_index, right_index in combinations(range(len(generated_random)), 2):
        if left_index in routed_terms or right_index in routed_terms:
            continue
        left = generated_random[left_index]
        right = generated_random[right_index]
        if (
            left.source[0] != right.source[0]
            or left.grouping == right.grouping
            or _grouping_is_nested(left, right)
        ):
            continue
        common_names = tuple(
            name
            for name in left.declaration.coefficient_names
            if name in right.declaration.coefficient_names
        )
        for coefficient_name in common_names:
            left_column = left.declaration.coefficient_names.index(coefficient_name)
            right_column = right.declaration.coefficient_names.index(coefficient_name)
            if not np.array_equal(
                _effective_random_column(left, left_column),
                _effective_random_column(right, right_column),
            ):
                continue
            positive = np.zeros(len(left.declaration.coefficient_names))
            negative = np.zeros(len(right.declaration.coefficient_names))
            positive[left_column] = 1.0
            negative[right_column] = 1.0
            name = _unique_name(
                f"{left.declaration.name}<->{right.declaration.name}:"
                f"{coefficient_name}",
                shift_names,
            )
            invariant_shifts.append(
                InvariantShift(
                    name,
                    left.declaration.name,
                    positive,
                    right.declaration.name,
                    negative,
                )
            )

    return FactorGraphModel(
        response_names=response_names,
        factors=factor_values,
        evaluators=evaluator_values,
        fixed_blocks=tuple(item.declaration for item in fixed_blocks),
        random_effect_terms=tuple(item.declaration for item in generated_random),
        centered_associations=tuple(centered_associations),
        invariant_shifts=tuple(invariant_shifts),
        nested_routes=tuple(nested_routes),
        target_id=target_id,
    )


def compile_formula(
    formulas: str | Mapping[str, str],
    data: Mapping[str, Any],
    *,
    factors: Sequence[LikelihoodFactor],
    evaluators: Sequence[FactorEvaluator],
    fixed_prior_mean: float = 0.0,
    fixed_prior_scale: float = 10.0,
    huang_wand_df: float = 2.0,
    huang_wand_scale: float = 1.0,
    fixed_pcn_scale: float = 0.25,
    random_pcn_scale: float = 0.25,
    target_id: str | None = None,
) -> CompiledFactorGraph:
    """Construct and validate a compiled graph from restricted formulas."""

    return compile_factor_graph(
        factor_graph_from_formula(
            formulas,
            data,
            factors=factors,
            evaluators=evaluators,
            fixed_prior_mean=fixed_prior_mean,
            fixed_prior_scale=fixed_prior_scale,
            huang_wand_df=huang_wand_df,
            huang_wand_scale=huang_wand_scale,
            fixed_pcn_scale=fixed_pcn_scale,
            random_pcn_scale=random_pcn_scale,
            target_id=target_id,
        )
    )


__all__ = ["FormulaSyntaxError", "compile_formula", "factor_graph_from_formula"]
