"""Controlled Phase C time-series expression builder."""

import logging
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from .expr_phase_policy import is_phase_c_enabled
from .mutation_engine import (
    ControlledMutationEngine,
    extract_field_names as extract_mutation_field_names,
    extract_lookbacks as extract_mutation_lookbacks,
    is_mutation_engine_enabled,
    parse_mutation_share,
)
from .result_aware_generation import (
    PHASE_C_HEAVY_OPERATORS,
    PHASE_C_LIGHT_OPERATORS,
    PhaseCOperatorBudgetAllocator,
    ResultAwarePhaseCAdvisor,
    is_result_aware_generation_enabled,
)

logger = logging.getLogger(__name__)


class ControlledTsExpressionBuilder:
    """Build deterministic scalar Phase C time-series expressions."""

    SHORT_LOOKBACKS = (5, 10)
    MEDIUM_LOOKBACKS = (20, 30)
    LONG_LOOKBACKS = (60,)
    LOOKBACK_ROTATION = SHORT_LOOKBACKS + MEDIUM_LOOKBACKS + LONG_LOOKBACKS
    VALID_LOOKBACKS = set(SHORT_LOOKBACKS + MEDIUM_LOOKBACKS + LONG_LOOKBACKS)
    UNARY_LOOKBACKS = {
        "ts_mean": 20,
        "ts_delta": 5,
        "ts_rank": 20,
        "ts_std_dev": 20,
        "ts_zscore": 20,
        "ts_min": 20,
        "ts_max": 20,
    }
    BINARY_LOOKBACKS = {
        "ts_corr": 20,
        "ts_covariance": 20,
        "ts_regression": 60,
    }
    CONTROLLED_WHITELIST = tuple(UNARY_LOOKBACKS) + tuple(BINARY_LOOKBACKS)
    BLOCKED_GUESSED_TS = {
        "ts_add",
        "ts_subtract",
        "ts_multiply",
        "ts_divide",
        "ts_log",
        "ts_sqrt",
    }
    REQUIRED_BASE_OPERATORS = {"rank", "reverse", "zscore", "subtract", "abs"}
    NUMERIC_FIELD_TYPES = {"matrix", "regular", "scalar", "numeric", "float", "integer", "double"}
    UNSAFE_OUTPUT_TYPES = {"vector", "group", "event", "events"}
    MAX_FIELD_USES = 3
    FAMILIES = (
        "momentum_revision",
        "level_normalization",
        "stability_volatility",
        "fundamental_trend_quality",
        "model_prediction_stability",
        "pairwise_relationship",
    )

    def __init__(self, operators: List[Dict], data_fields: List[Dict]):
        self.operators = operators or []
        self.data_fields = data_fields or []
        self.available_operator_names = {
            self._operator_name(op).lower()
            for op in self.operators
            if self._operator_name(op)
        }
        self.last_rejection_reason = ""
        self.generated_expressions = set()
        self.field_use_counts = Counter()
        self.pair_use_counts = Counter()
        self.family_use_counts = Counter()
        self.operator_family_use_counts = Counter()
        self.family_cursor = 0
        self.lookback_cursor = 0
        self.result_aware_advisor = ResultAwarePhaseCAdvisor() if is_result_aware_generation_enabled() else None
        self.operator_budget_allocator = PhaseCOperatorBudgetAllocator()
        self.mutation_engine = ControlledMutationEngine() if is_mutation_engine_enabled() else None
        self.mutation_share = parse_mutation_share() if self.mutation_engine is not None else 0.0
        self.total_phase_c_builds = 0
        self.mutation_phase_c_builds = 0
        self.economic_enabled = is_phase_c_enabled() and _economic_alpha_library_flag_enabled()
        self.economic_family_explore_share = 0.0
        self.economic_top_field_share = 0.0
        self.economic_heavy_share_cap = 0.0
        self.economic_phase_c_builds = 0
        self.economic_heavy_builds = 0
        self.alpha_quality_gate_enabled = False
        self.alpha_min_quality_score = 0.0
        self.alpha_top_field_share = 0.70
        self.alpha_explore_share = 0.30
        self.alpha_heavy_min_score = 0.75
        if self.economic_enabled:
            self.economic_family_explore_share = _parse_economic_family_explore_share()
            self.economic_top_field_share = _parse_economic_top_field_share()
            self.economic_heavy_share_cap = _parse_economic_heavy_share_cap()
            _record_counter("economic_alpha_library_enabled")
            self.alpha_quality_gate_enabled = _alpha_quality_gate_flag_enabled()
            if self.alpha_quality_gate_enabled:
                self.alpha_min_quality_score = _parse_alpha_min_quality_score()
                self.alpha_top_field_share = _parse_alpha_top_field_share()
                self.alpha_explore_share = _parse_alpha_explore_share()
                self.alpha_heavy_min_score = _parse_alpha_heavy_min_score()
                self.economic_top_field_share = self.alpha_top_field_share
                _record_counter("alpha_quality_gate_enabled")

    def build(self, family: str = None) -> Optional[str]:
        self.last_rejection_reason = ""
        if not is_phase_c_enabled():
            return self._reject("phase_c_not_enabled")

        fields = self._numeric_fields()
        if not fields:
            if any(self._is_event_field(field) for field in self.data_fields):
                return self._reject("ts_event_field_rejected")
            return self._reject("ts_field_type_incompatible")

        if not any(name in self.available_operator_names for name in self.CONTROLLED_WHITELIST):
            return self._reject("ts_operator_not_whitelisted")

        if family is None and sum(1 for name in self.CONTROLLED_WHITELIST if name in self.available_operator_names) == 1:
            expression_info = self._build_direct_operator_expression(fields)
            if expression_info:
                expression, lookback, used_fields = expression_info
                valid, reason = self.validate_expression_shape(expression)
                if valid and expression not in self.generated_expressions:
                    self.generated_expressions.add(expression)
                    for field_id in used_fields:
                        self.field_use_counts[field_id] += 1
                    _record_phase_c_hit(expression, "direct_whitelist", lookback)
                    self.total_phase_c_builds += 1
                    return expression
                self._reject(reason or "ts_duplicate_expression_rejected")

        if family is None:
            mutation_info = self._build_mutation_expression(fields)
            if mutation_info:
                expression, lookback, used_fields, family_name = mutation_info
                valid, reason = self.validate_expression_shape(expression)
                if valid and expression not in self.generated_expressions:
                    self.generated_expressions.add(expression)
                    self.family_use_counts[family_name] += 1
                    for field_id in used_fields:
                        self.field_use_counts[field_id] += 1
                    for operator in extract_operator_names(expression):
                        if operator.startswith("ts_"):
                            self.operator_family_use_counts[operator] += 1
                    self.mutation_phase_c_builds += 1
                    self.total_phase_c_builds += 1
                    _record_counter("mutation_budget_used")
                    _record_phase_c_hit(expression, family_name, lookback)
                    return expression
                _record_counter("mutation_rejected_unsafe")
                self._reject(reason or "ts_duplicate_expression_rejected")

            if self._result_aware_has_useful_memory():
                expression = self._accept_expression_info(self._build_budgeted_expression(fields))
                if expression:
                    return expression

            expression = self._accept_expression_info(self._build_economic_expression(fields), economic=True)
            if expression:
                return expression

            expression = self._accept_expression_info(self._build_budgeted_expression(fields))
            if expression:
                return expression

        families = [family] if family else self._rotated_families()
        for family_name in families:
            expression_info = self._build_family_expression(family_name, fields)
            if not expression_info:
                _record_family_retry(family_name)
                continue

            expression, lookback, used_fields = expression_info
            valid, reason = self.validate_expression_shape(expression)
            if not valid:
                self._reject(reason)
                continue
            if expression in self.generated_expressions:
                self._reject("ts_duplicate_expression_rejected")
                _record_family_retry(family_name)
                continue

            self.generated_expressions.add(expression)
            self.family_use_counts[family_name] += 1
            for field_id in used_fields:
                self.field_use_counts[field_id] += 1
            for operator in extract_operator_names(expression):
                if operator.startswith("ts_"):
                    self.operator_family_use_counts[operator] += 1
            _record_phase_c_hit(expression, family_name, lookback)
            self.total_phase_c_builds += 1
            return expression

        if family is None:
            expression_info = self._build_direct_operator_expression(fields)
            if expression_info:
                expression, lookback, used_fields = expression_info
                valid, reason = self.validate_expression_shape(expression)
                if valid and expression not in self.generated_expressions:
                    self.generated_expressions.add(expression)
                    for field_id in used_fields:
                        self.field_use_counts[field_id] += 1
                    _record_phase_c_hit(expression, "direct_whitelist", lookback)
                    self.total_phase_c_builds += 1
                    return expression
                self._reject(reason or "ts_duplicate_expression_rejected")

        return None if self.last_rejection_reason else self._reject("ts_operator_not_whitelisted")

    def _build_mutation_expression(self, fields: List[Dict]) -> Optional[Tuple[str, int, List[str], str]]:
        if self.mutation_engine is None or self.mutation_share <= 0:
            return None
        projected_total = self.total_phase_c_builds + 1
        if self.mutation_phase_c_builds >= self.mutation_share * projected_total:
            return None

        operator, lane = self.operator_budget_allocator.choose_operator(self.available_operator_names)
        if not operator:
            _record_counter("mutation_fallback_to_result_aware")
            return None

        try:
            candidates = self.mutation_engine.generate_candidates(
                limit=20,
                compatible_fields=fields,
                allow_reverse=False,
                include_wrappers=False,
            )
        except Exception as exc:
            logger.debug("Mutation engine failed; falling back to result-aware path: %s", exc)
            _record_counter("mutation_fallback_to_result_aware")
            return None

        for candidate in candidates:
            expression = candidate.expression
            if expression in self.generated_expressions:
                _record_counter("mutation_duplicate_skipped")
                continue
            ts_operator = self._primary_ts_operator(expression)
            if not ts_operator:
                _record_counter("mutation_rejected_unsafe")
                continue
            if ts_operator != operator:
                continue
            valid, reason = self.validate_expression_shape(expression)
            if not valid:
                _record_counter("mutation_rejected_unsafe")
                continue
            used_fields = [
                field_id for field_id in extract_mutation_field_names(expression)
                if field_id in {self._field_id(field) for field in fields}
            ]
            lookbacks = extract_mutation_lookbacks(expression)
            lookback = lookbacks[0] if lookbacks else self.UNARY_LOOKBACKS.get(ts_operator, self.BINARY_LOOKBACKS.get(ts_operator, 20))
            return expression, lookback, used_fields, self._family_for_operator(ts_operator, lane)

        _record_counter("mutation_fallback_to_result_aware")
        return None

    def _accept_expression_info(
        self,
        expression_info: Optional[Tuple[str, int, List[str], str]],
        *,
        economic: bool = False,
    ) -> Optional[str]:
        if not expression_info:
            return None
        expression, lookback, used_fields, family_name = expression_info
        valid, reason = self.validate_expression_shape(expression)
        if valid and expression not in self.generated_expressions:
            self.generated_expressions.add(expression)
            self.family_use_counts[family_name] += 1
            for field_id in used_fields:
                self.field_use_counts[field_id] += 1
            for operator in extract_operator_names(expression):
                if operator.startswith("ts_"):
                    self.operator_family_use_counts[operator] += 1
            _record_phase_c_hit(expression, family_name, lookback)
            self.total_phase_c_builds += 1
            if economic:
                self.economic_phase_c_builds += 1
                primary_operator = self._primary_ts_operator(expression)
                if primary_operator in PHASE_C_HEAVY_OPERATORS:
                    self.economic_heavy_builds += 1
                _record_counter("economic_candidate_emitted")
            return expression
        if economic:
            _record_counter("economic_candidate_rejected")
        self._reject(reason or "ts_duplicate_expression_rejected")
        return None

    def _result_aware_has_useful_memory(self) -> bool:
        if self.result_aware_advisor is None:
            return False
        try:
            self.result_aware_advisor.load()
            return self.result_aware_advisor.has_useful_memory()
        except Exception as exc:
            logger.debug("Result-aware memory unavailable before economic check: %s", exc)
            _record_plain_rejection("result_aware_fallback_to_deterministic")
            return False

    def _build_economic_expression(self, fields: List[Dict]) -> Optional[Tuple[str, int, List[str], str]]:
        active_explore_share = self.alpha_explore_share if self.alpha_quality_gate_enabled else self.economic_family_explore_share
        if not self.economic_enabled or active_explore_share <= 0:
            return None
        projected_total = self.total_phase_c_builds + 1
        if self.economic_phase_c_builds >= active_explore_share * projected_total:
            _record_counter("economic_fallback_to_result_aware")
            if self.alpha_quality_gate_enabled:
                _record_counter("alpha_quality_fallback_to_result_aware")
            return None

        try:
            from .economic_alpha_library import (
                classify_fields,
                get_allowed_lookbacks,
                get_preferred_operators,
            )
        except Exception as exc:
            logger.debug("Economic alpha library unavailable; using existing Phase C path: %s", exc)
            _record_counter("economic_fallback_to_result_aware")
            return None

        fields_by_id = {self._field_id(field): field for field in fields if self._field_id(field)}
        classified = classify_fields(fields)
        if not classified:
            _record_counter("economic_no_matching_fields")
            _record_counter("economic_fallback_to_result_aware")
            return None

        family_names = sorted(
            classified,
            key=lambda name: (self.family_use_counts[f"economic:{name}"], name),
        )
        for family_name in family_names:
            field = self._select_economic_field(family_name, classified.get(family_name, []), fields_by_id)
            if not field:
                continue
            operator = self._select_economic_operator(get_preferred_operators(family_name))
            if not operator:
                continue
            lookback = self._select_economic_lookback(get_allowed_lookbacks(family_name))
            if not lookback:
                continue

            field_id = self._field_id(field)
            if operator in PHASE_C_HEAVY_OPERATORS:
                if not self._economic_heavy_allowed(operator):
                    continue
                second = self._pick_economic_pair_field(field, fields)
                if not second:
                    _record_counter("economic_candidate_rejected")
                    continue
                second_id = self._field_id(second)
                expression = f"{operator}({field_id}, {second_id}, {lookback})"
                used_fields = [field_id, second_id]
            else:
                expression = f"{operator}({field_id}, {lookback})"
                used_fields = [field_id]

            if not self._passes_alpha_quality_gate(
                expression=expression,
                family_name=family_name,
                field_id=field_id,
                operator=operator,
                lookback=lookback,
            ):
                continue

            _record_counter("economic_family_selected")
            _record_counter("economic_field_selected")
            _record_counter("economic_operator_selected")
            return expression, lookback, used_fields, f"economic:{family_name}"

        _record_counter("economic_candidate_rejected")
        _record_counter("economic_fallback_to_result_aware")
        if self.alpha_quality_gate_enabled:
            _record_counter("alpha_quality_fallback_to_result_aware")
        return None

    def _passes_alpha_quality_gate(
        self,
        *,
        expression: str,
        family_name: str,
        field_id: str,
        operator: str,
        lookback: int,
    ) -> bool:
        if not self.alpha_quality_gate_enabled:
            return True
        if expression in self.generated_expressions:
            _record_counter("alpha_quality_duplicate_rejected")
            _record_counter("alpha_quality_candidate_rejected")
            return False
        try:
            from .economic_alpha_library import is_heavy_operator, score_economic_alpha_candidate

            memory_dir = os.getenv("WQ_ALPHA_MEMORY_DIR", "").strip() or None
            score = score_economic_alpha_candidate(
                family=family_name,
                field=field_id,
                operator=operator,
                lookback=lookback,
                expression=expression,
                memory_dir=memory_dir,
            )
            if is_heavy_operator(operator) and score.total_score < self.alpha_heavy_min_score:
                _record_counter("alpha_quality_heavy_rejected")
                _record_counter("alpha_quality_candidate_rejected")
                return False
            if score.total_score < self.alpha_min_quality_score:
                _record_counter("alpha_quality_candidate_rejected")
                return False
            _record_counter("alpha_quality_candidate_accepted")
            return True
        except Exception as exc:
            logger.debug("Alpha quality gate failed; rejecting economic candidate: %s", exc)
            _record_counter("alpha_quality_candidate_rejected")
            return False

    def _select_economic_field(self, family_name: str, field_ids: List[str], fields_by_id: Dict[str, Dict]) -> Optional[Dict]:
        candidates = [
            fields_by_id[field_id]
            for field_id in field_ids
            if field_id in fields_by_id and self.field_use_counts[field_id] < self.MAX_FIELD_USES
        ]
        if not candidates:
            candidates = [fields_by_id[field_id] for field_id in field_ids if field_id in fields_by_id]
        if not candidates:
            return None
        candidates = sorted(candidates, key=lambda field: (self.field_use_counts[self._field_id(field)], self._field_id(field)))
        top_cutoff = max(1, int(round(self.economic_top_field_share * 10)))
        if (self.total_phase_c_builds % 10) < top_cutoff:
            return candidates[0]
        return candidates[self.total_phase_c_builds % len(candidates)]

    def _select_economic_operator(self, preferred_operators: List[str]) -> Optional[str]:
        compatible = [
            operator for operator in preferred_operators
            if operator in self.available_operator_names and operator in self.CONTROLLED_WHITELIST
        ]
        light = [operator for operator in compatible if operator in PHASE_C_LIGHT_OPERATORS]
        if light:
            return sorted(light, key=lambda op: (self.operator_family_use_counts[op], preferred_operators.index(op)))[0]
        heavy = [operator for operator in compatible if operator in PHASE_C_HEAVY_OPERATORS]
        if heavy:
            return sorted(heavy, key=lambda op: (self.operator_family_use_counts[op], preferred_operators.index(op)))[0]
        return None

    def _select_economic_lookback(self, lookbacks: List[int]) -> Optional[int]:
        for lookback in lookbacks:
            if lookback in self.VALID_LOOKBACKS:
                return lookback
        return None

    def _economic_heavy_allowed(self, operator: str) -> bool:
        projected_total = self.total_phase_c_builds + 1
        if self.economic_heavy_share_cap <= 0 or self.economic_heavy_builds >= self.economic_heavy_share_cap * projected_total:
            _record_counter("economic_heavy_rejected")
            return False
        selected, lane = self.operator_budget_allocator.choose_operator({operator})
        if selected != operator or lane != "heavy":
            _record_counter("economic_heavy_rejected")
            return False
        return True

    def _pick_economic_pair_field(self, first: Dict, fields: List[Dict]) -> Optional[Dict]:
        first_id = self._field_id(first)
        first_type = self._field_type(first)
        candidates = [
            field for field in fields
            if self._field_id(field) != first_id and self._field_type(field) == first_type
        ]
        if not candidates:
            return None
        return sorted(candidates, key=lambda field: (self.field_use_counts[self._field_id(field)], self._field_id(field)))[0]

    def _build_result_aware_expression(self, fields: List[Dict]) -> Optional[Tuple[str, int, List[str], str]]:
        try:
            proposal = self.result_aware_advisor.propose_expression(
                available_operator_names=self.available_operator_names,
                fields=fields,
                generated_expressions=self.generated_expressions,
            )
        except Exception as exc:
            logger.debug("Result-aware Phase C proposal failed; using deterministic fallback: %s", exc)
            _record_plain_rejection("result_aware_fallback_to_deterministic")
            return None
        if not proposal:
            return None
        expression, family, lookback, used_fields = proposal
        return expression, lookback, used_fields, family

    def _primary_ts_operator(self, expression: str) -> str:
        for operator in extract_operator_names(expression):
            if operator.startswith("ts_"):
                return operator
        return ""

    def _build_budgeted_expression(self, fields: List[Dict]) -> Optional[Tuple[str, int, List[str], str]]:
        operator_weights = None
        bad_operator_values = None
        result_aware_loaded = False

        if self.result_aware_advisor is not None:
            try:
                self.result_aware_advisor.load()
                if self.result_aware_advisor.has_useful_memory():
                    result_aware_loaded = True
                    operator_weights = self.result_aware_advisor.operator_weights
                    bad_operator_values = self.result_aware_advisor.bad_operator_values
                else:
                    _record_plain_rejection("result_aware_fallback_to_deterministic")
            except Exception as exc:
                logger.debug("Result-aware memory unavailable for operator budget: %s", exc)
                _record_plain_rejection("result_aware_fallback_to_deterministic")

        # Legacy result-aware behavior must be allowed to lead for light
        # operators.  The memory advisor is supposed to boost the remembered
        # operator + field + lookback combination, and duplicate avoidance
        # should try the next expression under that same preferred operator.
        # If the budget allocator chooses an operator first, it can incorrectly
        # constrain the advisor and turn e.g. a boosted ts_delta(...) into
        # ts_mean(...).  Therefore: ask the result-aware advisor first; accept
        # light operators immediately; only route heavy proposals through the
        # heavy-budget check.
        if result_aware_loaded:
            expression_info = self._build_result_aware_expression(fields)
            if expression_info:
                expression, lookback, used_fields, family_name = expression_info
                primary_operator = self._primary_ts_operator(expression)
                if primary_operator in PHASE_C_LIGHT_OPERATORS:
                    return expression, lookback, used_fields, family_name
                if primary_operator in PHASE_C_HEAVY_OPERATORS:
                    # Do not consume a budget selection just to "check" whether
                    # a result-aware heavy proposal is allowed.  Consuming here
                    # double-counts lane usage: one selection for the check and
                    # another selection for the fallback path, which lets heavy
                    # operators exceed the Phase C budget.  Heavy result-aware
                    # memory still has influence below through operator_weights,
                    # but only when the allocator actually selects the heavy lane.
                    _record_plain_rejection("result_aware_heavy_budget_rejected")

        operator, lane = self.operator_budget_allocator.choose_operator(
            self.available_operator_names,
            operator_weights=operator_weights,
            bad_operator_values=bad_operator_values,
        )
        if not operator:
            return None

        if result_aware_loaded:
            expression_info = self._build_result_aware_expression_for_operator(fields, operator)
            if expression_info:
                return expression_info

        expression_info = self._build_operator_expression(operator, fields)
        if not expression_info:
            _record_budget_fallback()
            return None
        expression, lookback, used_fields = expression_info
        return expression, lookback, used_fields, self._family_for_operator(operator, lane)

    def _build_result_aware_expression_for_operator(self, fields: List[Dict], operator: str) -> Optional[Tuple[str, int, List[str], str]]:
        try:
            proposal = self.result_aware_advisor.propose_expression(
                available_operator_names=self.available_operator_names,
                fields=fields,
                generated_expressions=self.generated_expressions,
                preferred_operator=operator,
            )
        except Exception as exc:
            logger.debug("Result-aware Phase C operator proposal failed; using deterministic fallback: %s", exc)
            _record_plain_rejection("result_aware_fallback_to_deterministic")
            return None
        if not proposal:
            return None
        expression, family, lookback, used_fields = proposal
        return expression, lookback, used_fields, family

    def validate_expression_shape(self, expression: str) -> Tuple[bool, str]:
        if not expression or re.search(r"\b(OPERATOR\d+|DATA_FIELD\d+)\b", expression, re.IGNORECASE):
            return False, "ts_malformed_expression"

        operators = extract_operator_names(expression)
        if not operators:
            return False, "ts_malformed_expression"
        for operator in operators:
            if operator in self.BLOCKED_GUESSED_TS:
                return False, "guessed_ts_replacement_blocked"
            if operator.startswith("ts_") and operator not in self.CONTROLLED_WHITELIST:
                return False, "ts_operator_not_whitelisted"
            if operator not in self.available_operator_names:
                return False, "ts_operator_not_whitelisted"

        for operator, args in iter_calls(expression):
            if operator in {"log", "sqrt", "abs"} and len(args) != 1:
                return False, "ts_malformed_expression"
            if operator in {"add", "subtract", "multiply", "divide"} and len(args) != 2:
                return False, "ts_malformed_expression"
            if operator in self.UNARY_LOOKBACKS:
                if len(args) != 2 or not self._valid_lookback_arg(args[1]):
                    return False, "ts_missing_lookback"
            if operator in {"ts_corr", "ts_covariance"}:
                if len(args) != 3 or not self._valid_lookback_arg(args[2]):
                    return False, "ts_missing_lookback"
                if args[0].strip() == args[1].strip():
                    return False, "ts_pairwise_identical_fields"
            if operator == "ts_regression":
                if len(args) != 3 or not self._valid_lookback_arg(args[2]):
                    return False, "ts_missing_lookback"
                if args[0].strip() == args[1].strip():
                    return False, "ts_pairwise_identical_fields"

        return True, ""

    def _build_family_expression(self, family: str, fields: List[Dict]) -> Optional[Tuple[str, int, List[str]]]:
        if family == "momentum_revision":
            field = self._pick_field(fields, keywords=("revision", "estimate", "eps", "return", "sales"))
            if not field:
                return None
            field_id = self._field_id(field)
            rotated = self._rotated_lookbacks()
            lookbacks = [20, 60] + [lookback for lookback in rotated if lookback not in {20, 60}]
            templates = [
                (f"ts_delta({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates += [
                (f"ts_rank(ts_delta({field_id}, 5), {lookback})", lookback)
                for lookback in lookbacks
            ]
            return self._first_valid_template(templates, [field_id])

        if family == "level_normalization":
            field = self._pick_field(fields)
            if not field:
                return None
            field_id = self._field_id(field)
            lookbacks = self._rotated_lookbacks()
            templates = [
                (f"ts_rank({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates += [
                (f"ts_zscore({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates += [
                (f"subtract({field_id}, ts_mean({field_id}, {lookback}))", lookback)
                for lookback in lookbacks
            ]
            return self._first_valid_template(templates, [field_id])

        if family == "stability_volatility":
            field = self._pick_field(fields, keywords=("volatility", "beta", "turnover", "risk", "return"))
            if not field:
                return None
            field_id = self._field_id(field)
            lookbacks = self._rotated_lookbacks()
            templates = [
                (f"ts_std_dev({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates += [
                (f"reverse(ts_std_dev({field_id}, {lookback}))", lookback)
                for lookback in lookbacks
            ]
            return self._first_valid_template(templates, [field_id])

        if family == "fundamental_trend_quality":
            field = self._pick_field(fields, keywords=("roe", "roa", "roic", "margin", "cashflow", "sales", "revenue", "growth"))
            if not field:
                return None
            field_id = self._field_id(field)
            lookbacks = self._rotated_lookbacks()
            templates = [
                (f"ts_delta({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates += [
                (f"ts_rank({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            return self._first_valid_template(templates, [field_id])

        if family == "model_prediction_stability":
            field = self._pick_field(fields, keywords=("model", "prediction", "alpha", "score", "forecast", "estimate"))
            if not field:
                return None
            field_id = self._field_id(field)
            lookbacks = self._rotated_lookbacks()
            templates = [
                (f"ts_mean({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates += [
                (f"ts_zscore({field_id}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            return self._first_valid_template(templates, [field_id])

        if family == "pairwise_relationship":
            first, second = self._pick_pair_fields(fields)
            if not first or not second:
                return None
            field_a = self._field_id(first)
            field_b = self._field_id(second)
            rotated = self._rotated_lookbacks()
            lookbacks = [20, 60] + [lookback for lookback in rotated if lookback not in {20, 60}]
            templates = [
                (f"ts_corr({field_a}, {field_b}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates += [
                (f"ts_covariance({field_a}, {field_b}, {lookback})", lookback)
                for lookback in lookbacks
            ]
            templates.append((f"ts_regression({field_a}, {field_b}, 60)", 60))
            selected = self._first_valid_template(templates, [field_a, field_b])
            if selected:
                pair_key = tuple(sorted((field_a, field_b)))
                self.pair_use_counts[pair_key] += 1
            return selected

        return None

    def _first_valid_template(self, templates: List[Tuple[str, int]], used_fields: List[str]) -> Optional[Tuple[str, int, List[str]]]:
        for expression, lookback in templates:
            if expression in self.generated_expressions:
                self._reject("ts_duplicate_expression_rejected")
                continue
            operators = extract_operator_names(expression)
            if all(operator in self.available_operator_names for operator in operators):
                return expression, lookback, used_fields
        return None

    def _rotated_families(self) -> List[str]:
        families = list(self.FAMILIES)
        start = self.family_cursor % len(families)
        self.family_cursor += 1
        return families[start:] + families[:start]

    def _rotated_lookbacks(self) -> List[int]:
        lookbacks = list(self.LOOKBACK_ROTATION)
        start = self.lookback_cursor % len(lookbacks)
        self.lookback_cursor += 1
        return lookbacks[start:] + lookbacks[:start]

    def _pick_field(self, fields: List[Dict], keywords=()) -> Optional[Dict]:
        candidates = [
            field for field in fields
            if self.field_use_counts[self._field_id(field)] < self.MAX_FIELD_USES
        ]
        if not candidates:
            candidates = list(fields)
        preferred = [
            field for field in candidates
            if any(keyword in self._field_text(field) for keyword in keywords)
        ] if keywords else []
        model_or_economic = [
            field for field in candidates
            if any(keyword in self._field_text(field) for keyword in (
                "model", "prediction", "score", "forecast", "roe", "roa", "margin",
                "sales", "revenue", "eps", "estimate", "growth", "return", "price",
            ))
        ]
        pool = preferred or model_or_economic or candidates
        return sorted(pool, key=lambda field: (self.field_use_counts[self._field_id(field)], self._field_id(field)))[0]

    def _pick_pair_fields(self, fields: List[Dict]) -> Tuple[Optional[Dict], Optional[Dict]]:
        candidates = [
            field for field in fields
            if self.field_use_counts[self._field_id(field)] < self.MAX_FIELD_USES
        ]
        if len(candidates) < 2:
            candidates = list(fields)
        if len(candidates) < 2:
            self._reject("ts_missing_second_field")
            return None, None
        candidates = sorted(candidates, key=lambda field: (self.field_use_counts[self._field_id(field)], self._field_id(field)))
        best_pair = (None, None)
        best_pair_count = None
        for first in candidates:
            for second in candidates:
                if self._field_id(first) != self._field_id(second) and self._field_type(first) == self._field_type(second):
                    pair_key = tuple(sorted((self._field_id(first), self._field_id(second))))
                    pair_count = self.pair_use_counts[pair_key]
                    if best_pair_count is None or pair_count < best_pair_count:
                        best_pair = (first, second)
                        best_pair_count = pair_count
        if best_pair[0] and best_pair[1]:
            return best_pair
        self._reject("ts_pairwise_identical_fields")
        return None, None

    def _build_direct_operator_expression(self, fields: List[Dict]) -> Optional[Tuple[str, int, List[str]]]:
        by_name = {name: name for name in self.available_operator_names if name in self.CONTROLLED_WHITELIST}
        for name in self.CONTROLLED_WHITELIST:
            if name not in by_name:
                continue
            expression_info = self._build_operator_expression(name, fields)
            if expression_info:
                return expression_info
        return None

    def _build_operator_expression(self, name: str, fields: List[Dict]) -> Optional[Tuple[str, int, List[str]]]:
        if name not in self.CONTROLLED_WHITELIST or name not in self.available_operator_names:
            return None
        if name in self.UNARY_LOOKBACKS:
            candidates = [self._pick_field(fields)] + fields
            lookbacks = [self.UNARY_LOOKBACKS[name]] + [
                lookback for lookback in self._rotated_lookbacks()
                if lookback != self.UNARY_LOOKBACKS[name]
            ]
            templates = []
            used_by_expression = {}
            for field in candidates:
                if not field:
                    continue
                field_id = self._field_id(field)
                for lookback in lookbacks:
                    expression = f"{name}({field_id}, {lookback})"
                    templates.append((expression, lookback))
                    used_by_expression[expression] = [field_id]
            selected = self._first_valid_template(templates, [])
            if selected:
                expression, lookback, _ = selected
                return expression, lookback, used_by_expression.get(expression, [])
            return None

        pairs = []
        first, second = self._pick_pair_fields(fields)
        if first and second:
            pairs.append((first, second))
        for candidate_a in fields:
            for candidate_b in fields:
                if self._field_id(candidate_a) != self._field_id(candidate_b) and self._field_type(candidate_a) == self._field_type(candidate_b):
                    pairs.append((candidate_a, candidate_b))
        lookbacks = [self.BINARY_LOOKBACKS[name]] + [
            lookback for lookback in self._rotated_lookbacks()
            if lookback != self.BINARY_LOOKBACKS[name]
        ]
        templates = []
        used_by_expression = {}
        seen_pairs = set()
        for first, second in pairs:
            field_a = self._field_id(first)
            field_b = self._field_id(second)
            pair_key = (field_a, field_b)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            for lookback in lookbacks:
                expression = f"{name}({field_a}, {field_b}, {lookback})"
                templates.append((expression, lookback))
                used_by_expression[expression] = [field_a, field_b]
        selected = self._first_valid_template(templates, [])
        if selected:
            expression, lookback, _ = selected
            return expression, lookback, used_by_expression.get(expression, [])
        return None

    def _family_for_operator(self, operator: str, lane: str = "") -> str:
        if operator in PHASE_C_HEAVY_OPERATORS:
            return "pairwise_relationship"
        if operator == "ts_delta":
            return "momentum_revision"
        if operator == "ts_std_dev":
            return "stability_volatility"
        if operator in {"ts_min", "ts_max"}:
            return "fundamental_trend_quality"
        if operator in {"ts_mean", "ts_zscore"}:
            return "model_prediction_stability"
        return "level_normalization"

    def _numeric_fields(self) -> List[Dict]:
        fields = []
        for field in self.data_fields:
            if not self._field_id(field):
                continue
            if self._is_event_field(field):
                self._reject("ts_event_field_rejected")
                continue
            if self._recently_overused(field):
                continue
            if self._field_type(field) in self.NUMERIC_FIELD_TYPES:
                fields.append(field)
        return sorted(fields, key=self._field_id)

    def _recently_overused(self, field: Dict) -> bool:
        for key in ("recent_24h_uses", "recently_used_count", "usage_24h", "last_24h_count"):
            value = field.get(key) if isinstance(field, dict) else None
            if value is not None:
                try:
                    return int(value) >= self.MAX_FIELD_USES
                except (TypeError, ValueError):
                    return False
        return False

    def _valid_lookback_arg(self, value: str) -> bool:
        try:
            lookback = int(str(value).strip())
        except ValueError:
            return False
        return lookback in self.VALID_LOOKBACKS and lookback > 1

    def _operator_name(self, operator: Dict) -> str:
        if not isinstance(operator, dict):
            return str(operator or "").strip()
        return str(operator.get("name") or operator.get("id") or "").strip()

    def _field_id(self, field: Dict) -> str:
        if not isinstance(field, dict):
            return str(field or "").strip()
        return str(field.get("id") or field.get("field_id") or field.get("name") or "").strip()

    def _field_text(self, field: Dict) -> str:
        if not isinstance(field, dict):
            return ""
        parts = []
        for key in ("id", "field_id", "name", "description", "dataset", "category", "subcategory", "type", "fieldType"):
            value = field.get(key, "")
            if isinstance(value, dict):
                parts.extend(str(v) for v in value.values())
            else:
                parts.append(str(value))
        return " ".join(parts).lower()

    def _field_type(self, field: Dict) -> str:
        if not isinstance(field, dict):
            return ""
        for key in ("type", "fieldType", "dataType", "inputType", "outputType"):
            value = field.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
        return ""

    def _is_event_field(self, field: Dict) -> bool:
        if not isinstance(field, dict):
            return True
        for key in ("is_event_input", "isEventInput", "event_input", "eventInput"):
            value = field.get(key)
            if value is True or str(value).strip().lower() in {"1", "true", "yes", "y"}:
                return True
        text = self._field_text(field)
        return any(token in text for token in ("event", "events", "timestamp", "arrival_time"))

    def _reject(self, reason: str) -> None:
        self.last_rejection_reason = reason
        _record_rejection(reason)
        logger.info("Phase C controlled TS builder rejected: reason=%s", reason)
        return None


def extract_operator_names(expression: str) -> List[str]:
    return [
        match.group(1).lower()
        for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or "")
        if not match.group(1).upper().startswith(("OPERATOR", "DATA_FIELD"))
    ]


def iter_calls(expression: str):
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or ""):
        name = match.group(1).lower()
        args = _extract_call_args(expression, match.end())
        if args is not None:
            yield name, args


def _extract_call_args(expression: str, start: int) -> Optional[List[str]]:
    depth = 1
    current = []
    args = []
    i = start
    while i < len(expression) and depth > 0:
        char = expression[i]
        if char == "(":
            depth += 1
            current.append(char)
        elif char == ")":
            depth -= 1
            if depth == 0:
                arg = "".join(current).strip()
                if arg:
                    args.append(arg)
                break
            current.append(char)
        elif char == "," and depth == 1:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        i += 1
    return args if depth == 0 else None


def _record_phase_c_hit(expression: str, family: str, lookback: int):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().record_phase_c_ts_expression(expression, family, lookback)
    except Exception:
        logger.debug("Could not record Phase C TS hit")


def _record_rejection(reason: str):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        stats = get_runtime_generation_stats()
        if hasattr(stats, "record_phase_c_rejection"):
            stats.record_phase_c_rejection(reason)
        else:
            stats.record_rejection(reason)
    except Exception:
        logger.debug("Could not record Phase C rejection reason: %s", reason)


def _record_plain_rejection(reason: str):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().record_rejection(reason)
    except Exception:
        logger.debug("Could not record rejection reason: %s", reason)


def _record_budget_fallback():
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().increment("phase_c_operator_budget_fallback")
    except Exception:
        logger.debug("Could not record Phase C operator budget fallback")


def _record_counter(name: str, amount: int = 1):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().increment(name, amount)
    except Exception:
        logger.debug("Could not record runtime counter: %s", name)


def _record_family_retry(family: str):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        stats = get_runtime_generation_stats()
        if hasattr(stats, "record_phase_c_family_retry"):
            stats.record_phase_c_family_retry(family)
    except Exception:
        logger.debug("Could not record Phase C family retry: %s", family)


def _economic_alpha_library_flag_enabled() -> bool:
    return os.getenv("WQ_ECONOMIC_ALPHA_LIBRARY", "0").strip() == "1"


def _parse_economic_family_explore_share() -> float:
    try:
        from .economic_alpha_library import parse_economic_family_explore_share

        return parse_economic_family_explore_share()
    except Exception:
        logger.debug("Could not parse economic family explore share")
        return 0.20


def _parse_economic_top_field_share() -> float:
    try:
        from .economic_alpha_library import parse_economic_top_field_share

        return parse_economic_top_field_share()
    except Exception:
        logger.debug("Could not parse economic top field share")
        return 0.70


def _parse_economic_heavy_share_cap() -> float:
    try:
        from .economic_alpha_library import parse_economic_heavy_share_cap

        return parse_economic_heavy_share_cap()
    except Exception:
        logger.debug("Could not parse economic heavy share cap")
        return 0.05


def _alpha_quality_gate_flag_enabled() -> bool:
    return os.getenv("WQ_ALPHA_QUALITY_GATE", "0").strip() == "1"


def _parse_alpha_min_quality_score() -> float:
    try:
        from .economic_alpha_library import parse_alpha_min_quality_score

        return parse_alpha_min_quality_score()
    except Exception:
        logger.debug("Could not parse alpha minimum quality score")
        return 0.0


def _parse_alpha_top_field_share() -> float:
    try:
        from .economic_alpha_library import parse_alpha_top_field_share

        return parse_alpha_top_field_share()
    except Exception:
        logger.debug("Could not parse alpha top field share")
        return 0.70


def _parse_alpha_explore_share() -> float:
    try:
        from .economic_alpha_library import parse_alpha_explore_share

        return parse_alpha_explore_share()
    except Exception:
        logger.debug("Could not parse alpha explore share")
        return 0.30


def _parse_alpha_heavy_min_score() -> float:
    try:
        from .economic_alpha_library import parse_alpha_heavy_min_score

        return parse_alpha_heavy_min_score()
    except Exception:
        logger.debug("Could not parse alpha heavy minimum score")
        return 0.75
