"""Controlled Phase B group expression builder."""

import re
from typing import Dict, List, Optional, Tuple


class ControlledGroupExpressionBuilder:
    """Build deterministic scalar group expressions with explicit group fields."""

    APPROVED_OPERATORS = {"group_rank", "group_zscore", "group_neutralize"}

    def __init__(self, operators: List[Dict], data_fields: List[Dict]):
        self.operators = operators or []
        self.data_fields = data_fields or []
        self.last_rejection_reason = ""

    def build(self) -> Optional[str]:
        self.last_rejection_reason = ""
        operator = self._select_operator()
        if not operator:
            return self._reject("phase_b_group_no_supported_operator")

        if not self._has_supported_arity(operator):
            return self._reject("phase_b_group_unsupported_arity")

        numeric_field = self._select_numeric_field()
        if not numeric_field:
            return self._reject("phase_b_group_no_numeric_field")

        group_field = self._select_group_field()
        if not group_field:
            return self._reject("phase_b_group_missing_group_field")

        return f"{self._operator_name(operator)}({self._field_id(numeric_field)}, {self._field_id(group_field)})"

    def _select_operator(self) -> Optional[Dict]:
        candidates = [
            op for op in self.operators
            if self._operator_name(op).lower() in self.APPROVED_OPERATORS
        ]
        return sorted(candidates, key=self._operator_name)[0] if candidates else None

    def _select_numeric_field(self) -> Optional[Dict]:
        candidates = [
            field for field in self.data_fields
            if self._field_id(field) and self._field_type(field) in {"matrix", "scalar", "numeric", "float", "integer"}
        ]
        return sorted(candidates, key=self._field_id)[0] if candidates else None

    def _select_group_field(self) -> Optional[Dict]:
        candidates = [
            field for field in self.data_fields
            if self._field_id(field) and self._field_type(field) == "group"
        ]
        return sorted(candidates, key=self._field_id)[0] if candidates else None

    def _has_supported_arity(self, operator: Dict) -> bool:
        num_inputs, min_inputs = self._operator_arity(operator)
        return num_inputs == 2 and min_inputs <= 2

    def _operator_arity(self, operator: Dict) -> Tuple[int, int]:
        if "num_inputs" in operator or "min_inputs" in operator:
            num_inputs = int(operator.get("num_inputs", operator.get("min_inputs", 1)))
            min_inputs = int(operator.get("min_inputs", num_inputs))
            return num_inputs, min_inputs

        definition = str(operator.get("definition", ""))
        matches = re.findall(r"\binput(\d+)\b", definition, re.IGNORECASE)
        if matches:
            count = max(max(int(match) for match in matches), definition.count(",") + 1)
            return count, count
        if "," in definition:
            return 2, 2
        return 1, 1

    def _operator_name(self, operator: Dict) -> str:
        return str(operator.get("name") or operator.get("id") or "").strip()

    def _field_id(self, field: Dict) -> str:
        return str(field.get("id") or field.get("field_id") or field.get("name") or "").strip()

    def _field_type(self, field: Dict) -> str:
        for key in ("type", "fieldType", "dataType", "inputType", "outputType"):
            value = field.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
        return ""

    def _reject(self, reason: str) -> None:
        self.last_rejection_reason = reason
        return None
