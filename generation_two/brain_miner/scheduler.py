"""Thompson sampling over dataset/stage/family arms."""

from __future__ import annotations

import random
from collections import defaultdict

from .store import ExperimentStore


def arm_key(row: dict) -> str:
    return f"{row.get('dataset_id') or '-'}|{row.get('stage') or 1}|{row.get('family') or '-'}"


def _priority(row: dict) -> float:
    value = row.get("priority")
    if value is None:
        return 0.0
    return float(value)


def _sort_key(row: dict) -> tuple[float, int]:
    ident = row.get("id")
    if not isinstance(ident, int):
        ident = 0
    return (-_priority(row), ident)


def _row_key(row: dict) -> tuple:
    ident = row.get("id")
    if ident is not None:
        return ("id", ident)
    return ("obj", id(row))


class ThompsonScheduler:
    def __init__(
        self,
        store: ExperimentStore,
        *,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        explore_fraction: float = 0.1,
        urgent_priority: float = 100.0,
        rng: random.Random | None = None,
    ) -> None:
        self.store = store
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.explore_fraction = float(explore_fraction)
        self.urgent_priority = float(urgent_priority)
        self.rng = rng if rng is not None else random.Random()

    def select(self, candidates: list[dict], k: int) -> list[dict]:
        if k <= 0 or not candidates:
            return []
        selected: list[dict] = []
        selected_keys: set[tuple] = set()
        urgent = [row for row in candidates if _priority(row) >= self.urgent_priority]
        urgent.sort(key=_sort_key)
        for row in urgent:
            if len(selected) >= k:
                return selected
            key = _row_key(row)
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
        if len(selected) >= k:
            return selected
        remaining = [row for row in candidates if _row_key(row) not in selected_keys]
        if not remaining:
            return selected
        stats = self.store.arm_stats()
        while remaining and len(selected) < k:
            grouped: dict[str, list[dict]] = defaultdict(list)
            for row in remaining:
                grouped[arm_key(row)].append(row)
            arms = sorted(grouped)
            if self.rng.random() < self.explore_fraction:
                arm = self.rng.choice(arms)
            else:
                arm = self._best_arm(arms, stats)
            pick = min(grouped[arm], key=_sort_key)
            pick_key = _row_key(pick)
            selected.append(pick)
            selected_keys.add(pick_key)
            remaining = [row for row in remaining if _row_key(row) != pick_key]
        return selected

    def _best_arm(self, arms: list[str], stats: dict[str, tuple[int, float]]) -> str:
        winner = arms[0]
        winner_theta: float | None = None
        for arm in arms:
            trials, reward_sum = stats.get(arm, (0, 0.0))
            alpha = self.prior_alpha + float(reward_sum)
            beta = self.prior_beta + float(trials) - float(reward_sum)
            if alpha <= 0.0:
                alpha = 1e-9
            if beta <= 0.0:
                beta = 1e-9
            theta = self.rng.betavariate(alpha, beta)
            if winner_theta is None or theta > winner_theta:
                winner = arm
                winner_theta = theta
        return winner


__all__ = ["ThompsonScheduler", "arm_key"]
