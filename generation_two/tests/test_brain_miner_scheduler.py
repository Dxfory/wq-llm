import random

import pytest

from generation_two.brain_miner.scheduler import ThompsonScheduler, arm_key
from generation_two.brain_miner.store import ExperimentStore


class BoomRng(random.Random):
    def random(self):
        raise AssertionError("rng should not be used")

    def betavariate(self, alpha, beta):
        raise AssertionError("rng should not be used")

    def choice(self, seq):
        raise AssertionError("rng should not be used")


class ScriptedRng(random.Random):
    def __init__(self, rolls, thetas, choices=None):
        super().__init__(0)
        self._rolls = list(rolls)
        self._thetas = list(thetas)
        self._choices = list(choices or [])
        self.params = []

    def random(self):
        if not self._rolls:
            raise AssertionError("unexpected random()")
        return self._rolls.pop(0)

    def betavariate(self, alpha, beta):
        self.params.append((alpha, beta))
        if not self._thetas:
            raise AssertionError(f"unexpected betavariate({alpha}, {beta})")
        return self._thetas.pop(0)

    def choice(self, seq):
        if not self._choices:
            raise AssertionError("unexpected choice()")
        return seq[self._choices.pop(0)]


@pytest.fixture
def store(tmp_path):
    db = ExperimentStore(tmp_path / "scheduler.db")
    try:
        yield db
    finally:
        db.close()


def test_arm_key():
    assert arm_key({}) == "-|1|-"
    assert arm_key({"dataset_id": "", "stage": 0, "family": ""}) == "-|1|-"
    assert arm_key({"dataset_id": "fund", "stage": 2, "family": "value"}) == "fund|2|value"
    assert arm_key({"dataset_id": "fund", "stage": None, "family": None}) == "fund|1|-"


def test_urgent_first_without_rng(store):
    candidates = [
        {"id": 1, "priority": 100, "dataset_id": "a", "stage": 1, "family": "f"},
        {"id": 2, "priority": 99.9, "dataset_id": "a", "stage": 1, "family": "f"},
        {"id": 3, "priority": 150, "dataset_id": "b", "stage": 1, "family": "g"},
        {"id": 4, "priority": 100, "dataset_id": "b", "stage": 2, "family": "g"},
    ]
    scheduler = ThompsonScheduler(store, rng=BoomRng())
    assert [row["id"] for row in scheduler.select(candidates, 3)] == [3, 1, 4]
    assert [row["id"] for row in scheduler.select(candidates, 2)] == [3, 1]
    assert scheduler.select([], 4) == []
    assert scheduler.select(candidates, 0) == []


def test_exploit_uses_arm_stats_and_best_candidate(store):
    store.arm_update("alpha|1|fam", 1.0)
    store.arm_update("alpha|1|fam", 1.0)
    store.arm_update("alpha|1|fam", 0.0)
    store.arm_update("beta|2|fam", 0.0)
    candidates = [
        {"id": 10, "priority": 1, "dataset_id": "alpha", "stage": 1, "family": "fam"},
        {"id": 11, "priority": 5, "dataset_id": "alpha", "stage": 1, "family": "fam"},
        {"id": 12, "priority": 4, "dataset_id": "beta", "stage": 1, "family": "fam"},
        {"id": 13, "priority": 3, "dataset_id": "beta", "stage": 2, "family": "fam"},
    ]
    rng = ScriptedRng(
        rolls=[0.5, 0.5, 0.5, 0.5],
        thetas=[0.1, 0.4, 0.95, 0.2, 0.9, 0.3, 0.3],
    )
    scheduler = ThompsonScheduler(store, explore_fraction=0.1, rng=rng)
    chosen = [row["id"] for row in scheduler.select(list(candidates), 4)]
    assert chosen == [13, 12, 11, 10]
    assert rng.params == [
        (3.0, 2.0),
        (1.0, 1.0),
        (1.0, 2.0),
        (3.0, 2.0),
        (1.0, 1.0),
        (3.0, 2.0),
        (3.0, 2.0),
    ]
    assert [row["id"] for row in candidates] == [10, 11, 12, 13]


def test_explore_picks_random_arm(store):
    candidates = [
        {"id": 1, "priority": 1, "dataset_id": "a", "stage": 1, "family": "f"},
        {"id": 2, "priority": 9, "dataset_id": "m", "stage": 1, "family": "f"},
        {"id": 3, "priority": 4, "dataset_id": "z", "stage": 1, "family": "f"},
        {"id": 4, "priority": 8, "dataset_id": "z", "stage": 1, "family": "f"},
    ]
    rng = ScriptedRng(rolls=[0.0, 0.0], thetas=[], choices=[2, 1])
    scheduler = ThompsonScheduler(store, explore_fraction=0.1, rng=rng)
    assert [row["id"] for row in scheduler.select(candidates, 2)] == [4, 2]


def test_seeded_determinism_urgent_prefix_and_no_duplicates(store):
    store.arm_update(arm_key({"dataset_id": "d0", "stage": 1, "family": "f"}), 1)
    store.arm_update(arm_key({"dataset_id": "d0", "stage": 1, "family": "f"}), 1)
    store.arm_update(arm_key({"dataset_id": "d1", "stage": 2, "family": "g"}), 0)
    candidates = []
    for i in range(1, 9):
        candidates.append(
            {
                "id": i,
                "priority": float((i * 3) % 7),
                "dataset_id": f"d{i % 3}",
                "stage": (i % 2) + 1,
                "family": "f" if i % 2 == 0 else "g",
            }
        )
    candidates.append({"id": 100, "priority": 250, "dataset_id": "d0", "stage": 1, "family": "f"})
    candidates.append({"id": 101, "priority": 180, "dataset_id": "d1", "stage": 2, "family": "g"})
    duplicate = dict(candidates[0])

    def run(seed):
        scheduler = ThompsonScheduler(store, explore_fraction=0.1, rng=random.Random(seed))
        return [row["id"] for row in scheduler.select(candidates, 6)]

    first = run(42)
    second = run(42)
    assert first == second
    assert first[:2] == [100, 101]
    assert len(first) == 6
    assert len(set(first)) == 6

    scheduler = ThompsonScheduler(store, rng=random.Random(1))
    full = scheduler.select(candidates + [duplicate], 100)
    assert len(full) == len(candidates)
    assert len({row["id"] for row in full}) == len(candidates)
    assert full[0]["id"] == 100
    assert full[1]["id"] == 101
