"""Local FEDEMO-TS tabular Q-learning agent."""
from __future__ import annotations

from collections import defaultdict, deque
from typing import DefaultDict, Dict, Iterable, Tuple
import pickle
import random
import numpy as np

from .config import (
    ACTIONS,
    ACTION_NAMES,
    LearningConfig,
    EEFOConfig,
    ObjectiveWeights,
    StateBins,
)
from .eefo import EnhancedElectricFishOptimizer

State = Tuple[int, ...]
Key = Tuple[State, int]


class FedemoAgent:
    """Sparse Q-learning agent with SPSI monitoring and bounded EEFO guidance."""

    def __init__(
        self,
        node_id: int,
        learning_cfg: LearningConfig | None = None,
        eefo_cfg: EEFOConfig | None = None,
        objective_weights: ObjectiveWeights | None = None,
        bins: StateBins | None = None,
        eefo_enabled: bool = True,
        seed: int | None = None,
    ):
        self.node_id = int(node_id)
        self.learning_cfg = learning_cfg or LearningConfig()
        self.objective_weights = objective_weights or ObjectiveWeights()
        self.bins = bins or StateBins()
        self.alpha = self.learning_cfg.alpha
        self.gamma = self.learning_cfg.gamma
        self.epsilon = self.learning_cfg.epsilon_start
        self.epsilon_min = self.learning_cfg.epsilon_min
        self.epsilon_decay = self.learning_cfg.epsilon_decay
        self.q_table: DefaultDict[Key, float] = defaultdict(float)
        self.td_sum: DefaultDict[Key, float] = defaultdict(float)
        self.visit_count: DefaultDict[Key, int] = defaultdict(int)
        self.last_visit_step: DefaultDict[Key, int] = defaultdict(int)
        self.update_counter = 0
        self.pruned_entries = 0

        w = self.learning_cfg.spsi_window
        self.td_window = deque(maxlen=w)
        self.reward_window = deque(maxlen=w)
        self.queue_drift_window = deque(maxlen=w)
        self.sla_window = deque(maxlen=w)
        self.last_queue: float | None = None
        self.performance_reference = 0.0
        self.feedback_score = 0.0
        self.rng = random.Random(seed)
        self.eefo_enabled = bool(eefo_enabled)
        self.eefo = EnhancedElectricFishOptimizer(eefo_cfg, seed=seed) if eefo_enabled else None

    @staticmethod
    def _bin(value: float, thresholds: Tuple[float, ...]) -> int:
        for idx, threshold in enumerate(thresholds):
            if value <= threshold:
                return idx
        return len(thresholds)

    def discretize_state(self, obs: Dict[str, float | str | int]) -> State:
        service_map = {"LS": 0, "ES": 1, "DT": 2}
        return (
            self._bin(float(obs.get("queue_len", 0.0)), self.bins.queue_len),
            self._bin(float(obs.get("cpu_load", 0.0)), self.bins.cpu_load),
            self._bin(float(obs.get("memory_availability", 1.0)), self.bins.memory_availability),
            self._bin(float(obs.get("bandwidth", 10.0)), self.bins.bandwidth_mbps),
            self._bin(float(obs.get("energy_ratio", 1.0)), self.bins.energy_ratio),
            self._bin(float(obs.get("task_size", 10.0)), self.bins.task_size_mi),
            self._bin(float(obs.get("deadline", 3.0)), self.bins.deadline_s),
            service_map.get(str(obs.get("service_class", "DT")), 2),
        )

    def objective_weights_for(self, obs: Dict[str, float | str | int]) -> Tuple[float, float, float]:
        we = self.objective_weights.energy
        wd = self.objective_weights.delay
        ws = self.objective_weights.sla
        service_class = str(obs.get("service_class", "DT"))
        queue = float(obs.get("queue_len", 0.0))
        energy_ratio = float(obs.get("energy_ratio", 1.0))
        if service_class == "LS":
            wd += 0.13
            ws += 0.10
            we -= 0.08
        elif service_class == "ES":
            we += 0.17
            wd -= 0.05
        if energy_ratio < 0.35:
            we += 0.11
        if queue > 20:
            wd += 0.10
            ws += 0.04
        weights = np.array([max(0.01, we), max(0.01, wd), max(0.01, ws)], dtype=float)
        weights /= weights.sum()
        return float(weights[0]), float(weights[1]), float(weights[2])

    def q_values(self, state: State, global_q: Dict[str, float] | None = None) -> np.ndarray:
        vals = []
        for action in ACTIONS:
            local = self.q_table[(state, action)]
            if global_q is None:
                vals.append(local)
            else:
                # Global values are used as a weak prior at decision time; direct
                # personalized mixing happens only after a federation event.
                g = float(global_q.get(str((state, action)), local))
                vals.append(0.90 * local + 0.10 * g)
        return np.asarray(vals, dtype=float)

    def choose_action(
        self,
        obs: Dict[str, float | str | int],
        global_q: Dict[str, float] | None = None,
    ) -> Tuple[int, State, Dict[str, float | int | str]]:
        state = self.discretize_state(obs)
        qv = self.q_values(state, global_q)
        trace: Dict[str, float | int | str] = {}
        if self.rng.random() < self.epsilon:
            action = self.rng.choice(list(ACTIONS))
            trace["selection_mode"] = "epsilon_random"
        elif self.eefo_enabled and self.eefo is not None:
            action, eefo_trace = self.eefo.optimize(obs, qv, self.objective_weights_for(obs), self.feedback_score)
            trace.update(eefo_trace.as_dict())
            trace["selection_mode"] = "q_plus_eefo"
        else:
            action = int(ACTIONS[int(np.argmax(qv))])
            trace["selection_mode"] = "q_argmax"
        trace["action_name"] = ACTION_NAMES[int(action)]
        return int(action), state, trace

    def update(
        self,
        obs: Dict[str, float | str | int],
        action: int,
        reward: float,
        next_obs: Dict[str, float | str | int],
        sla_violation: int,
    ) -> float:
        state = self.discretize_state(obs)
        next_state = self.discretize_state(next_obs)
        old = self.q_table[(state, action)]
        target = float(reward) + self.gamma * max(self.q_table[(next_state, a)] for a in ACTIONS)
        td_error = target - old
        key = (state, int(action))
        self.q_table[key] = old + self.alpha * td_error
        self.td_sum[key] += abs(float(td_error))
        self.visit_count[key] += 1
        self.update_counter += 1
        self.last_visit_step[key] = self.update_counter

        queue = float(obs.get("queue_len", 0.0))
        drift = 0.0 if self.last_queue is None else abs(queue - self.last_queue) / 40.0
        self.last_queue = queue
        self.td_window.append(float(td_error))
        self.reward_window.append(float(reward))
        self.queue_drift_window.append(float(drift))
        self.sla_window.append(float(sla_violation))
        self.feedback_score = float(reward) - self.performance_reference
        self.performance_reference = 0.90 * self.performance_reference + 0.10 * float(reward)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        if self.learning_cfg.q_pruning_enabled and self.update_counter % self.learning_cfg.q_prune_interval == 0:
            self.prune_experience()
        return float(td_error)

    def spsi_components(self) -> Dict[str, float]:
        td_var = float(np.var(self.td_window)) if len(self.td_window) > 1 else 0.0
        reward_var = float(np.var(self.reward_window)) if len(self.reward_window) > 1 else 0.0
        queue_drift = float(np.mean(self.queue_drift_window)) if self.queue_drift_window else 0.0
        sla_dev = float(np.mean(self.sla_window)) if self.sla_window else 0.0
        return {
            "td": float(np.clip(td_var / 0.25, 0.0, 1.0)),
            "reward": float(np.clip(reward_var / 0.25, 0.0, 1.0)),
            "queue": float(np.clip(queue_drift, 0.0, 1.0)),
            "sla": float(np.clip(sla_dev, 0.0, 1.0)),
        }

    def compute_spsi(self) -> float:
        c = self.spsi_components()
        cfg = self.learning_cfg
        value = (
            cfg.spsi_td_weight * c["td"]
            + cfg.spsi_reward_weight * c["reward"]
            + cfg.spsi_queue_weight * c["queue"]
            + cfg.spsi_sla_weight * c["sla"]
        )
        return float(np.clip(value, 0.0, 1.0))

    def selected_q_entries(self) -> Dict[str, float]:
        selected: Dict[str, float] = {}
        cfg = self.learning_cfg
        for key, value in self.q_table.items():
            if self.td_sum[key] >= cfg.selective_td_threshold or self.visit_count[key] >= cfg.selective_frequency_threshold:
                selected[str(key)] = float(value)
        if not selected and self.q_table:
            ranked = sorted(
                self.q_table,
                key=lambda k: (self.td_sum[k], self.visit_count[k]),
                reverse=True,
            )[: min(12, len(self.q_table))]
            selected = {str(k): float(self.q_table[k]) for k in ranked}
        return selected

    def mark_shared(self, keys: Iterable[str]) -> None:
        keyset = set(keys)
        for raw in list(self.q_table.keys()):
            if str(raw) in keyset:
                # TD importance is event-local. Visit count is retained as an
                # experience-confidence signal for future aggregation weights.
                self.td_sum[raw] = 0.0

    def full_q_entries(self) -> Dict[str, float]:
        return {str(key): float(value) for key, value in self.q_table.items()}

    def q_entry_frequency(self, key: str) -> int:
        for raw_key, count in self.visit_count.items():
            if str(raw_key) == key:
                return int(count)
        return 0

    def personalized_mixing_factor(self, spsi: float) -> float:
        cfg = self.learning_cfg
        excess = max(0.0, float(spsi) - cfg.spsi_threshold)
        scale = excess / max(1.0 - cfg.spsi_threshold, 1e-9)
        lam = cfg.local_global_mixing_base + cfg.local_global_mixing_gain * min(1.0, scale)
        return float(min(cfg.local_global_mixing_max, max(0.0, lam)))

    def prune_experience(self) -> int:
        """Bound sparse Q-table growth without deleting frequently used entries."""
        cfg = self.learning_cfg
        if len(self.q_table) <= cfg.q_max_entries:
            return 0
        excess = len(self.q_table) - cfg.q_max_entries
        candidates = [
            k for k in self.q_table
            if self.visit_count[k] < cfg.q_min_visits_keep
        ]
        candidates.sort(key=lambda k: (self.visit_count[k], self.td_sum[k], self.last_visit_step[k]))
        to_remove = candidates[:excess]
        if len(to_remove) < excess:
            remaining = [k for k in self.q_table if k not in set(to_remove)]
            remaining.sort(key=lambda k: (self.visit_count[k], self.td_sum[k], self.last_visit_step[k]))
            to_remove.extend(remaining[: excess - len(to_remove)])
        for k in to_remove:
            self.q_table.pop(k, None)
            self.td_sum.pop(k, None)
            self.visit_count.pop(k, None)
            self.last_visit_step.pop(k, None)
        self.pruned_entries += len(to_remove)
        return len(to_remove)

    def memory_metrics(self) -> Dict[str, int]:
        payload = pickle.dumps(dict(self.q_table), protocol=pickle.HIGHEST_PROTOCOL)
        logical_entry_bytes = (
            self.learning_cfg.q_value_bytes
            + self.learning_cfg.state_action_key_bytes
            + self.learning_cfg.metadata_bytes
        )
        return {
            "q_entries": int(len(self.q_table)),
            "serialized_q_bytes": int(len(payload)),
            "logical_q_bytes": int(len(self.q_table) * logical_entry_bytes),
            "pruned_entries": int(self.pruned_entries),
            "theoretical_states": int(self.bins.theoretical_states()),
            "theoretical_q_cells": int(self.bins.theoretical_states() * len(ACTIONS)),
        }
