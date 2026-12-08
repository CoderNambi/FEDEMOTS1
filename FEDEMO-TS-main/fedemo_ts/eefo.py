"""Complete Enhanced Electric Fish Optimization (EEFO) module.

This implementation follows the EEFO components used by the EMO-TS work:
population initialization, active electrolocation, passive electrolocation,
fitness evaluation, amplitude/frequency adaptation, convergence check, and
feedback integration. In FEDEMO-TS Paper 2, EEFO is used only to guide action
selection. The Bellman Q-value update is not perturbed, which preserves the
standard reinforcement-learning update structure.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .config import ACTIONS, ACTION_LOCAL, ACTION_PEER_EDGE, ACTION_CLOUD, EEFOConfig


@dataclass
class EEFOTrace:
    best_fitness: float
    iterations: int
    mean_amplitude: float
    mean_frequency: float
    active_alpha: float
    active_beta: float
    passive_gamma: float
    passive_delta: float
    feedback_reference: float
    selected_action: int

    def as_dict(self) -> Dict[str, float | int]:
        return {
            "eefo_best_fitness": self.best_fitness,
            "eefo_iterations": self.iterations,
            "eefo_mean_amplitude": self.mean_amplitude,
            "eefo_mean_frequency": self.mean_frequency,
            "eefo_active_alpha": self.active_alpha,
            "eefo_active_beta": self.active_beta,
            "eefo_passive_gamma": self.passive_gamma,
            "eefo_passive_delta": self.passive_delta,
            "eefo_feedback_reference": self.feedback_reference,
            "eefo_selected_action": self.selected_action,
        }


class EnhancedElectricFishOptimizer:
    """Full EEFO optimizer for FEDEMO-TS action selection."""

    def __init__(self, cfg: EEFOConfig | None = None, seed: int | None = None):
        self.cfg = cfg or EEFOConfig()
        self.rng = np.random.default_rng(seed)
        self.dim = self.cfg.dimensions
        self.pop = self.cfg.population_size
        self.lb = self.cfg.lower_bound
        self.ub = self.cfg.upper_bound
        self.active_alpha = self.cfg.active_alpha
        self.active_beta = self.cfg.active_beta
        self.passive_gamma = self.cfg.passive_gamma
        self.passive_delta = self.cfg.passive_delta
        self.feedback_reference = 0.0
        self.temperature = self.cfg.eefo_temperature
        self.history: List[float] = []
        self._initialize_population()

    # 1. Population initialization
    def _initialize_population(self) -> None:
        self.positions = self.lb + (self.ub - self.lb) * self.rng.random((self.pop, self.dim))
        self.fitness_values = np.full(self.pop, np.inf, dtype=float)
        self.best_position = self.positions[0].copy()
        self.best_fitness = np.inf
        self.previous_best_fitness = np.inf
        self.frequency = np.full(self.pop, 0.5, dtype=float)
        self.amplitude = np.full(self.pop, 0.5, dtype=float)

    def _estimate_action_metrics(self, obs: Dict[str, float | str | int], action: int) -> Dict[str, float]:
        queue = float(obs.get("queue_len", 0.0))
        cpu = float(obs.get("cpu_load", 0.0))
        energy_ratio = float(obs.get("energy_ratio", 1.0))
        size = float(obs.get("task_size", 10.0))
        deadline = max(float(obs.get("deadline", 3.0)), 1e-6)
        bandwidth = max(float(obs.get("bandwidth", 10.0)), 1.0)
        service_class = str(obs.get("service_class", "DT"))

        if action == ACTION_LOCAL:
            delay = 0.035 * queue + size / 850.0 * (1.0 + cpu) + 0.035
            energy = 0.024 * size * (1.0 + 0.35 * cpu) * (1.10 - 0.25 * energy_ratio)
            utilization = min(1.0, cpu + 0.14)
        elif action == ACTION_PEER_EDGE:
            delay = 0.025 * queue + size / 950.0 + size / bandwidth * 0.065 + 0.070
            energy = 0.014 * size + 0.0025 * queue
            utilization = min(1.0, cpu + 0.08)
        else:
            delay = size / 3500.0 + size / bandwidth * 0.18 + 0.48
            energy = 0.017 * size + 0.018
            utilization = 0.70

        if service_class == "LS" and action == ACTION_CLOUD:
            delay *= 1.12
        if service_class == "ES" and action == ACTION_LOCAL:
            energy *= 0.88
        sla_ratio = delay / deadline
        sla = 1.0 if sla_ratio > 1.0 else max(0.0, sla_ratio - 0.75)
        completion = 1.0 - min(1.0, sla)
        wastage = max(0.0, utilization - 0.85)
        return {
            "energy": float(energy),
            "delay": float(delay),
            "sla": float(np.clip(sla, 0.0, 1.0)),
            "completion": float(completion),
            "utilization": float(utilization),
            "wastage": float(wastage),
        }

    # 3. Fitness function
    def fitness(self, position: np.ndarray, obs: Dict[str, float | str | int], q_values: np.ndarray, weights: Tuple[float, float, float]) -> Tuple[float, int, Dict[str, float]]:
        bias = np.asarray(position, dtype=float)
        scores = np.asarray(q_values, dtype=float) + self.temperature * bias
        action = int(ACTIONS[int(np.argmax(scores))])
        metrics = self._estimate_action_metrics(obs, action)
        we, wd, ws = weights
        q_advantage = float(np.max(q_values) - np.mean(q_values)) if len(q_values) else 0.0
        cost = (
            we * (metrics["energy"] / 1.2)
            + wd * (metrics["delay"] / max(float(obs.get("deadline", 3.0)), 1e-6))
            + ws * metrics["sla"]
            + 0.08 * metrics["wastage"]
            - 0.04 * metrics["completion"]
            - 0.025 * metrics["utilization"]
            - 0.015 * q_advantage
        )
        return float(cost), action, metrics

    # 2. Active electrolocation: targeted local search
    def active_electrolocation(self, fish_index: int) -> np.ndarray:
        current = self.positions[fish_index]
        neighbour = self.positions[int(self.rng.integers(0, self.pop))]
        r1 = self.rng.random(self.dim)
        r2 = self.rng.uniform(-1.0, 1.0, self.dim)
        candidate = current + self.active_alpha * r1 * (self.best_position - current) + self.active_beta * self.amplitude[fish_index] * r2 * (current - neighbour)
        return np.clip(candidate, self.lb, self.ub)

    # 4. Passive electrolocation: broader global search
    def passive_electrolocation(self, fish_index: int) -> np.ndarray:
        current = self.positions[fish_index]
        random_position = self.lb + (self.ub - self.lb) * self.rng.random(self.dim)
        r1 = self.rng.random(self.dim)
        r2 = self.rng.uniform(-1.0, 1.0, self.dim)
        candidate = current + self.passive_gamma * r1 * (self.best_position - current) + self.passive_delta * self.frequency[fish_index] * r2 * (random_position - current)
        return np.clip(candidate, self.lb, self.ub)

    # 5. Amplitude and frequency adjustments
    def update_amplitude_frequency(self, metrics: List[Dict[str, float]]) -> None:
        for idx, metric in enumerate(metrics):
            performance = 0.50 * metric["completion"] + 0.30 * (1.0 - metric["sla"]) + 0.20 * metric["utilization"]
            energy_score = 1.0 / (1.0 + metric["energy"])
            proximity = 1.0 / (1.0 + float(np.linalg.norm(self.positions[idx] - self.best_position)))
            self.frequency[idx] = float(np.clip(0.08 + 0.92 * proximity * performance, 0.05, 1.0))
            self.amplitude[idx] = float(np.clip(0.08 + 0.92 * (1.0 - 0.50 * performance - 0.25 * energy_score), 0.05, 1.0))

    # 7. Feedback integration
    def integrate_feedback(self, feedback_score: float) -> None:
        delta_feedback = float(feedback_score - self.feedback_reference)
        # Better recent feedback increases local refinement and reduces random breadth.
        self.active_alpha = float(np.clip(self.active_alpha + self.cfg.feedback_rate * delta_feedback, 0.05, 1.35))
        self.active_beta = float(np.clip(self.active_beta - 0.5 * self.cfg.feedback_rate * delta_feedback, 0.05, 1.35))
        # Worse recent feedback increases global exploration.
        self.passive_gamma = float(np.clip(self.passive_gamma + 0.5 * self.cfg.feedback_rate * max(0.0, -delta_feedback), 0.05, 1.35))
        self.passive_delta = float(np.clip(self.passive_delta + self.cfg.feedback_rate * max(0.0, -delta_feedback), 0.05, 1.35))
        self.feedback_reference = 0.92 * self.feedback_reference + 0.08 * float(feedback_score)
        self.temperature *= self.cfg.decay_per_call

    # 6. Convergence check
    def converged(self) -> bool:
        if len(self.history) < 2:
            return False
        return abs(self.history[-1] - self.history[-2]) < self.cfg.convergence_eps

    def optimize(self, obs: Dict[str, float | str | int], q_values: np.ndarray, weights: Tuple[float, float, float], feedback_score: float = 0.0) -> Tuple[int, EEFOTrace]:
        self.integrate_feedback(feedback_score)
        iterations = 0
        selected_action = int(ACTIONS[int(np.argmax(q_values))])
        for iterations in range(1, self.cfg.max_iterations + 1):
            metrics_for_eod: List[Dict[str, float]] = []
            for i in range(self.pop):
                current_fit, current_action, current_metrics = self.fitness(self.positions[i], obs, q_values, weights)
                if self.rng.random() < 0.55:
                    candidate = self.active_electrolocation(i)
                else:
                    candidate = self.passive_electrolocation(i)
                candidate_fit, candidate_action, candidate_metrics = self.fitness(candidate, obs, q_values, weights)
                if candidate_fit < current_fit:
                    self.positions[i] = candidate
                    self.fitness_values[i] = candidate_fit
                    fit, action, metrics = candidate_fit, candidate_action, candidate_metrics
                else:
                    self.fitness_values[i] = current_fit
                    fit, action, metrics = current_fit, current_action, current_metrics
                if fit < self.best_fitness:
                    self.previous_best_fitness = self.best_fitness
                    self.best_fitness = fit
                    self.best_position = self.positions[i].copy()
                    selected_action = action
                metrics_for_eod.append(metrics)
            self.update_amplitude_frequency(metrics_for_eod)
            self.history.append(float(self.best_fitness))
            if self.converged():
                break
        final_fit, final_action, _ = self.fitness(self.best_position, obs, q_values, weights)
        selected_action = final_action
        trace = EEFOTrace(
            best_fitness=float(final_fit),
            iterations=int(iterations),
            mean_amplitude=float(np.mean(self.amplitude)),
            mean_frequency=float(np.mean(self.frequency)),
            active_alpha=float(self.active_alpha),
            active_beta=float(self.active_beta),
            passive_gamma=float(self.passive_gamma),
            passive_delta=float(self.passive_delta),
            feedback_reference=float(self.feedback_reference),
            selected_action=int(selected_action),
        )
        return int(selected_action), trace
