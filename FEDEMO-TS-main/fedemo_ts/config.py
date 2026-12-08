"""Configuration objects for the complete FEDEMO-TS implementation.

The constants in this file are the single source of truth for the Python
simulator, the TCP policy bridge, sensitivity experiments, and the Java adapter
configuration documented in ``edgecloudsim_v5_adapter``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class StateBins:
    """Discretization rules used by tabular Q-learning.

    Four thresholds create five bins for every continuous feature. Service class
    is categorical with three values. The default theoretical state count is
    therefore 5^7 * 3 = 234,375 states and 703,125 state-action cells for three
    actions. Only visited cells are stored because the Q-table is sparse.
    """

    queue_len: Tuple[float, ...] = (3, 8, 15, 25)
    cpu_load: Tuple[float, ...] = (0.15, 0.35, 0.60, 0.85)
    memory_availability: Tuple[float, ...] = (0.20, 0.40, 0.65, 0.85)
    bandwidth_mbps: Tuple[float, ...] = (4, 8, 14, 22)
    energy_ratio: Tuple[float, ...] = (0.15, 0.35, 0.60, 0.85)
    task_size_mi: Tuple[float, ...] = (7, 10, 14, 18)
    deadline_s: Tuple[float, ...] = (1.5, 2.5, 3.5, 4.5)

    def theoretical_states(self) -> int:
        continuous = (
            len(self.queue_len) + 1,
            len(self.cpu_load) + 1,
            len(self.memory_availability) + 1,
            len(self.bandwidth_mbps) + 1,
            len(self.energy_ratio) + 1,
            len(self.task_size_mi) + 1,
            len(self.deadline_s) + 1,
        )
        out = 3  # LS, ES, DT
        for n in continuous:
            out *= n
        return out


@dataclass(frozen=True)
class SimulationConfig:
    """Core simulator settings."""

    num_edge_nodes: int = 20
    num_cloud_nodes: int = 2
    num_tasks: int = 1000
    seed: int = 42
    workload: str = "mixed"  # uniform, bursty, mixed, drift
    non_iid_strength: float = 0.75
    drift_points: Tuple[float, float] = (0.33, 0.66)
    task_failure_probability: float = 0.025
    federation_dropout_probability: float = 0.04
    bandwidth_jitter: float = 0.18
    container_overhead_enabled: bool = True
    peer_capacity_threshold: float = 0.92
    peer_max_candidates: int = 5
    trace_csv: str | None = None
    log_tasks: bool = True


@dataclass(frozen=True)
class LearningConfig:
    """Q-learning, SPSI, selective transport, and pruning settings."""

    alpha: float = 0.12
    gamma: float = 0.92
    epsilon_start: float = 0.35
    epsilon_min: float = 0.03
    epsilon_decay: float = 0.995

    # SPSI: the same coefficients are used everywhere in the implementation.
    spsi_td_weight: float = 0.35
    spsi_reward_weight: float = 0.25
    spsi_queue_weight: float = 0.20
    spsi_sla_weight: float = 0.20
    spsi_threshold: float = 0.30
    spsi_window: int = 50

    # Event-triggered federation. Cooldown is only a rate limiter; it is not a
    # periodic trigger. No aggregation occurs unless at least one node exceeds
    # the SPSI threshold.
    federation_cooldown_steps: int = 5
    static_fedavg_interval: int = 20

    # An SPSI threshold crossing triggers an event. The event then recruits a
    # small cohort of connected peers so aggregation represents real cross-node
    # policy transport instead of a one-node echo. Peers are ranked by overlap
    # between their selected state-action entries and the triggering entries.
    federation_min_cohort_size: int = 3
    federation_max_cohort_size: int = 5

    # Personalized mixing rule used in the paper and Algorithm 1:
    # lambda_i = lambda_base + lambda_gain * normalized_excess_spsi
    # normalized_excess_spsi = (SPSI_i - tau)/(1 - tau), clipped to [0,1].
    local_global_mixing_base: float = 0.35
    local_global_mixing_gain: float = 0.40
    local_global_mixing_max: float = 0.75

    selective_td_threshold: float = 0.02
    selective_frequency_threshold: int = 2

    # Sparse-table state aggregation / experience pruning.
    q_pruning_enabled: bool = True
    q_prune_interval: int = 250
    q_max_entries: int = 50_000
    q_min_visits_keep: int = 2

    # Logical transport accounting.
    q_value_bytes: int = 8
    state_action_key_bytes: int = 20
    metadata_bytes: int = 16


@dataclass(frozen=True)
class EEFOConfig:
    """Enhanced Electric Fish Optimization settings."""

    population_size: int = 18
    dimensions: int = 3
    lower_bound: float = -0.8
    upper_bound: float = 0.8
    active_alpha: float = 0.55
    active_beta: float = 0.45
    passive_gamma: float = 0.65
    passive_delta: float = 0.35
    feedback_rate: float = 0.08
    convergence_eps: float = 1e-5
    max_iterations: int = 7
    eefo_temperature: float = 0.85
    decay_per_call: float = 0.999


@dataclass(frozen=True)
class ObjectiveWeights:
    """Base multi-objective reward weights."""

    energy: float = 0.34
    delay: float = 0.33
    sla: float = 0.33


ACTIONS: Tuple[int, int, int] = (0, 1, 2)
ACTION_LOCAL = 0
ACTION_PEER_EDGE = 1
ACTION_CLOUD = 2
ACTION_NAMES = {
    ACTION_LOCAL: "local_edge_execution",
    ACTION_PEER_EDGE: "peer_edge_offload",
    ACTION_CLOUD: "cloud_offload",
}


def bins_for_level(level: str) -> StateBins:
    """Return coarse/default/fine binning for scalability experiments."""
    level = level.lower()
    if level == "coarse":
        return StateBins(
            queue_len=(8, 20),
            cpu_load=(0.35, 0.75),
            memory_availability=(0.35, 0.75),
            bandwidth_mbps=(8, 18),
            energy_ratio=(0.35, 0.75),
            task_size_mi=(10, 17),
            deadline_s=(2.5, 4.5),
        )
    if level == "fine":
        return StateBins(
            queue_len=(2, 5, 9, 14, 20, 28),
            cpu_load=(0.10, 0.25, 0.40, 0.55, 0.70, 0.85),
            memory_availability=(0.15, 0.30, 0.45, 0.60, 0.75, 0.90),
            bandwidth_mbps=(3, 6, 10, 14, 19, 25),
            energy_ratio=(0.10, 0.25, 0.40, 0.55, 0.70, 0.85),
            task_size_mi=(6, 8, 11, 14, 17, 21),
            deadline_s=(1.25, 2.0, 2.75, 3.5, 4.5, 5.5),
        )
    return StateBins()
