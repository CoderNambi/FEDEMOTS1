"""Heterogeneous edge-cloud environment used by the FEDEMO-TS experiments.

The simulator is intentionally lightweight so reviewer experiments can finish
quickly. It includes explicit non-IID service-class profiles, temporal drift,
resource shocks, peer-edge conflict resolution, task/node failures, network
jitter, and container start-up overhead. The EdgeCloudSim v5 adapter included in
this package provides a second execution path for Java/Python integration tests.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import math
import numpy as np

from .config import (
    ACTION_LOCAL,
    ACTION_PEER_EDGE,
    ACTION_CLOUD,
    ACTION_NAMES,
    SimulationConfig,
)


@dataclass
class EdgeNode:
    node_id: int
    cpu_mips: float
    memory_mb: float
    energy_budget_j: float
    bandwidth_mbps: float
    base_latency_s: float
    x: float
    y: float
    queue_work: float = 0.0
    consumed_energy_j: float = 0.0
    busy_time_s: float = 0.0
    failed_until: int = 0

    @property
    def residual_energy_ratio(self) -> float:
        return max(0.05, 1.0 - self.consumed_energy_j / max(self.energy_budget_j, 1e-9))

    @property
    def cpu_load(self) -> float:
        return float(np.clip(self.queue_work / 45.0, 0.0, 1.0))

    @property
    def queue_len_proxy(self) -> float:
        return float(np.clip(self.queue_work / 2.0, 0.0, 40.0))

    def decay_queue(self) -> None:
        self.queue_work = max(0.0, self.queue_work * 0.88 - self.cpu_mips / 8500.0)


@dataclass
class CloudNode:
    node_id: int
    cpu_mips: float = 3500.0
    latency_s: float = 0.42
    queue_work: float = 0.0

    @property
    def cpu_load(self) -> float:
        return float(np.clip(self.queue_work / 80.0, 0.0, 1.0))

    def decay_queue(self) -> None:
        self.queue_work = max(0.0, self.queue_work * 0.86 - self.cpu_mips / 12000.0)


@dataclass
class Task:
    task_id: int
    source_node: int
    size_mi: float
    memory_mb: float
    deadline_s: float
    service_class: str
    phase: str


@dataclass
class StepResult:
    task_id: int
    node_id: int
    requested_action: int
    executed_action: int
    action_name: str
    peer_id: int
    fallback_reason: str
    energy_j: float
    delay_s: float
    sla_violation: int
    reward: float
    edge_cpu_util: float
    cloud_cpu_util: float
    bandwidth_mbps: float
    failed_execution: int
    container_overhead_s: float
    service_class: str
    workload: str
    phase: str

    def as_dict(self) -> Dict[str, float | str | int]:
        return asdict(self)


class EdgeCloudEnvironment:
    """Sparse, reproducible edge-cloud scheduling environment."""

    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.step_index = 0
        self.edge_nodes = self._create_edge_nodes(cfg.num_edge_nodes)
        self.cloud_nodes = [CloudNode(i) for i in range(cfg.num_cloud_nodes)]
        self.base_profiles = self._create_base_non_iid_profiles()
        self.rr_pointer = 0
        self.last_results: List[StepResult] = []

    def _create_edge_nodes(self, n: int) -> List[EdgeNode]:
        nodes: List[EdgeNode] = []
        for i in range(n):
            cpu = float(self.rng.uniform(520, 1100))
            memory = float(self.rng.choice([256, 384, 512, 768]))
            energy = float(self.rng.uniform(120, 280))
            bw = float(self.rng.uniform(8, 25))
            lat = float(self.rng.uniform(0.015, 0.090))
            angle = 2 * math.pi * i / max(n, 1)
            radius = float(self.rng.uniform(0.2, 1.0))
            nodes.append(EdgeNode(i, cpu, memory, energy, bw, lat, math.cos(angle) * radius, math.sin(angle) * radius))
        return nodes

    def _create_base_non_iid_profiles(self) -> Dict[int, Dict[str, float]]:
        """Create deterministic group biases blended by non_iid_strength."""
        profiles: Dict[int, Dict[str, float]] = {}
        n = max(1, len(self.edge_nodes))
        templates = (
            np.array([0.78, 0.12, 0.10]),  # LS-heavy
            np.array([0.12, 0.78, 0.10]),  # ES-heavy
            np.array([0.10, 0.12, 0.78]),  # DT-heavy
            np.array([0.34, 0.33, 0.33]),  # mixed
        )
        uniform = np.array([1 / 3, 1 / 3, 1 / 3])
        strength = float(np.clip(self.cfg.non_iid_strength, 0.0, 1.0))
        for node in self.edge_nodes:
            group = min(3, (4 * node.node_id) // n)
            p = (1.0 - strength) * uniform + strength * templates[group]
            p = p / p.sum()
            profiles[node.node_id] = {"LS": float(p[0]), "ES": float(p[1]), "DT": float(p[2])}
        return profiles

    def _fraction(self) -> float:
        return self.step_index / max(1, self.cfg.num_tasks)

    def phase(self) -> str:
        if self.cfg.workload != "drift":
            if self.cfg.workload == "uniform":
                return "uniform"
            if self.cfg.workload == "bursty":
                return "burst" if (self.step_index // 80) % 3 == 1 else "normal"
            if self.cfg.workload == "mixed":
                return "burst" if (self.step_index // 120) % 4 in (1, 2) else "normal"
            return "normal"
        f = self._fraction()
        if f < self.cfg.drift_points[0]:
            return "drift_phase_0"
        if f < self.cfg.drift_points[1]:
            return "drift_phase_1"
        return "drift_phase_2"

    def _profile_for(self, node_id: int) -> Dict[str, float]:
        base = self.base_profiles[node_id]
        if self.cfg.workload != "drift":
            return base
        # Rotate the service-class preferences at each drift boundary. Policy
        # knowledge learned by one group becomes relevant to another group.
        phase = self.phase()
        vec = np.array([base["LS"], base["ES"], base["DT"]])
        if phase == "drift_phase_1":
            vec = np.roll(vec, 1)
        elif phase == "drift_phase_2":
            vec = np.roll(vec, 2)
        return {"LS": float(vec[0]), "ES": float(vec[1]), "DT": float(vec[2])}

    def next_task(self) -> Task:
        phase = self.phase()
        n = len(self.edge_nodes)
        if phase in ("burst", "drift_phase_1"):
            hot_start, hot_end = 0, max(2, n // 3)
            source = int(self.rng.integers(hot_start, hot_end)) if self.rng.random() < 0.72 else int(self.rng.integers(0, n))
        elif phase == "drift_phase_2":
            hot_start = max(0, n // 2)
            source = int(self.rng.integers(hot_start, n)) if self.rng.random() < 0.72 else int(self.rng.integers(0, n))
        else:
            source = int(self.rng.integers(0, n))

        profile = self._profile_for(source)
        classes = np.array(["LS", "ES", "DT"])
        probs = np.array([profile[c] for c in classes])
        service_class = str(self.rng.choice(classes, p=probs))
        if service_class == "LS":
            size = float(self.rng.uniform(5, 14)); deadline = float(self.rng.uniform(0.75, 2.2))
        elif service_class == "ES":
            size = float(self.rng.uniform(6, 18)); deadline = float(self.rng.uniform(2.0, 4.5))
        else:
            size = float(self.rng.uniform(8, 22)); deadline = float(self.rng.uniform(3.0, 6.0))
        memory = float(size * self.rng.uniform(12, 45))
        if phase in ("burst", "drift_phase_1"):
            size *= float(self.rng.uniform(1.08, 1.40))
            deadline *= float(self.rng.uniform(0.78, 0.95))
        elif phase == "drift_phase_2":
            size *= float(self.rng.uniform(1.02, 1.25))
            deadline *= float(self.rng.uniform(0.82, 1.0))
        task = Task(self.step_index, source, size, memory, deadline, service_class, phase)
        self.step_index += 1
        return task

    def observe(self, task: Task) -> Dict[str, float | str | int]:
        node = self.edge_nodes[task.source_node]
        return {
            "node_id": task.source_node,
            "queue_len": node.queue_len_proxy,
            "cpu_load": node.cpu_load,
            "memory_availability": max(0.0, 1.0 - task.memory_mb / max(node.memory_mb, 1.0)),
            "bandwidth": self._effective_bandwidth(node),
            "energy_ratio": node.residual_energy_ratio,
            "task_size": task.size_mi,
            "deadline": task.deadline_s,
            "service_class": task.service_class,
            "workload_phase": task.phase,
            "step": self.step_index,
        }

    def decay(self) -> None:
        for node in self.edge_nodes:
            node.decay_queue()
        for cloud in self.cloud_nodes:
            cloud.decay_queue()

    def _effective_bandwidth(self, node: EdgeNode) -> float:
        jitter = float(self.rng.normal(1.0, self.cfg.bandwidth_jitter))
        phase = self.phase()
        factor = 1.0
        if phase in ("burst", "drift_phase_1"):
            factor = 0.62
        elif phase == "drift_phase_2":
            factor = 0.78
        return float(np.clip(node.bandwidth_mbps * jitter * factor, 1.0, 50.0))

    def _container_overhead(self, target_load: float, remote: bool) -> float:
        if not self.cfg.container_overhead_enabled:
            return 0.0
        base = 0.018 if not remote else 0.045
        return float(base + self.rng.uniform(0.0, 0.055) + 0.035 * target_load)

    def _maybe_fail(self, node: EdgeNode) -> bool:
        if self.step_index < node.failed_until:
            return True
        probability = self.cfg.task_failure_probability
        if self.phase() == "drift_phase_2":
            probability *= 1.8
        if self.rng.random() < probability:
            node.failed_until = self.step_index + int(self.rng.integers(3, 12))
            return True
        return False

    def federation_connectivity(self) -> Dict[int, bool]:
        p = self.cfg.federation_dropout_probability
        if self.phase() == "drift_phase_2":
            p = min(0.35, p * 2.0)
        return {n.node_id: bool(self.rng.random() >= p) for n in self.edge_nodes}

    def _peer_candidates(self, source_id: int, required_memory: float) -> List[EdgeNode]:
        source = self.edge_nodes[source_id]
        candidates = []
        for peer in self.edge_nodes:
            if peer.node_id == source_id:
                continue
            if self.step_index < peer.failed_until:
                continue
            if peer.cpu_load >= self.cfg.peer_capacity_threshold:
                continue
            if required_memory > peer.memory_mb:
                continue
            dist = math.hypot(peer.x - source.x, peer.y - source.y)
            score = 0.45 * peer.cpu_load + 0.30 * (1 - peer.residual_energy_ratio) + 0.25 * dist
            candidates.append((score, peer))
        candidates.sort(key=lambda x: x[0])
        return [p for _, p in candidates[: self.cfg.peer_max_candidates]]

    def step(
        self,
        task: Task,
        action: int,
        reward_weights: Tuple[float, float, float] = (0.34, 0.33, 0.33),
    ) -> Tuple[Dict[str, float | str | int], StepResult]:
        source = self.edge_nodes[task.source_node]
        bandwidth = self._effective_bandwidth(source)
        requested_action = int(action)
        executed_action = requested_action
        peer_id = -1
        fallback_reason = ""
        failed = 0
        container = 0.0

        if requested_action == ACTION_PEER_EDGE:
            peers = self._peer_candidates(task.source_node, task.memory_mb)
            if peers:
                peer = peers[0]
                peer_id = peer.node_id
            else:
                executed_action = ACTION_CLOUD
                fallback_reason = "no_peer_capacity_or_peer_unavailable"

        if executed_action == ACTION_LOCAL:
            target_load = source.cpu_load
            container = self._container_overhead(target_load, remote=False)
            proc = task.size_mi / max(source.cpu_mips, 1.0)
            queue = 0.035 * source.queue_len_proxy
            if self._maybe_fail(source):
                failed = 1; proc *= 1.8
            delay = queue + proc * (1 + target_load) + container + source.base_latency_s
            energy = 0.024 * task.size_mi * (1.0 + 0.45 * target_load) * (1.12 - 0.22 * source.residual_energy_ratio)
            source.queue_work += task.size_mi * 0.95
            source.busy_time_s += proc
            source.consumed_energy_j += energy

        elif executed_action == ACTION_PEER_EDGE:
            peer = next(n for n in self.edge_nodes if n.node_id == peer_id)
            target_load = peer.cpu_load
            tx = task.size_mi / max(bandwidth, 1.0) * 0.040
            dist = math.hypot(peer.x - source.x, peer.y - source.y)
            container = self._container_overhead(target_load, remote=True)
            proc = task.size_mi / max(peer.cpu_mips, 1.0)
            queue = 0.018 * peer.queue_len_proxy
            if self._maybe_fail(peer):
                # A conflict/failure discovered after selection is resolved with
                # cloud fallback rather than silently dropping the task.
                fallback_reason = "peer_failed_after_selection"
                executed_action = ACTION_CLOUD
                cloud = min(self.cloud_nodes, key=lambda c: c.cpu_load)
                tx = task.size_mi / max(bandwidth, 1.0) * 0.18
                proc = task.size_mi / cloud.cpu_mips
                delay = tx + cloud.latency_s + 0.025 * cloud.queue_work + proc * (1 + cloud.cpu_load) + container
                energy = 0.017 * task.size_mi + 0.018 + 0.0015 * source.queue_len_proxy
                cloud.queue_work += task.size_mi * 0.75
            else:
                delay = tx + 0.015 + 0.030 * dist + queue + proc * (1 + 0.75 * target_load) + container
                energy = 0.014 * task.size_mi + 0.0035 * task.size_mi * dist + 0.003 * source.queue_len_proxy
                peer.queue_work += task.size_mi * 0.85
                peer.busy_time_s += proc
                peer.consumed_energy_j += energy * 0.35
            source.consumed_energy_j += energy * 0.65

        else:
            cloud = min(self.cloud_nodes, key=lambda c: c.cpu_load)
            target_load = cloud.cpu_load
            tx = task.size_mi / max(bandwidth, 1.0) * 0.18
            container = self._container_overhead(target_load, remote=True)
            proc = task.size_mi / cloud.cpu_mips
            queue = 0.025 * cloud.queue_work
            delay = tx + cloud.latency_s + queue + proc * (1 + target_load) + container
            energy = 0.017 * task.size_mi + 0.018 + 0.0015 * source.queue_len_proxy
            cloud.queue_work += task.size_mi * 0.75
            cloud.latency_s = float(np.clip(cloud.latency_s + self.rng.normal(0, 0.006), 0.25, 0.75))
            source.consumed_energy_j += energy

        if task.service_class == "LS" and executed_action == ACTION_CLOUD:
            delay *= 1.08
        if task.service_class == "ES" and executed_action == ACTION_LOCAL:
            energy *= 0.88
        if task.service_class == "DT" and executed_action == ACTION_CLOUD:
            delay *= 0.93

        sla_violation = int(delay > task.deadline_s or failed == 1)
        we, wd, ws = reward_weights
        reward = -(we * (energy / 1.2) + wd * (delay / max(task.deadline_s, 1e-6)) + ws * sla_violation)
        reward += 0.05 * (1 - sla_violation)
        edge_util = float(np.mean([n.cpu_load for n in self.edge_nodes]))
        cloud_util = float(np.mean([c.cpu_load for c in self.cloud_nodes]))
        result = StepResult(
            task_id=task.task_id,
            node_id=task.source_node,
            requested_action=requested_action,
            executed_action=executed_action,
            action_name=ACTION_NAMES[executed_action],
            peer_id=peer_id,
            fallback_reason=fallback_reason,
            energy_j=float(energy),
            delay_s=float(delay),
            sla_violation=sla_violation,
            reward=float(reward),
            edge_cpu_util=edge_util,
            cloud_cpu_util=cloud_util,
            bandwidth_mbps=float(bandwidth),
            failed_execution=failed,
            container_overhead_s=float(container),
            service_class=task.service_class,
            workload=self.cfg.workload,
            phase=task.phase,
        )
        self.last_results.append(result)
        next_obs = self.observe(task)
        return next_obs, result

    def baseline_action(self, name: str, task: Task) -> int:
        if name == "RR":
            action = self.rr_pointer % 3
            self.rr_pointer += 1
            return action
        if name == "FCFS":
            node = self.edge_nodes[task.source_node]
            if node.queue_len_proxy < 12 and node.residual_energy_ratio > 0.25:
                return ACTION_LOCAL
            return ACTION_CLOUD
        raise ValueError(f"Unknown baseline {name}")
