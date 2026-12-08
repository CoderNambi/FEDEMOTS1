"""SPSI-triggered selective federated coordination for FEDEMO-TS."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Tuple
import ast
import math

from .config import LearningConfig
from .agent import FedemoAgent


@dataclass
class CommunicationRecord:
    round_id: int
    step: int
    participating_nodes: int
    unavailable_nodes: int
    entries_uploaded: int
    aggregated_entries: int
    upload_bytes: int
    download_bytes: int
    total_bytes: int
    bandwidth_mbps: float
    transmission_time_s: float
    aggregation_type: str
    mean_spsi: float
    max_spsi: float

    def as_dict(self) -> Dict[str, float | int | str]:
        return {
            "round_id": self.round_id,
            "step": self.step,
            "participating_nodes": self.participating_nodes,
            "unavailable_nodes": self.unavailable_nodes,
            "entries_uploaded": self.entries_uploaded,
            "aggregated_entries": self.aggregated_entries,
            "upload_bytes": self.upload_bytes,
            "download_bytes": self.download_bytes,
            "total_bytes": self.total_bytes,
            "communication_kb": self.total_bytes / 1024.0,
            "bandwidth_mbps": self.bandwidth_mbps,
            "transmission_time_s": self.transmission_time_s,
            "aggregation_type": self.aggregation_type,
            "mean_spsi": self.mean_spsi,
            "max_spsi": self.max_spsi,
        }


class StabilityAwareFederationServer:
    """Event-triggered, stability/access-weighted Q-table aggregation."""

    def __init__(self, learning_cfg: LearningConfig | None = None):
        self.learning_cfg = learning_cfg or LearningConfig()
        self.global_q: Dict[str, float] = {}
        self.round_id = 0
        self.last_event_step = -10**9
        self.communication_records: List[CommunicationRecord] = []

    def _entry_bytes(self) -> int:
        cfg = self.learning_cfg
        return cfg.q_value_bytes + cfg.state_action_key_bytes + cfg.metadata_bytes

    @staticmethod
    def _transmission_time(total_bytes: int, bandwidth_mbps: float) -> float:
        return (8.0 * total_bytes) / max(float(bandwidth_mbps) * 1_000_000.0, 1.0)

    def _eligible(
        self,
        agents: Iterable[FedemoAgent],
        connectivity: Mapping[int, bool] | None,
        mode: str,
        forced: bool,
    ) -> Tuple[List[Tuple[FedemoAgent, float, Dict[str, float]]], int]:
        """Return the connected cohort participating in the current event.

        For ``spsi_selective`` mode, an SPSI threshold crossing is the *event
        trigger*.  The triggering node(s) are then expanded with a small cohort
        of connected peers.  This preserves event-triggered communication while
        ensuring that a federation round performs genuine cross-node policy
        transport instead of simply returning one node's own Q-values.

        Peer ranking is based only on information already available to the
        federation layer: overlap of selectively shareable state-action keys,
        access-frequency support on the overlap, and lower SPSI as a weak
        stability preference.
        """
        connected: List[Tuple[FedemoAgent, float, Dict[str, float]]] = []
        unavailable = 0
        for agent in agents:
            is_connected = True if connectivity is None else bool(connectivity.get(agent.node_id, True))
            if not is_connected:
                unavailable += 1
                continue
            spsi = agent.compute_spsi()
            entries = agent.full_q_entries() if mode == "static_full" else agent.selected_q_entries()
            if entries:
                connected.append((agent, spsi, entries))

        if forced or mode == "static_full":
            return connected, unavailable

        triggers = [x for x in connected if x[1] >= self.learning_cfg.spsi_threshold]
        if not triggers:
            return [], unavailable

        max_size = max(1, int(self.learning_cfg.federation_max_cohort_size))
        min_size = min(max_size, max(1, int(self.learning_cfg.federation_min_cohort_size)))

        # Start with all trigger nodes, capped only if many nodes cross at once.
        cohort = list(sorted(triggers, key=lambda x: x[1], reverse=True)[:max_size])
        cohort_ids = {x[0].node_id for x in cohort}
        reference_keys = set().union(*[set(x[2]) for x in cohort])

        # Recruit stable/less-unstable peers that have the most relevant
        # experience for the triggering policy region.
        candidates = []
        for item in connected:
            agent, spsi, entries = item
            if agent.node_id in cohort_ids:
                continue
            keys = set(entries)
            overlap_keys = reference_keys & keys
            overlap_ratio = len(overlap_keys) / max(1, len(reference_keys))
            support = sum(math.log1p(agent.q_entry_frequency(k)) for k in overlap_keys)
            # Deterministic ordering: overlap first, then empirical support,
            # then lower instability, then node id.
            candidates.append((overlap_ratio, support, -float(spsi), -agent.node_id, item))
        candidates.sort(reverse=True, key=lambda x: x[:4])

        target_size = max(min_size, len(cohort))
        target_size = min(max_size, target_size)
        for *_score, item in candidates:
            if len(cohort) >= target_size:
                break
            cohort.append(item)

        return cohort, unavailable

    def maybe_aggregate(
        self,
        agents: Iterable[FedemoAgent],
        step: int,
        bandwidth_mbps: float = 10.0,
        connectivity: Mapping[int, bool] | None = None,
        mode: str = "spsi_selective",
        forced: bool = False,
    ) -> bool:
        """Aggregate only when an SPSI event exists (unless a baseline forces it).

        ``federation_cooldown_steps`` prevents back-to-back transport storms but
        never creates a periodic aggregation by itself.
        """
        if not forced and mode != "static_full":
            if step - self.last_event_step < self.learning_cfg.federation_cooldown_steps:
                return False
        updates, unavailable = self._eligible(agents, connectivity, mode, forced)
        if not updates:
            return False
        self._aggregate_updates(updates, step, bandwidth_mbps, mode, unavailable)
        self.last_event_step = int(step)
        return True

    def _aggregate_updates(
        self,
        updates: List[Tuple[FedemoAgent, float, Dict[str, float]]],
        step: int,
        bandwidth_mbps: float,
        mode: str,
        unavailable: int,
    ) -> None:
        all_keys = sorted(set().union(*[set(entries) for _, _, entries in updates]))
        new_global: Dict[str, float] = {}

        for key in all_keys:
            numerator = 0.0
            denominator = 0.0
            for agent, spsi, entries in updates:
                if key not in entries:
                    continue
                if mode == "static_full":
                    weight = 1.0
                else:
                    freq = agent.q_entry_frequency(key)
                    # Frequently observed entries have greater empirical support;
                    # unstable agents have reduced aggregation influence.
                    weight = max(math.log1p(freq) * math.exp(-float(spsi)), 1e-4)
                numerator += weight * float(entries[key])
                denominator += weight
            if denominator > 0:
                aggregated = numerator / denominator
                previous = self.global_q.get(key, aggregated)
                new_global[key] = 0.70 * aggregated + 0.30 * previous

        self.global_q.update(new_global)

        # Directed personalized policy transport. In SPSI-selective mode,
        # stable cohort peers act as donors; only nodes that actually crossed
        # the SPSI threshold receive the aggregated correction. This avoids
        # unnecessary modification of already-stable local policies and reduces
        # negative transfer under non-IID workloads. Static FedAvg remains
        # symmetric and updates all participating nodes.
        for agent, spsi, entries in updates:
            should_receive = (mode == "static_full") or (spsi >= self.learning_cfg.spsi_threshold)
            if should_receive:
                lam = 1.0 if mode == "static_full" else agent.personalized_mixing_factor(spsi)
                local_raw = {str(k): k for k in list(agent.q_table.keys())}
                for key, global_value in new_global.items():
                    raw = local_raw.get(key)
                    if raw is None:
                        try:
                            raw = ast.literal_eval(key)
                        except (ValueError, SyntaxError):
                            continue
                        local_value = 0.0
                    else:
                        local_value = float(agent.q_table[raw])
                    agent.q_table[raw] = (1.0 - lam) * local_value + lam * float(global_value)
            # Reset event-local TD importance only for entries uploaded by this
            # node; imported entries keep zero visits until used locally.
            agent.mark_shared(entries.keys())

        entry_bytes = self._entry_bytes()
        entries_uploaded = sum(len(entries) for _, _, entries in updates)
        upload_bytes = entries_uploaded * entry_bytes
        download_bytes = len(new_global) * entry_bytes * len(updates)
        total_bytes = upload_bytes + download_bytes
        spsis = [float(s) for _, s, _ in updates]
        self.communication_records.append(
            CommunicationRecord(
                round_id=self.round_id,
                step=int(step),
                participating_nodes=len(updates),
                unavailable_nodes=int(unavailable),
                entries_uploaded=int(entries_uploaded),
                aggregated_entries=int(len(new_global)),
                upload_bytes=int(upload_bytes),
                download_bytes=int(download_bytes),
                total_bytes=int(total_bytes),
                bandwidth_mbps=float(bandwidth_mbps),
                transmission_time_s=self._transmission_time(total_bytes, bandwidth_mbps),
                aggregation_type=mode,
                mean_spsi=sum(spsis) / len(spsis),
                max_spsi=max(spsis),
            )
        )
        self.round_id += 1

    def total_communication_kb(self) -> float:
        return sum(r.total_bytes for r in self.communication_records) / 1024.0

    def records_as_dicts(self) -> List[Dict[str, float | int | str]]:
        return [r.as_dict() for r in self.communication_records]
