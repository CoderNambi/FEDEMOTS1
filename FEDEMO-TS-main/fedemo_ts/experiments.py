"""Experiment orchestration for FEDEMO-TS and reviewer-requested analyses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import math
import numpy as np
import pandas as pd

from .config import SimulationConfig, LearningConfig, EEFOConfig, StateBins, bins_for_level
from .environment import EdgeCloudEnvironment
from .agent import FedemoAgent
from .federation import StabilityAwareFederationServer


@dataclass(frozen=True)
class MethodConfig:
    name: str
    q_learning: bool = True
    eefo: bool = True
    federation: bool = True
    static_fedavg: bool = False
    centralized: bool = False
    heuristic: str | None = None


METHODS: List[MethodConfig] = [
    MethodConfig("FEDEMO-TS", True, True, True),
    MethodConfig("FEDEMO-TS no EEFO", True, False, True),
    MethodConfig("Q + EEFO no FL", True, True, False),
    MethodConfig("Static FedAvg Q", True, False, True, static_fedavg=True),
    MethodConfig("Standalone Q", True, False, False),
    MethodConfig("Centralized Q + EEFO", True, True, False, centralized=True),
    MethodConfig("RR", False, False, False, heuristic="RR"),
    MethodConfig("FCFS", False, False, False, heuristic="FCFS"),
]
METHOD_MAP = {m.name: m for m in METHODS}

DRIFT_METHODS = [
    METHOD_MAP["FEDEMO-TS"],
    METHOD_MAP["Q + EEFO no FL"],
    METHOD_MAP["Static FedAvg Q"],
    METHOD_MAP["Standalone Q"],
]


def summarize_results(
    task_df: pd.DataFrame,
    communication_kb: float,
    method: str,
    workload: str,
    nodes: int,
    seed: int,
    agents: Sequence[FedemoAgent],
    federation_rounds: int,
) -> Dict[str, float | int | str]:
    if task_df.empty:
        return {}
    memories = [a.memory_metrics() for a in agents]
    return {
        "method": method,
        "workload": workload,
        "nodes": nodes,
        "seed": seed,
        "tasks": int(len(task_df)),
        "avg_energy_j_per_task": float(task_df["energy_j"].mean()),
        "total_energy_j": float(task_df["energy_j"].sum()),
        "avg_delay_s": float(task_df["delay_s"].mean()),
        "sla_violation_percent": float(task_df["sla_violation"].mean() * 100.0),
        "edge_cpu_util_percent": float(task_df["edge_cpu_util"].mean() * 100.0),
        "cloud_cpu_util_percent": float(task_df["cloud_cpu_util"].mean() * 100.0),
        "avg_bandwidth_mbps": float(task_df["bandwidth_mbps"].mean()),
        "failure_percent": float(task_df["failed_execution"].mean() * 100.0),
        "peer_fallback_percent": float((task_df["fallback_reason"] != "").mean() * 100.0),
        "avg_container_overhead_s": float(task_df["container_overhead_s"].mean()),
        "avg_reward": float(task_df["reward"].mean()),
        "communication_kb": float(communication_kb),
        "federation_rounds": int(federation_rounds),
        "mean_q_entries": float(np.mean([m["q_entries"] for m in memories])) if memories else 0.0,
        "max_q_entries": int(max([m["q_entries"] for m in memories], default=0)),
        "mean_serialized_q_kb": float(np.mean([m["serialized_q_bytes"] for m in memories]) / 1024.0) if memories else 0.0,
        "max_serialized_q_kb": float(max([m["serialized_q_bytes"] for m in memories], default=0) / 1024.0),
        "total_pruned_entries": int(sum(m["pruned_entries"] for m in memories)),
        "theoretical_states": int(memories[0]["theoretical_states"]) if memories else 0,
        "theoretical_q_cells": int(memories[0]["theoretical_q_cells"]) if memories else 0,
    }


def _unique_agents(agent_map: Dict[int, FedemoAgent]) -> List[FedemoAgent]:
    seen = set()
    out = []
    for agent in agent_map.values():
        if id(agent) not in seen:
            out.append(agent); seen.add(id(agent))
    return out


def run_method(
    sim_cfg: SimulationConfig,
    learning_cfg: LearningConfig,
    eefo_cfg: EEFOConfig,
    method_cfg: MethodConfig,
    bins: StateBins | None = None,
) -> Tuple[Dict[str, float | int | str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    env = EdgeCloudEnvironment(sim_cfg)
    server = StabilityAwareFederationServer(learning_cfg)
    bins = bins or StateBins()

    if method_cfg.centralized:
        central = FedemoAgent(0, learning_cfg, eefo_cfg, bins=bins, eefo_enabled=method_cfg.eefo, seed=sim_cfg.seed + 500)
        agents = {node.node_id: central for node in env.edge_nodes}
    else:
        agents = {
            node.node_id: FedemoAgent(
                node.node_id,
                learning_cfg,
                eefo_cfg,
                bins=bins,
                eefo_enabled=method_cfg.eefo,
                seed=sim_cfg.seed + node.node_id,
            )
            for node in env.edge_nodes
        }

    task_rows: List[Dict[str, float | int | str]] = []
    trace_rows: List[Dict[str, float | int | str]] = []

    for step in range(sim_cfg.num_tasks):
        env.decay()
        task = env.next_task()
        obs = env.observe(task)
        agent = agents[task.source_node]

        if method_cfg.heuristic:
            action = env.baseline_action(method_cfg.heuristic, task)
            state = ()
            trace = {"selection_mode": method_cfg.heuristic}
            weights = (0.34, 0.33, 0.33)
        else:
            global_q = server.global_q if method_cfg.federation else None
            action, state, trace = agent.choose_action(obs, global_q=global_q)
            weights = agent.objective_weights_for(obs)

        next_obs, result = env.step(task, action, reward_weights=weights)
        row = result.as_dict()
        row.update({"method": method_cfg.name, "seed": sim_cfg.seed, "nodes": sim_cfg.num_edge_nodes, "state": str(state)})
        task_rows.append(row)

        if method_cfg.q_learning:
            td = agent.update(obs, result.executed_action, result.reward, next_obs, result.sla_violation)
            components = agent.spsi_components()
            trace_rows.append({
                "method": method_cfg.name,
                "task_id": task.task_id,
                "node_id": task.source_node,
                "phase": task.phase,
                "spsi": agent.compute_spsi(),
                "spsi_td": components["td"],
                "spsi_reward": components["reward"],
                "spsi_queue": components["queue"],
                "spsi_sla": components["sla"],
                "td_error": td,
                "epsilon": agent.epsilon,
                **trace,
            })

        if method_cfg.federation:
            unique = _unique_agents(agents)
            recent_bw = float(np.mean([r["bandwidth_mbps"] for r in task_rows[-min(20, len(task_rows)):]]))
            connectivity = env.federation_connectivity()
            if method_cfg.static_fedavg:
                if step > 0 and step % learning_cfg.static_fedavg_interval == 0:
                    server.maybe_aggregate(unique, step, recent_bw, connectivity, mode="static_full", forced=True)
            else:
                server.maybe_aggregate(unique, step, recent_bw, connectivity, mode="spsi_selective", forced=False)

    task_df = pd.DataFrame(task_rows)
    comm_df = pd.DataFrame(server.records_as_dicts())
    trace_df = pd.DataFrame(trace_rows)
    unique = _unique_agents(agents)
    summary = summarize_results(
        task_df,
        server.total_communication_kb(),
        method_cfg.name,
        sim_cfg.workload,
        sim_cfg.num_edge_nodes,
        sim_cfg.seed,
        unique,
        len(server.communication_records),
    )
    if not comm_df.empty:
        comm_df["method"] = method_cfg.name
        comm_df["workload"] = sim_cfg.workload
        comm_df["nodes"] = sim_cfg.num_edge_nodes
        comm_df["seed"] = sim_cfg.seed
    return summary, task_df, comm_df, trace_df


def run_main_experiments(
    num_tasks: int = 1000,
    nodes: int = 20,
    seeds: Sequence[int] = (42, 43, 44),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries, tasks, comms, traces = [], [], [], []
    for seed in seeds:
        for workload in ("uniform", "bursty", "mixed"):
            for method in METHODS:
                sim = SimulationConfig(num_edge_nodes=nodes, num_tasks=num_tasks, seed=int(seed), workload=workload)
                summary, task, comm, trace = run_method(sim, LearningConfig(), EEFOConfig(), method)
                summaries.append(summary)
                if method.name in ("FEDEMO-TS", "Q + EEFO no FL", "Static FedAvg Q", "Standalone Q"):
                    tasks.append(task)
                    traces.append(trace)
                if not comm.empty:
                    comms.append(comm)
    return (
        pd.DataFrame(summaries),
        pd.concat(tasks, ignore_index=True) if tasks else pd.DataFrame(),
        pd.concat(comms, ignore_index=True) if comms else pd.DataFrame(),
        pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(),
    )


def aggregate_seed_summary(summary: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "avg_energy_j_per_task", "avg_delay_s", "sla_violation_percent", "avg_reward",
        "communication_kb", "federation_rounds", "mean_q_entries", "mean_serialized_q_kb",
    ]
    rows = []
    for (workload, method), g in summary.groupby(["workload", "method"], sort=False):
        row = {"workload": workload, "method": method, "n_seeds": int(g["seed"].nunique())}
        for m in metrics:
            row[m + "_mean"] = float(g[m].mean())
            row[m + "_std"] = float(g[m].std(ddof=1)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _recovery_steps(phase_df: pd.DataFrame, window: int = 35, tolerance: float = 0.10) -> float:
    if len(phase_df) < window * 2:
        return float("nan")
    loss = (-phase_df["reward"].to_numpy(dtype=float))
    tail_n = max(window, len(loss) // 4)
    target = float(np.median(loss[-tail_n:]))
    threshold = target * (1.0 + tolerance)
    rolling = pd.Series(loss).rolling(window).mean().to_numpy()
    for i in range(window - 1, len(rolling)):
        if np.isfinite(rolling[i]) and rolling[i] <= threshold:
            return float(i - window + 1)
    return float(len(loss))


def run_drift_non_iid_experiment(
    num_tasks: int = 1800,
    nodes: int = 20,
    seeds: Sequence[int] = (42, 43, 44),
    non_iid_strength: float = 0.85,
    learning_cfg: LearningConfig | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries, task_logs, comm_logs, trace_logs = [], [], [], []
    for seed in seeds:
        for method in DRIFT_METHODS:
            sim = SimulationConfig(
                num_edge_nodes=nodes,
                num_tasks=num_tasks,
                seed=int(seed),
                workload="drift",
                non_iid_strength=non_iid_strength,
                task_failure_probability=0.03,
                federation_dropout_probability=0.06,
                bandwidth_jitter=0.22,
            )
            cfg = learning_cfg or LearningConfig()
            summary, task, comm, trace = run_method(sim, cfg, EEFOConfig(), method)
            summaries.append(summary); task_logs.append(task); trace_logs.append(trace)
            if not comm.empty: comm_logs.append(comm)

    tasks = pd.concat(task_logs, ignore_index=True)
    comms = pd.concat(comm_logs, ignore_index=True) if comm_logs else pd.DataFrame()
    traces = pd.concat(trace_logs, ignore_index=True) if trace_logs else pd.DataFrame()

    phase_rows = []
    recovery_rows = []
    for (method, seed, phase), g in tasks.groupby(["method", "seed", "phase"], sort=False):
        phase_rows.append({
            "method": method,
            "seed": int(seed),
            "phase": phase,
            "tasks": int(len(g)),
            "avg_energy_j_per_task": float(g["energy_j"].mean()),
            "avg_delay_s": float(g["delay_s"].mean()),
            "sla_violation_percent": float(g["sla_violation"].mean() * 100),
            "avg_reward": float(g["reward"].mean()),
            "peer_fallback_percent": float((g["fallback_reason"] != "").mean() * 100),
        })
        if phase != "drift_phase_0":
            recovery_rows.append({
                "method": method,
                "seed": int(seed),
                "phase": phase,
                "recovery_steps_to_110pct_steady_loss": _recovery_steps(g.sort_values("task_id")),
            })

    phase_df = pd.DataFrame(phase_rows)
    recovery_df = pd.DataFrame(recovery_rows)
    if not comms.empty:
        comm_phase = []
        # Map communication step to drift phase using task-fraction boundaries.
        for _, r in comms.iterrows():
            f = float(r["step"]) / max(1, num_tasks)
            phase = "drift_phase_0" if f < 0.33 else ("drift_phase_1" if f < 0.66 else "drift_phase_2")
            comm_phase.append(phase)
        comms = comms.copy(); comms["phase"] = comm_phase

    return pd.DataFrame(summaries), tasks, comms, traces, phase_df.merge(recovery_df, how="left", on=["method", "seed", "phase"])


def drift_federation_benefit(phase_results: pd.DataFrame) -> pd.DataFrame:
    """Direct FEDEMO-TS vs local Q+EEFO comparison after drift."""
    rows = []
    for phase in ("drift_phase_1", "drift_phase_2"):
        fed = phase_results[(phase_results.method == "FEDEMO-TS") & (phase_results.phase == phase)]
        local = phase_results[(phase_results.method == "Q + EEFO no FL") & (phase_results.phase == phase)]
        for seed in sorted(set(fed.seed) & set(local.seed)):
            a = fed[fed.seed == seed].iloc[0]; b = local[local.seed == seed].iloc[0]
            rows.append({
                "phase": phase, "seed": int(seed),
                "energy_delta_percent_fed_vs_local": 100 * (b.avg_energy_j_per_task - a.avg_energy_j_per_task) / b.avg_energy_j_per_task,
                "delay_delta_percent_fed_vs_local": 100 * (b.avg_delay_s - a.avg_delay_s) / b.avg_delay_s,
                "sla_delta_percentage_points_fed_vs_local": b.sla_violation_percent - a.sla_violation_percent,
                "reward_delta_fed_minus_local": a.avg_reward - b.avg_reward,
                "recovery_steps_fed": a.recovery_steps_to_110pct_steady_loss,
                "recovery_steps_local": b.recovery_steps_to_110pct_steady_loss,
            })
    return pd.DataFrame(rows)


def run_sensitivity(num_tasks: int = 700, nodes: int = 20, seed: int = 142) -> pd.DataFrame:
    rows = []
    for threshold in (0.20, 0.30, 0.40, 0.50, 0.60):
        for mix_base in (0.25, 0.35, 0.45):
            cfg = LearningConfig(
                spsi_threshold=threshold,
                local_global_mixing_base=mix_base,
                local_global_mixing_max=min(0.90, mix_base + 0.40),
            )
            sim = SimulationConfig(num_edge_nodes=nodes, num_tasks=num_tasks, seed=seed, workload="mixed")
            summary, _, _, _ = run_method(sim, cfg, EEFOConfig(max_iterations=5), METHOD_MAP["FEDEMO-TS"])
            summary.update({"spsi_threshold": threshold, "mixing_base": mix_base})
            rows.append(summary)
    return pd.DataFrame(rows)


def run_scalability(num_tasks: int = 700, seed: int = 242) -> pd.DataFrame:
    rows = []
    for nodes in (20, 40, 60, 80, 100):
        sim = SimulationConfig(num_edge_nodes=nodes, num_tasks=num_tasks, seed=seed + nodes, workload="mixed")
        summary, _, _, _ = run_method(sim, LearningConfig(), EEFOConfig(max_iterations=5), METHOD_MAP["FEDEMO-TS"])
        rows.append(summary)
    return pd.DataFrame(rows)


def run_state_space_scalability(num_tasks: int = 550, seed: int = 342) -> pd.DataFrame:
    rows = []
    for level in ("coarse", "default", "fine"):
        bins = bins_for_level(level)
        for nodes in (20, 60, 100):
            sim = SimulationConfig(num_edge_nodes=nodes, num_tasks=num_tasks, seed=seed + nodes, workload="mixed")
            summary, _, _, _ = run_method(sim, LearningConfig(), EEFOConfig(max_iterations=4), METHOD_MAP["FEDEMO-TS"], bins=bins)
            summary["bin_level"] = level
            rows.append(summary)
    return pd.DataFrame(rows)


def run_failure_robustness(num_tasks: int = 700, nodes: int = 20, seed: int = 442) -> pd.DataFrame:
    rows = []
    for dropout, failure in ((0.0, 0.0), (0.05, 0.025), (0.10, 0.05), (0.20, 0.08)):
        sim = SimulationConfig(
            num_edge_nodes=nodes, num_tasks=num_tasks, seed=seed, workload="mixed",
            federation_dropout_probability=dropout, task_failure_probability=failure,
        )
        summary, _, comm, _ = run_method(sim, LearningConfig(), EEFOConfig(max_iterations=5), METHOD_MAP["FEDEMO-TS"])
        summary["federation_dropout_probability"] = dropout
        summary["task_failure_probability"] = failure
        summary["unavailable_agent_events"] = int(comm["unavailable_nodes"].sum()) if not comm.empty else 0
        rows.append(summary)
    return pd.DataFrame(rows)


def run_communication_bandwidth(num_tasks: int = 500, nodes: int = 20, seed: int = 542) -> pd.DataFrame:
    rows = []
    for jitter in (0.05, 0.18, 0.35):
        sim = SimulationConfig(num_edge_nodes=nodes, num_tasks=num_tasks, seed=seed, workload="mixed", bandwidth_jitter=jitter)
        summary, _, comm, _ = run_method(sim, LearningConfig(), EEFOConfig(max_iterations=5), METHOD_MAP["FEDEMO-TS"])
        summary["bandwidth_jitter"] = jitter
        summary["avg_transmission_time_s"] = float(comm["transmission_time_s"].mean()) if not comm.empty else 0.0
        summary["max_transmission_time_s"] = float(comm["transmission_time_s"].max()) if not comm.empty else 0.0
        rows.append(summary)
    return pd.DataFrame(rows)


def paired_seed_statistics(summary: pd.DataFrame, method_a: str = "FEDEMO-TS", method_b: str = "Standalone Q") -> pd.DataFrame:
    """Paired tests on independent seed-level means (not task-level pseudo-replication)."""
    rows = []
    try:
        from scipy.stats import ttest_rel
    except Exception:
        ttest_rel = None
    for workload in sorted(summary.workload.unique()):
        a = summary[(summary.method == method_a) & (summary.workload == workload)].set_index("seed")
        b = summary[(summary.method == method_b) & (summary.workload == workload)].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        for label, col in (("Energy", "avg_energy_j_per_task"), ("Delay", "avg_delay_s"), ("SLA", "sla_violation_percent")):
            av = a.loc[common, col].to_numpy(float); bv = b.loc[common, col].to_numpy(float)
            if len(common) >= 2 and ttest_rel is not None:
                p = float(ttest_rel(av, bv).pvalue)
            else:
                p = float("nan")
            rows.append({
                "workload": workload, "metric": label, "method_a": method_a, "method_b": method_b,
                "n_seeds": len(common), "mean_a": float(av.mean()) if len(av) else float("nan"),
                "mean_b": float(bv.mean()) if len(bv) else float("nan"), "p_value_paired_t": p,
            })
    return pd.DataFrame(rows)
