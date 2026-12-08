"""Run baseline, sensitivity, scalability, robustness, and reviewer experiments."""
from __future__ import annotations
import argparse, platform, sys
from pathlib import Path

from fedemo_ts.experiments import (
    run_main_experiments, aggregate_seed_summary, run_sensitivity, run_scalability,
    run_state_space_scalability, run_failure_robustness, run_communication_bandwidth,
    paired_seed_statistics, run_drift_non_iid_experiment, drift_federation_benefit,
)
from fedemo_ts.reporting import write_csv, make_line_plot, make_drift_plot, write_manifest


def parse_seeds(s: str):
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, default=1000)
    p.add_argument("--drift-tasks", type=int, default=1800)
    p.add_argument("--nodes", type=int, default=20)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--quick", action="store_true", help="short smoke run")
    p.add_argument("--skip-plots", action="store_true")
    args = p.parse_args()
    seeds = parse_seeds(args.seeds)
    if args.quick:
        args.tasks = min(args.tasks, 220); args.drift_tasks = min(args.drift_tasks, 450); seeds = seeds[:1]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    summary, tasks, comms, traces = run_main_experiments(args.tasks, args.nodes, seeds)
    aggregate = aggregate_seed_summary(summary)
    stats = paired_seed_statistics(summary)
    sensitivity = run_sensitivity(max(250, args.tasks // 2), args.nodes, seeds[0] + 100)
    scalability = run_scalability(max(250, args.tasks // 2), seeds[0] + 200)
    state_scale = run_state_space_scalability(max(220, args.tasks // 2), seeds[0] + 300)
    robustness = run_failure_robustness(max(250, args.tasks // 2), args.nodes, seeds[0] + 400)
    bandwidth = run_communication_bandwidth(max(220, args.tasks // 2), args.nodes, seeds[0] + 500)
    drift_summary, drift_tasks, drift_comms, drift_traces, drift_phases = run_drift_non_iid_experiment(
        args.drift_tasks, args.nodes, seeds, non_iid_strength=0.85
    )
    drift_benefit = drift_federation_benefit(drift_phases)

    files = {
        "main_results_by_seed.csv": summary,
        "main_results_mean_std.csv": aggregate,
        "task_level_logs.csv": tasks,
        "communication_round_logs.csv": comms,
        "learning_trace_logs.csv": traces,
        "statistical_validation_seed_level.csv": stats,
        "spsi_sensitivity_analysis.csv": sensitivity,
        "scalability_analysis.csv": scalability,
        "state_space_memory_scalability.csv": state_scale,
        "failure_disconnect_robustness.csv": robustness,
        "bandwidth_communication_analysis.csv": bandwidth,
        "drift_results_by_seed.csv": drift_summary,
        "drift_task_logs.csv": drift_tasks,
        "drift_communication_logs.csv": drift_comms,
        "drift_learning_traces.csv": drift_traces,
        "drift_phase_results.csv": drift_phases,
        "drift_federation_benefit.csv": drift_benefit,
    }
    for name, df in files.items(): write_csv(df, out / name)

    if not args.skip_plots:
        make_line_plot(scalability, "nodes", "avg_delay_s", "Average delay (s)", out / "plots/scalability_delay.png")
        make_line_plot(scalability, "nodes", "communication_kb", "Communication (KB)", out / "plots/scalability_communication.png")
        make_line_plot(state_scale, "theoretical_states", "mean_serialized_q_kb", "Mean serialized Q-table (KB)", out / "plots/state_space_memory.png", group="nodes")
        make_drift_plot(drift_tasks, "reward", "Reward (rolling mean)", out / "plots/drift_reward_recovery.png")
        make_drift_plot(drift_tasks, "sla_violation", "SLA violation (rolling rate)", out / "plots/drift_sla_recovery.png")

    write_manifest(out, {
        "python": sys.version,
        "platform": platform.platform(),
        "tasks": args.tasks,
        "drift_tasks": args.drift_tasks,
        "nodes": args.nodes,
        "seeds": list(seeds),
        "note": "GPU is not required: FEDEMO-TS uses sparse tabular Q-learning; CPU is normally faster for this implementation.",
    })
    print(f"Completed. Results: {out.resolve()}")

if __name__ == "__main__": main()
