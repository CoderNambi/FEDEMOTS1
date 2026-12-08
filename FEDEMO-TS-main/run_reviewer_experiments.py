"""Fast runner focused on Reviewer 2 comments 2, 4, 5 and 7."""
from __future__ import annotations
import argparse
from pathlib import Path
from fedemo_ts.config import LearningConfig
from fedemo_ts.experiments import (
    run_drift_non_iid_experiment, drift_federation_benefit,
    run_state_space_scalability, run_failure_robustness,
)
from fedemo_ts.reporting import write_csv, make_drift_plot


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, default=1800)
    p.add_argument("--nodes", type=int, default=20)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--out", type=str, default="reviewer_results")
    p.add_argument("--spsi-threshold", type=float, default=0.08)
    p.add_argument("--min-cohort-size", type=int, default=3)
    p.add_argument("--max-cohort-size", type=int, default=5)
    a=p.parse_args(); seeds=tuple(int(x) for x in a.seeds.split(","))
    out=Path(a.out); out.mkdir(parents=True, exist_ok=True)
    learning_cfg=LearningConfig(
        spsi_threshold=a.spsi_threshold,
        federation_min_cohort_size=a.min_cohort_size,
        federation_max_cohort_size=a.max_cohort_size,
    )
    ds, dt, dc, tr, phases = run_drift_non_iid_experiment(
        a.tasks, a.nodes, seeds, 0.85, learning_cfg=learning_cfg
    )
    benefit=drift_federation_benefit(phases)
    state=run_state_space_scalability(max(400,a.tasks//3), seeds[0]+300)
    failure=run_failure_robustness(max(500,a.tasks//3), a.nodes, seeds[0]+400)
    for name,df in {
        "drift_results_by_seed.csv":ds, "drift_task_logs.csv":dt,
        "drift_communication_logs.csv":dc, "drift_learning_traces.csv":tr,
        "drift_phase_results.csv":phases, "drift_federation_benefit.csv":benefit,
        "state_space_memory_scalability.csv":state, "failure_disconnect_robustness.csv":failure,
    }.items(): write_csv(df,out/name)
    make_drift_plot(dt,"reward","Reward (rolling mean)",out/"drift_reward_recovery.png")
    make_drift_plot(dt,"sla_violation","SLA violation (rolling rate)",out/"drift_sla_recovery.png")
    print(out.resolve())
if __name__ == "__main__": main()
