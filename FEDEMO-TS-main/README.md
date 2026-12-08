# FEDEMO-TS Paper — Complete Implementation

**Target paper:** *Federated Reinforcement Learning with SPSI-Guided Policy Transport for Multi-Objective Scheduling in Edge–Cloud Systems*

## 1. Implemented method

- Sparse tabular Q-learning with explicit state discretization.
- Three actions: local edge execution, peer-edge offloading, cloud offloading.
- Full EEFO-inspired bounded action-selection optimizer.
- Bellman TD update remains unchanged; EEFO never perturbs Q-values.
- SPSI from TD-error variation, reward volatility, queue drift, and SLA deviation.
- SPSI-triggered participation; no fixed-period aggregation in FEDEMO-TS.
- Selective Q-entry sharing based on TD importance or access frequency.
- Stability/access-weighted global aggregation.
- Personalized local/global Q-value mixing.
- Static full-table FedAvg retained only as a baseline.
- Node-wise non-IID task profiles and explicit three-phase workload drift.
- Agent/network dropout simulation and task-execution failures.
- Peer-edge capacity filtering and deterministic conflict fallback.
- Sparse Q-table pruning and measured serialized/logical memory use.
- Seed-level statistical validation.
- Byte-level communication accounting and bandwidth-dependent transmission time.

## 2. Reviewer-focused experiments

`run_reviewer_experiments.py` runs the fastest high-priority experiments:

1. **Strong non-IID + temporal workload drift**
   - Phase 0: initial workload regime.
   - Phase 1: first abrupt workload/resource shift.
   - Phase 2: second shift with rotated task-class dominance and network/resource changes.
   - Compares FEDEMO-TS, Q+EEFO without federation, Static FedAvg Q, and Standalone Q.
   - Exports post-drift energy, delay, SLA, reward, federation events, communication, and recovery metrics.

2. **State-space and memory scalability**
   - Coarse, default, and fine state discretization.
   - 20, 60, and 100 edge nodes.
   - Reports theoretical state count, theoretical Q cells, visited sparse entries, serialized Q-table size, and communication cost.

3. **Failure/disconnection robustness**
   - Increasing task-failure and federation-dropout probabilities.
   - Reports scheduling metrics, peer fallback, federation rounds, and unavailable-agent effects.

`run_all_experiments.py` additionally runs uniform/bursty/mixed baselines, SPSI sensitivity, node scalability, bandwidth analysis, and paired seed-level tests.

## 3. Ubuntu setup

```bash
cd fedemo_paper2_complete
chmod +x scripts/ubuntu_setup.sh
./scripts/ubuntu_setup.sh
source .venv/bin/activate
```

Manual setup:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip openjdk-21-jdk git unzip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q tests
```

### GPU note

CUDA is **not required**. FEDEMO-TS uses sparse tabular Q-learning rather than a neural network. CPU performance and available RAM are more relevant than GPU acceleration. A later DQN/GNN/Transformer extension can use the GPU, but no CUDA dependency is needed for the submitted method.

## 4. Fast run for the current revision

Start with three seeds:

```bash
python run_reviewer_experiments.py \
  --tasks 1800 \
  --nodes 20 \
  --seeds 42,43,44 \
  --out reviewer_results
```

Expected main files:

- `drift_results_by_seed.csv`
- `drift_phase_results.csv`
- `drift_federation_benefit.csv`
- `drift_task_logs.csv`
- `drift_communication_logs.csv`
- `drift_learning_traces.csv`
- `state_space_memory_scalability.csv`
- `failure_disconnect_robustness.csv`
- drift recovery plots

For stronger reviewer evidence after the fast run:

```bash
python run_reviewer_experiments.py \
  --tasks 3000 \
  --nodes 20 \
  --seeds 42,43,44,45,46 \
  --out reviewer_results_5seeds
```

Do not copy smoke-test values or expected values into the manuscript. Report only actual generated results.

## 5. Full experiment suite

```bash
python run_all_experiments.py \
  --tasks 1000 \
  --drift-tasks 2400 \
  --nodes 20 \
  --seeds 42,43,44 \
  --out results_final
```

Outputs include:

- `main_results_by_seed.csv`
- `main_results_mean_std.csv`
- `task_level_logs.csv`
- `communication_round_logs.csv`
- `learning_trace_logs.csv`
- `statistical_validation_seed_level.csv`
- `spsi_sensitivity_analysis.csv`
- `scalability_analysis.csv`
- `state_space_memory_scalability.csv`
- `failure_disconnect_robustness.csv`
- `bandwidth_communication_analysis.csv`
- `drift_results_by_seed.csv`
- `drift_phase_results.csv`
- `drift_federation_benefit.csv`
- plots and `experiment_manifest.json`

## 6. State discretization used by the implementation

Seven continuous state variables use four thresholds each, giving five bins per feature. Service class has three categories.

| State feature | Default thresholds |
|---|---|
| Queue length | 3, 8, 15, 25 |
| CPU utilization | 0.15, 0.35, 0.60, 0.85 |
| Memory availability | 0.20, 0.40, 0.65, 0.85 |
| Bandwidth (Mbps) | 4, 8, 14, 22 |
| Residual-energy ratio | 0.15, 0.35, 0.60, 0.85 |
| Task size (MI) | 7, 10, 14, 18 |
| Deadline (s) | 1.5, 2.5, 3.5, 4.5 |
| Service class | LS, ES, DT |

The theoretical state count is:

`5^7 × 3 = 234,375 states`

With three actions:

`234,375 × 3 = 703,125 state-action cells`

Only visited entries are stored in the sparse Q-table. Actual memory consumption is exported by the experiments.

## 7. Java ↔ Python EdgeCloudSim integration

The adapter targets **EdgeCloudSim v5.0**. The EdgeCloudSim repository itself is not redistributed inside this package. Clone the official source separately, then install the adapter.

```bash
git clone --branch v5.0 https://github.com/CagataySonmez/EdgeCloudSim.git ~/EdgeCloudSim
cd fedemo_paper2_complete
./edgecloudsim_v5_adapter/scripts/install_into_edgecloudsim.sh ~/EdgeCloudSim
./edgecloudsim_v5_adapter/scripts/verify_adapter.sh ~/EdgeCloudSim
```

Start the Python policy bridge in terminal 1:

```bash
cd fedemo_paper2_complete
source .venv/bin/activate
FEDEMO_NODES=20 FEDEMO_SEED=42 \
  ./edgecloudsim_v5_adapter/scripts/start_bridge.sh
```

Run EdgeCloudSim in terminal 2:

```bash
cd fedemo_paper2_complete
FEDEMO_NODES=20 FEDEMO_SEED=42 EDGE_PARALLEL=1 EDGE_ITERATIONS=1 \
  ./edgecloudsim_v5_adapter/scripts/run_sample_app2.sh ~/EdgeCloudSim
```

### Bridge data flow

| Stage | Java → Python / Python → Java |
|---|---|
| Task arrival | EdgeCloudSim sends task ID, source node, queue proxy, CPU, memory proxy, bandwidth proxy, residual-energy ratio, task size, deadline, service class. |
| Scheduling | Python FEDEMO-TS returns action 0=local edge, 1=peer edge, 2=cloud. |
| Placement | Java orchestrator selects a feasible edge/cloud VM. Peer conflicts fall back to another feasible edge VM. |
| Completion | Java sends modeled task energy, measured simulation delay, SLA result, and next-state values. |
| Learning | Python applies Bellman update, updates SPSI, and performs SPSI-triggered selective federation when required. |
| Logging | Python writes task-level and communication-level bridge logs. |

Protocol details: `docs/JAVA_PYTHON_PROTOCOL.md`.

## 8. EdgeCloudSim adapter assumptions

Several fields required by the paper are not directly exposed by the stock sample application. The adapter therefore uses explicit, documented mappings:

- **Service class:** EdgeCloudSim task type modulo 3 → LS / ES / DT.
- **Deadline:** configurable defaults: LS=2 s, ES=4 s, DT=5 s.
- **Memory availability:** utilization-derived proxy because free per-task RAM is not directly exposed by sample_app2.
- **Residual energy:** modeled cumulative per-node budget, default 200 J.
- **Task energy:** paper-specific analytical per-task model, not physical power measurement.
- **Bandwidth state:** network-delay-derived proxy for the scheduler state; native EdgeCloudSim networking remains responsible for simulated transfer delay.

These mappings must be described in the revised Methods/Experimental Setup if EdgeCloudSim bridge results are reported.

## 9. Important method equations implemented in code

See `docs/MANUSCRIPT_METHODS_ALIGNMENT.md`. Keep manuscript equations identical to that document.

Most important distinctions:

- FEDEMO-TS **does not use periodic FedAvg**.
- Static FedAvg Q is a **baseline only**.
- Federation occurs only when an eligible connected node satisfies `SPSI_i >= tau`.
- EEFO guides action selection only.
- The Bellman TD update is unchanged.

## 10. Validation already performed on this package

The package has passed:

```text
python -m compileall ...    PASS
python -m pytest -q tests   4 passed
small reviewer run          PASS
small full-suite run        PASS
TCP bridge smoke test       PASS
```

A direct EdgeCloudSim Java compile cannot be performed in the packaging environment because the external EdgeCloudSim repository is not available locally. `verify_adapter.sh` performs that compile immediately after the official v5.0 repository is cloned on Ubuntu.

## 11. Package structure

```text
fedemo_paper2_complete/
├── fedemo_ts/
│   ├── agent.py
│   ├── bridge_server.py
│   ├── config.py
│   ├── eefo.py
│   ├── environment.py
│   ├── experiments.py
│   ├── federation.py
│   └── reporting.py
├── edgecloudsim_v5_adapter/
│   ├── java/
│   └── scripts/
├── docs/
├── examples/
├── scripts/
├── tests/
├── run_all_experiments.py
├── run_reviewer_experiments.py
└── requirements.txt
```
