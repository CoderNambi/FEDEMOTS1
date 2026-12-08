# Reviewer Comment → Implementation / Evidence Matrix

| Reviewer concern | Implementation/evidence |
|---|---|
| Federation equations inconsistent | `config.py`, `agent.py`, `federation.py`; exact equations summarized in `MANUSCRIPT_METHODS_ALIGNMENT.md`. |
| Federation benefit under stronger heterogeneity/drift | `run_reviewer_experiments.py`; `drift_*` CSVs and recovery plots. |
| Java/Python integration unclear | `bridge_server.py`, Java adapter, `JAVA_PYTHON_PROTOCOL.md`. |
| Code availability | Complete package prepared for GitHub/Zenodo archival; repository DOI/link must be created before submission. |
| State aggregation/discretization unclear | Explicit thresholds in `StateBins`; coarse/default/fine experiment. |
| Experience pruning unclear | Sparse-table visit-aware pruning in `agent.py`; pruned-entry count exported. |
| Q-table memory/scalability | `state_space_memory_scalability.csv`. |
| Agent participation | Only connected nodes with SPSI over threshold participate in FEDEMO-TS. |
| Disconnected agents | Connectivity mask excludes unavailable nodes; robustness experiment quantifies the effect. |
| Peer-edge offloading/conflicts | Capacity-filtered peer selection and fallback in Python environment; EdgeCloudSim Java orchestrator selects a feasible non-local edge VM and falls back to another feasible edge VM. |
| Workload drift absent | Three explicit temporal phases plus node-wise non-IID service-class profiles. |
| Synthetic workload limitation | Keep as an explicit limitation. No real-trace result is claimed in the package. Synthetic-workload dependence remains an explicit limitation unless an independently sourced trace experiment is added. |
| Predictive workload awareness | Current implementation is reactive. Prediction is not silently added. LSTM/forecasting remains future work unless a new predictive experiment is intentionally added. |
| Statistical validity | Seed-level paired tests; task-level pseudo-replication avoided. |
| Communication cost | Per-entry byte accounting, per-round bytes/KB, transmission time. |
