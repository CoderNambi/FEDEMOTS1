# Experimental Results

This directory contains curated result files used in the FEDEMO-TS manuscript.

## final_cohort

Final SPSI-guided cohort federation experiment.

Configuration:

- Edge nodes: 20
- Seeds: 42, 43, 44, 45, 46
- SPSI threshold: 0.08
- Minimum federation cohort: 3 agents
- Maximum federation cohort: 5 agents
- Tasks per seed: 3000

The experiment evaluates temporal workload drift, non-IID edge workloads,
selective federation, communication overhead, and recovery behaviour.

## main_experiments

Contains summary outputs for:

- baseline comparison
- scalability analysis
- SPSI sensitivity
- communication analysis
- state-space and memory scalability
- statistical validation

Large task-level and communication-level raw logs are excluded from Git
to keep the repository lightweight.
