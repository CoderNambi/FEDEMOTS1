# EdgeCloudSim v5 ↔ Python FEDEMO-TS Protocol

Transport: persistent TCP socket, UTF-8, tab-separated records, one request/response per line.

Default endpoint: `127.0.0.1:5555`.

## Action request

Java sends:

`ACT  task_id node_id queue cpu mem bandwidth energy_ratio task_size deadline service`

Python returns:

`ACTION task_id action spsi`

Action values:

- `0` local edge execution
- `1` peer-edge offloading
- `2` cloud offloading

## Outcome request

After successful task completion Java sends:

`OUT task_id node_id energy delay sla queue cpu mem bandwidth energy_ratio task_size deadline service`

Python returns:

`OK task_id td_error spsi federation_triggered`

The outcome causes:

1. multi-objective reward computation,
2. Bellman TD update,
3. SPSI update,
4. optional SPSI-triggered selective federation.

## Status

`STATUS`

returns:

`STATUS completed_tasks pending_tasks federation_rounds communication_kb q_entries`

## Liveness

`PING` → `PONG`

## Error handling

The Java client performs one reconnect/retry. If policy selection remains unavailable, the Java orchestrator fails open to local edge execution so a simulator run is not terminated by a transient bridge failure.

## Reproducibility logs

The Python bridge writes:

- `bridge_task_log.csv`
- `bridge_communication_log.csv` when federation occurs
- `bridge_summary.json`
