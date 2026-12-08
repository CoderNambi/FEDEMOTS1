# Manuscript ↔ Implementation Alignment

Use this file as the single consistency checklist when revising Sections 3.2–3.7 and Algorithm 1.

## Bellman Q update

`TD_t = r_t + gamma * max_a' Q(s_{t+1}, a') - Q(s_t,a_t)`

`Q(s_t,a_t) <- Q(s_t,a_t) + alpha * TD_t`

EEFO does not alter the update.

## SPSI

Implementation coefficients:

- TD-error component: 0.35
- reward-volatility component: 0.25
- queue-drift component: 0.20
- SLA-deviation component: 0.20

`SPSI_i = 0.35*C_TD + 0.25*C_R + 0.20*C_Q + 0.20*C_SLA`

All components are computed as bounded recent-window instability measures inside `agent.py`.

Use one coefficient notation everywhere in the manuscript, preferably `rho_1 ... rho_4`.

## Federation trigger

FEDEMO-TS participant eligibility:

`SPSI_i >= tau`, with default `tau = 0.30`.

The cooldown of 5 steps only prevents transport storms after an SPSI event. The cooldown never creates a periodic aggregation event.

## Selective transport

A state-action entry is eligible when TD importance exceeds the configured threshold or access frequency exceeds the configured frequency threshold.

Default thresholds:

- selective TD threshold = 0.02
- selective access-frequency threshold = 2

## Stability/access-aware aggregation

For each shared state-action key:

`omega_i(s,a) = max(log(1 + n_i(s,a)) * exp(-SPSI_i), 1e-4)`

`Q_agg(s,a) = sum_i omega_i Q_i(s,a) / sum_i omega_i`

A light server-side temporal smoothing is applied:

`Q_g <- 0.70*Q_agg + 0.30*Q_g_previous`

If the manuscript omits server smoothing, remove smoothing from code before generating final reported results. Do not describe plain FedAvg for FEDEMO-TS. Plain equal-weight full-table FedAvg is implemented only in the `Static FedAvg Q` baseline.

## Personalized local-global mixing

`x_i = clip((SPSI_i - tau)/(1 - tau), 0, 1)`

`lambda_i = min(lambda_max, lambda_base + lambda_gain*x_i)`

Defaults:

- lambda_base = 0.35
- lambda_gain = 0.40
- lambda_max = 0.75

`Q_i <- (1-lambda_i)Q_i + lambda_i Q_g`

Use this same expression in Section 3.3/3.4 and Algorithm 1.

## EEFO action guidance

Candidate actions are evaluated using normalized/scale-bounded energy, delay, SLA penalty, and utilization terms. The EEFO module produces a bounded action preference. The preference influences action selection; no Gaussian perturbation is injected into Q-values.

## State discretization

Default: five bins for each of seven continuous state features + three service classes.

Theoretical states = 234,375.
Theoretical state-action cells = 703,125.

Storage is sparse and contains only visited states. Memory is measured in `state_space_memory_scalability.csv`.
