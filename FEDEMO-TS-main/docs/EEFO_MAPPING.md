# EEFO Mapping for Paper 2

The EEFO module implements the complete EMO-TS EEFO stages while avoiding direct perturbation of the Q-table.

| EEFO stage | Implementation |
|---|---|
| Population initialization | `EnhancedElectricFishOptimizer._initialize_population()` |
| Active electrolocation | `active_electrolocation()` |
| Passive electrolocation | `passive_electrolocation()` |
| Fitness function | `fitness()` with energy, delay, SLA, completion, utilization, and Q-advantage terms |
| Amplitude and frequency adjustment | `update_amplitude_frequency()` |
| Convergence check | `converged()` |
| Feedback integration | `integrate_feedback()` |
| Full optimization loop | `optimize()` |

## Reviewer-safe integration

EEFO returns an action recommendation through `Q(s,a) + EEFO_bias(a)`. The Q-table is updated only through the standard Bellman temporal-difference update. This preserves reinforcement-learning update consistency and avoids the reviewer concern that random Q-table perturbation can break convergence properties.
