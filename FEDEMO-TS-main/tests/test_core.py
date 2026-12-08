from fedemo_ts.config import StateBins, LearningConfig, SimulationConfig, EEFOConfig
from fedemo_ts.agent import FedemoAgent
from fedemo_ts.environment import EdgeCloudEnvironment
from fedemo_ts.federation import StabilityAwareFederationServer


def test_default_state_count():
    bins = StateBins()
    assert bins.theoretical_states() == 234_375
    assert bins.theoretical_states() * 3 == 703_125


def test_personalized_mixing_is_bounded_and_monotonic():
    cfg = LearningConfig(spsi_threshold=0.30, local_global_mixing_base=0.35,
                         local_global_mixing_gain=0.40, local_global_mixing_max=0.75)
    a = FedemoAgent(0, learning_cfg=cfg, eefo_cfg=EEFOConfig(), bins=StateBins(), seed=42)
    low = a.personalized_mixing_factor(0.30)
    mid = a.personalized_mixing_factor(0.65)
    high = a.personalized_mixing_factor(1.00)
    assert abs(low - 0.35) < 1e-9
    assert low < mid <= high <= 0.75


def test_drift_environment_has_three_phases_and_non_iid_profiles():
    env = EdgeCloudEnvironment(SimulationConfig(num_edge_nodes=12, num_tasks=120, seed=42,
                                                workload="drift", non_iid_strength=0.85,
                                                task_failure_probability=0.0,
                                                federation_dropout_probability=0.0))
    phases = set()
    source_classes = {}
    for _ in range(120):
        task = env.next_task()
        phases.add(task.phase)
        source_classes.setdefault(task.source_node, set()).add(task.service_class)
    assert phases == {"drift_phase_0", "drift_phase_1", "drift_phase_2"}
    assert len(source_classes) > 1


def test_spsi_federation_can_trigger_and_records_bytes():
    cfg = LearningConfig(spsi_threshold=0.0, federation_cooldown_steps=0,
                         selective_td_threshold=0.0, selective_frequency_threshold=1,
                         federation_min_cohort_size=3, federation_max_cohort_size=3)
    agents = [FedemoAgent(i, learning_cfg=cfg, eefo_cfg=EEFOConfig(), bins=StateBins(), seed=42+i)
              for i in range(3)]
    obs = {"queue_len": 2.0, "cpu_load": 0.3, "memory_availability": 0.7,
           "bandwidth": 10.0, "energy_ratio": 0.8, "task_size": 10.0,
           "deadline": 2.0, "service_class": "LS"}
    nxt = dict(obs); nxt["queue_len"] = 3.0
    for a in agents:
        action, _, _ = a.choose_action(obs)
        a.update(obs, action, -0.2, nxt, 0)
    server = StabilityAwareFederationServer(cfg)
    assert server.maybe_aggregate(agents, step=1, bandwidth_mbps=10.0, mode="spsi_selective")
    assert server.total_communication_kb() > 0
    assert len(server.communication_records) == 1
    assert server.communication_records[0].participating_nodes == 3
