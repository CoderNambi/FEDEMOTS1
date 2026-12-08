package edu.boun.edgecloudsim.applications.sample_app2;

import edu.boun.edgecloudsim.edge_client.MobileDeviceManager;
import edu.boun.edgecloudsim.edge_orchestrator.EdgeOrchestrator;

/** Scenario factory replacing only orchestration/device feedback while preserving sample_app2 models. */
public class FedemoScenarioFactory extends SampleScenarioFactory {
    private final String orchestratorPolicy;
    private final String simulationScenario;

    public FedemoScenarioFactory(int numberOfMobileDevices, double simulationTime,
                                 String orchestratorPolicy, String simulationScenario) {
        super(numberOfMobileDevices, simulationTime, orchestratorPolicy, simulationScenario);
        this.orchestratorPolicy = orchestratorPolicy;
        this.simulationScenario = simulationScenario;
    }

    @Override public EdgeOrchestrator getEdgeOrchestrator() {
        return new FedemoEdgeOrchestrator(orchestratorPolicy, simulationScenario);
    }

    @Override public MobileDeviceManager getMobileDeviceManager() throws Exception {
        return new FedemoMobileDeviceManager();
    }
}
