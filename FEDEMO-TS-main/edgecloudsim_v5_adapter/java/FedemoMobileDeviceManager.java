package edu.boun.edgecloudsim.applications.sample_app2;

import org.cloudbus.cloudsim.core.SimEvent;
import edu.boun.edgecloudsim.edge_client.Task;

/** Adds completed-task feedback to the existing sample_app2 network flow. */
public class FedemoMobileDeviceManager extends SampleMobileDeviceManager {
    // sample_app2 defines BASE=100000 and RESPONSE_RECEIVED_BY_MOBILE_DEVICE=BASE+6.
    private static final int RESPONSE_RECEIVED_BY_MOBILE_DEVICE = 100006;

    public FedemoMobileDeviceManager() throws Exception { super(); }

    @Override
    protected void processOtherEvent(SimEvent ev) {
        boolean finalResponse = ev != null && ev.getTag() == RESPONSE_RECEIVED_BY_MOBILE_DEVICE && ev.getData() instanceof Task;
        Task completed = finalResponse ? (Task)ev.getData() : null;
        super.processOtherEvent(ev);
        if (completed != null) FedemoRuntime.reportCompletion(completed);
    }
}
