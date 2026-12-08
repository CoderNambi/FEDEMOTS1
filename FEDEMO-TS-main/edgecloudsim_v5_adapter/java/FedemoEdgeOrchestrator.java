package edu.boun.edgecloudsim.applications.sample_app2;

import java.util.List;
import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Vm;
import org.cloudbus.cloudsim.core.CloudSim;
import edu.boun.edgecloudsim.cloud_server.CloudVM;
import edu.boun.edgecloudsim.core.SimManager;
import edu.boun.edgecloudsim.core.SimSettings;
import edu.boun.edgecloudsim.edge_client.CpuUtilizationModel_Custom;
import edu.boun.edgecloudsim.edge_client.Task;
import edu.boun.edgecloudsim.edge_orchestrator.EdgeOrchestrator;
import edu.boun.edgecloudsim.edge_server.EdgeHost;
import edu.boun.edgecloudsim.edge_server.EdgeVM;

/** EdgeCloudSim v5 orchestrator delegating placement decisions to FEDEMO-TS Python. */
public class FedemoEdgeOrchestrator extends EdgeOrchestrator {
    private int numberOfHost;

    public FedemoEdgeOrchestrator(String policy, String simScenario) { super(policy, simScenario); }

    @Override public void initialize() {
        numberOfHost = SimSettings.getInstance().getNumOfEdgeHosts();
        FedemoRuntime.initialize(numberOfHost);
    }

    @Override public int getDeviceToOffload(Task task) {
        int action = FedemoRuntime.select(task);
        return action == FedemoRuntime.CLOUD ? SimSettings.CLOUD_DATACENTER_ID : SimSettings.GENERIC_EDGE_DEVICE_ID;
    }

    private boolean localHost(Task task, int hostIndex) {
        try {
            EdgeHost host = (EdgeHost) SimManager.getInstance().getEdgeServerManager().getDatacenterList().get(hostIndex).getHostList().get(0);
            return task.getSubmittedLocation() != null && host.getLocation().getServingWlanId() == task.getSubmittedLocation().getServingWlanId();
        } catch (Exception ex) {
            return hostIndex == Math.floorMod(task.getMobileDeviceId(), Math.max(numberOfHost,1));
        }
    }

    private Vm bestEdgeVm(Task task, boolean peerOnly, boolean localOnly) {
        Vm selected = null; double capacity = -1.0;
        for (int hostIndex=0; hostIndex<numberOfHost; hostIndex++) {
            boolean local = localHost(task, hostIndex);
            if (peerOnly && local) continue;
            if (localOnly && !local) continue;
            List<EdgeVM> vms = SimManager.getInstance().getEdgeServerManager().getVmList(hostIndex);
            for (EdgeVM vm : vms) {
                double required = ((CpuUtilizationModel_Custom)task.getUtilizationModelCpu()).predictUtilization(vm.getVmType());
                double available = 100.0 - vm.getCloudletScheduler().getTotalUtilizationOfCpu(CloudSim.clock());
                if (required <= available && available > capacity) { selected = vm; capacity = available; }
            }
        }
        return selected;
    }

    @Override public Vm getVmToOffload(Task task, int deviceId) {
        if (deviceId == SimSettings.CLOUD_DATACENTER_ID) {
            Vm selected = null; double capacity = -1.0;
            List<Host> hosts = SimManager.getInstance().getCloudServerManager().getDatacenter().getHostList();
            for (int h=0; h<hosts.size(); h++) {
                for (CloudVM vm : SimManager.getInstance().getCloudServerManager().getVmList(h)) {
                    double required = ((CpuUtilizationModel_Custom)task.getUtilizationModelCpu()).predictUtilization(vm.getVmType());
                    double available = 100.0 - vm.getCloudletScheduler().getTotalUtilizationOfCpu(CloudSim.clock());
                    if (required <= available && available > capacity) { selected = vm; capacity = available; }
                }
            }
            return selected;
        }
        if (deviceId != SimSettings.GENERIC_EDGE_DEVICE_ID) return null;
        int action = FedemoRuntime.actionFor(task.getCloudletId());
        Vm selected = action == FedemoRuntime.PEER ? bestEdgeVm(task, true, false) : bestEdgeVm(task, false, true);
        if (selected == null && action == FedemoRuntime.PEER) {
            // Resolve peer-edge conflicts deterministically: use another feasible edge VM;
            // if no peer exists, use any edge VM and record the fallback in bridge state.
            selected = bestEdgeVm(task, false, false);
            FedemoRuntime.markPeerFallback(task.getCloudletId());
        }
        if (selected == null) selected = bestEdgeVm(task, false, false);
        return selected;
    }

    @Override public void processEvent(org.cloudbus.cloudsim.core.SimEvent ev) {}
    @Override public void shutdownEntity() {}
    @Override public void startEntity() {}
}
