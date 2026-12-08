package edu.boun.edgecloudsim.applications.sample_app2;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import org.cloudbus.cloudsim.UtilizationModelFull;
import org.cloudbus.cloudsim.core.CloudSim;
import edu.boun.edgecloudsim.core.SimManager;
import edu.boun.edgecloudsim.core.SimSettings;
import edu.boun.edgecloudsim.edge_client.Task;

/** Shared Java-side state for the FEDEMO-TS EdgeCloudSim adapter. */
public final class FedemoRuntime {
    public static final int LOCAL = 0, PEER = 1, CLOUD = 2;
    private static final FedemoPolicyClient CLIENT = new FedemoPolicyClient();
    private static final ConcurrentHashMap<Integer, Decision> DECISIONS = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<Integer, AtomicInteger> PENDING = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<Integer, Double> ENERGY_USED = new ConcurrentHashMap<>();
    private static volatile int numberOfHosts = 1;

    private FedemoRuntime() {}

    public static void initialize(int hosts) { numberOfHosts = Math.max(1, hosts); }

    public static final class Decision {
        final int nodeId, action;
        final double cpu, queue, mem, bandwidth, energyRatio, taskSize, deadline;
        final String serviceClass;
        Decision(int nodeId, int action, double cpu, double queue, double mem, double bandwidth,
                 double energyRatio, double taskSize, double deadline, String serviceClass) {
            this.nodeId=nodeId; this.action=action; this.cpu=cpu; this.queue=queue; this.mem=mem;
            this.bandwidth=bandwidth; this.energyRatio=energyRatio; this.taskSize=taskSize;
            this.deadline=deadline; this.serviceClass=serviceClass;
        }
    }

    private static int sourceNode(Task task) {
        int wlan = task.getSubmittedLocation() == null ? task.getMobileDeviceId() : task.getSubmittedLocation().getServingWlanId();
        return Math.floorMod(wlan, numberOfHosts);
    }

    private static String serviceClass(Task task) {
        switch (Math.floorMod(task.getTaskType(), 3)) {
            case 0: return "LS";
            case 1: return "ES";
            default: return "DT";
        }
    }

    private static double deadline(Task task) {
        String sc = serviceClass(task);
        if ("LS".equals(sc)) return Double.parseDouble(System.getProperty("fedemo.deadline.ls", "2.0"));
        if ("ES".equals(sc)) return Double.parseDouble(System.getProperty("fedemo.deadline.es", "4.0"));
        return Double.parseDouble(System.getProperty("fedemo.deadline.dt", "5.0"));
    }

    private static double edgeCpu() {
        try { return Math.max(0.0, Math.min(1.0, SimManager.getInstance().getEdgeServerManager().getAvgUtilization()/100.0)); }
        catch (Exception ex) { return 0.0; }
    }

    private static double bandwidth(Task task) {
        try {
            Task dummy = new Task(0, 0, 0, 0, 128, 128, new UtilizationModelFull(), new UtilizationModelFull(), new UtilizationModelFull());
            double d = SimManager.getInstance().getNetworkModel().getUploadDelay(task.getMobileDeviceId(), SimSettings.CLOUD_DATACENTER_ID, dummy);
            if (d > 0) return Math.max(1.0, Math.min(100.0, 1.0/d));
        } catch (Exception ignored) {}
        return 10.0;
    }

    private static double energyRatio(int nodeId) {
        double budget = Double.parseDouble(System.getProperty("fedemo.energy.budget.j", "200.0"));
        double used = ENERGY_USED.getOrDefault(nodeId, 0.0);
        return Math.max(0.0, Math.min(1.0, 1.0 - used/Math.max(budget, 1e-9)));
    }

    public static int select(Task task) {
        int node = sourceNode(task);
        double queue = PENDING.computeIfAbsent(node, k -> new AtomicInteger()).get();
        double cpu = edgeCpu();
        double mem = Math.max(0.0, 1.0 - cpu); // utilization-derived availability proxy
        double bw = bandwidth(task);
        double er = energyRatio(node);
        double size = Math.max(1.0, task.getCloudletLength()); // EdgeCloudSim task length is MI
        double dl = deadline(task);
        String sc = serviceClass(task);
        int action;
        try {
            action = CLIENT.selectAction(task.getCloudletId(), node, queue, cpu, mem, bw, er, size, dl, sc);
        } catch (Exception ex) {
            System.err.println("FEDEMO bridge unavailable; fail-open to local edge: " + ex.getMessage());
            action = LOCAL;
        }
        if (action < LOCAL || action > CLOUD) action = LOCAL;
        DECISIONS.put(task.getCloudletId(), new Decision(node, action, cpu, queue, mem, bw, er, size, dl, sc));
        PENDING.computeIfAbsent(node, k -> new AtomicInteger()).incrementAndGet();
        return action;
    }

    public static int actionFor(int taskId) {
        Decision d = DECISIONS.get(taskId);
        return d == null ? LOCAL : d.action;
    }

    public static void markPeerFallback(int taskId) {
        // Placement remains on the edge tier. Keep the requested PEER action in
        // the learning trace; the orchestrator resolves the conflict by selecting
        // another feasible edge VM rather than silently relabeling it as cloud.
    }

    private static double modeledEnergy(Decision d) {
        if (d.action == LOCAL) return 0.024*d.taskSize*(1.0 + 0.45*d.cpu)*(1.12 - 0.22*d.energyRatio) * ("ES".equals(d.serviceClass) ? 0.88 : 1.0);
        if (d.action == PEER) return 0.014*d.taskSize + 0.0025*d.queue;
        return 0.017*d.taskSize + 0.018 + 0.0015*d.queue;
    }

    public static void reportCompletion(Task task) {
        Decision d = DECISIONS.remove(task.getCloudletId());
        if (d == null) return;
        AtomicInteger pending = PENDING.get(d.nodeId);
        if (pending != null) pending.updateAndGet(v -> Math.max(0, v-1));
        double delay = Math.max(0.0, CloudSim.clock() - task.getCreationTime());
        double energy = modeledEnergy(d);
        ENERGY_USED.merge(d.nodeId, energy, Double::sum);
        int sla = delay > d.deadline ? 1 : 0;
        double queue = PENDING.computeIfAbsent(d.nodeId, k -> new AtomicInteger()).get();
        double cpu = edgeCpu();
        double mem = Math.max(0.0, 1.0-cpu);
        double bw = bandwidth(task);
        double er = energyRatio(d.nodeId);
        try {
            CLIENT.reportOutcome(task.getCloudletId(), d.nodeId, energy, delay, sla,
                    queue, cpu, mem, bw, er, d.taskSize, d.deadline, d.serviceClass);
        } catch (Exception ex) {
            System.err.println("FEDEMO outcome report failed: " + ex.getMessage());
        }
    }
}
