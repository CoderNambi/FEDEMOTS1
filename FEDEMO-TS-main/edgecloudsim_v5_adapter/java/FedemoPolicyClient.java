package edu.boun.edgecloudsim.applications.sample_app2;

import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;

/** Line-oriented TCP client for the FEDEMO-TS Python policy bridge. */
public final class FedemoPolicyClient implements Closeable {
    private final String host;
    private final int port;
    private Socket socket;
    private BufferedReader reader;
    private BufferedWriter writer;

    public FedemoPolicyClient() {
        this.host = System.getProperty("fedemo.host", "127.0.0.1");
        this.port = Integer.parseInt(System.getProperty("fedemo.port", "5555"));
    }

    private synchronized void ensureConnected() throws IOException {
        if (socket != null && socket.isConnected() && !socket.isClosed()) return;
        socket = new Socket();
        socket.connect(new InetSocketAddress(host, port), 3000);
        socket.setTcpNoDelay(true);
        socket.setSoTimeout(10000);
        reader = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));
        writer = new BufferedWriter(new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8));
    }

    public synchronized String request(String line) throws IOException {
        IOException last = null;
        for (int attempt = 0; attempt < 2; attempt++) {
            try {
                ensureConnected();
                writer.write(line); writer.write("\n"); writer.flush();
                String response = reader.readLine();
                if (response == null) throw new EOFException("Python bridge closed the connection");
                return response;
            } catch (IOException ex) {
                last = ex;
                closeQuietly();
            }
        }
        throw last == null ? new IOException("Bridge request failed") : last;
    }

    public int selectAction(int taskId, int nodeId, double queue, double cpu, double mem,
                            double bandwidth, double energyRatio, double taskSize,
                            double deadline, String serviceClass) throws IOException {
        String line = String.format(java.util.Locale.US,
            "ACT\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%s",
            taskId, nodeId, queue, cpu, mem, bandwidth, energyRatio, taskSize, deadline, serviceClass);
        String[] p = request(line).split("\\t");
        if (p.length < 3 || !"ACTION".equals(p[0])) throw new IOException("Unexpected ACT response: " + String.join("\t", p));
        return Integer.parseInt(p[2]);
    }

    public void reportOutcome(int taskId, int nodeId, double energy, double delay, int sla,
                              double queue, double cpu, double mem, double bandwidth,
                              double energyRatio, double taskSize, double deadline,
                              String serviceClass) throws IOException {
        String line = String.format(java.util.Locale.US,
            "OUT\t%d\t%d\t%.8f\t%.8f\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%s",
            taskId, nodeId, energy, delay, sla, queue, cpu, mem, bandwidth, energyRatio, taskSize, deadline, serviceClass);
        String response = request(line);
        if (!response.startsWith("OK\t")) throw new IOException("Unexpected OUT response: " + response);
    }

    private void closeQuietly() {
        try { if (reader != null) reader.close(); } catch (Exception ignored) {}
        try { if (writer != null) writer.close(); } catch (Exception ignored) {}
        try { if (socket != null) socket.close(); } catch (Exception ignored) {}
        reader = null; writer = null; socket = null;
    }

    @Override public synchronized void close() { closeQuietly(); }
}
