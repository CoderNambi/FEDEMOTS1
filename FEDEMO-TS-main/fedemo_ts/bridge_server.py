"""TCP bridge between EdgeCloudSim v5 (Java) and FEDEMO-TS (Python).

Protocol (tab separated, one request/response per line)
--------------------------------------------------------
ACT  task_id node_id queue cpu mem bandwidth energy_ratio task_size deadline service
 -> ACTION task_id action spsi

OUT  task_id node_id energy delay sla queue cpu mem bandwidth energy_ratio task_size deadline service
 -> OK task_id td_error spsi federation_triggered

STATUS
 -> STATUS tasks pending federation_rounds communication_kb q_entries

PING -> PONG
QUIT -> BYE

The bridge keeps the exact same FedemoAgent and StabilityAwareFederationServer
classes used by the standalone simulator. Therefore the manuscript equations,
Algorithm 1, reviewer experiments, and EdgeCloudSim integration share one
implementation rather than separate approximations.
"""
from __future__ import annotations

import argparse
import csv
import json
import signal
import socketserver
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

from .agent import FedemoAgent
from .config import LearningConfig, EEFOConfig, ObjectiveWeights, StateBins
from .federation import StabilityAwareFederationServer


class BridgeRuntime:
    def __init__(
        self,
        num_nodes: int = 20,
        seed: int = 42,
        output_dir: str = "edgecloudsim_bridge_results",
        learning_cfg: LearningConfig | None = None,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.seed = int(seed)
        self.learning_cfg = learning_cfg or LearningConfig()
        self.agents: Dict[int, FedemoAgent] = {
            i: FedemoAgent(
                i,
                learning_cfg=self.learning_cfg,
                eefo_cfg=EEFOConfig(),
                objective_weights=ObjectiveWeights(),
                bins=StateBins(),
                eefo_enabled=True,
                seed=self.seed + i,
            )
            for i in range(self.num_nodes)
        }
        self.server = StabilityAwareFederationServer(self.learning_cfg)
        self.pending: Dict[int, Tuple[int, Dict[str, float | str | int], int]] = {}
        self.step = 0
        self.completed = 0
        self.lock = threading.RLock()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.task_log = self.output_dir / "bridge_task_log.csv"
        self.comm_log = self.output_dir / "bridge_communication_log.csv"
        self._task_header_written = self.task_log.exists() and self.task_log.stat().st_size > 0
        self._last_comm_written = 0
        self.started_at = time.time()

    @staticmethod
    def _obs(parts: list[str], offset: int) -> Dict[str, float | str | int]:
        # queue, cpu, mem, bandwidth, energy_ratio, task_size, deadline, service
        return {
            "queue_len": float(parts[offset]),
            "cpu_load": float(parts[offset + 1]),
            "memory_availability": float(parts[offset + 2]),
            "bandwidth": float(parts[offset + 3]),
            "energy_ratio": float(parts[offset + 4]),
            "task_size": float(parts[offset + 5]),
            "deadline": float(parts[offset + 6]),
            "service_class": str(parts[offset + 7]),
        }

    @staticmethod
    def _reward(agent: FedemoAgent, obs: Dict[str, float | str | int], energy: float, delay: float, sla: int) -> float:
        we, wd, ws = agent.objective_weights_for(obs)
        deadline = max(float(obs.get("deadline", 3.0)), 1e-9)
        reward = -(we * (float(energy) / 1.2) + wd * (float(delay) / deadline) + ws * int(sla))
        reward += 0.05 * (1 - int(sla))
        return float(reward)

    def act(self, parts: list[str]) -> str:
        if len(parts) != 11:
            raise ValueError("ACT expects 10 fields after ACT")
        task_id = int(parts[1]); node_id = int(parts[2]) % self.num_nodes
        obs = self._obs(parts, 3)
        with self.lock:
            agent = self.agents[node_id]
            action, _, _ = agent.choose_action(obs, self.server.global_q)
            self.pending[task_id] = (node_id, obs, int(action))
            return f"ACTION\t{task_id}\t{action}\t{agent.compute_spsi():.8f}"

    def outcome(self, parts: list[str]) -> str:
        if len(parts) != 14:
            raise ValueError("OUT expects 13 fields after OUT")
        task_id = int(parts[1]); reported_node = int(parts[2]) % self.num_nodes
        energy = float(parts[3]); delay = float(parts[4]); sla = int(float(parts[5]))
        next_obs = self._obs(parts, 6)
        with self.lock:
            if task_id not in self.pending:
                # Robustness: tolerate a reconnect/replay by reconstructing a
                # local action rather than terminating an EdgeCloudSim run.
                agent = self.agents[reported_node]
                obs = dict(next_obs)
                action, _, _ = agent.choose_action(obs, self.server.global_q)
                node_id = reported_node
            else:
                node_id, obs, action = self.pending.pop(task_id)
                agent = self.agents[node_id]
            reward = self._reward(agent, obs, energy, delay, sla)
            td = agent.update(obs, action, reward, next_obs, sla)
            self.step += 1

            # Java bridge reports connectivity through normal socket liveness.
            # Per-node disconnect simulation belongs to the Python robustness
            # experiment; the live bridge includes every reachable node.
            triggered = self.server.maybe_aggregate(
                self.agents.values(),
                step=self.step,
                bandwidth_mbps=max(float(next_obs.get("bandwidth", 10.0)), 0.1),
                connectivity=None,
                mode="spsi_selective",
                forced=False,
            )
            self.completed += 1
            self._append_task(task_id, node_id, action, energy, delay, sla, reward, td, agent.compute_spsi(), triggered)
            self._flush_new_comm_records()
            return f"OK\t{task_id}\t{td:.8f}\t{agent.compute_spsi():.8f}\t{int(triggered)}"

    def _append_task(self, task_id: int, node_id: int, action: int, energy: float, delay: float, sla: int, reward: float, td: float, spsi: float, triggered: bool) -> None:
        fields = ["task_id","node_id","action","energy_j","delay_s","sla_violation","reward","td_error","spsi","federation_triggered"]
        with self.task_log.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if not self._task_header_written:
                w.writeheader(); self._task_header_written = True
            w.writerow({
                "task_id": task_id, "node_id": node_id, "action": action,
                "energy_j": energy, "delay_s": delay, "sla_violation": sla,
                "reward": reward, "td_error": td, "spsi": spsi,
                "federation_triggered": int(triggered),
            })

    def _flush_new_comm_records(self) -> None:
        records = self.server.records_as_dicts()
        if self._last_comm_written >= len(records):
            return
        new = records[self._last_comm_written:]
        with self.comm_log.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(new[0].keys()))
            if self.comm_log.stat().st_size == 0:
                w.writeheader()
            w.writerows(new)
        self._last_comm_written = len(records)

    def status(self) -> str:
        q_entries = sum(len(a.q_table) for a in self.agents.values())
        return "\t".join([
            "STATUS", str(self.completed), str(len(self.pending)),
            str(len(self.server.communication_records)), f"{self.server.total_communication_kb():.6f}", str(q_entries),
        ])

    def write_summary(self) -> None:
        with self.lock:
            self._flush_new_comm_records()
            memory = {str(i): a.memory_metrics() for i, a in self.agents.items()}
            summary = {
                "completed_tasks": self.completed,
                "pending_tasks": len(self.pending),
                "federation_rounds": len(self.server.communication_records),
                "communication_kb": self.server.total_communication_kb(),
                "elapsed_wall_s": time.time() - self.started_at,
                "learning_config": asdict(self.learning_cfg),
                "per_node_memory": memory,
            }
            (self.output_dir / "bridge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


class RequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        runtime: BridgeRuntime = self.server.runtime  # type: ignore[attr-defined]
        while True:
            raw = self.rfile.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                parts = line.split("\t")
                cmd = parts[0].upper()
                if cmd == "PING":
                    response = "PONG"
                elif cmd == "ACT":
                    response = runtime.act(parts)
                elif cmd == "OUT":
                    response = runtime.outcome(parts)
                elif cmd == "STATUS":
                    response = runtime.status()
                elif cmd == "QUIT":
                    response = "BYE"
                    self.wfile.write((response + "\n").encode("utf-8")); self.wfile.flush(); break
                else:
                    response = f"ERROR\tunknown_command\t{cmd}"
            except Exception as exc:  # keep simulator alive and report the error
                response = f"ERROR\t{type(exc).__name__}\t{str(exc).replace(chr(9), ' ')}"
            self.wfile.write((response + "\n").encode("utf-8"))
            self.wfile.flush()


class ThreadedTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    p = argparse.ArgumentParser(description="FEDEMO-TS EdgeCloudSim TCP policy bridge")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--nodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="edgecloudsim_bridge_results")
    args = p.parse_args()

    runtime = BridgeRuntime(args.nodes, args.seed, args.out)
    server = ThreadedTCPServer((args.host, args.port), RequestHandler)
    server.runtime = runtime  # type: ignore[attr-defined]

    stop_once = {"done": False}
    def _stop(*_args):
        if stop_once["done"]:
            return
        stop_once["done"] = True
        runtime.write_summary()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    print(f"FEDEMO-TS policy bridge listening on {args.host}:{args.port} for {args.nodes} edge nodes", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        runtime.write_summary()
        server.server_close()


if __name__ == "__main__":
    main()
