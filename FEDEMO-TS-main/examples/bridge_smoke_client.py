"""Tiny client for checking the Java/Python bridge without EdgeCloudSim."""
from __future__ import annotations

import argparse
import socket


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--tasks", type=int, default=1, help="number of synthetic ACT/OUT round trips")
    args = p.parse_args()

    with socket.create_connection((args.host, args.port), timeout=5) as s:
        f = s.makefile("rwb")

        def send(line: str) -> str:
            f.write((line + "\n").encode("utf-8")); f.flush()
            reply = f.readline().decode("utf-8").strip()
            print(reply)
            if reply.startswith("ERROR"):
                raise RuntimeError(reply)
            return reply

        send("PING")
        for task_id in range(1, args.tasks + 1):
            node_id = (task_id - 1) % 4
            service = ("LS", "ES", "DT")[task_id % 3]
            deadline = {"LS": 2.0, "ES": 4.0, "DT": 5.0}[service]
            send(
                f"ACT\t{task_id}\t{node_id}\t4\t0.30\t0.75\t12\t0.85\t10\t{deadline}\t{service}"
            )
            send(
                f"OUT\t{task_id}\t{node_id}\t0.24\t0.31\t0\t3\t0.26\t0.78\t13\t0.84\t10\t{deadline}\t{service}"
            )
        send("STATUS")
        send("QUIT")


if __name__ == "__main__":
    main()
