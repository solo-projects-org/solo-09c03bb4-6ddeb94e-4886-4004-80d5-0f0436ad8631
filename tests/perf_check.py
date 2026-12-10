#!/usr/bin/env python3
"""Performance / memory check for the 16-dim, 1000-label, 60k-order scenario.

Spawns the gateway, drives 60k route+complete cycles across 8 models with
1000 cycling labels, then measures:
  * end-to-end throughput and milestone route latency (should stay flat as
    total orders grow — routing is O(D^2 * models), quarantine O(labels*D^2))
  * one label quarantine (which reverses ~60 postings spread over models)
  * a 20k-draw seeded query
  * server RSS via /api/metrics, asserted <= 64 MiB

Usage: python3 tests/perf_check.py [base_url] [orders]
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORDERS = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
D = 16
N_LABELS = 1000
N_MODELS = 8
MEM_LIMIT = 64 * 1024 * 1024


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class KeepAliveClient:
    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.conn = http.client.HTTPConnection(host, port, timeout=60)

    def call(self, method: str, path: str, obj=None):
        body = json.dumps(obj, separators=(",", ":")) if obj is not None else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(3):
            try:
                self.conn.request(method, path, body=body, headers=headers)
                resp = self.conn.getresponse()
                raw = resp.read()
                return resp.status, json.loads(raw.decode("utf-8")) if raw else {}
            except (http.client.HTTPException, OSError, ConnectionError):
                try:
                    self.conn.close()
                except Exception:
                    pass
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=60)
                if attempt == 2:
                    raise
        raise RuntimeError("unreachable")


class LCG:
    """Deterministic small PRNG (Numerical Recipes constants)."""
    def __init__(self, seed: int = 20261210):
        self.s = seed & 0xFFFFFFFF

    def u(self) -> float:
        self.s = (1664525 * self.s + 1013904223) & 0xFFFFFFFF
        return self.s / 4294967296.0

    def vec(self, d: int) -> list:
        # roughly zero-mean, bounded features
        return [round(self.u() * 2.0 - 1.0, 6) for _ in range(d)]

    def reward(self) -> float:
        return round((self.u() * 2.0 - 1.0) * 10.0, 6)


def wait_health(cli: KeepAliveClient, deadline: float = 20.0) -> bool:
    end = time.time() + deadline
    while time.time() < end:
        try:
            st, _ = cli.call("GET", "/health")
            if st == 200:
                return True
        except Exception:
            time.sleep(0.2)
    return False


def timed_routes(cli: KeepAliveClient, n: int, rng: LCG, prefix: str,
                 beta: float = 0.2) -> list:
    lat = []
    for i in range(n):
        x = rng.vec(D)
        t0 = time.perf_counter()
        st, r = cli.call("POST", "/api/route",
                         {"ticket": f"{prefix}-{i}-{time.perf_counter_ns()}",
                          "x": x, "beta": beta})
        dt = (time.perf_counter() - t0) * 1000
        if st != 200:
            raise RuntimeError(f"route failed {st} {r}")
        lat.append(dt)
        # release immediately so slot accounting stays balanced
        cli.call("POST", "/api/abort", {"ticket": r["ticket"]})
    lat.sort()
    return lat


def pct(lat, q):
    return lat[min(len(lat) - 1, int(len(lat) * q))]


def main() -> int:
    base_arg = os.environ.get("BASE_URL")
    orders = ORDERS
    for a in sys.argv[1:]:
        if a.isdigit():
            orders = int(a)
        else:
            base_arg = a
    proc = None
    if base_arg:
        from urllib.parse import urlparse
        u = urlparse(base_arg)
        host, port = u.hostname or "127.0.0.1", u.port or 8080
        cli = KeepAliveClient(host, port)
        if not wait_health(cli):
            print("server unreachable"); return 2
        print(f"using external server {base_arg}")
    else:
        port = free_port()
        env = dict(os.environ)
        env.update({"PORTS": str(port), "HOST": "127.0.0.1",
                    "LOG_REQUESTS": "0", "PYTHONUNBUFFERED": "1"})
        proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "server.py")],
                                cwd=str(ROOT), env=env,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        cli = KeepAliveClient("127.0.0.1", port)
        if not wait_health(cli):
            print("server failed to start"); proc.terminate(); return 2
        print(f"spawned server on 127.0.0.1:{port}")

    failures = []
    try:
        st, r = cli.call("POST", "/api/config",
                         {"d": D, "lambda": 1.0, "sigma": 1.0})
        assert st == 200, r
        for m in range(N_MODELS):
            st, r = cli.call("POST", "/api/models",
                             {"id": f"m{m}", "slots": 64, "enabled": True})
            assert st == 200, r

        rng = LCG()
        t_start = time.perf_counter()
        milestone_route_ms = {}
        chunk = 10000
        for i in range(orders):
            x = rng.vec(D)
            label = f"lab_{i % N_LABELS:04d}"
            ticket = f"O{i:06d}"
            t0 = time.perf_counter()
            st, rr = cli.call("POST", "/api/route",
                              {"ticket": ticket, "x": x,
                               "beta": 0.1 + 0.01 * (i % 5)})
            route_ms = (time.perf_counter() - t0) * 1000
            if st != 200:
                raise RuntimeError(f"route {i} failed: {st} {rr}")
            if i in (999, 19999, 49999, orders - 1):
                milestone_route_ms[i] = route_ms
            y = rng.reward()
            st, cr = cli.call("POST", "/api/complete",
                              {"ticket": ticket, "reward": y, "label": label})
            if st != 200 or not cr.get("posterior_updated"):
                raise RuntimeError(f"complete {i} failed: {st} {cr}")
            if (i + 1) % chunk == 0:
                el = time.perf_counter() - t_start
                print(f"  {i+1:>6}/{ORDERS} orders  elapsed={el:6.1f}s  "
                      f"throughput={(i+1)/el:7.0f} orders/s  "
                      f"last route={route_ms:5.2f}ms")
        total = time.perf_counter() - t_start
        print(f"\nload done: {orders} route+complete cycles in {total:.1f}s "
              f"({orders/total:.0f} cycles/s)")
        print("milestone single-route latencies (ms):",
              {k: round(v, 3) for k, v in milestone_route_ms.items()})

        # Post-load route latency batch (tickets aborted to keep slots free).
        lat = timed_routes(cli, 100, LCG(123), "post")
        print(f"post-load routes n=100: median={pct(lat,.5):.2f}ms "
              f"p95={pct(lat,.95):.2f}ms max={lat[-1]:.2f}ms")
        if pct(lat, .95) > 100:
            failures.append(f"route p95 too high: {pct(lat,.95):.1f}ms")

        # Quarantine one label (~60 postings spread over the 8 models).
        t0 = time.perf_counter()
        st, qr = cli.call("POST", "/api/quarantine", {"label": "lab_0000"})
        qms = (time.perf_counter() - t0) * 1000
        print(f"quarantine lab_0000: {qms:.1f}ms -> "
              f"reversed={qr.get('reversed_observations')} "
              f"models={len(qr.get('reversed_models', []))}")
        if st != 200 or qr.get("reversed_observations", 0) < 1:
            failures.append(f"quarantine failed: {st} {qr}")
        if qms > 5000:
            failures.append(f"quarantine too slow: {qms:.0f}ms")

        # Route right after quarantine still correct/fast.
        lat2 = timed_routes(cli, 50, LCG(456), "postq")
        print(f"post-quarantine routes n=50: median={pct(lat2,.5):.2f}ms "
              f"p95={pct(lat2,.95):.2f}ms")

        # Seeded 20k-draw query across all 8 models.
        t0 = time.perf_counter()
        st, q = cli.call("POST", "/api/query",
                         {"x": [0.3] * D, "seed": 20261210, "draws": 20000})
        qms = (time.perf_counter() - t0) * 1000
        print(f"20k-draw query over {len(q.get('model_list', []))} models: "
              f"{qms:.0f}ms; argmax win keys={list(q.get('argmax_win', {}))[:3]}")
        if st != 200:
            failures.append(f"query failed: {st}")

        # Memory.
        st, m = cli.call("GET", "/api/metrics")
        mem = m.get("memory", {})
        rss = mem.get("rss_bytes")
        rss_mib = rss / 1024 / 1024 if rss else None
        print(f"server RSS = {rss_mib:.1f} MiB "
              f"(max_rss={mem.get('max_rss_kib')/1024:.1f} MiB); "
              f"counts={m.get('counts')}")
        if rss is None:
            failures.append("no RSS reported")
        elif rss > MEM_LIMIT:
            failures.append(f"RSS {rss_mib:.1f} MiB exceeds 64 MiB")

        # Functional sanity after the heavy run: duplicate rejection still works.
        st, d = cli.call("POST", "/api/route",
                         {"ticket": "O000000", "x": [0.1] * D, "beta": 0})
        if st != 409 or d.get("reason") != "duplicate_ticket":
            failures.append(f"duplicate handling after load broken: {st} {d}")
        else:
            print("duplicate-ticket rejection still correct after 60k orders")

    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    if failures:
        print("\nPERF CHECK FAILURES:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nPERF CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
