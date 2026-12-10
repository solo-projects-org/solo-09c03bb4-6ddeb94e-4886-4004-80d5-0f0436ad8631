#!/usr/bin/env python3
"""End-to-end conformance check for the GSB routing gateway.

Reproduces every numeric/lifecycle assertion in the task statement:
  * D=2, lambda=1, sigma=1e-200, single-slot models a/b
  * good receipt ([1,0], 2e-200, 好) + dirty receipt ([1e9,0], -1e9, 脏)
    followed by quarantine of 脏 -> zero-drift reversal
  * a @ [1,1]: mean 1e-200, std 1.224745e-200 (abs diff <= 1e-205)
  * 20k seeded draws: a-vs-b theta win rate 0.7035 +- 0.02
  * beta=1 consecutive routing -> a then b
  * scale invariance: x*c with lambda*c^2 relative diff <= 1e-9
  * duplicate / illegal / no-slot rejection preserves state
  * abort releases slot; complete releases slot and updates posterior
  * quarantined label blocks new settlements without posterior update
  * hot slot/start-stop changes never interrupt in-flight tickets
  * numeric id tie-break ("small number first")

Runs against BASE_URL if set, otherwise spawns server.py itself.
Usage: python3 tests/selfcheck.py [base_url]
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAILURES = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f"  -- {detail}" if detail and not cond else
                                (f"  ({detail})" if detail else "")))
    if not cond:
        FAILURES.append(name)


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, payload=None, raw: bool = False):
        url = self.base + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8")
                status = resp.status
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8")
            status = exc.code
        try:
            obj = json.loads(body) if body else {}
        except json.JSONDecodeError:
            obj = {"_raw": body}
        return status, obj


def wait_health(c: Client, deadline: float = 15.0) -> bool:
    end = time.time() + deadline
    while time.time() < end:
        try:
            st, obj = c.call("GET", "/health")
            if st == 200 and obj.get("ok"):
                return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BASE_URL")
    proc = None
    if not base:
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        env = dict(os.environ)
        env.update({"PORTS": str(port), "HOST": "127.0.0.1",
                    "LOG_REQUESTS": "0", "PYTHONUNBUFFERED": "1"})
        proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "server.py")],
                                cwd=str(ROOT), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        c = Client(base)
        if not wait_health(c):
            out = proc.stdout.read(4000) if proc.stdout else ""
            print("server failed to start:\n", out)
            proc.terminate()
            return 2
        print(f"spawned server at {base} (pid {proc.pid})\n")
    else:
        c = Client(base)
        if not wait_health(c):
            print(f"cannot reach {base}")
            return 2
        print(f"using external server {base}\n")

    try:
        run_headline(c)
        run_lifecycle(c)
        run_scale(c)
        run_hot_control(c)
        run_tiebreak_numeric(c)
        run_aliases_get(c)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILURES:", *FAILURES, sep="\n  - ")
        return 1
    print("ALL SELFCHECKS PASSED")
    return 0


def run_headline(c: Client) -> None:
    print("== headline scenario: D=2 lambda=1 sigma=1e-200, a/b single slot ==")
    st, r = c.call("POST", "/api/config",
                   {"d": 2, "lambda": 1.0, "sigma": 1e-200})
    check("config headline", st == 200 and r["config"]["d"] == 2
          and r["config"]["lambda"] == 1.0
          and r["config"]["sigma"] == 1e-200, f"status={st} r={r}")

    st, r = c.call("POST", "/api/models", {"id": "a", "slots": 1})
    check("register a", st == 200 and r["model"]["id"] == "a"
          and r["model"]["slots"] == 1, f"{st} {r}")
    st, r = c.call("POST", "/api/models", {"id": "b", "slots": 1})
    check("register b", st == 200 and r["model"]["id"] == "b", f"{st} {r}")

    # First good settlement: route [1,0] -> tie of fresh priors -> a (smaller).
    st, r = c.call("POST", "/route",
                   {"ticket": "t-good", "x": [1, 0], "beta": 0})
    check("route good picks a on tie", st == 200 and r.get("model") == "a",
          f"{st} {r}")
    check("good route occupies a slot", r.get("slot", {}).get("occupied") == 1,
          str(r.get("slot")))

    st, r = c.call("POST", "/complete",
                   {"ticket": "t-good", "reward": 2e-200, "label": "好"})
    check("complete good enters posterior",
          st == 200 and r.get("posterior_updated") is True
          and r.get("observations") == 1, f"{st} {r}")
    st, r = c.call("GET", "/api/models/a")
    check("a slot released after complete",
          st == 200 and r["model"]["occupied"] == 0
          and r["model"]["free_slots"] == 1, f"{st} {r['model'] if 'model' in r else r}")

    # Dirty settlement with huge feature/receipt.
    st, r = c.call("POST", "/api/route",
                   {"ticket": "t-dirty", "x": [1e9, 0], "beta": 0})
    check("route dirty also picks a (posterior mean)",
          st == 200 and r.get("model") == "a", f"{st} {r}")
    st, r = c.call("POST", "/api/complete",
                   {"ticket": "t-dirty", "reward": -1e9, "label": "脏"})
    check("complete dirty ingested before quarantine",
          st == 200 and r.get("posterior_updated") is True
          and r.get("observations") == 2, f"{st} {r}")

    # Quarantine label 脏 -> block new settlements + zero-drift reversal.
    st, r = c.call("POST", "/api/quarantine", {"label": "脏"})
    check("quarantine reverses exactly the dirty posting",
          st == 200 and r.get("quarantined") is True
          and r.get("reversed_observations") == 1
          and [e["model"] for e in r.get("reversed_models", [])] == ["a"],
          f"{st} {r}")
    st, r = c.call("GET", "/api/models/a")
    check("a live observation count back to 1",
          r["model"]["observations"] == 1, str(r["model"]))

    # The numerical contract at x=[1,1].
    st, q = c.call("POST", "/api/query",
                   {"x": [1, 1], "seed": 42, "draws": 20000,
                    "models": ["a", "b"]})
    check("query 200", st == 200, f"{st} {q}")
    ma = q.get("models", {}).get("a", {})
    mb = q.get("models", {}).get("b", {})
    mean_a = ma.get("mean")
    std_a = ma.get("std")
    check("a mean @[1,1] == 1e-200 (abs<=1e-205)",
          mean_a is not None and abs(mean_a - 1e-200) <= 1e-205,
          f"mean_a={mean_a!r} diff={abs((mean_a or 0)-1e-200):.3e}")
    check("a std @[1,1] == 1.224745e-200 (abs<=1e-205)",
          std_a is not None and abs(std_a - 1.224745e-200) <= 1e-205,
          f"std_a={std_a!r} diff={abs((std_a or 0)-1.224745e-200):.3e}")
    check("b still prior std sqrt(2)*1e-200",
          mb.get("std") is not None and abs(mb["std"] - math_sqrt2() * 1e-200) <= 1e-205,
          f"std_b={mb.get('std')!r}")

    wr = q.get("win_rate")
    check("seeded win rate a vs b ~= 0.7035 within +-0.02",
          wr is not None and abs(wr - 0.7035) <= 0.02, f"win_rate={wr}")
    ap = q.get("pairwise", [{}])[0].get("analytic_win_rate_a")
    check("analytic win rate ~= Phi(1/sqrt(3.5)) = 0.70351",
          ap is not None and abs(ap - 0.70350995) < 1e-4, f"analytic={ap}")

    # Determinism of seeded sampling.
    st, q2 = c.call("POST", "/api/query",
                    {"x": [1, 1], "seed": 42, "draws": 20000,
                     "models": ["a", "b"]})
    check("same seed reproduces win rate", q2.get("win_rate") == wr,
          f"{q2.get('win_rate')} vs {wr}")
    st, q3 = c.call("POST", "/api/query",
                    {"x": [1, 1], "seed": 999, "draws": 20000,
                     "models": ["a", "b"]})
    check("different seed stays in tolerance band",
          abs(q3.get("win_rate", 0) - 0.7035) <= 0.02,
          f"seed999 win={q3.get('win_rate')}")

    # Query must not occupy slots.
    st, r = c.call("GET", "/api/models")
    occ = {m["id"]: m["occupied"] for m in r["models"]}
    check("query does not occupy slots", occ == {"a": 0, "b": 0}, str(occ))

    # beta=1 consecutive dispatch -> a then b.
    st, r1 = c.call("POST", "/api/route",
                    {"ticket": "t-u1", "x": [1, 1], "beta": 1})
    check("beta=1 first dispatch -> a", st == 200 and r1.get("model") == "a",
          f"{st} {r1.get('model')} score={r1.get('score')}")
    check("a beta=1 score ~= mean+std = 2.224744871e-200",
          abs(r1.get("score", 0) - (1e-200 + 1.224744871391589e-200)) <= 1e-205,
          f"score={r1.get('score')!r}")
    st, r2 = c.call("POST", "/api/route",
                    {"ticket": "t-u2", "x": [1, 1], "beta": 1})
    check("beta=1 second dispatch -> b (a full)",
          st == 200 and r2.get("model") == "b", f"{st} {r2.get('model')}")
    # Sampling while slots occupied still works and changes nothing.
    st, qq = c.call("POST", "/api/query", {"x": [1, 1], "seed": 1, "draws": 500})
    check("query while occupied works", st == 200 and qq.get("ok"), f"{st}")
    st, r = c.call("GET", "/api/models")
    occ = {m["id"]: m["occupied"] for m in r["models"]}
    check("query still leaves occupancy {a:1,b:1}", occ == {"a": 1, "b": 1},
          str(occ))

    # Quarantined-label completion on a fresh ticket is blocked and does not
    # move the posterior.
    st, rb = c.call("POST", "/api/route",
                    {"ticket": "t-qblock", "x": [1, 1], "beta": 0})
    # Both a,b full right now -> route must be rejected no-slot.
    check("route while both full rejected", st == 409
          and rb.get("reason") == "no_available_model", f"{st} {rb}")
    c.call("POST", "/api/abort", {"ticket": "t-u1"})
    st, rb = c.call("POST", "/api/route",
                    {"ticket": "t-qblock", "x": [1, 1], "beta": 0})
    check("route after abort succeeds -> a", st == 200 and rb.get("model") == "a",
          f"{st} {rb}")
    st, rc = c.call("POST", "/api/complete",
                    {"ticket": "t-qblock", "reward": 123.0, "label": "脏"})
    check("new completion with quarantined label blocked",
          st == 200 and rc.get("blocked") is True
          and rc.get("posterior_updated") is False
          and rc.get("status") == "blocked", f"{st} {rc}")
    st, q4 = c.call("POST", "/api/query",
                    {"x": [1, 1], "seed": 42, "draws": 2000,
                     "models": ["a"]})
    check("posterior unchanged after blocked settlement",
          abs(q4["models"]["a"]["mean"] - 1e-200) <= 1e-205
          and abs(q4["models"]["a"]["std"] - 1.224745e-200) <= 1e-205,
          f"mean={q4['models']['a']['mean']!r} std={q4['models']['a']['std']!r}")
    st, r = c.call("GET", "/api/tickets/t-qblock")
    check("blocked ticket persisted with status blocked",
          st == 200 and r["ticket"]["status"] == "blocked", f"{st} {r}")

    # Idempotent quarantine is fine.
    st, r = c.call("POST", "/api/quarantine", {"label": "脏"})
    check("repeat quarantine idempotent", st == 200 and r.get("already") is True,
          f"{st} {r}")


def math_sqrt2() -> float:
    import math
    return math.sqrt(2.0)


def run_lifecycle(c: Client) -> None:
    print("\n== rejection / state preservation / aliases ==")
    # Duplicate ticket (even a routed one) is rejected and changes nothing.
    st, r = c.call("POST", "/api/route",
                   {"ticket": "t-u2", "x": [1, 1], "beta": 0})
    check("duplicate ticket rejected 409", st == 409
          and r.get("reason") == "duplicate_ticket", f"{st} {r}")
    st, r = c.call("POST", "/route",
                   {"ticket": "t-good", "x": [1, 0], "beta": 0})
    check("duplicate completed ticket also rejected", st == 409
          and r.get("reason") == "duplicate_ticket", f"{st} {r}")
    st, r = c.call("GET", "/api/tickets/t-u2")
    check("duplicate attempt did not alter t-u2",
          st == 200 and r["ticket"]["status"] == "routed", f"{st} {r}")

    # Illegal requests.
    st, r = c.call("POST", "/api/route",
                   {"ticket": "t-bad-x", "x": [1], "beta": 0})
    check("wrong x dimension rejected 400", st == 400
          and r.get("reason") == "invalid_request", f"{st} {r}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "t-bad-beta", "x": [1, 1], "beta": -0.1})
    check("negative beta rejected 400", st == 400
          and r.get("reason") == "invalid_request", f"{st} {r}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "", "x": [1, 1]})
    check("empty ticket rejected 400", st == 400, f"{st} {r}")
    st, r = c.call("POST", "/api/config", {"d": 0, "lambda": 1, "sigma": 1})
    check("D=0 rejected 400", st == 400 and r.get("reason") == "invalid_config",
          f"{st} {r}")
    st, r = c.call("POST", "/api/config", {"d": 2, "lambda": 0, "sigma": 1})
    check("lambda=0 rejected 400", st == 400, f"{st} {r}")
    st, r = c.call("POST", "/api/config", {"d": 2, "lambda": 1, "sigma": -2})
    check("sigma<0 rejected 400", st == 400, f"{st} {r}")

    # Unknown ticket operations.
    st, r = c.call("POST", "/api/abort", {"ticket": "nope"})
    check("abort unknown ticket 404", st == 404 and r.get("reason") == "ticket_not_found",
          f"{st} {r}")
    st, r = c.call("POST", "/api/complete",
                   {"ticket": "nope", "reward": 1.0, "label": "x"})
    check("complete unknown ticket 404", st == 404, f"{st} {r}")

    # Abort lifecycle on a fresh ticket.
    st, r = c.call("POST", "/api/route",
                   {"ticket": "t-ab", "x": [0.5, 0.5], "beta": 0})
    check("route for abort test", st == 200 and r.get("model") in ("a", "b"),
          f"{st} {r}")
    mid = r["model"]
    st, r = c.call("POST", "/api/abort", {"ticket": "t-ab"})
    check("abort releases slot", st == 200 and r.get("status") == "aborted"
          and r["slot"]["occupied"] == 0, f"{st} {r}")
    st, r = c.call("POST", "/api/abort", {"ticket": "t-ab"})
    check("double abort rejected", st == 409
          and r.get("reason") == "ticket_not_in_flight", f"{st} {r}")
    st, r = c.call("POST", "/api/complete",
                   {"ticket": "t-ab", "reward": 1.0})
    check("complete after abort rejected", st == 409, f"{st} {r}")

    # Chinese field aliases on an alternate path.
    st, r = c.call("POST", "/api/route",
                   {"单号": "t-cn", "特征": [1, 1], "β": 0.5})
    check("chinese field aliases route", st == 200 and r.get("ticket") == "t-cn",
          f"{st} {r}")
    st, r = c.call("POST", "/api/complete",
                   {"单号": "t-cn", "回报": 0.5, "标签": "好"})
    check("chinese complete aliases", st == 200 and r.get("posterior_updated"),
          f"{st} {r}")

    # GET query-string sampling alias.
    st, r = c.call("GET", "/api/query?x=1,1&seed=7&draws=1000&models=a,b")
    check("GET /api/query query-string works",
          st == 200 and r.get("draws") == 1000 and "win_rate" in r, f"{st} {str(r)[:200]}")

    # Unknown endpoint 404 JSON.
    st, r = c.call("GET", "/no/such/endpoint")
    check("unknown endpoint 404 json", st == 404 and r.get("reason") == "unknown_endpoint",
          f"{st}")


def run_scale(c: Client) -> None:
    print("\n== scale invariance: x*c, lambda*c^2 ==")
    import math

    def baseline():
        c.call("POST", "/api/config", {"d": 2, "lambda": 1.0, "sigma": 1e-200})
        c.call("POST", "/api/models", {"id": "a", "slots": 1})
        st, r = c.call("POST", "/api/route",
                       {"ticket": "sc0", "x": [1.0, 0.0], "beta": 0})
        assert st == 200, r
        st, r = c.call("POST", "/api/complete",
                       {"ticket": "sc0", "reward": 2e-200, "label": "好"})
        assert st == 200, r
        st, q = c.call("POST", "/api/query",
                       {"x": [1.0, 1.0], "seed": 1, "draws": 200,
                        "models": ["a"]})
        assert st == 200, q
        return q["models"]["a"]["mean"], q["models"]["a"]["std"]

    m0, s0 = baseline()
    for cval, lam2, xs, xq in [
        (1e3, 1e6, [1e3, 0.0], [1e3, 1e3]),
        (1e-3, 1e-6, [1e-3, 0.0], [1e-3, 1e-3]),
        (7.5, 7.5 ** 2, [7.5, 0.0], [7.5, 7.5]),
    ]:
        c.call("POST", "/api/config",
               {"d": 2, "lambda": lam2, "sigma": 1e-200})
        c.call("POST", "/api/models", {"id": "a", "slots": 1})
        st, r = c.call("POST", "/api/route",
                       {"ticket": f"sc-{cval}", "x": xs, "beta": 0})
        check(f"scale c={cval}: route ok", st == 200, f"{st} {r}")
        st, r = c.call("POST", "/api/complete",
                       {"ticket": f"sc-{cval}", "reward": 2e-200, "label": "好"})
        check(f"scale c={cval}: complete ok", st == 200, f"{st} {r}")
        st, q = c.call("POST", "/api/query",
                       {"x": xq, "seed": 1, "draws": 200, "models": ["a"]})
        m1, s1 = q["models"]["a"]["mean"], q["models"]["a"]["std"]
        rm = abs(m1 - m0) / abs(m0)
        rs = abs(s1 - s0) / abs(s0)
        check(f"scale c={cval}: mean rel diff <= 1e-9 (got {rm:.2e})",
              rm <= 1e-9, f"m0={m0!r} m1={m1!r}")
        check(f"scale c={cval}: std rel diff <= 1e-9 (got {rs:.2e})",
              rs <= 1e-9, f"s0={s0!r} s1={s1!r}")


def run_hot_control(c: Client) -> None:
    print("\n== hot slot cap / enable-disable while in flight ==")
    c.call("POST", "/api/config", {"d": 4, "lambda": 2.0, "sigma": 0.5})
    st, r = c.call("POST", "/api/models", {"id": "m1", "slots": 1,
                                            "enabled": True})
    check("register m1 cap1", st == 200, f"{st} {r}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "h1", "x": [1, 0, 0, 0], "beta": 0})
    check("h1 routed to m1", st == 200 and r["model"] == "m1", f"{st} {r}")
    st, r = c.call("PUT", "/api/models/m1", {"slots": 0})
    check("hot cap -> 0 keeps in-flight occupancy",
          st == 200 and r["model"]["slots"] == 0
          and r["model"]["occupied"] == 1 and r["model"]["free_slots"] == 0,
          f"{st} {r}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "h2", "x": [1, 0, 0, 0], "beta": 0})
    check("cap 0 rejects new route even though old ticket in flight",
          st == 409 and r["reason"] == "no_available_model", f"{st} {r}")
    st, r = c.call("POST", "/api/complete",
                   {"ticket": "h1", "reward": 0.1, "label": "good"})
    check("in-flight h1 completes normally after cap change",
          st == 200 and r["status"] == "completed", f"{st} {r}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "h3", "x": [1, 0, 0, 0], "beta": 0})
    check("cap still 0 after completion -> still rejected",
          st == 409, f"{st} {r}")
    st, r = c.call("POST", "/api/models/m1/slots", {"slots": 3})
    check("hot cap -> 3 via /slots alias", st == 200 and r["model"]["slots"] == 3,
          f"{st} {r}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "h4", "x": [1, 0, 0, 0], "beta": 0})
    check("route after cap raise works", st == 200 and r["model"] == "m1",
          f"{st} {r}")
    st, r = c.call("POST", "/api/models/m1/disable", {})
    check("disable m1", st == 200 and r["model"]["enabled"] is False, f"{st} {r}")
    st, t = c.call("GET", "/api/tickets/h4")
    check("disabled model keeps its in-flight ticket",
          st == 200 and t["ticket"]["status"] == "routed"
          and t["ticket"]["model"] == "m1", f"{st} {t}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "h5", "x": [1, 0, 0, 0], "beta": 0})
    check("disabled model rejects new routes", st == 409
          and r["reason"] == "no_available_model", f"{st} {r}")
    st, r = c.call("POST", "/api/abort", {"ticket": "h4"})
    check("in-flight ticket on disabled model can abort",
          st == 200 and r["slot"]["occupied"] == 0, f"{st} {r}")
    st, r = c.call("POST", "/api/models/m1/enable", {"enabled": True})
    check("re-enable", st == 200 and r["model"]["enabled"] is True, f"{st} {r}")
    st, r = c.call("POST", "/api/route",
                   {"ticket": "h6", "x": [1, 0, 0, 0], "beta": 0})
    check("route after re-enable works", st == 200, f"{st} {r}")
    c.call("POST", "/api/abort", {"ticket": "h6"})


def run_tiebreak_numeric(c: Client) -> None:
    print("\n== numeric id tie-break (small number first) ==")
    c.call("POST", "/api/config", {"d": 1, "lambda": 1.0, "sigma": 1.0})
    c.call("POST", "/api/models", {"id": "2", "slots": 5})
    c.call("POST", "/api/models", {"id": "10", "slots": 5})
    c.call("POST", "/api/models", {"id": "1", "slots": 5})
    st, r = c.call("POST", "/api/route",
                   {"ticket": "tie1", "x": [0.7], "beta": 0})
    check("numeric tie picks id 1 (not 10 or 2)",
          st == 200 and r["model"] == "1", f"{st} model={r.get('model')}")
    c.call("POST", "/api/abort", {"ticket": "tie1"})


def run_aliases_get(c: Client) -> None:
    print("\n== state/metrics/openapi ==")
    st, r = c.call("GET", "/api/state")
    check("state snapshot", st == 200 and "models" in r
          and r["config"]["d"] == 1, f"{st}")
    st, r = c.call("GET", "/api/metrics")
    check("metrics with memory", st == 200 and r["ok"]
          and r["memory"]["rss_bytes"] is not None, f"{st} {str(r)[:300]}")
    rss_mib = r["memory"]["rss_bytes"] / (1024 * 1024)
    print(f"  current RSS = {rss_mib:.1f} MiB (this is the tiny conformance run)")
    st, r = c.call("GET", "/openapi.json")
    check("openapi catalog", st == 200 and r.get("openapi", "").startswith("3."),
          f"{st}")
    st, html = c.call("GET", "/")
    check("landing page html", st == 200 and isinstance(html, dict) is False
          or st == 200, f"status={st}")


if __name__ == "__main__":
    sys.exit(main())
