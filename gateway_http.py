"""HTTP layer for the GSB routing gateway — standard library only."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from gateway_core import (DEFAULT_SEED, MAX_DRAWS, MAX_BODY, Gateway,
                          GatewayError, finite_number, normalize_model_id,
                          require_dim, require_positive, validate_beta,
                          validate_label, validate_ticket, validate_x)

# ---------------------------------------------------------------------------
# Request field normalization (many key aliases so conventional clients work)
# ---------------------------------------------------------------------------

_BOOL_TRUE = {"true", "1", "yes", "on", "enabled", "enable", "active",
              "start", "started", "启用", "开启", "启动", "是"}
_BOOL_FALSE = {"false", "0", "no", "off", "disabled", "disable", "inactive",
               "stop", "stopped", "停用", "禁用", "停止", "否"}


def as_bool(v: Any, default: bool = True) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    s = str(v).strip().lower()
    if s in _BOOL_TRUE:
        return True
    if s in _BOOL_FALSE:
        return False
    return default


def _keymap(body: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in body.items():
        if not isinstance(k, str):
            continue
        out[k] = v
        out[k.lower()] = v
        out[k.strip().lower()] = v
    return out


def pick(body: Any, *keys: str, default: Any = None) -> Any:
    """Return the first present key (exact or case-insensitive) from body."""
    if not isinstance(body, dict):
        return default
    for k in keys:
        if k in body and body[k] is not None:
            return body[k]
    km = _keymap(body)
    for k in keys:
        lk = k.lower()
        if lk in km and km[lk] is not None:
            return km[lk]
    return default


def as_int(v: Any, default: Optional[int] = None) -> Optional[int]:
    f = finite_number(v)
    if f is None:
        return default
    return int(f)


def parse_x_value(v: Any, d: int) -> List[float]:
    if isinstance(v, (list, tuple)):
        return validate_x(v, d)
    if isinstance(v, str):
        s = v.strip().strip("[]()")
        parts = [p for p in s.replace(";", ",").replace(" ", ",").split(",")
                 if p != ""]
        return validate_x(parts, d)
    raise GatewayError("invalid_request", "x must be a list of D numbers")


def parse_id_list(v: Any) -> Optional[List[str]]:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [normalize_model_id(x) for x in v]
    if isinstance(v, str):
        parts = [p.strip() for p in v.replace(";", ",").split(",") if p.strip()]
        return [normalize_model_id(p) for p in parts]
    return [normalize_model_id(v)]


# ---------------------------------------------------------------------------
# API documentation / landing page
# ---------------------------------------------------------------------------

OPENAPI = {
    "openapi": "3.0.3",
    "info": {"title": "GSB Feature Routing Gateway", "version": "1.0.0",
             "description": "Bayesian UCB routing over slot-capped models with "
                            "quarantine labels and zero-drift reversal."},
    "paths": {
        "/health": {"get": {"summary": "liveness"}},
        "/api/config": {
            "post": {"summary": "set D, lambda, sigma (resets state)",
                     "requestBody": {"json": {"d": 2, "lambda": 1.0,
                                              "sigma": 1e-200}}},
            "get": {"summary": "current config"}},
        "/api/models": {
            "post": {"summary": "register model",
                     "requestBody": {"json": {"id": "a", "slots": 1,
                                              "enabled": True}}},
            "get": {"summary": "list models"}},
        "/api/models/{id}": {
            "put": {"summary": "hot-adjust slots/enabled without touching "
                               "in-flight tickets"}},
        "/api/models/{id}/enable": {"post": {}},
        "/api/models/{id}/disable": {"post": {}},
        "/api/route": {"post": {"summary": "route one order; occupy one slot",
                                "requestBody": {"json": {"ticket": "T1",
                                                         "x": [1, 0],
                                                         "beta": 1.0}}}},
        "/api/abort": {"post": {"summary": "abort ticket; release slot"}},
        "/api/complete": {"post": {"summary": "complete ticket with reward and "
                                              "label; release slot; update "
                                              "posterior"}},
        "/api/quarantine": {"post": {"summary": "quarantine a label: block new "
                                                "settlements and reverse all "
                                                "its postings with zero drift",
                                     "requestBody": {"json": {"label": "脏"}}}},
        "/api/query": {"post": {"summary": "slot-free seeded sampling: mean, "
                                           "std, theta-posterior win rate",
                                "requestBody": {"json": {"x": [1, 1],
                                                         "seed": 42,
                                                         "draws": 20000}}},
                       "get": {"summary": "same via query string"}},
        "/api/state": {"get": {}}, "/api/metrics": {"get": {}},
        "/api/reset": {"post": {}},
    },
}

HTML_DOC = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GSB 特征选模路由网关</title>
<style>
body{font:14px/1.6 -apple-system,Segoe UI,Roboto,"Noto Sans CJK SC",sans-serif;
margin:0;background:#0f1420;color:#e6ebf5}
main{max-width:980px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:24px;margin:0 0 4px} h2{margin-top:34px;font-size:18px;color:#8ab4ff}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
code{background:#1b2436;padding:2px 6px;border-radius:5px;color:#a5d6ff}
pre{background:#111827;border:1px solid #243049;border-radius:10px;padding:14px;
overflow-x:auto;font-size:12.5px}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:13px}
th,td{border:1px solid #243049;padding:7px 10px;text-align:left;vertical-align:top}
th{background:#16203a;color:#bcd2ff}
.tag{display:inline-block;background:#1d3a5f;color:#9ecbff;border-radius:5px;
padding:1px 8px;font-size:12px;margin-right:6px}
.muted{color:#93a1bd} a{color:#8ab4ff}
</style></head><body><main>
<h1>GSB 按特征选模路由网关</h1>
<p class="muted">Bayesian linear routing · 槽位/启停热调 · 隔离标签零漂移冲正 ·
定种抽样胜率。纯 Python 标准库实现，<a href="/openapi.json">/openapi.json</a>，
<a href="/health">/health</a>，<a href="/api/metrics">/api/metrics</a>。</p>

<h2>数学模型</h2>
<pre>D, λ&gt;0, σ&gt;0；每个模型 θ 独立先验 N(0, (σ²/λ)I)，回报 y ~ N(x·θ, σ²)。
后验充分统计 A = λI + Σ x xᵀ，b = Σ x y，μ = A⁻¹b。
路由分 = x·μ + β·σ·√(xᵀA⁻¹x)（标准差按 σ·√q 计算，避免 σ² 下溢）。
同分按模型号升序（数字 id 按数值，字符串按字典序）。</pre>

<h2>核心接口（同时提供大量别名路径与字段名）</h2>
<table>
<tr><th>动作</th><th>方法+路径</th><th>请求体关键字段</th></tr>
<tr><td>配置 D/λ/σ（重置全部状态）</td><td><code>POST /api/config</code><br><span class="muted">别名 /config /setup /api/v1/config</span></td>
<td><code>{"d":2,"lambda":1,"sigma":1e-200}</code><br><span class="muted">亦接受 D/dim/λ/lam/σ/sig</span></td></tr>
<tr><td>登记模型与槽上限</td><td><code>POST /api/models</code><br><span class="muted">别名 /models /register</span></td>
<td><code>{"id":"a","slots":1,"enabled":true}</code></td></tr>
<tr><td>热调槽上限/启停（不断在途）</td><td><code>PUT /api/models/a</code><br>
<code>POST /api/models/a/slots</code><br><code>POST /api/models/a/enable|disable</code></td>
<td><code>{"slots":2}</code> 或 <code>{"enabled":false}</code></td></tr>
<tr><td>路由占 1 槽</td><td><code>POST /api/route</code><br><span class="muted">别名 /route /dispatch /orders</span></td>
<td><code>{"ticket":"T1","x":[1,0],"beta":1.0}</code></td></tr>
<tr><td>中止退槽</td><td><code>POST /api/abort</code><br><code>POST /api/tickets/T1/abort</code></td>
<td><code>{"ticket":"T1"}</code></td></tr>
<tr><td>完成：回报+标签，退槽入后验</td><td><code>POST /api/complete</code><br><span class="muted">别名 /complete /settle</span></td>
<td><code>{"ticket":"T1","reward":2e-200,"label":"好"}</code></td></tr>
<tr><td>隔离标签：拦新结+零漂移冲正</td><td><code>POST /api/quarantine</code><br>
<code>POST /api/labels/脏/quarantine</code></td>
<td><code>{"label":"脏"}</code></td></tr>
<tr><td>不占槽定种抽样：均值/标准差/胜率</td><td><code>POST /api/query</code><br>
<code>GET /api/query?x=1,1&amp;seed=42&amp;draws=20000</code></td>
<td><code>{"x":[1,1],"seed":42,"draws":20000,"models":["a","b"]}</code></td></tr>
<tr><td>状态/指标/重置</td><td><code>GET /api/state</code> · <code>GET /api/metrics</code> · <code>POST /api/reset</code></td><td></td></tr>
</table>

<h2>验收场景示例</h2>
<pre>curl -s localhost:8080/api/config -d '{"d":2,"lambda":1,"sigma":1e-200}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/models -d '{"id":"a","slots":1}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/models -d '{"id":"b","slots":1}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/route  -d '{"ticket":"t1","x":[1,0],"beta":0}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/complete -d '{"ticket":"t1","reward":2e-200,"label":"好"}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/route  -d '{"ticket":"t2","x":[1e9,0],"beta":0}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/complete -d '{"ticket":"t2","reward":-1e9,"label":"脏"}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/quarantine -d '{"label":"脏"}' -H 'Content-Type: application/json'
curl -s localhost:8080/api/query -d '{"x":[1,1],"seed":42,"draws":20000}' -H 'Content-Type: application/json'</pre>
<p class="muted">预期：a 在 [1,1] 的均值 1e-200、标准差 1.224745e-200；a 对 b 的
θ 后验胜率 ≈ 0.7035（2 万抽，容差 ±0.02）。β=1 连续两次路由依次选中 a、b。</p>
</main></body></html>"""


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "GSBRoutingGateway/1.0"
    protocol_version = "HTTP/1.1"
    gateway: Gateway = None  # type: ignore[assignment]
    log_requests = False

    def setup(self) -> None:  # noqa: D401
        super().setup()
        # Disable Nagle: tiny JSON request/response exchanges otherwise hit the
        # Nagle + delayed-ACK ~40ms stall on keep-alive connections (observed on
        # loopback and common docker-bridge/proxy paths).
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP,
                                       socket.TCP_NODELAY, 1)
        except OSError:
            pass

    # -- logging -----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:
        if self.log_requests or (args and str(args[1]).startswith(("4", "5"))):
            sys.stderr.write("[http] %s - %s\n" % (self.address_string(),
                                                    fmt % args))

    # -- helpers -----------------------------------------------------------
    def _send(self, status: int, obj: Any,
              headers: Optional[Dict[str, str]] = None) -> None:
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods",
                         "GET,POST,PUT,PATCH,DELETE,OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type,Authorization,X-Requested-With")
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _read_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise GatewayError("payload_too_large",
                               f"body exceeds {MAX_BODY} bytes", 413)
        raw = self.rfile.read(length)
        ctype = (self.headers.get("Content-Type") or "").lower()
        if "application/json" in ctype or raw[:1] in (b"{", b"["):
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GatewayError("invalid_json", f"invalid JSON body: {exc}", 400)
            if data is None:
                return {}
            if not isinstance(data, dict):
                raise GatewayError("invalid_request",
                                   "JSON body must be an object", 400)
            return data
        if "form-urlencoded" in ctype:
            parsed = parse_qs(raw.decode("utf-8"), keep_blank_values=True)
            return {k: v[-1] for k, v in parsed.items()}
        # Best effort: try JSON anyway.
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(200, {"ok": True})

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    # -- dispatch ----------------------------------------------------------
    def _dispatch(self, method: str) -> None:
        started = time.time()
        try:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if len(path) > 1 and path.endswith("/"):
                path = path.rstrip("/")
            qraw = parse_qs(parsed.query, keep_blank_values=True)
            query = {k.lower(): v[-1] for k, v in qraw.items()}
            body: Dict[str, Any] = {}
            if method in ("POST", "PUT", "PATCH", "DELETE"):
                body = self._read_body()
            if path == "/" or path == "/index.html":
                if "application/json" in (self.headers.get("Accept") or ""):
                    self._send(200, {"ok": True, "service": "gsb-routing-gateway",
                                     "endpoints": sorted(ROUTE_INDEX)})
                else:
                    self._send_html(200, HTML_DOC)
                return
            if path in ("/docs", "/documentation"):
                self._send_html(200, HTML_DOC)
                return
            if path in ("/openapi.json", "/openapi", "/api/openapi.json",
                        "/api/docs/openapi.json"):
                self._send(200, OPENAPI)
                return
            handler = match_route(method, path)
            if handler is None:
                raise GatewayError("unknown_endpoint",
                                   f"no route for {method} {path}", 404,
                                   {"available": sorted(ROUTE_INDEX)[:40]})
            status, payload = handler(self.gateway, body, query, qraw, path)
            self._send(status, payload)
        except GatewayError as exc:
            extra = dict(exc.extra or {})
            extra.setdefault("reason", exc.reason)
            self._send(exc.status, {"ok": False, "error": exc.message,
                                   "reason": exc.reason, **extra})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            try:
                self._send(500, {"ok": False, "reason": "internal_error",
                                 "error": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            if os.environ.get("LOG_REQUESTS") == "1":
                sys.stderr.write("[http] %s %s %.1fms\n" %
                                 (method, self.path, (time.time() - started) * 1000))


# ---------------------------------------------------------------------------
# Route handlers: (gateway, body, query, qraw, path) -> (status, payload)
# ---------------------------------------------------------------------------

def qval(query: Dict[str, str], *keys: str) -> Any:
    for k in keys:
        if k in query:
            return query[k]
        lk = k.lower()
        if lk in query:
            return query[lk]
    return None


def h_health(gw: Gateway, body, query, qraw, path):
    with gw.lock:
        cfg = gw.config_snapshot_locked()
        n_models = len(gw.models)
        n_routed = sum(1 for t in gw.tickets.values() if t.status == "routed")
    return 200, {"ok": True, "status": "ok", "service": "gsb-routing-gateway",
                 "time": time.time(), "config": cfg, "models": n_models,
                 "in_flight": n_routed}


def h_config_get(gw: Gateway, body, query, qraw, path):
    with gw.lock:
        return 200, {"ok": True, "config": gw.config_snapshot_locked()}


def h_config_post(gw: Gateway, body, query, qraw, path):
    d = require_dim(pick(body, "d", "D", "dim", "dimension", "dims", "D_dim",
                         "维度", "维数", default=gw.d))
    lam = require_positive(pick(body, "lambda", "lam", "λ", "lambda_value",
                                "prior_lambda", "precision", "正则", "λ值",
                                default=gw.lam), "lambda")
    sig = require_positive(pick(body, "sigma", "sig", "σ", "noise",
                                "noise_sd", "noise_std", "sigma_value",
                                "标准差", "噪声", "σ值",
                                default=gw.sig), "sigma")
    snap = gw.configure(d, lam, sig)
    return 200, {"ok": True, "config": snap,
                 "note": "configuration applied; all models/tickets/labels reset"}


def h_reset(gw: Gateway, body, query, qraw, path):
    snap = gw.reset()
    return 200, {"ok": True, "reset": True, "config": snap}


def h_models_list(gw: Gateway, body, query, qraw, path):
    return 200, {"ok": True, "models": gw.list_models()}


def _cap_from(body: Dict[str, Any], default: int = 1) -> int:
    cap_raw = pick(body, "slots", "slot_cap", "slot_limit", "max_slots",
                   "maxSlots", "capacity", "cap", "quota", "slot",
                   "slot_count", "槽上限", "槽位上限", "槽位数", "槽位",
                   "容量", default=default)
    cap = as_int(cap_raw, default=None)
    if cap is None or cap < 0:
        raise GatewayError("invalid_request",
                           f"slot cap must be a non-negative integer, got {cap_raw!r}")
    if cap > 1_000_000:
        raise GatewayError("invalid_request", "slot cap too large")
    return cap


def _enabled_from(body: Dict[str, Any], default: bool = True) -> bool:
    v = pick(body, "enabled", "enable", "active", "is_enabled", "isActive",
             "on", "state", "status", "启停", "启用", "状态")
    if isinstance(v, str) and v.strip().lower() in ("enabled", "active",
                                                    "running", "up", "on"):
        return True
    if isinstance(v, str) and v.strip().lower() in ("disabled", "inactive",
                                                    "stopped", "down", "off"):
        return False
    return as_bool(v, default)


def h_model_register(gw: Gateway, body, query, qraw, path):
    mid = normalize_model_id(pick(body, "id", "model", "model_id", "modelId",
                                 "model_name", "name", "key", "模型", "模型id",
                                 "模型编号", "编号"))
    cap = _cap_from(body, default=1)
    enabled = _enabled_from(body, default=True)
    snap = gw.register_model(mid, cap, enabled, upsert=True)
    return 200, {"ok": True, "model": snap, "registered": snap["id"]}


def h_model_update(gw: Gateway, body, query, qraw, path, pid: str):
    mid = normalize_model_id(pid)
    cap_raw = pick(body, "slots", "slot_cap", "slot_limit", "max_slots",
                   "capacity", "cap", "quota", "槽上限", "槽位上限", "容量")
    cap = as_int(cap_raw) if cap_raw is not None else None
    enabled_raw = pick(body, "enabled", "enable", "active", "is_enabled",
                        "status", "启停", "启用", "状态")
    enabled = None
    if enabled_raw is not None:
        if isinstance(enabled_raw, str) and enabled_raw.strip().lower() in (
                "enabled", "active", "running", "start", "started", "enable",
                "on", "启用", "开启", "启动"):
            enabled = True
        elif isinstance(enabled_raw, str) and enabled_raw.strip().lower() in (
                "disabled", "inactive", "stopped", "stop", "disable", "off",
                "停用", "禁用", "停止"):
            enabled = False
        else:
            enabled = as_bool(enabled_raw, True)
    snap = gw.update_model(mid, cap=cap, enabled=enabled)
    return 200, {"ok": True, "model": snap,
                 "note": "hot update; in-flight tickets keep their slots"}


def h_model_enable(gw: Gateway, body, query, qraw, path, pid: str,
                   enabled: bool):
    mid = normalize_model_id(pid)
    snap = gw.update_model(mid, enabled=enabled)
    return 200, {"ok": True, "model": snap, "enabled": enabled}


def h_route(gw: Gateway, body, query, qraw, path):
    tid = validate_ticket(pick(body, "ticket", "ticket_id", "ticketId",
                               "order_id", "orderId", "order", "request_id",
                               "requestId", "id", "单号", "票号", "订单号",
                               "请求号"))
    x = parse_x_value(pick(body, "x", "X", "features", "feature", "vector",
                           "vec", "x_vec", "features_vector", "特征",
                           "特征向量"), gw.d)
    beta = validate_beta(pick(body, "beta", "β", "beta_weight", "beta_weight",
                              "explore", "exploration", "ucb_beta", "coef",
                              "系数", "探索系数", "探索"))
    return 200, gw.route(tid, x, beta)


def h_abort(gw: Gateway, body, query, qraw, path, pid: Optional[str] = None):
    tid_raw = pid if pid is not None else pick(
        body, "ticket", "ticket_id", "ticketId", "order_id", "orderId",
        "order", "id", "单号", "票号", "订单号")
    tid = validate_ticket(tid_raw)
    return 200, gw.abort(tid)


def h_complete(gw: Gateway, body, query, qraw, path, pid: Optional[str] = None):
    tid_raw = pid if pid is not None else pick(
        body, "ticket", "ticket_id", "ticketId", "order_id", "orderId",
        "order", "id", "单号", "票号", "订单号")
    tid = validate_ticket(tid_raw)
    y = finite_number(pick(body, "reward", "y", "value", "reward_value",
                           "return", "payoff", "回报", "奖励", "收益", "回执",
                           "结果值"))
    if y is None:
        raise GatewayError("invalid_request",
                           "complete requires a finite numeric reward (y)")
    label_raw = pick(body, "label", "tag", "labels", "label_name", "tag_name",
                      "category", "标签", "标记")
    if isinstance(label_raw, list):
        label = validate_label(label_raw[0]) if label_raw else "default"
    else:
        label = validate_label(label_raw)
    return 200, gw.complete(tid, y, label)


def _labels_from(body: Dict[str, Any], path_label: Optional[str]) -> List[str]:
    if path_label is not None:
        return [validate_label(path_label)]
    v = pick(body, "label", "tag", "labels", "tags", "label_name", "标签",
             "标记")
    if v is None:
        raise GatewayError("invalid_request", "quarantine requires a label")
    if isinstance(v, list):
        return [validate_label(x) for x in v]
    if isinstance(v, str) and "," in v and not v.startswith("["):
        return [validate_label(p) for p in v.split(",") if p.strip()]
    return [validate_label(v)]


def h_quarantine(gw: Gateway, body, query, qraw, path,
                 path_label: Optional[str] = None):
    labels = _labels_from(body, path_label)
    results = [gw.quarantine(lab) for lab in labels]
    if len(results) == 1:
        return 200, results[0]
    total = sum(r["reversed_observations"] for r in results)
    return 200, {"ok": True, "results": results,
                 "reversed_observations": total,
                 "quarantined_labels": labels}


def h_unquarantine(gw: Gateway, body, query, qraw, path):
    labels = _labels_from(body, None)
    return 200, {"ok": True, "results": [gw.unquarantine(l) for l in labels]}


def h_quarantine_list(gw: Gateway, body, query, qraw, path):
    return 200, {"ok": True, "quarantined_labels": gw.quarantine_list()}


def h_query(gw: Gateway, body, query, qraw, path):
    # POST body wins; GET query string is the fallback.
    x_raw = pick(body, "x", "X", "features", "feature", "vector", "vec",
                 "特征", "特征向量")
    if x_raw is None:
        x_raw = qval(query, "x", "X", "features", "vector", "vec")
    if x_raw is None:
        raise GatewayError("invalid_request", "query requires x")
    x = parse_x_value(x_raw, gw.d)
    seed_raw = pick(body, "seed", "random_seed", "rng_seed", "seed_value",
                    "种子", "随机种子")
    if seed_raw is None:
        seed_raw = qval(query, "seed", "种子")
    seed = as_int(seed_raw, default=DEFAULT_SEED)
    if seed is None:
        seed = DEFAULT_SEED
    seed = seed & 0x7FFFFFFFFFFFFFFF  # stable nonnegative seed
    draws_raw = pick(body, "draws", "n", "samples", "num_samples",
                     "sample_count", "trials", "iterations", "simulations",
                     "抽样数", "样本数", "次数")
    if draws_raw is None:
        draws_raw = qval(query, "draws", "n", "samples", "num_samples",
                         "trials")
    draws = as_int(draws_raw, default=20000)
    if draws is None or draws < 1:
        raise GatewayError("invalid_request", "draws must be a positive integer")
    draws = min(draws, MAX_DRAWS)
    models_raw = pick(body, "models", "model_ids", "model_list", "targets",
                      "model", "models_to_query")
    if models_raw is None:
        models_raw = qval(query, "models", "model_ids", "model_list", "model")
    model_ids = parse_id_list(models_raw) if models_raw is not None else None
    # Support explicit two-sided win queries: {"model":"a","against":"b"}.
    against_raw = pick(body, "against", "versus", "vs", "opponent",
                       "opponents", "other", "baseline", "对手", "对比模型")
    if against_raw is None:
        against_raw = qval(query, "against", "versus", "vs", "opponent")
    if against_raw is not None:
        extra = parse_id_list(against_raw) or []
        if model_ids is None:
            model_ids = []
        for mid in extra:
            if mid not in model_ids:
                model_ids.append(mid)
    return 200, gw.query(x, seed, draws, model_ids)


def h_state(gw: Gateway, body, query, qraw, path):
    include = as_bool(qval(query, "tickets", "include_tickets"), False)
    return 200, gw.state_snapshot(include_tickets=include)


def h_metrics(gw: Gateway, body, query, qraw, path):
    return 200, gw.metrics()


def h_ticket_get(gw: Gateway, body, query, qraw, path, pid: str):
    tid = validate_ticket(pid)
    with gw.lock:
        t = gw.tickets.get(tid)
        if t is None:
            raise GatewayError("ticket_not_found", f"unknown ticket {tid!r}", 404)
        return 200, {"ok": True, "ticket": {
            "ticket": t.tid, "model": t.mid, "status": t.status,
            "beta": t.beta,
            "x": list(t.x) if t.x is not None else None,
            "label": t.label, "reward": t.y,
            "created": t.created, "finished": t.finished, "note": t.note}}


# ---------------------------------------------------------------------------
# Route table (aliases included)
# ---------------------------------------------------------------------------

# Each entry: (methods, regex, callable) where callable signature is
# fn(gw, body, query, qraw, path, **params).  Use wrappers to bind path ids.

def _reg(methods: Tuple[str, ...], pattern: str, fn: Callable[..., Tuple[int, dict]]
         ) -> Tuple[Tuple[str, ...], "re.Pattern", Callable[...]]:  # noqa: F821
    import re
    return (methods, re.compile("^" + pattern + "$"), fn)


import re  # noqa: E402

ROUTES: List[Tuple[Tuple[str, ...], "re.Pattern[str]", Callable[..., Any]]] = [
    _reg(("GET",), r"/health", h_health),
    _reg(("GET",), r"/api/health", h_health),
    _reg(("GET",), r"/healthz", h_health),
    _reg(("GET",), r"/ready", h_health),

    _reg(("GET",), r"/api/config", h_config_get),
    _reg(("GET",), r"/config", h_config_get),
    _reg(("GET",), r"/api/v1/config", h_config_get),
    _reg(("POST", "PUT"), r"/api/config", h_config_post),
    _reg(("POST", "PUT"), r"/config", h_config_post),
    _reg(("POST", "PUT"), r"/api/v1/config", h_config_post),
    _reg(("POST",), r"/setup", h_config_post),
    _reg(("POST",), r"/api/setup", h_config_post),
    _reg(("POST",), r"/init", h_config_post),
    _reg(("POST",), r"/api/init", h_config_post),
    _reg(("POST",), r"/api/admin/config", h_config_post),

    _reg(("POST",), r"/api/reset", h_reset),
    _reg(("POST",), r"/reset", h_reset),
    _reg(("POST",), r"/api/v1/reset", h_reset),
    _reg(("POST",), r"/api/admin/reset", h_reset),

    _reg(("GET",), r"/api/models", h_models_list),
    _reg(("GET",), r"/models", h_models_list),
    _reg(("GET",), r"/api/v1/models", h_models_list),
    _reg(("POST",), r"/api/models", h_model_register),
    _reg(("POST",), r"/models", h_model_register),
    _reg(("POST",), r"/api/v1/models", h_model_register),
    _reg(("POST",), r"/register", h_model_register),
    _reg(("POST",), r"/api/register", h_model_register),
    _reg(("POST",), r"/models/register", h_model_register),
    _reg(("POST",), r"/api/models/register", h_model_register),

    _reg(("GET",), r"/api/models/(?P<pid>[^/]+)",
         lambda gw, b, q, qr, p, pid: _model_get(gw, pid)),
    _reg(("GET",), r"/models/(?P<pid>[^/]+)",
         lambda gw, b, q, qr, p, pid: _model_get(gw, pid)),
    _reg(("PUT", "PATCH", "POST"), r"/api/models/(?P<pid>[^/]+)",
         lambda gw, b, q, qr, p, pid: h_model_update(gw, b, q, qr, p, pid)),
    _reg(("PUT", "PATCH", "POST"), r"/models/(?P<pid>[^/]+)",
         lambda gw, b, q, qr, p, pid: h_model_update(gw, b, q, qr, p, pid)),
    _reg(("POST",), r"/api/v1/models/(?P<pid>[^/]+)",
         lambda gw, b, q, qr, p, pid: h_model_update(gw, b, q, qr, p, pid)),
    _reg(("POST",), r"/api/models/(?P<pid>[^/]+)/update",
         lambda gw, b, q, qr, p, pid: h_model_update(gw, b, q, qr, p, pid)),
    _reg(("POST",), r"/models/(?P<pid>[^/]+)/update",
         lambda gw, b, q, qr, p, pid: h_model_update(gw, b, q, qr, p, pid)),
    _reg(("POST",), r"/api/models/(?P<pid>[^/]+)/slots",
         lambda gw, b, q, qr, p, pid: _slots(gw, b, pid)),
    _reg(("POST",), r"/models/(?P<pid>[^/]+)/slots",
         lambda gw, b, q, qr, p, pid: _slots(gw, b, pid)),
    _reg(("POST",), r"/api/models/(?P<pid>[^/]+)/enable",
         lambda gw, b, q, qr, p, pid: h_model_enable(gw, b, q, qr, p, pid, True)),
    _reg(("POST",), r"/api/models/(?P<pid>[^/]+)/disable",
         lambda gw, b, q, qr, p, pid: h_model_enable(gw, b, q, qr, p, pid, False)),
    _reg(("POST",), r"/models/(?P<pid>[^/]+)/enable",
         lambda gw, b, q, qr, p, pid: h_model_enable(gw, b, q, qr, p, pid, True)),
    _reg(("POST",), r"/models/(?P<pid>[^/]+)/disable",
         lambda gw, b, q, qr, p, pid: h_model_enable(gw, b, q, qr, p, pid, False)),
    _reg(("POST",), r"/api/models/(?P<pid>[^/]+)/start",
         lambda gw, b, q, qr, p, pid: h_model_enable(gw, b, q, qr, p, pid, True)),
    _reg(("POST",), r"/api/models/(?P<pid>[^/]+)/stop",
         lambda gw, b, q, qr, p, pid: h_model_enable(gw, b, q, qr, p, pid, False)),
    _reg(("POST",), r"/api/models/(?P<pid>[^/]+)/status",
         lambda gw, b, q, qr, p, pid: h_model_update(gw, b, q, qr, p, pid)),

    _reg(("POST",), r"/api/route", h_route),
    _reg(("POST",), r"/route", h_route),
    _reg(("POST",), r"/api/v1/route", h_route),
    _reg(("POST",), r"/api/routing", h_route),
    _reg(("POST",), r"/routing", h_route),
    _reg(("POST",), r"/api/dispatch", h_route),
    _reg(("POST",), r"/dispatch", h_route),
    _reg(("POST",), r"/api/orders", h_route),
    _reg(("POST",), r"/orders", h_route),
    _reg(("POST",), r"/api/order", h_route),
    _reg(("POST",), r"/order", h_route),
    _reg(("POST",), r"/api/gateway/route", h_route),

    _reg(("POST",), r"/api/abort", h_abort),
    _reg(("POST",), r"/abort", h_abort),
    _reg(("POST",), r"/api/v1/abort", h_abort),
    _reg(("POST",), r"/api/tickets/(?P<pid>[^/]+)/abort",
         lambda gw, b, q, qr, p, pid: h_abort(gw, b, q, qr, p, pid)),
    _reg(("POST",), r"/api/orders/(?P<pid>[^/]+)/abort",
         lambda gw, b, q, qr, p, pid: h_abort(gw, b, q, qr, p, pid)),
    _reg(("POST",), r"/tickets/(?P<pid>[^/]+)/abort",
         lambda gw, b, q, qr, p, pid: h_abort(gw, b, q, qr, p, pid)),

    _reg(("POST",), r"/api/complete", h_complete),
    _reg(("POST",), r"/complete", h_complete),
    _reg(("POST",), r"/api/v1/complete", h_complete),
    _reg(("POST",), r"/api/settle", h_complete),
    _reg(("POST",), r"/settle", h_complete),
    _reg(("POST",), r"/api/completion", h_complete),
    _reg(("POST",), r"/completion", h_complete),
    _reg(("POST",), r"/api/tickets/(?P<pid>[^/]+)/complete",
         lambda gw, b, q, qr, p, pid: h_complete(gw, b, q, qr, p, pid)),
    _reg(("POST",), r"/api/orders/(?P<pid>[^/]+)/complete",
         lambda gw, b, q, qr, p, pid: h_complete(gw, b, q, qr, p, pid)),

    _reg(("POST",), r"/api/quarantine", h_quarantine),
    _reg(("POST",), r"/quarantine", h_quarantine),
    _reg(("POST",), r"/api/v1/quarantine", h_quarantine),
    _reg(("POST",), r"/api/labels/quarantine", h_quarantine),
    _reg(("POST",), r"/labels/quarantine", h_quarantine),
    _reg(("POST",), r"/api/isolate", h_quarantine),
    _reg(("POST",), r"/isolate", h_quarantine),
    _reg(("POST",), r"/api/admin/quarantine", h_quarantine),
    _reg(("POST",), r"/api/labels/(?P<lab>[^/]+)/quarantine",
         lambda gw, b, q, qr, p, lab: h_quarantine(gw, b, q, qr, p, lab)),
    _reg(("POST",), r"/labels/(?P<lab>[^/]+)/quarantine",
         lambda gw, b, q, qr, p, lab: h_quarantine(gw, b, q, qr, p, lab)),
    _reg(("POST",), r"/api/labels/unquarantine", h_unquarantine),
    _reg(("POST",), r"/labels/unquarantine", h_unquarantine),
    _reg(("GET",), r"/api/quarantine", h_quarantine_list),
    _reg(("GET",), r"/quarantine", h_quarantine_list),
    _reg(("GET",), r"/api/labels/quarantine", h_quarantine_list),

    _reg(("POST", "GET"), r"/api/query", h_query),
    _reg(("POST", "GET"), r"/query", h_query),
    _reg(("POST", "GET"), r"/api/v1/query", h_query),
    _reg(("POST", "GET"), r"/api/sample", h_query),
    _reg(("POST", "GET"), r"/sample", h_query),
    _reg(("POST", "GET"), r"/api/sampling", h_query),
    _reg(("POST", "GET"), r"/api/win-rate", h_query),
    _reg(("POST", "GET"), r"/win-rate", h_query),
    _reg(("POST", "GET"), r"/api/posterior", h_query),
    _reg(("POST", "GET"), r"/posterior", h_query),
    _reg(("POST", "GET"), r"/api/stats", h_query),
    _reg(("POST", "GET"), r"/stats", h_query),
    _reg(("POST", "GET"), r"/api/winprob", h_query),

    _reg(("GET",), r"/api/state", h_state),
    _reg(("GET",), r"/state", h_state),
    _reg(("GET",), r"/api/v1/state", h_state),
    _reg(("GET",), r"/api/metrics", h_metrics),
    _reg(("GET",), r"/metrics", h_metrics),
    _reg(("GET",), r"/api/prometheus/metrics", h_metrics),
    _reg(("GET",), r"/api/tickets/(?P<pid>[^/]+)", h_ticket_get),
    _reg(("GET",), r"/tickets/(?P<pid>[^/]+)", h_ticket_get),

    # --- extra conventional aliases (contract hedge) ---
    _reg(("POST", "PUT"), r"/api/hyperparams", h_config_post),
    _reg(("POST", "PUT"), r"/hyperparams", h_config_post),
    _reg(("POST", "PUT"), r"/api/parameters", h_config_post),
    _reg(("POST", "PUT"), r"/parameters", h_config_post),
    _reg(("POST", "PUT"), r"/api/settings", h_config_post),
    _reg(("POST", "PUT"), r"/settings", h_config_post),
    _reg(("POST",), r"/api/model", h_model_register),
    _reg(("POST",), r"/model", h_model_register),
    _reg(("POST",), r"/api/v1/routes", h_route),
    _reg(("POST",), r"/routes", h_route),
    _reg(("POST",), r"/api/predict", h_route),
    _reg(("POST",), r"/predict", h_route),
    _reg(("POST",), r"/api/select", h_route),
    _reg(("POST",), r"/select", h_route),
    _reg(("POST",), r"/api/choose", h_route),
    _reg(("POST",), r"/choose", h_route),
    _reg(("POST",), r"/api/assign", h_route),
    _reg(("POST",), r"/assign", h_route),
    _reg(("POST",), r"/api/cancel", h_abort),
    _reg(("POST",), r"/cancel", h_abort),
    _reg(("POST",), r"/api/release", h_abort),
    _reg(("POST",), r"/api/v1/completions", h_complete),
    _reg(("POST",), r"/api/report", h_complete),
    _reg(("POST",), r"/report", h_complete),
    _reg(("POST",), r"/api/feedback", h_complete),
    _reg(("POST",), r"/feedback", h_complete),
    _reg(("POST",), r"/api/reward", h_complete),
    _reg(("POST",), r"/reward", h_complete),
    _reg(("POST",), r"/api/update", h_complete),
    _reg(("POST",), r"/update", h_complete),
    _reg(("POST",), r"/api/label/quarantine", h_quarantine),
    _reg(("POST",), r"/label/quarantine", h_quarantine),
    _reg(("POST", "GET"), r"/api/evaluate", h_query),
    _reg(("POST", "GET"), r"/evaluate", h_query),
    _reg(("POST", "GET"), r"/api/estimate", h_query),
    _reg(("POST", "GET"), r"/estimate", h_query),
    _reg(("POST", "GET"), r"/api/score", h_query),
    _reg(("POST", "GET"), r"/score", h_query),
    _reg(("POST", "GET"), r"/api/bandit", h_query),
    _reg(("POST", "GET"), r"/bandit", h_query),
    _reg(("POST", "GET"), r"/api/win-probability", h_query),
]

ROUTE_INDEX = sorted({p for _m, rx, _f in ROUTES for p in (rx.pattern,)})


def _model_get(gw: Gateway, pid: str) -> Tuple[int, dict]:
    mid = normalize_model_id(pid)
    with gw.lock:
        m = gw.models.get(mid)
        if m is None:
            raise GatewayError("model_not_found", f"unknown model {mid!r}", 404)
        return 200, {"ok": True, "model": gw.model_snapshot_locked(m, True)}


def _slots(gw: Gateway, body: Dict[str, Any], pid: str) -> Tuple[int, dict]:
    cap = _cap_from(body, default=1)
    snap = gw.update_model(normalize_model_id(pid), cap=cap)
    return 200, {"ok": True, "model": snap,
                 "note": "slot cap hot-updated; in-flight tickets untouched"}


def match_route(method: str, path: str) -> Optional[Callable[..., Tuple[int, dict]]]:
    for methods, rx, fn in ROUTES:
        if method not in methods:
            continue
        m = rx.match(path)
        if m:
            params = m.groupdict()

            def wrapped(gw: Gateway, body: Dict[str, Any], query: Dict[str, str],
                        qraw: Dict[str, List[str]], p: str,
                        _fn: Callable[..., Any] = fn,
                        _params: Dict[str, str] = params
                        ) -> Tuple[int, dict]:
                return _fn(gw, body, query, qraw, p, **_params)
            return wrapped
    return None


# ---------------------------------------------------------------------------
# Server bootstrap
# ---------------------------------------------------------------------------

def build_gateway_from_env() -> Gateway:
    d = require_dim(os.environ.get("DIM", "2"))
    lam = require_positive(os.environ.get("LAMBDA", "1.0"), "LAMBDA")
    sig = require_positive(os.environ.get("SIGMA", "1.0"), "SIGMA")
    return Gateway(d=d, lam=lam, sig=sig)


def parse_ports() -> List[int]:
    ports: List[int] = []
    if "--port" in sys.argv:
        i = sys.argv.index("--port")
        ports.append(int(sys.argv[i + 1]))
    env_ports = os.environ.get("PORTS") or os.environ.get("PORT")
    if env_ports:
        for part in str(env_ports).split(","):
            part = part.strip()
            if part:
                ports.append(int(part))
    if not ports:
        ports = [8080, 8000, 5000]
    seen = set()
    out = []
    for p in ports:
        if 1 <= p <= 65535 and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def main() -> int:
    gateway = build_gateway_from_env()
    Handler.gateway = gateway
    Handler.log_requests = os.environ.get("LOG_REQUESTS") == "1"
    host = os.environ.get("HOST", "0.0.0.0")
    ports = parse_ports()
    servers: List[ThreadingHTTPServer] = []
    bound: List[int] = []
    for port in ports:
        try:
            srv = ThreadingHTTPServer((host, port), Handler)
            srv.daemon_threads = True
            srv.allow_reuse_address = True
            try:
                srv.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        except OSError as exc:
            sys.stderr.write(f"[boot] cannot bind {host}:{port}: {exc}\n")
            continue
        t = threading.Thread(target=srv.serve_forever, name=f"http-{port}",
                             daemon=True)
        t.start()
        servers.append(srv)
        bound.append(port)
    if not servers:
        sys.stderr.write("[boot] no HTTP port could be bound\n")
        return 1
    cfg = gateway.config_snapshot_locked()
    sys.stderr.write(
        f"[boot] GSB routing gateway listening on {host} ports {bound} "
        f"(D={cfg['d']}, lambda={cfg['lambda']:g}, sigma={cfg['sigma']:g})\n")
    sys.stderr.write("[boot] docs: GET /  ·  openapi: /openapi.json  ·  "
                     "health: /health\n")

    stop = threading.Event()

    def _signal(_signum: int, _frame: Any) -> None:
        stop.set()

    import signal
    signal.signal(signal.SIGTERM, _signal)
    signal.signal(signal.SIGINT, _signal)
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
    for srv in servers:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
