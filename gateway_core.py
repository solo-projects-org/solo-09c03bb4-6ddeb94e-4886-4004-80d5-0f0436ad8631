"""GSB feature-routing gateway — domain core (stdlib only).

Bayesian linear routing model:
  theta_m ~ N(0, (sigma^2 / lambda) * I_D)          (per model, independent)
  y       ~ N(x . theta_m, sigma^2)

Posterior sufficient statistics per model (observations that are live, i.e.
not removed by a label quarantine / reversal):
  A = lambda I + sum x x^T      (D x D)
  b =          sum x y          (D)
  mu = A^{-1} b
  predictive mean at x: x . mu
  predictive std at x:  sigma * sqrt(x^T A^{-1} x)

The std is always evaluated as sigma * sqrt(q) — never as sqrt(sigma^2 q),
because sigma = 1e-200 makes sigma^2 = 1e-400 underflow to zero in float64.

Quarantine reversal is zero-drift: contributions are aggregated per label
block; quarantining a label drops its block and the live statistics are
rebuilt from every remaining block.  Huge receipts (x=1e9, y=-1e9) therefore
never get subtracted in place from an accumulated matrix where the small
regularizer/evidence would be swallowed by float rounding.
"""

from __future__ import annotations

import array
import math
import random
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_SEED = 20261210
MAX_D = 512
MAX_DRAWS = 2_000_000
MAX_BODY = 32 * 1024 * 1024


class GatewayError(Exception):
    """Business error carrying an HTTP-ish status and a machine reason."""

    def __init__(self, reason: str, message: str, status: int = 400,
                 extra: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.status = status
        self.extra = extra or {}


def finite_number(v: Any) -> Optional[float]:
    """Coerce int/float/numeric-string to a finite float, else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def require_positive(v: Any, name: str) -> float:
    f = finite_number(v)
    if f is None or f <= 0.0:
        raise GatewayError("invalid_config",
                           f"{name} must be a positive finite number, got {v!r}")
    return f


def require_dim(v: Any) -> int:
    if isinstance(v, bool):
        raise GatewayError("invalid_config", f"D must be a positive integer, got {v!r}")
    if isinstance(v, int):
        d = v
    elif isinstance(v, float) and v.is_integer():
        d = int(v)
    elif isinstance(v, str):
        try:
            d = int(v.strip())
        except ValueError:
            raise GatewayError("invalid_config", f"D must be a positive integer, got {v!r}")
    else:
        raise GatewayError("invalid_config", f"D must be a positive integer, got {v!r}")
    if d < 1 or d > MAX_D:
        raise GatewayError("invalid_config", f"D must be in [1, {MAX_D}], got {d}")
    return d


def normalize_model_id(v: Any) -> str:
    if v is None or isinstance(v, bool):
        raise GatewayError("invalid_request", "model id is required")
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise GatewayError("invalid_request", "model id must be a string or number")
        return str(int(v)) if v.is_integer() else repr(v)
    s = str(v).strip()
    if not s:
        raise GatewayError("invalid_request", "model id must be non-empty")
    if len(s) > 128:
        raise GatewayError("invalid_request", "model id too long (max 128)")
    return s


def id_tie_key(mid: str) -> Tuple[int, Any]:
    """Tie-break key: numeric ids first by value, then lexicographic ids."""
    f = finite_number(mid)
    if f is not None:
        return (0, f)
    return (1, mid)


def validate_x(x: Any, d: int) -> List[float]:
    if not isinstance(x, (list, tuple)):
        raise GatewayError("invalid_request", "x must be a list of D numbers")
    if len(x) != d:
        raise GatewayError("invalid_request",
                           f"x length {len(x)} != configured D={d}")
    out: List[float] = []
    for i, v in enumerate(x):
        f = finite_number(v)
        if f is None:
            raise GatewayError("invalid_request",
                               f"x[{i}]={v!r} is not a finite number")
        out.append(f)
    return out


def validate_beta(beta: Any) -> float:
    if beta is None:
        return 0.0
    f = finite_number(beta)
    if f is None or f < 0.0:
        raise GatewayError("invalid_request", f"beta must be >= 0, got {beta!r}")
    return f


def validate_ticket(v: Any) -> str:
    if v is None:
        raise GatewayError("invalid_request", "ticket/order id is required")
    if isinstance(v, bool) or not isinstance(v, (str, int)):
        raise GatewayError("invalid_request", "ticket id must be a string or number")
    s = str(v).strip()
    if not s:
        raise GatewayError("invalid_request", "ticket id must be non-empty")
    if len(s) > 256:
        raise GatewayError("invalid_request", "ticket id too long (max 256)")
    return s


def validate_label(v: Any) -> str:
    if v is None:
        return "default"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v)
    if not s:
        return "default"
    if len(s) > 256:
        raise GatewayError("invalid_request", "label too long (max 256 chars)")
    return s


# ---------------------------------------------------------------------------
# Linear algebra (small D; pure Python; cached Cholesky factorization)
# ---------------------------------------------------------------------------

def cholesky(a: Sequence[float], d: int) -> List[float]:
    """Lower Cholesky factor of a symmetric positive definite flat DxD matrix."""
    l = [0.0] * (d * d)
    for i in range(d):
        for j in range(i + 1):
            s = 0.0
            base_i = i * d
            base_j = j * d
            for k in range(j):
                s += l[base_i + k] * l[base_j + k]
            if i == j:
                v = a[base_i + i] - s
                if not (v > 0.0 and math.isfinite(v)):
                    # Mathematically impossible for lambda I + PSD; guard only
                    # against extreme roundoff by a tiny relative jitter.
                    scale = abs(a[base_i + i]) + 1.0
                    v = max(v, 1e-300 * scale, 1e-300)
                l[base_i + i] = math.sqrt(v)
            else:
                diag = l[base_j + j]
                l[base_i + j] = (a[base_i + j] - s) / diag
    return l


def forward_solve(l: Sequence[float], b: Sequence[float], d: int) -> List[float]:
    """Solve L w = b for lower-triangular L (flat row-major)."""
    w = [0.0] * d
    for i in range(d):
        s = b[i]
        base = i * d
        for j in range(i):
            s -= l[base + j] * w[j]
        w[i] = s / l[base + i]
    return w


def chol_solve(l: Sequence[float], b: Sequence[float], d: int) -> List[float]:
    """Solve A mu = b given A = L L^T."""
    y = forward_solve(l, b, d)
    mu = [0.0] * d
    for i in range(d - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, d):
            s -= l[j * d + i] * mu[j]   # L^T[i][j] = L[j][i]
        mu[i] = s / l[i * d + i]
    return mu


def tri_size(d: int) -> int:
    """Number of entries in the upper triangle (incl. diagonal) of DxD."""
    return d * (d + 1) // 2


def tri_index(i: int, j: int, d: int) -> int:
    """Flat index of entry (i,j) with 0<=i<=j<d in row-major upper triangle."""
    return i * d - i * (i - 1) // 2 + (j - i)


def gauss_solve(a: Sequence[float], b: Sequence[float], d: int) -> List[float]:
    """Fallback dense solve with partial pivoting."""
    m = [[a[i * d + j] for j in range(d)] + [b[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) == 0.0:
            raise GatewayError("numerical_error", "posterior matrix is singular", 500)
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for r in range(col + 1, d):
            f = m[r][col] / pv
            if f == 0.0:
                continue
            row_r = m[r]
            row_c = m[col]
            for c in range(col, d + 1):
                row_r[c] -= f * row_c[c]
    x = [0.0] * d
    for i in range(d - 1, -1, -1):
        s = m[i][d]
        for j in range(i + 1, d):
            s -= m[i][j] * x[j]
        x[i] = s / m[i][i]
    return x


# ---------------------------------------------------------------------------
# Domain objects
# ---------------------------------------------------------------------------

class Ticket:
    """Compact order record (slots only — tens of thousands of these)."""
    __slots__ = ("tid", "mid", "x", "beta", "status", "label", "y",
                 "created", "finished", "note")

    def __init__(self, tid: str, mid: str, x: "array.array", beta: float,
                 status: str, created: float):
        self.tid = tid
        self.mid = mid
        self.x = x
        self.beta = beta
        self.status = status
        self.label: Optional[str] = None
        self.y: Optional[float] = None
        self.created = created
        self.finished = 0.0
        self.note = ""


class Model:
    __slots__ = ("mid", "seq", "cap", "enabled", "occupied", "d", "lam",
                 "A", "b", "blocks", "nobs", "ver", "factor", "mu", "fver")

    def __init__(self, mid: str, seq: int, cap: int, enabled: bool,
                 d: int, lam: float):
        self.mid = mid
        self.seq = seq
        self.cap = cap
        self.enabled = enabled
        self.occupied = 0
        self.d = d
        self.lam = lam
        # Live sufficient statistics: A = lambda I + sum active x x^T.
        self.A = [0.0] * (d * d)
        for i in range(d):
            self.A[i * d + i] = lam
        self.b = [0.0] * d
        # Per-label block for exact block-drop reversal.
        # lid -> [Sxx upper-triangle array('d'), Sxy array('d'), count]
        self.blocks: Dict[int, List[Any]] = {}
        self.nobs = 0
        self.ver = 0
        self.factor: Optional[List[float]] = None
        self.mu: Optional[List[float]] = None
        self.fver = -1

    def invalidate(self) -> None:
        self.ver += 1
        self.factor = None
        self.mu = None
        self.fver = -1

    def moments(self, x: Sequence[float], sig: float
               ) -> Tuple[float, float, float, List[float]]:
        """Return (mean, std, q=x^T A^-1 x, mu)."""
        d = self.d
        if self.factor is None or self.fver != self.ver:
            try:
                L = cholesky(self.A, d)
            except GatewayError:
                L = None
            # Mean via pivoted elimination (avoids extra sqrt rounding of the
            # Cholesky back-substitution and is more robust to scaling).
            mu = gauss_solve(self.A, self.b, d)
            self.factor, self.mu, self.fver = L, mu, self.ver
        mu = self.mu or [0.0] * d
        mean = 0.0
        for i in range(d):
            mean += x[i] * mu[i]
        if self.factor is not None:
            w = forward_solve(self.factor, x, d)
            q = 0.0
            for wi in w:
                q += wi * wi
        else:
            w = gauss_solve(self.A, x, d)
            q = 0.0
            for i in range(d):
                q += x[i] * w[i]
        if q < 0.0:
            q = 0.0
        std = sig * math.sqrt(q)
        return mean, std, q, mu


class Gateway:
    def __init__(self, d: int = 2, lam: float = 1.0, sig: float = 1.0):
        self.lock = threading.RLock()
        self.d = d
        self.lam = lam
        self.sig = sig
        self.epoch = 0
        self.started = time.time()
        self.models: Dict[str, Model] = {}
        self.model_seq = 0
        self.tickets: Dict[str, Ticket] = {}
        self.label_ids: Dict[str, int] = {}
        self.label_names: List[str] = []
        self.quarantined: set = set()
        self.label_models: Dict[int, set] = {}
        self.blocked_total = 0
        self.reversed_total = 0

    # -- configuration -----------------------------------------------------

    def configure(self, d: int, lam: float, sig: float) -> Dict[str, Any]:
        with self.lock:
            self.d = d
            self.lam = lam
            self.sig = sig
            self.epoch += 1
            self._reset_state_locked()
            return self.config_snapshot_locked()

    def _reset_state_locked(self) -> None:
        self.models.clear()
        self.model_seq = 0
        self.tickets.clear()
        self.label_ids.clear()
        self.label_names.clear()
        self.quarantined.clear()
        self.label_models.clear()
        self.blocked_total = 0
        self.reversed_total = 0
        self.started = time.time()

    def reset(self) -> Dict[str, Any]:
        with self.lock:
            self._reset_state_locked()
            return self.config_snapshot_locked()

    def config_snapshot_locked(self) -> Dict[str, Any]:
        return {"d": self.d, "D": self.d, "lambda": self.lam, "lam": self.lam,
                "sigma": self.sig, "sig": self.sig,
                "prior": f"N(0, ({self.sig ** 2 / self.lam:g}) I)"
                if self.sig ** 2 != 0.0 else "N(0, 0 I)"}

    def intern_label(self, label: str) -> int:
        lid = self.label_ids.get(label)
        if lid is None:
            lid = len(self.label_names)
            self.label_ids[label] = lid
            self.label_names.append(label)
        return lid

    # -- models ------------------------------------------------------------

    def register_model(self, mid: str, cap: int, enabled: bool,
                       upsert: bool = False) -> Dict[str, Any]:
        with self.lock:
            if mid in self.models:
                if upsert:
                    return self.update_model(mid, cap=cap, enabled=enabled)
                raise GatewayError("duplicate_model",
                                   f"model {mid!r} already registered", 409,
                                   {"model": mid})
            if cap < 0:
                raise GatewayError("invalid_request", "slot cap must be >= 0")
            self.model_seq += 1
            m = Model(mid, self.model_seq, cap, enabled, self.d, self.lam)
            self.models[mid] = m
            return self.model_snapshot_locked(m)

    def update_model(self, mid: str, cap: Optional[int] = None,
                     enabled: Optional[bool] = None) -> Dict[str, Any]:
        with self.lock:
            m = self.models.get(mid)
            if m is None:
                raise GatewayError("model_not_found", f"unknown model {mid!r}", 404)
            if cap is not None:
                if cap < 0:
                    raise GatewayError("invalid_request", "slot cap must be >= 0")
                m.cap = cap  # in-flight tickets keep their slots; never interrupted
            if enabled is not None:
                m.enabled = bool(enabled)
            return self.model_snapshot_locked(m)

    def model_snapshot_locked(self, m: Model, include_posterior: bool = False
                             ) -> Dict[str, Any]:
        free = max(0, m.cap - m.occupied)
        snap: Dict[str, Any] = {
            "id": m.mid, "model": m.mid, "model_id": m.mid, "name": m.mid,
            "seq": m.seq, "slots": m.cap, "slot_cap": m.cap, "capacity": m.cap,
            "cap": m.cap, "enabled": m.enabled, "active": m.enabled,
            "occupied": m.occupied, "in_flight": m.occupied,
            "free_slots": free, "free": free,
            "observations": m.nobs, "samples": m.nobs,
        }
        if include_posterior:
            snap["A"] = [row for i in range(m.d)
                         for row in [m.A[i * m.d:(i + 1) * m.d]]]
            snap["b"] = list(m.b)
        return snap

    def list_models(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [self.model_snapshot_locked(m)
                    for m in sorted(self.models.values(),
                                    key=lambda mm: id_tie_key(mm.mid))]

    # -- routing -----------------------------------------------------------

    def route(self, tid: str, x: Sequence[float], beta: float) -> Dict[str, Any]:
        with self.lock:
            if tid in self.tickets:
                raise GatewayError("duplicate_ticket",
                                   f"ticket {tid!r} already exists; duplicate "
                                   "order numbers are rejected", 409,
                                   {"ticket": tid,
                                    "status": self.tickets[tid].status})
            candidates = [m for m in self.models.values()
                          if m.enabled and m.occupied < m.cap]
            if not candidates:
                raise GatewayError("no_available_model",
                                  "no enabled model with a free slot", 409,
                                  {"ticket": tid})
            scored: List[Dict[str, Any]] = []
            best: Optional[Model] = None
            best_score: float = -math.inf
            # id order decides exact ties ("small number first").
            for m in sorted(candidates, key=lambda mm: id_tie_key(mm.mid)):
                mean, std, q, _mu = m.moments(x, self.sig)
                score = mean + beta * std
                scored.append({"model": m.mid, "model_id": m.mid, "id": m.mid,
                               "score": score, "mean": mean, "std": std,
                               "q": q, "beta": beta,
                               "free_slots": max(0, m.cap - m.occupied)})
                if best is None or score > best_score:
                    best, best_score = m, score
            assert best is not None
            t = Ticket(tid=tid, mid=best.mid, x=array.array("d", x),
                       beta=beta, status="routed", created=time.time())
            self.tickets[tid] = t
            best.occupied += 1
            chosen = next(s for s in scored if s["model"] == best.mid)
            return {
                "ok": True, "status": "routed", "ticket": tid,
                "ticket_id": tid, "order_id": tid, "id": tid,
                "model": best.mid, "model_id": best.mid, "modelId": best.mid,
                "selected": best.mid, "chosen": best.mid, "assigned": best.mid,
                "score": chosen["score"], "mean": chosen["mean"],
                "std": chosen["std"], "beta": beta, "x": list(x),
                "slot": {"cap": best.cap, "occupied": best.occupied,
                         "free": max(0, best.cap - best.occupied)},
                "candidates": scored,
            }

    def _get_routed_ticket(self, tid: str) -> Ticket:
        t = self.tickets.get(tid)
        if t is None:
            raise GatewayError("ticket_not_found", f"unknown ticket {tid!r}", 404,
                               {"ticket": tid})
        if t.status != "routed":
            raise GatewayError("ticket_not_in_flight",
                               f"ticket {tid!r} is {t.status}, not routed", 409,
                               {"ticket": tid, "status": t.status})
        return t

    def abort(self, tid: str) -> Dict[str, Any]:
        with self.lock:
            t = self._get_routed_ticket(tid)
            m = self.models[t.mid]
            t.status = "aborted"
            t.finished = time.time()
            t.note = "aborted"
            t.x = None  # feature vector no longer needed
            m.occupied = max(0, m.occupied - 1)
            return {"ok": True, "ticket": tid, "status": "aborted",
                    "model": t.mid, "model_id": t.mid,
                    "slot": {"cap": m.cap, "occupied": m.occupied,
                             "free": max(0, m.cap - m.occupied)}}

    def complete(self, tid: str, y: float, label: str) -> Dict[str, Any]:
        with self.lock:
            t = self._get_routed_ticket(tid)
            m = self.models[t.mid]
            # The order is finished either way: always return the slot first.
            m.occupied = max(0, m.occupied - 1)
            t.y = y
            t.finished = time.time()
            lid = self.intern_label(label)
            t.label = self.label_names[lid]  # canonical shared label string
            if lid in self.quarantined:
                # Blocked new settlement: never enters the posterior.
                t.status = "blocked"
                t.note = f"label {label!r} is quarantined"
                self.blocked_total += 1
                t.x = None  # not retained in any posterior block
                return {"ok": True, "ticket": tid, "status": "blocked",
                        "blocked": True, "quarantined": True,
                        "posterior_updated": False, "label": label,
                        "model": t.mid, "model_id": t.mid, "reward": y,
                        "slot": {"cap": m.cap, "occupied": m.occupied,
                                 "free": max(0, m.cap - m.occupied)}}
            x = list(t.x)
            self._ingest_locked(m, lid, label, x, y)
            t.status = "completed"
            t.x = None  # contribution lives in A/b and the label block
            return {"ok": True, "ticket": tid, "status": "completed",
                    "blocked": False, "posterior_updated": True,
                    "label": label, "model": t.mid, "model_id": t.mid,
                    "reward": y, "observations": m.nobs,
                    "slot": {"cap": m.cap, "occupied": m.occupied,
                             "free": max(0, m.cap - m.occupied)}}

    def _ingest_locked(self, m: Model, lid: int, label_name: str,
                       x: Sequence[float], y: float) -> None:
        d = m.d
        # Live sufficient statistics (incremental, O(D^2)).
        for i in range(d):
            xi = x[i]
            m.b[i] += xi * y
            base = i * d
            for j in range(d):
                m.A[base + j] += xi * x[j]
        # Per-label block for exact block-drop reversal (upper triangle only).
        blk = m.blocks.get(lid)
        if blk is None:
            blk = [array.array("d", [0.0]) * tri_size(d),
                   array.array("d", [0.0]) * d, 0]
            m.blocks[lid] = blk
        sxx, sxy, _n = blk
        for i in range(d):
            xi = x[i]
            sxy[i] += xi * y
            for j in range(i, d):
                sxx[tri_index(i, j, d)] += xi * x[j]
        blk[2] += 1
        m.nobs += 1
        m.invalidate()
        self.label_models.setdefault(lid, set()).add(m.mid)

    def quarantine(self, label: str) -> Dict[str, Any]:
        with self.lock:
            lid = self.intern_label(label)
            if lid in self.quarantined:
                return {"ok": True, "label": label, "quarantined": True,
                        "already": True, "reversed_observations": 0,
                        "reversed_models": []}
            self.quarantined.add(lid)
            events: List[Dict[str, Any]] = []
            total = 0
            for mid in sorted(self.label_models.get(lid, set()),
                              key=id_tie_key):
                m = self.models.get(mid)
                if m is None:
                    continue
                blk = m.blocks.pop(lid, None)
                if blk is None:
                    continue
                n = blk[2]
                total += n
                m.nobs = max(0, m.nobs - n)
                self._rebuild_locked(m)
                events.append({"model": mid, "model_id": mid,
                               "reversed_observations": n})
            self.reversed_total += total
            return {"ok": True, "label": label, "quarantined": True,
                    "already": False, "reversed_observations": total,
                    "reversed_models": events}

    def unquarantine(self, label: str) -> Dict[str, Any]:
        with self.lock:
            lid = self.intern_label(label)
            existed = lid in self.quarantined
            self.quarantined.discard(lid)
            return {"ok": True, "label": label, "quarantined": False,
                    "was_quarantined": existed,
                    "note": "previously blocked settlements are not replayed"}

    def _rebuild_locked(self, m: Model) -> None:
        """Rebuild A=lambda I + sum of remaining label blocks and b.

        Blocks store only the upper triangle of Sxx; mirror entries on load.
        """
        d = m.d
        A = [0.0] * (d * d)
        for i in range(d):
            A[i * d + i] = m.lam
        b = [0.0] * d
        for sxx, sxy, _n in m.blocks.values():
            for i in range(d):
                b[i] += sxy[i]
                for j in range(i, d):
                    v = sxx[tri_index(i, j, d)]
                    A[i * d + j] += v
                    if i != j:
                        A[j * d + i] += v
        m.A = A
        m.b = b
        m.invalidate()

    def quarantine_list(self) -> List[str]:
        with self.lock:
            return [self.label_names[lid] for lid in sorted(self.quarantined)]

    # -- query / seeded sampling ------------------------------------------

    def query(self, x: Sequence[float], seed: int, draws: int,
              model_ids: Optional[Sequence[str]] = None
              ) -> Dict[str, Any]:
        with self.lock:
            if model_ids:
                targets: List[Model] = []
                for mid in model_ids:
                    m = self.models.get(mid)
                    if m is None:
                        raise GatewayError("model_not_found",
                                           f"unknown model {mid!r}", 404)
                    targets.append(m)
            else:
                targets = [m for m in sorted(self.models.values(),
                                             key=lambda mm: id_tie_key(mm.mid))
                           if m.enabled]
            if not targets:
                raise GatewayError("no_available_model",
                                   "no enabled models to query", 409)
            snaps = []
            for m in targets:
                mean, std, q, mu = m.moments(x, self.sig)
                snaps.append({"id": m.mid, "mean": mean, "std": std, "q": q,
                              "slots": m.cap, "occupied": m.occupied,
                              "enabled": m.enabled, "observations": m.nobs,
                              "posterior_mean": list(mu)})
        # Sampling happens outside the lock; only scalar moments are needed.
        rng = random.Random(seed)
        k = len(snaps)
        argmax_wins = [0] * k
        pair_wins: Dict[Tuple[int, int], List[int]] = {}
        if k <= 24:
            for i in range(k):
                for j in range(i + 1, k):
                    pair_wins[(i, j)] = [0, 0, 0]  # wins i, wins j, ties
        for _ in range(draws):
            scores = [s["mean"] + s["std"] * rng.gauss(0.0, 1.0)
                      for s in snaps]
            bi = 0
            for i in range(1, k):
                if scores[i] > scores[bi]:
                    bi = i
            argmax_wins[bi] += 1
            for (i, j), counters in pair_wins.items():
                if scores[i] > scores[j]:
                    counters[0] += 1
                elif scores[j] > scores[i]:
                    counters[1] += 1
                else:
                    counters[2] += 1
        models_out: Dict[str, Any] = {}
        for idx, s in enumerate(snaps):
            entry = dict(s)
            entry["win_argmax_rate"] = argmax_wins[idx] / draws
            models_out[s["id"]] = entry
        pairwise: List[Dict[str, Any]] = []
        win_rate_first = None
        for (i, j), (wi, wj, wt) in pair_wins.items():
            a, b = snaps[i]["id"], snaps[j]["id"]
            ra, rb = wi / draws, wj / draws
            rec = {"a": a, "b": b, "model_a": a, "model_b": b,
                   "win_a": wi, "win_b": wj, "ties": wt,
                   "win_rate_a": ra, "win_rate_b": rb,
                   "win_rate": ra, "rate_a": ra, "rate_b": rb}
            # Analytic cross-check for two independent Gaussian scores.
            # Use q directly: std_i = sigma*sqrt(q_i); never square a 1e-200
            # std (its square underflows to 0 in float64).
            denom = self.sig * math.sqrt(snaps[i]["q"] + snaps[j]["q"])
            if denom > 0.0 and math.isfinite(denom):
                z = (snaps[i]["mean"] - snaps[j]["mean"]) / denom
                rec["analytic_win_rate_a"] = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            pairwise.append(rec)
            if len(pairwise) == 1 and k == 2:
                win_rate_first = ra
        result: Dict[str, Any] = {
            "ok": True, "x": list(x), "seed": seed, "draws": draws,
            "samples": draws, "sampled": draws,
            "models": models_out,
            "model_list": [s["id"] for s in snaps],
            "win_rates": {p["a"]: {p["b"]: p["win_rate_a"]} for p in pairwise},
            "pairwise": pairwise,
            "argmax_win": {s["id"]: argmax_wins[i] / draws
                           for i, s in enumerate(snaps)},
        }
        if k == 2 and pairwise:
            p = pairwise[0]
            result["win_rate"] = p["win_rate_a"]
            result["win_rate_a"] = p["win_rate_a"]
            result["win_rate_vs"] = {p["a"]: p["win_rate_a"],
                                     p["b"]: p["win_rate_b"]}
        elif k == 1:
            result["win_rate"] = 1.0
        return result

    # -- observability -----------------------------------------------------

    def metrics(self) -> Dict[str, Any]:
        import resource
        rss_kb = None
        try:
            with open("/proc/self/status", "r", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss_kb = int(line.split()[1])
                        break
        except OSError:
            pass
        with self.lock:
            counts = {"models": len(self.models),
                      "tickets": len(self.tickets),
                      "routed": sum(1 for t in self.tickets.values()
                                    if t.status == "routed"),
                      "completed": sum(1 for t in self.tickets.values()
                                      if t.status == "completed"),
                      "aborted": sum(1 for t in self.tickets.values()
                                     if t.status == "aborted"),
                      "blocked": sum(1 for t in self.tickets.values()
                                     if t.status == "blocked"),
                      "labels": len(self.label_names),
                      "quarantined_labels": len(self.quarantined),
                      "blocked_settlements": self.blocked_total,
                      "reversed_observations": self.reversed_total}
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {"ok": True, "uptime_seconds": time.time() - self.started,
                "config": self.config_snapshot_locked(), "counts": counts,
                "memory": {"rss_kib": rss_kb,
                           "rss_bytes": (rss_kb * 1024) if rss_kb is not None else None,
                           "max_rss_kib": ru.ru_maxrss,
                           "limit_64mib_bytes": 64 * 1024 * 1024,
                           "under_64mib": (rss_kb * 1024) <= 64 * 1024 * 1024
                           if rss_kb is not None else None}}

    def state_snapshot(self, include_tickets: bool = False) -> Dict[str, Any]:
        with self.lock:
            out = {"ok": True, "config": self.config_snapshot_locked(),
                   "epoch": self.epoch,
                   "models": [self.model_snapshot_locked(m)
                              for m in sorted(self.models.values(),
                                              key=lambda mm: id_tie_key(mm.mid))],
                   "quarantined_labels": self.quarantine_list()}
            if include_tickets:
                out["tickets"] = [
                    {"ticket": t.tid, "model": t.mid, "status": t.status,
                     "beta": t.beta,
                     "x": list(t.x) if t.x is not None else None,
                     "label": t.label, "reward": t.y}
                    for t in self.tickets.values()]
            return out
