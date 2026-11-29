"""
CYBER-14 Streaming Detection & Mitigation Service (v3).
Uses FastAPI + scikit-learn + numpy + joblib (no pandas dependency).
"""

import hashlib
import json
import os
import sqlite3
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from joblib import load

try:
    from src.features import (
        FEATURE_COLUMNS,
        compute_features_from_history,
        features_dict_to_array,
        is_flash_crowd_signature,
        o2_reference_classify,
    )
except ImportError:
    from features import (
        FEATURE_COLUMNS,
        compute_features_from_history,
        features_dict_to_array,
        is_flash_crowd_signature,
        o2_reference_classify,
    )

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = BASE_DIR / "models" / "ddos_model_v3.joblib"
DB_PATH = DATA_DIR / "traffic_v3.db"

CONFIDENCE_THRESHOLD = float(os.getenv("DDOS_CONFIDENCE_THRESHOLD", "0.70"))
BLOCK_DURATION_SECONDS = int(os.getenv("DDOS_BLOCK_DURATION_SECONDS", "30"))
LATENCY_BUDGET_MS = float(os.getenv("DDOS_LATENCY_BUDGET_MS", "50.0"))
ADMIN_TOKEN = os.getenv("CYBER14_ADMIN_TOKEN", "cyber14-lab-admin-token")

app = FastAPI(title="CYBER-14 DDoS Detection & Mitigation System (v3)")
state_lock = threading.Lock()

model = None
model_version = "fallback-o2"
model_error: Optional[str] = None

try:
    loaded = load(str(MODEL_PATH))
    if isinstance(loaded, dict) and "model" in loaded:
        model = loaded["model"]
        model_version = loaded.get("model_version", "3.0.0")
    else:
        model = loaded
        model_version = "legacy-estimator"
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
except (ImportError, OSError, ValueError) as exc:
    model_error = f"{type(exc).__name__}: {exc}"

request_history = defaultdict(lambda: deque(maxlen=2000))
global_request_history = deque(maxlen=15000)
blocked_ips_memory: Dict[str, Dict[str, Any]] = {}
latency_samples_ms = deque(maxlen=500)

system_state: Dict[str, Any] = {
    "mode": "NORMAL" if model is not None else "DEGRADED_SAFE",
    "degraded_reason": None if model is not None else f"ML model unavailable: {model_error}",
    "degraded_since": None if model is not None else datetime.now().isoformat(),
    "last_recovery_time_ms": None,
    "consecutive_slow_count": 0,
    "last_audit_hash": "GENESIS",
}


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with state_lock:
        conn = _get_conn()
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ip TEXT, path TEXT, payload_bytes INTEGER, syn_flag REAL, timestamp TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ip TEXT, path TEXT, attack_type TEXT, confidence REAL, action TEXT,
                requests_last_10s REAL, requests_per_second REAL, mean_interarrival_seconds REAL,
                unique_paths_last_10s REAL, active_source_ips_last_10s REAL,
                source_ip_entropy REAL, destination_path_entropy REAL, top_ip_traffic_share REAL,
                latency_ms REAL, system_mode TEXT, http_status INTEGER, timestamp TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS blocked_ips (
                ip TEXT PRIMARY KEY, attack_type TEXT, blocked_until TEXT,
                reason TEXT, blocked_at TEXT, status TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT, severity TEXT, ip TEXT, details TEXT,
                prev_hash TEXT, record_hash TEXT, timestamp TEXT
            )
        """)
        cur.execute("SELECT record_hash FROM audit_events ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        if row:
            system_state["last_audit_hash"] = row["record_hash"]
        conn.commit()
        conn.close()


def append_audit_event(
    event_type: str, severity: str, ip: Optional[str], details: Dict[str, Any], now: Optional[datetime] = None
) -> str:
    ts = (now or datetime.now()).isoformat()
    payload = json.dumps(details, sort_keys=True)
    with state_lock:
        prev_hash = system_state["last_audit_hash"]
        digest_input = f"{prev_hash}|{event_type}|{severity}|{ip}|{payload}|{ts}"
        record_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()
        conn = _get_conn()
        conn.execute(
            "INSERT INTO audit_events (event_type, severity, ip, details, prev_hash, record_hash, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (event_type, severity, ip, payload, prev_hash, record_hash, ts),
        )
        conn.commit()
        conn.close()
        system_state["last_audit_hash"] = record_hash
        return record_hash


def load_active_blocks() -> None:
    now = datetime.now()
    with state_lock:
        conn = _get_conn()
        cur = conn.cursor()
        cur.execute("SELECT ip, attack_type, blocked_until, reason, status FROM blocked_ips")
        for row in cur.fetchall():
            blocked_until = datetime.fromisoformat(row["blocked_until"])
            if row["status"] == "ACTIVE" and blocked_until > now:
                blocked_ips_memory[row["ip"]] = {
                    "blocked_until": blocked_until, "attack_type": row["attack_type"], "reason": row["reason"]
                }
            elif row["status"] == "ACTIVE" and blocked_until <= now:
                cur.execute("UPDATE blocked_ips SET status='EXPIRED' WHERE ip=?", (row["ip"],))
        conn.commit()
        conn.close()


init_db()
load_active_blocks()


def check_block(ip: str, now: datetime) -> Optional[Dict[str, Any]]:
    with state_lock:
        entry = blocked_ips_memory.get(ip)
        if entry is None:
            return None
        if now >= entry["blocked_until"]:
            del blocked_ips_memory[ip]
            conn = _get_conn()
            conn.execute("UPDATE blocked_ips SET status='EXPIRED' WHERE ip=?", (ip,))
            conn.commit()
            conn.close()
            return None
        return entry


def save_block(ip: str, attack_type: str, blocked_until: datetime, reason: str, now: datetime) -> None:
    with state_lock:
        blocked_ips_memory[ip] = {"blocked_until": blocked_until, "attack_type": attack_type, "reason": reason}
        conn = _get_conn()
        conn.execute(
            """
            INSERT INTO blocked_ips (ip, attack_type, blocked_until, reason, blocked_at, status)
            VALUES (?, ?, ?, ?, ?, 'ACTIVE')
            ON CONFLICT(ip) DO UPDATE SET
                attack_type=excluded.attack_type, blocked_until=excluded.blocked_until,
                reason=excluded.reason, blocked_at=excluded.blocked_at, status='ACTIVE'
            """,
            (ip, attack_type, blocked_until.isoformat(), reason, now.isoformat()),
        )
        conn.commit()
        conn.close()


def revoke_block(ip: str, now: datetime) -> bool:
    with state_lock:
        existed_mem = ip in blocked_ips_memory
        if existed_mem:
            del blocked_ips_memory[ip]
        conn = _get_conn()
        cur = conn.cursor()
        cur.execute("UPDATE blocked_ips SET status='REVOKED', blocked_until=? WHERE ip=? AND status='ACTIVE'", (now.isoformat(), ip))
        existed_db = cur.rowcount > 0
        conn.commit()
        conn.close()
        return existed_mem or existed_db


def log_detection(
    ip: str, path: str, attack_type: str, confidence: Optional[float], action: str,
    feats: Optional[Dict[str, float]], latency_ms: float, now: datetime, http_status: int,
) -> None:
    with state_lock:
        conn = _get_conn()
        conn.execute(
            """
            INSERT INTO detections (
                ip, path, attack_type, confidence, action,
                requests_last_10s, requests_per_second, mean_interarrival_seconds,
                unique_paths_last_10s, active_source_ips_last_10s,
                source_ip_entropy, destination_path_entropy, top_ip_traffic_share,
                latency_ms, system_mode, http_status, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ip, path, attack_type, confidence, action,
                feats["requests_last_10s"] if feats else None,
                feats["requests_per_second"] if feats else None,
                feats["mean_interarrival_seconds"] if feats else None,
                feats["unique_paths_last_10s"] if feats else None,
                feats["active_source_ips_last_10s"] if feats else None,
                feats["source_ip_entropy"] if feats else None,
                feats["destination_path_entropy"] if feats else None,
                feats["top_ip_traffic_share"] if feats else None,
                round(latency_ms, 4), system_state["mode"], http_status, now.isoformat(),
            ),
        )
        conn.commit()
        conn.close()


def enter_degraded_mode(reason: str, ip: Optional[str] = None) -> None:
    if system_state["mode"] != "DEGRADED_SAFE":
        system_state["mode"] = "DEGRADED_SAFE"
        system_state["degraded_reason"] = reason
        system_state["degraded_since"] = datetime.now().isoformat()
        append_audit_event("DEGRADED_MODE_ENTERED", "WARN", ip, {"reason": reason})


def predict_request(feats: Dict[str, float]) -> Tuple[str, float, float]:
    if system_state["mode"] == "DEGRADED_SAFE" or model is None:
        o2_label, o2_conf, _ = o2_reference_classify(feats)
        mapped = "HTTP_FLOOD" if o2_label == "DDOS" else o2_label
        attack_prob = 0.0 if mapped in ("BENIGN", "FLASH_CROWD") else o2_conf
        return mapped, o2_conf, attack_prob

    X = features_dict_to_array(feats)
    probs = model.predict_proba(X)[0]
    classes = [str(c) for c in model.classes_]
    best_idx = int(np.argmax(probs))
    attack_type = classes[best_idx]
    confidence = float(probs[best_idx])

    safe_prob = sum(float(probs[i]) for i, c in enumerate(classes) if c in ("BENIGN", "FLASH_CROWD"))
    attack_prob = max(0.0, 1.0 - safe_prob)

    if attack_type in ("BENIGN", "FLASH_CROWD") and attack_prob >= CONFIDENCE_THRESHOLD:
        atk_indices = [i for i, c in enumerate(classes) if c not in ("BENIGN", "FLASH_CROWD")]
        top_atk_idx = max(atk_indices, key=lambda i: float(probs[i]))
        attack_type = classes[top_atk_idx]
        confidence = float(probs[top_atk_idx])

    if attack_prob < 0.55 and feats["requests_per_second"] >= 4.0 and not is_flash_crowd_signature(feats):
        return "UNKNOWN_ANOMALY", confidence, max(attack_prob, 0.75)
    return attack_type, confidence, attack_prob


def verify_admin_token(x_admin_token: Optional[str], ip: str, endpoint: str) -> None:
    if not x_admin_token or x_admin_token != ADMIN_TOKEN:
        append_audit_event(
            "NT4_UNAUTHORISED_ADMIN_ACCESS", "CRITICAL", ip,
            {"endpoint": endpoint, "token_present": bool(x_admin_token)},
        )
        raise HTTPException(status_code=403, detail="Forbidden: valid X-Admin-Token required for control operations.")


def _process_protected_request(request: Request) -> Dict[str, Any]:
    t_start = time.perf_counter()
    now = datetime.now()
    ip = request.client.host if request.client else "unknown"
    path = request.url.path

    xff = request.headers.get("x-forwarded-for")
    if xff and xff.split(",")[0].strip() != ip:
        append_audit_event(
            "NT4_SPOOFED_HEADER_IGNORED", "WARN", ip,
            {"x_forwarded_for": xff, "actual_client_ip": ip, "path": path}, now=now,
        )

    active_block = check_block(ip, now)
    if active_block is not None:
        remaining = max(0.0, (active_block["blocked_until"] - now).total_seconds())
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        latency_samples_ms.append(latency_ms)
        log_detection(ip, path, active_block["attack_type"], None, "REJECTED_429", None, latency_ms, now, http_status=429)
        raise HTTPException(
            status_code=429,
            detail={"message": "Too many requests. Mitigation active.", "attack_type": active_block["attack_type"], "retry_after_seconds": round(remaining, 1)},
        )

    try:
        payload_bytes = int(request.headers.get("content-length") or len(request.url.query) + 280)
    except ValueError:
        payload_bytes = 280

    syn_flag = 1.0 if request.headers.get("x-sim-syn-flag") == "1" else 0.0
    if "x-sim-payload-bytes" in request.headers:
        try:
            payload_bytes = max(40, min(1500, int(request.headers["x-sim-payload-bytes"])))
        except ValueError:
            pass

    with state_lock:
        conn = _get_conn()
        conn.execute(
            "INSERT INTO requests (ip, path, payload_bytes, syn_flag, timestamp) VALUES (?, ?, ?, ?, ?)",
            (ip, path, payload_bytes, syn_flag, now.isoformat()),
        )
        conn.commit()
        conn.close()
        request_history[ip].append((now, path, payload_bytes, syn_flag))
        global_request_history.append((now, ip, path, payload_bytes, syn_flag))

    feats = compute_features_from_history(request_history[ip], global_request_history, now)
    attack_type, confidence, attack_prob = predict_request(feats)

    flash_crowd_safe = is_flash_crowd_signature(feats)
    if attack_type in ("BENIGN", "FLASH_CROWD") and attack_prob < CONFIDENCE_THRESHOLD:
        action = "ALLOW"
    elif flash_crowd_safe:
        action = "FLASH_CROWD_ALLOW"
        append_audit_event(
            "NT1_FLASH_CROWD_CONTAINED", "INFO", ip,
            {"original_prediction": attack_type, "confidence": round(confidence, 3), "entropy": round(feats["source_ip_entropy"], 3)},
            now=now,
        )
        attack_type = "FLASH_CROWD"
    elif attack_prob >= CONFIDENCE_THRESHOLD or attack_type == "UNKNOWN_ANOMALY":
        action = "RATE_LIMIT"
    else:
        action = "MONITOR"

    mitigation_expires_in = None
    if action == "RATE_LIMIT":
        blocked_until = now + timedelta(seconds=BLOCK_DURATION_SECONDS)
        reason = f"O3 classified {attack_type} (attack_prob={attack_prob:.2f}, path_entropy={feats['destination_path_entropy']:.2f})"
        save_block(ip, attack_type, blocked_until, reason, now)
        append_audit_event(
            "MITIGATION_ENFORCED", "WARN", ip,
            {"attack_type": attack_type, "confidence": round(confidence, 3), "attack_prob": round(attack_prob, 3), "duration_s": BLOCK_DURATION_SECONDS},
            now=now,
        )
        mitigation_expires_in = BLOCK_DURATION_SECONDS

    latency_ms = (time.perf_counter() - t_start) * 1000.0
    latency_samples_ms.append(latency_ms)

    if latency_ms > LATENCY_BUDGET_MS and system_state["mode"] == "NORMAL":
        system_state["consecutive_slow_count"] += 1
        if system_state["consecutive_slow_count"] >= 5:
            enter_degraded_mode(f"Latency budget exceeded ({latency_ms:.2f}ms > {LATENCY_BUDGET_MS}ms)", ip=ip)
    else:
        system_state["consecutive_slow_count"] = 0

    log_detection(ip, path, attack_type, confidence, action, feats, latency_ms, now, http_status=200)

    return {
        "ip": ip, "path": path, "attack_type": attack_type, "prediction": attack_type,
        "confidence": round(confidence, 3), "attack_prob": round(attack_prob, 3),
        "action": action, "latency_ms": round(latency_ms, 3),
        "system_mode": system_state["mode"], "features": feats,
        "mitigation_active": action == "RATE_LIMIT", "mitigation_expires_in_seconds": mitigation_expires_in,
    }


@app.get("/")
def home():
    return {"service": "CYBER-14 DDoS Detection & Mitigation System", "model_version": model_version, "system_mode": system_state["mode"], "dashboard": "/dashboard"}


@app.get("/health")
def health():
    return {
        "status": "ok" if system_state["mode"] == "NORMAL" else "degraded",
        "system_mode": system_state["mode"],
        "degraded_reason": system_state["degraded_reason"],
        "model_mode": "ML multi-class" if (model is not None and system_state["mode"] == "NORMAL") else "DEGRADED_SAFE (O2 fallback)",
        "model_version": model_version,
        "model_error": model_error,
    }


@app.get("/api/data")
def get_data_root(request: Request):
    return _process_protected_request(request)


@app.get("/api/data/{subpath:path}")
def get_data_subpath(subpath: str, request: Request):
    return _process_protected_request(request)


@app.post("/api/unblock/{ip}")
def unblock_ip(ip: str, request: Request, x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token")):
    caller_ip = request.client.host if request.client else "unknown"
    verify_admin_token(x_admin_token, caller_ip, f"/api/unblock/{ip}")
    now = datetime.now()
    existed = revoke_block(ip, now)
    append_audit_event("ADMIN_UNBLOCK_REVOKE", "INFO", ip, {"revoked_by": caller_ip, "was_blocked": existed}, now=now)
    return {"ip": ip, "was_blocked": existed, "status": "REVOKED"}


@app.post("/api/system/degrade")
def force_degrade_mode(request: Request, reason: str = "Operator or NT-3 simulated stress degradation", x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token")):
    caller_ip = request.client.host if request.client else "unknown"
    verify_admin_token(x_admin_token, caller_ip, "/api/system/degrade")
    enter_degraded_mode(reason, ip=caller_ip)
    return {"system_mode": system_state["mode"], "reason": reason}


@app.post("/api/system/recover")
def recover_system_mode(request: Request, x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token")):
    caller_ip = request.client.host if request.client else "unknown"
    verify_admin_token(x_admin_token, caller_ip, "/api/system/recover")
    if model is None:
        raise HTTPException(status_code=503, detail="Cannot exit DEGRADED_SAFE: ML model artifact not loaded.")

    t0 = time.perf_counter()
    _ = model.predict_proba(np.ones((1, len(FEATURE_COLUMNS)), dtype=float))
    recovery_ms = (time.perf_counter() - t0) * 1000.0

    system_state["mode"] = "NORMAL"
    system_state["degraded_reason"] = None
    system_state["consecutive_slow_count"] = 0
    system_state["last_recovery_time_ms"] = round(recovery_ms, 3)

    append_audit_event("DEGRADED_MODE_RECOVERED", "INFO", caller_ip, {"warmup_latency_ms": round(recovery_ms, 3), "restored_mode": "NORMAL"})
    return {"system_mode": "NORMAL", "recovery_latency_ms": round(recovery_ms, 3)}


@app.get("/dashboard-data")
def dashboard_data():
    now = datetime.now()
    with state_lock:
        conn = _get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM detections ORDER BY id DESC LIMIT 30")
        detections = [dict(r) for r in cur.fetchall()]
        cur.execute("SELECT * FROM blocked_ips ORDER BY blocked_at DESC LIMIT 20")
        blocked_rows = [dict(r) for r in cur.fetchall()]
        cur.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT 20")
        audit_rows = [dict(r) for r in cur.fetchall()]
        conn.close()

    for row in blocked_rows:
        blocked_until = datetime.fromisoformat(row["blocked_until"])
        remaining = (blocked_until - now).total_seconds()
        if row["status"] == "ACTIVE" and remaining <= 0:
            row["status"] = "EXPIRED"
        row["remaining_seconds"] = max(0.0, round(remaining, 1)) if row["status"] == "ACTIVE" else 0.0

    samples = list(latency_samples_ms)
    agg_feats = compute_features_from_history([], global_request_history, now)

    return {
        "server_time": now.isoformat(),
        "system_mode": system_state["mode"],
        "degraded_reason": system_state["degraded_reason"],
        "last_recovery_time_ms": system_state["last_recovery_time_ms"],
        "model_version": model_version,
        "latency_stats": {
            "p50_ms": round(float(np.percentile(samples, 50)), 3) if samples else 0.0,
            "p95_ms": round(float(np.percentile(samples, 95)), 3) if samples else 0.0,
            "p99_ms": round(float(np.percentile(samples, 99)), 3) if samples else 0.0,
            "sample_count": len(samples),
        },
        "aggregate_telemetry": {
            "global_requests_last_10s": agg_feats["global_requests_last_10s"],
            "active_source_ips_last_10s": agg_feats["active_source_ips_last_10s"],
            "source_ip_entropy": round(agg_feats["source_ip_entropy"], 3),
            "normalized_source_ip_entropy": round(agg_feats["normalized_source_ip_entropy"], 3),
            "destination_path_entropy": round(agg_feats["destination_path_entropy"], 3),
            "top_ip_traffic_share": round(agg_feats["top_ip_traffic_share"], 3),
        },
        "currently_blocked_count": sum(1 for r in blocked_rows if r["status"] == "ACTIVE"),
        "recent_detections": detections,
        "blocked_ips": blocked_rows,
        "audit_events": audit_rows,
    }


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page():
    dashboard_path = BASE_DIR / "src" / "static" / "dashboard.html"
    return dashboard_path.read_text(encoding="utf-8")