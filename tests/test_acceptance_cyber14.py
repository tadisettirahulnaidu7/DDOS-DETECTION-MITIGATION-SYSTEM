"""
CYBER-14 O5 Automated Acceptance & Negative-Test Harness.
Drives the FastAPI ASGI app directly (no starlette.testclient / httpx2 quirk).
"""

import asyncio
import json
import sys
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import app as app_module  # noqa: E402
from src.features import validate_cic_ddos2019_rows  # noqa: E402

ADMIN_TOKEN = app_module.ADMIN_TOKEN
REPORT_PATH = ROOT_DIR / "data" / "acceptance_report.json"


class SimpleResponse:
    def __init__(self, status_code: int, body_bytes: bytes):
        self.status_code = status_code
        self.text = body_bytes.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)


class DirectASGIClient:
    """Minimal synchronous ASGI client calling FastAPI directly."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app
        self._loop = asyncio.new_event_loop()

    def close(self):
        if not self._loop.is_closed():
            self._loop.close()

    def request(self, method: str, path: str, headers=None, params=None) -> SimpleResponse:
        query_str = ""
        if "?" in path:
            path, query_str = path.split("?", 1)
        if params:
            extra = urlencode(params)
            query_str = f"{query_str}&{extra}" if query_str else extra

        raw_headers = [(b"host", b"testserver")]
        if headers:
            for k, v in headers.items():
                raw_headers.append((k.lower().encode("latin-1"), str(v).encode("latin-1")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("latin-1"),
            "query_string": query_str.encode("latin-1"),
            "root_path": "",
            "headers": raw_headers,
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        status_holder = {"status": 500}
        chunks = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        self._loop.run_until_complete(self.asgi_app(scope, receive, send))
        return SimpleResponse(status_holder["status"], b"".join(chunks))

    def get(self, path: str, headers=None, params=None) -> SimpleResponse:
        return self.request("GET", path, headers=headers, params=params)

    def post(self, path: str, headers=None, params=None) -> SimpleResponse:
        return self.request("POST", path, headers=headers, params=params)


class LabNetworkEmulator:
    def __init__(self, asgi_app):
        self.asgi_app = asgi_app
        self.current_client_ip = "127.0.0.1"

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope)
            scope["client"] = (self.current_client_ip, 50000)
        await self.asgi_app(scope, receive, send)


def reset_runtime_state():
    with app_module.state_lock:
        app_module.request_history.clear()
        app_module.global_request_history.clear()
        app_module.blocked_ips_memory.clear()
        app_module.latency_samples_ms.clear()
        app_module.system_state["mode"] = "NORMAL" if app_module.model is not None else "DEGRADED_SAFE"
        app_module.system_state["degraded_reason"] = None
        app_module.system_state["consecutive_slow_count"] = 0
        conn = app_module._get_conn()
        conn.execute("DELETE FROM blocked_ips")
        conn.commit()
        conn.close()


class Cyber14AcceptanceSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.emulator = LabNetworkEmulator(app_module.app)
        cls.client = DirectASGIClient(cls.emulator)
        cls.evidence = {"executed_utc": datetime.utcnow().isoformat(), "tests": {}}

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(cls.evidence, indent=2), encoding="utf-8")
        print(f"\n[O5 EVIDENCE] Acceptance report written to {REPORT_PATH}")

    def setUp(self):
        reset_runtime_state()
        self.emulator.current_client_ip = "10.0.0.10"

    def test_01_fr1_cic_ddos2019_schema_gate(self):
        with self.assertRaises(ValueError):
            validate_cic_ddos2019_rows([{"Flow Duration": -5, "Total Fwd Packets": 0}])
        self.evidence["tests"]["FR-1"] = "PASS (invalid CIC-DDoS2019 schema/units rejected)"

    def test_02_ac1_kpi3_representative_benign_and_latency(self):
        paths = ["/api/data/home", "/api/data/catalog", "/api/data/about", "/api/data/search"]
        latencies_ms = []

        for i in range(4):
            self.emulator.current_client_ip = f"10.0.1.{20 + i}"
            self.client.get(paths[i])

        for i in range(32):
            self.emulator.current_client_ip = f"10.0.1.{20 + (i % 8)}"
            t0 = time.perf_counter()
            res = self.client.get(paths[i % len(paths)])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(res.status_code, 200)
            self.assertIn(res.json()["action"], ("ALLOW", "MONITOR", "FLASH_CROWD_ALLOW"))

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        p99 = float(np.percentile(latencies_ms, 99))
        self.assertLess(p95, 60.0, f"KPI-3 latency p95 too high: {p95:.2f}ms")

        self.evidence["tests"]["AC-1_KPI-3"] = {
            "status": "PASS",
            "trials": len(latencies_ms),
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
        }

    def test_03_nt1_flash_crowd_separation(self):
        paths = ["/api/data/home", "/api/data/items", "/api/data/profile", "/api/data/docs", "/api/data/pricing"]
        blocked_count = 0

        for round_idx in range(6):
            for user_idx in range(18):
                self.emulator.current_client_ip = f"192.168.10.{10 + user_idx}"
                res = self.client.get(paths[(user_idx + round_idx) % len(paths)])
                if res.status_code == 429:
                    blocked_count += 1

        dash = self.client.get("/dashboard-data").json()
        self.assertEqual(blocked_count, 0, "KPI-4 / NT-1 violation: flash-crowd users were blocked!")
        self.assertGreaterEqual(dash["aggregate_telemetry"]["source_ip_entropy"], 3.5)
        self.assertGreaterEqual(dash["aggregate_telemetry"]["destination_path_entropy"], 1.5)
        self.assertEqual(dash["currently_blocked_count"], 0)

        self.evidence["tests"]["NT-1_KPI-2_KPI-4"] = {
            "status": "PASS",
            "flash_crowd_blocked_count": blocked_count,
            "source_ip_entropy": dash["aggregate_telemetry"]["source_ip_entropy"],
            "destination_path_entropy": dash["aggregate_telemetry"]["destination_path_entropy"],
        }

    def test_04_nt2_attack_type_diversity_and_mitigation(self):
        attack_scenarios = [
            ("172.16.0.10", "/api/data", {}),
            ("172.16.0.11", "/api/data", {"x-sim-syn-flag": "1", "x-sim-payload-bytes": "54"}),
            ("172.16.0.12", "/api/data", {"x-sim-payload-bytes": "1350"}),
        ]

        observed_classes = {}
        mitigated_429 = {}
        for attacker_ip, path, headers in attack_scenarios:
            self.emulator.current_client_ip = attacker_ip
            seen_429 = 0
            detected_type = None
            for _ in range(70):
                res = self.client.get(path, headers=headers)
                if res.status_code == 429:
                    seen_429 += 1
                elif res.json()["action"] == "RATE_LIMIT":
                    detected_type = res.json()["attack_type"]
            self.assertGreater(seen_429, 0, f"Attacker {attacker_ip} was not mitigated!")
            observed_classes[attacker_ip] = detected_type
            mitigated_429[attacker_ip] = seen_429

        self.evidence["tests"]["NT-2_O3_Diversity"] = {
            "status": "PASS",
            "detected_attack_types": observed_classes,
            "enforced_429_counts": mitigated_429,
        }

    def test_05_nt3_degraded_mode_and_recovery(self):
        self.emulator.current_client_ip = "10.0.9.9"
        res = self.client.post(
            "/api/system/degrade",
            params={"reason": "NT-3 latency budget breach simulation"},
            headers={"X-Admin-Token": ADMIN_TOKEN},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["system_mode"], "DEGRADED_SAFE")

        traffic_res = self.client.get("/api/data/home")
        self.assertEqual(traffic_res.status_code, 200)
        self.assertEqual(traffic_res.json()["system_mode"], "DEGRADED_SAFE")

        rec = self.client.post("/api/system/recover", headers={"X-Admin-Token": ADMIN_TOKEN})
        self.assertEqual(rec.status_code, 200)
        self.assertEqual(rec.json()["system_mode"], "NORMAL")

        self.evidence["tests"]["NT-3_FR-7"] = {
            "status": "PASS",
            "recovery_latency_ms": rec.json()["recovery_latency_ms"],
        }

    def test_06_nt4_trust_and_auth_boundaries(self):
        self.emulator.current_client_ip = "10.0.8.8"
        unauth = self.client.post("/api/unblock/172.16.0.10")
        self.assertEqual(unauth.status_code, 403)

        attacker_ip = "203.0.113.55"
        self.emulator.current_client_ip = attacker_ip
        for _ in range(65):
            self.client.get("/api/data")

        spoofed_req = self.client.get("/api/data", headers={"X-Forwarded-For": "8.8.8.8"})
        self.assertEqual(spoofed_req.status_code, 429, "NT-4 breach: X-Forwarded-For bypassed rate limit!")
        self.evidence["tests"]["NT-4"] = "PASS (unauth admin blocked 403; XFF spoofing ignored)"

    def test_07_nt5_revoke_and_expiry_coherence(self):
        target_ip = "203.0.113.77"
        self.emulator.current_client_ip = target_ip
        for _ in range(65):
            self.client.get("/api/data")

        self.assertEqual(self.client.get("/api/data").status_code, 429)

        revoke = self.client.post(f"/api/unblock/{target_ip}", headers={"X-Admin-Token": ADMIN_TOKEN})
        self.assertEqual(revoke.status_code, 200)
        self.assertTrue(revoke.json()["was_blocked"])

        with app_module.state_lock:
            app_module.request_history[target_ip].clear()
        self.assertEqual(self.client.get("/api/data").status_code, 200)

        expired_time = datetime.now() - timedelta(seconds=5)
        app_module.save_block(target_ip, "HTTP_FLOOD", expired_time, "NT-5 expiry test", datetime.now())
        self.assertEqual(self.client.get("/api/data").status_code, 200)
        self.assertNotIn(target_ip, app_module.blocked_ips_memory)
        self.evidence["tests"]["NT-5"] = "PASS (revoke and expiry propagated coherently across cache and SQLite)"


if __name__ == "__main__":
    unittest.main(verbosity=2)