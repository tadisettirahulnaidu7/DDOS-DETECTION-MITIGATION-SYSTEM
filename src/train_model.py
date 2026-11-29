"""
O3 Multi-Class Model Trainer (scikit-learn RandomForestClassifier + numpy + joblib) +
FR-1 CIC-DDoS2019 Ingestion & Validation + O2-vs-O3 Evaluation.
"""

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

try:
    from src.features import (
        ATTACK_CLASSES,
        FEATURE_COLUMNS,
        SCHEMA_VERSION,
        map_cic_ddos2019_rows_to_features,
        o2_reference_classify,
        validate_cic_ddos2019_rows,
    )
except ImportError:
    from features import (
        ATTACK_CLASSES,
        FEATURE_COLUMNS,
        SCHEMA_VERSION,
        map_cic_ddos2019_rows_to_features,
        o2_reference_classify,
        validate_cic_ddos2019_rows,
    )

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CIC_DIR = DATA_DIR / "cic_ddos2019"
MODELS_DIR = BASE_DIR / "models"
MODEL_VERSION = "3.0.0-cic2019"
RANDOM_SEED = 42


def generate_cic_schema_aligned_rows(n_per_class: int = 450) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(RANDOM_SEED)
    rows: List[Dict[str, Any]] = []

    def add_batch(batch_dict: Dict[str, Any], count: int):
        keys = list(batch_dict.keys())
        for i in range(count):
            row = {}
            for k in keys:
                v = batch_dict[k]
                row[k] = v[i].item() if hasattr(v, "__getitem__") and not isinstance(v, str) else v
            rows.append(row)

    # 1. BENIGN
    b_pps = rng.uniform(0.1, 0.9, n_per_class)
    add_batch({
        "Flow Duration": rng.uniform(2_000_000, 10_000_000, n_per_class),
        "Total Fwd Packets": np.maximum(1, np.round(b_pps * 10)),
        "Flow Packets/s": b_pps,
        "Fwd Packet Length Mean": rng.uniform(220, 750, n_per_class),
        "Flow IAT Mean": (1_000_000 / b_pps) * rng.uniform(0.8, 1.3, n_per_class),
        "Flow IAT Std": rng.uniform(400_000, 1_800_000, n_per_class),
        "SYN Flag Count": rng.integers(0, 2, n_per_class),
        "Destination Port": rng.choice([80, 443, 8000], n_per_class),
        "Unique Paths": rng.integers(2, 6, n_per_class),
        "Global Requests 10s": rng.integers(2, 20, n_per_class),
        "Active Source IPs": rng.integers(1, 5, n_per_class),
        "Source IP Entropy": rng.uniform(0.5, 2.0, n_per_class),
        "Normalized Source IP Entropy": rng.uniform(0.55, 0.95, n_per_class),
        "Destination Path Entropy": rng.uniform(1.0, 2.3, n_per_class),
        "Top IP Traffic Share": rng.uniform(0.25, 0.65, n_per_class),
        "Label": "BENIGN",
    }, n_per_class)

    # 2. FLASH_CROWD
    fc_pps = rng.uniform(0.3, 1.8, n_per_class)
    fc_ips = rng.integers(10, 45, n_per_class)
    add_batch({
        "Flow Duration": rng.uniform(3_000_000, 10_000_000, n_per_class),
        "Total Fwd Packets": np.maximum(2, np.round(fc_pps * 10)),
        "Flow Packets/s": fc_pps,
        "Fwd Packet Length Mean": rng.uniform(280, 900, n_per_class),
        "Flow IAT Mean": (1_000_000 / fc_pps) * rng.uniform(0.7, 1.4, n_per_class),
        "Flow IAT Std": rng.uniform(350_000, 1_600_000, n_per_class),
        "SYN Flag Count": rng.integers(0, 2, n_per_class),
        "Destination Port": rng.choice([80, 443, 8000], n_per_class),
        "Unique Paths": rng.integers(3, 8, n_per_class),
        "Global Requests 10s": fc_ips * rng.uniform(4.0, 10.0, n_per_class),
        "Active Source IPs": fc_ips,
        "Source IP Entropy": np.log2(fc_ips) * rng.uniform(0.82, 0.99, n_per_class),
        "Normalized Source IP Entropy": rng.uniform(0.82, 0.99, n_per_class),
        "Destination Path Entropy": rng.uniform(1.3, 2.5, n_per_class),
        "Top IP Traffic Share": rng.uniform(0.03, 0.16, n_per_class),
        "Label": "FLASH_CROWD",
    }, n_per_class)

    # 3. HTTP_FLOOD
    hf_pps = rng.uniform(4.5, 28.0, n_per_class)
    hf_ips = rng.integers(1, 4, n_per_class)
    add_batch({
        "Flow Duration": rng.uniform(200_000, 4_000_000, n_per_class),
        "Total Fwd Packets": np.round(hf_pps * 10),
        "Flow Packets/s": hf_pps,
        "Fwd Packet Length Mean": rng.uniform(180, 340, n_per_class),
        "Flow IAT Mean": (1_000_000 / hf_pps) * rng.uniform(0.85, 1.15, n_per_class),
        "Flow IAT Std": rng.uniform(2_000, 45_000, n_per_class),
        "SYN Flag Count": rng.integers(0, 2, n_per_class),
        "Destination Port": rng.choice([80, 443, 8000], n_per_class),
        "Unique Paths": rng.integers(1, 3, n_per_class),
        "Global Requests 10s": np.round(hf_pps * 10) * hf_ips,
        "Active Source IPs": hf_ips,
        "Source IP Entropy": np.where(hf_ips == 1, 0.0, rng.uniform(0.2, 1.1, n_per_class)),
        "Normalized Source IP Entropy": np.where(hf_ips == 1, 0.0, rng.uniform(0.15, 0.65, n_per_class)),
        "Destination Path Entropy": rng.uniform(0.0, 0.45, n_per_class),
        "Top IP Traffic Share": rng.uniform(0.45, 1.0, n_per_class),
        "Label": "HTTP_FLOOD",
    }, n_per_class)

    # 4. SYN_FLOOD
    sf_pps = rng.uniform(6.0, 40.0, n_per_class)
    sf_pkts = np.round(sf_pps * 10)
    add_batch({
        "Flow Duration": rng.uniform(50_000, 2_000_000, n_per_class),
        "Total Fwd Packets": sf_pkts,
        "Flow Packets/s": sf_pps,
        "Fwd Packet Length Mean": rng.uniform(40, 74, n_per_class),
        "Flow IAT Mean": 1_000_000 / sf_pps,
        "Flow IAT Std": rng.uniform(500, 15_000, n_per_class),
        "SYN Flag Count": np.round(sf_pkts * rng.uniform(0.75, 1.0, n_per_class)),
        "Destination Port": rng.choice([80, 443, 8000], n_per_class),
        "Unique Paths": np.ones(n_per_class),
        "Global Requests 10s": sf_pkts * rng.integers(1, 3, n_per_class),
        "Active Source IPs": rng.integers(1, 3, n_per_class),
        "Source IP Entropy": rng.uniform(0.0, 0.8, n_per_class),
        "Normalized Source IP Entropy": rng.uniform(0.0, 0.5, n_per_class),
        "Destination Path Entropy": rng.uniform(0.0, 0.2, n_per_class),
        "Top IP Traffic Share": rng.uniform(0.55, 1.0, n_per_class),
        "Label": "SYN_FLOOD",
    }, n_per_class)

    # 5. UDP_AMP
    ua_pps = rng.uniform(10.0, 60.0, n_per_class)
    ua_pkts = np.round(ua_pps * 10)
    add_batch({
        "Flow Duration": rng.uniform(100_000, 3_000_000, n_per_class),
        "Total Fwd Packets": ua_pkts,
        "Flow Packets/s": ua_pps,
        "Fwd Packet Length Mean": rng.uniform(950, 1460, n_per_class),
        "Flow IAT Mean": 1_000_000 / ua_pps,
        "Flow IAT Std": rng.uniform(1_000, 25_000, n_per_class),
        "SYN Flag Count": np.zeros(n_per_class),
        "Destination Port": rng.choice([19, 123, 1900], n_per_class),
        "Unique Paths": np.ones(n_per_class),
        "Global Requests 10s": ua_pkts * rng.integers(1, 4, n_per_class),
        "Active Source IPs": rng.integers(1, 4, n_per_class),
        "Source IP Entropy": rng.uniform(0.0, 1.1, n_per_class),
        "Normalized Source IP Entropy": rng.uniform(0.0, 0.6, n_per_class),
        "Destination Path Entropy": np.zeros(n_per_class),
        "Top IP Traffic Share": rng.uniform(0.45, 1.0, n_per_class),
        "Label": "UDP_AMP",
    }, n_per_class)

    # 6. DNS_AMP
    da_pps = rng.uniform(7.0, 35.0, n_per_class)
    da_pkts = np.round(da_pps * 10)
    add_batch({
        "Flow Duration": rng.uniform(150_000, 3_500_000, n_per_class),
        "Total Fwd Packets": da_pkts,
        "Flow Packets/s": da_pps,
        "Fwd Packet Length Mean": rng.uniform(450, 880, n_per_class),
        "Flow IAT Mean": 1_000_000 / da_pps,
        "Flow IAT Std": rng.uniform(3_000, 35_000, n_per_class),
        "SYN Flag Count": np.zeros(n_per_class),
        "Destination Port": np.full(n_per_class, 53),
        "Unique Paths": np.ones(n_per_class),
        "Global Requests 10s": da_pkts * rng.integers(1, 4, n_per_class),
        "Active Source IPs": rng.integers(1, 4, n_per_class),
        "Source IP Entropy": rng.uniform(0.0, 1.2, n_per_class),
        "Normalized Source IP Entropy": rng.uniform(0.0, 0.65, n_per_class),
        "Destination Path Entropy": rng.uniform(0.0, 0.15, n_per_class),
        "Top IP Traffic Share": rng.uniform(0.40, 1.0, n_per_class),
        "Label": "DNS_AMP",
    }, n_per_class)

    return rows


def load_and_validate_dataset() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(CIC_DIR.glob("*.csv")) if CIC_DIR.exists() else []

    if csv_files:
        raw_rows: List[Dict[str, Any]] = []
        for path in csv_files:
            with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                raw_rows.extend(csv.DictReader(f))
        provenance: Dict[str, Any] = {
            "source_type": "CIC-DDoS2019_CSV",
            "source_url": "https://www.unb.ca/cic/datasets/ddos-2019.html",
            "files": [p.name for p in csv_files],
        }
    else:
        raw_rows = generate_cic_schema_aligned_rows(n_per_class=450)
        fallback_path = DATA_DIR / "cic_ddos2019_schema_aligned.csv"
        fieldnames = list(raw_rows[0].keys())
        with fallback_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(raw_rows)
        provenance = {
            "source_type": "CIC-DDoS2019_SCHEMA_ALIGNED_SYNTHETIC",
            "source_url": "https://www.unb.ca/cic/datasets/ddos-2019.html",
            "files": [fallback_path.name],
            "note": "Generated using CIC-DDoS2019 schema & units because raw CSVs were absent.",
        }

    clean_rows, quality_report = validate_cic_ddos2019_rows(raw_rows)
    provenance["access_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["quality_gate"] = quality_report
    return clean_rows, provenance


def evaluate_o2_vs_o3(
    X_test: np.ndarray,
    y_test: np.ndarray,
    model: RandomForestClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Dict[str, Any]:
    test_dicts = [dict(zip(FEATURE_COLUMNS, row.tolist())) for row in X_test]

    for row in test_dicts[:5]:
        o2_reference_classify(row)
    _ = model.predict(X_test[:5])

    o2_preds, o2_latencies_ms = [], []
    for row in test_dicts:
        t0 = time.perf_counter()
        lbl, _, _ = o2_reference_classify(row)
        o2_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        o2_preds.append(lbl)
    o2_preds_arr = np.array(o2_preds)

    o3_latencies_ms = []
    for i in range(max(60, min(100, len(X_test)))):
        sample = X_test[i % len(X_test) : (i % len(X_test)) + 1]
        t0 = time.perf_counter()
        _ = model.predict(sample)
        o3_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    o3_preds = model.predict(X_test)
    y_binary_true = np.where(np.isin(y_test, ["BENIGN", "FLASH_CROWD"]), "SAFE", "ATTACK")
    o2_binary_pred = np.where(np.isin(o2_preds_arr, ["BENIGN", "FLASH_CROWD"]), "SAFE", "ATTACK")
    o3_binary_pred = np.where(np.isin(o3_preds, ["BENIGN", "FLASH_CROWD"]), "SAFE", "ATTACK")

    fc_mask = y_test == "FLASH_CROWD"
    o2_fc_fp = float(np.mean(o2_preds_arr[fc_mask] == "DDOS")) * 100.0 if fc_mask.any() else 0.0
    o3_fc_fp = float(np.mean(~np.isin(o3_preds[fc_mask], ["BENIGN", "FLASH_CROWD"]))) * 100.0 if fc_mask.any() else 0.0

    atk_mask = ~np.isin(y_test, ["BENIGN", "FLASH_CROWD"])
    o3_atk_rate = float(np.mean(o3_preds[atk_mask] == y_test[atk_mask])) * 100.0 if atk_mask.any() else 0.0

    # Ablation: Per-IP features only (first 6 columns)
    ablation = RandomForestClassifier(n_estimators=120, max_depth=14, random_state=RANDOM_SEED, n_jobs=1)
    ablation.fit(X_train[:, :6], y_train)
    ab_preds = ablation.predict(X_test[:, :6])
    ab_fc_fp = float(np.mean(~np.isin(ab_preds[fc_mask], ["BENIGN", "FLASH_CROWD"]))) * 100.0 if fc_mask.any() else 0.0

    return {
        "o2_reference": {
            "binary_accuracy_pct": round(float(accuracy_score(y_binary_true, o2_binary_pred)) * 100.0, 2),
            "flash_crowd_false_positive_pct": round(o2_fc_fp, 2),
            "latency_p50_ms": round(float(np.percentile(o2_latencies_ms, 50)), 4),
            "latency_p95_ms": round(float(np.percentile(o2_latencies_ms, 95)), 4),
            "latency_p99_ms": round(float(np.percentile(o2_latencies_ms, 99)), 4),
        },
        "o3_multiclass_candidate": {
            "multiclass_accuracy_pct": round(float(accuracy_score(y_test, o3_preds)) * 100.0, 2),
            "binary_accuracy_pct": round(float(accuracy_score(y_binary_true, o3_binary_pred)) * 100.0, 2),
            "attack_type_detection_rate_pct": round(o3_atk_rate, 2),
            "flash_crowd_false_positive_pct": round(o3_fc_fp, 2),
            "latency_p50_ms": round(float(np.percentile(o3_latencies_ms, 50)), 4),
            "latency_p95_ms": round(float(np.percentile(o3_latencies_ms, 95)), 4),
            "latency_p99_ms": round(float(np.percentile(o3_latencies_ms, 99)), 4),
            "classification_report": classification_report(y_test, o3_preds, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, o3_preds, labels=ATTACK_CLASSES).tolist(),
        },
        "ablation_per_ip_only": {
            "multiclass_accuracy_pct": round(float(accuracy_score(y_test, ab_preds)) * 100.0, 2),
            "flash_crowd_false_positive_pct": round(ab_fc_fp, 2),
        },
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    clean_rows, provenance = load_and_validate_dataset()
    X, y = map_cic_ddos2019_rows_to_features(clean_rows)

    X_dev, X_ac3, y_dev, y_ac3 = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=14,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    model.fit(X_dev, y_dev)

    eval_results = evaluate_o2_vs_o3(X_ac3, y_ac3, model, X_dev, y_dev)
    schema_hash = hashlib.sha256(",".join(FEATURE_COLUMNS).encode("utf-8")).hexdigest()[:16]

    artifact = {
        "model": model,
        "model_version": MODEL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash,
        "feature_columns": FEATURE_COLUMNS,
        "classes": list(model.classes_),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    model_path = MODELS_DIR / "ddos_model_v3.joblib"
    dump(artifact, model_path)

    eval_path = DATA_DIR / "o2_vs_o3_evaluation.json"
    eval_path.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")

    manifest_path = DATA_DIR / "evidence_manifest.json"
    manifest_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print("=" * 65)
    print(f"CYBER-14 O3 MULTI-CLASS TRAINING COMPLETE ({MODEL_VERSION})")
    print("=" * 65)
    print("O2 Reference Binary Accuracy :", eval_results["o2_reference"]["binary_accuracy_pct"], "%")
    print("O3 Multi-Class Accuracy      :", eval_results["o3_multiclass_candidate"]["multiclass_accuracy_pct"], "%")
    print("O3 Flash-Crowd FP Rate       :", eval_results["o3_multiclass_candidate"]["flash_crowd_false_positive_pct"], "%")
    print("Ablation (Per-IP Only) FC FP :", eval_results["ablation_per_ip_only"]["flash_crowd_false_positive_pct"], "%")
    print("O3 Inference p95 Latency     :", eval_results["o3_multiclass_candidate"]["latency_p95_ms"], "ms")
    print(f"Saved model   : {model_path}")
    print(f"Saved manifest: {manifest_path}")
    print(f"Saved eval    : {eval_path}")


if __name__ == "__main__":
    main()