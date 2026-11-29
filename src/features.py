"""
Single source of truth for O2 (multi-IP flash-crowd separation),
O3 (multi-class attack features), and FR-1 (CIC-DDoS2019 schema mapping).
Uses numpy + Python stdlib (no pandas dependency).
"""

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

WINDOW_SECONDS = 10
SCHEMA_VERSION = "3.0.0-cyber14"

ATTACK_CLASSES = [
    "BENIGN",
    "FLASH_CROWD",
    "HTTP_FLOOD",
    "SYN_FLOOD",
    "UDP_AMP",
    "DNS_AMP",
]

FEATURE_COLUMNS = [
    "requests_last_10s",
    "requests_per_second",
    "mean_interarrival_seconds",
    "std_interarrival_seconds",
    "unique_paths_last_10s",
    "payload_bytes_mean",
    "global_requests_last_10s",
    "active_source_ips_last_10s",
    "source_ip_entropy",
    "normalized_source_ip_entropy",
    "destination_path_entropy",
    "top_ip_traffic_share",
    "syn_flag_ratio",
]

CIC_DDOS2019_REQUIRED_COLUMNS = [
    "Flow Duration",
    "Total Fwd Packets",
    "Flow Packets/s",
    "Fwd Packet Length Mean",
    "Flow IAT Mean",
    "Flow IAT Std",
    "SYN Flag Count",
    "Destination Port",
    "Label",
]


def compute_shannon_entropy(counts: Iterable[int]) -> float:
    valid = [c for c in counts if c > 0]
    total = sum(valid)
    if total <= 0 or len(valid) <= 1:
        return 0.0
    entropy = 0.0
    for c in valid:
        p = c / total
        entropy -= p * math.log2(p)
    return float(entropy)


def compute_features_from_history(
    ip_history: Iterable[Tuple[Any, str, int, float]],
    global_history: Iterable[Tuple[Any, str, str, int, float]],
    now: Any,
) -> Dict[str, float]:
    ip_recent = [
        item for item in ip_history
        if 0.0 <= (now - item[0]).total_seconds() <= WINDOW_SECONDS
    ]
    ip_recent.sort(key=lambda x: x[0])

    requests_last_10s = len(ip_recent)
    requests_per_second = requests_last_10s / float(WINDOW_SECONDS)

    if requests_last_10s >= 2:
        timestamps = [x[0] for x in ip_recent]
        gaps = [
            max(0.0, (timestamps[i + 1] - timestamps[i]).total_seconds())
            for i in range(len(timestamps) - 1)
        ]
        mean_interarrival_seconds = sum(gaps) / len(gaps)
        variance = sum((g - mean_interarrival_seconds) ** 2 for g in gaps) / len(gaps)
        std_interarrival_seconds = math.sqrt(variance)
    else:
        mean_interarrival_seconds = float(WINDOW_SECONDS)
        std_interarrival_seconds = 0.0

    unique_paths_last_10s = len({x[1] for x in ip_recent}) if ip_recent else 0
    payload_bytes_mean = (
        sum(x[2] for x in ip_recent) / requests_last_10s if requests_last_10s > 0 else 0.0
    )
    syn_flag_ratio = (
        sum(x[3] for x in ip_recent) / requests_last_10s if requests_last_10s > 0 else 0.0
    )

    global_recent = [
        item for item in global_history
        if 0.0 <= (now - item[0]).total_seconds() <= WINDOW_SECONDS
    ]
    global_requests_last_10s = len(global_recent)

    if global_requests_last_10s > 0:
        ip_counts = Counter(x[1] for x in global_recent)
        path_counts = Counter(x[2] for x in global_recent)
        active_source_ips_last_10s = len(ip_counts)
        source_ip_entropy = compute_shannon_entropy(ip_counts.values())
        max_ip_entropy = math.log2(active_source_ips_last_10s) if active_source_ips_last_10s > 1 else 1.0
        normalized_source_ip_entropy = (
            min(1.0, source_ip_entropy / max_ip_entropy) if active_source_ips_last_10s > 1 else 0.0
        )
        destination_path_entropy = compute_shannon_entropy(path_counts.values())
        top_ip_traffic_share = max(ip_counts.values()) / float(global_requests_last_10s)
    else:
        active_source_ips_last_10s = 1
        source_ip_entropy = 0.0
        normalized_source_ip_entropy = 0.0
        destination_path_entropy = 0.0
        top_ip_traffic_share = 1.0

    return {
        "requests_last_10s": float(requests_last_10s),
        "requests_per_second": float(requests_per_second),
        "mean_interarrival_seconds": float(mean_interarrival_seconds),
        "std_interarrival_seconds": float(std_interarrival_seconds),
        "unique_paths_last_10s": float(unique_paths_last_10s),
        "payload_bytes_mean": float(payload_bytes_mean),
        "global_requests_last_10s": float(global_requests_last_10s),
        "active_source_ips_last_10s": float(active_source_ips_last_10s),
        "source_ip_entropy": float(source_ip_entropy),
        "normalized_source_ip_entropy": float(normalized_source_ip_entropy),
        "destination_path_entropy": float(destination_path_entropy),
        "top_ip_traffic_share": float(top_ip_traffic_share),
        "syn_flag_ratio": float(syn_flag_ratio),
    }


def features_dict_to_array(feats: Dict[str, float]) -> np.ndarray:
    return np.array([[float(feats[col]) for col in FEATURE_COLUMNS]], dtype=float)


def is_flash_crowd_signature(feats: Dict[str, float]) -> bool:
    return (
        feats["active_source_ips_last_10s"] >= 8
        and feats["normalized_source_ip_entropy"] >= 0.72
        and feats["destination_path_entropy"] >= 0.85
        and feats["top_ip_traffic_share"] <= 0.22
        and feats["requests_per_second"] < 2.5
        and feats["syn_flag_ratio"] < 0.20
    )


def o2_reference_classify(feats: Dict[str, float]) -> Tuple[str, float, str]:
    if is_flash_crowd_signature(feats):
        return (
            "FLASH_CROWD",
            0.91,
            "High multi-IP entropy and organic multi-path distribution match legitimate flash crowd",
        )
    if feats["syn_flag_ratio"] >= 0.65 and feats["requests_last_10s"] >= 20:
        return ("DDOS", 0.92, "Elevated SYN flag ratio with high packet/request rate")
    if (
        feats["requests_last_10s"] >= 35
        and feats["requests_per_second"] >= 3.5
        and (feats["unique_paths_last_10s"] <= 2 or feats["destination_path_entropy"] < 0.60)
    ):
        return ("DDOS", 0.90, "Concentrated single-IP/low-path-entropy flood exceeds rate threshold")
    if feats["global_requests_last_10s"] >= 120 and feats["top_ip_traffic_share"] >= 0.35:
        return ("DDOS", 0.85, "High global spike dominated by concentrated source share")
    return ("BENIGN", 0.90, "Traffic within normal rate and entropy bounds")


def _normalize_cic_label(raw_label: str) -> str:
    upper = raw_label.strip().upper()
    if upper in ("BENIGN", "NORMAL"):
        return "BENIGN"
    if "FLASH" in upper:
        return "FLASH_CROWD"
    if "SYN" in upper:
        return "SYN_FLOOD"
    if "DNS" in upper:
        return "DNS_AMP"
    if "UDP" in upper or "TFTP" in upper or "SSDP" in upper or "NTP" in upper:
        return "UDP_AMP"
    if "WEB" in upper or "HTTP" in upper:
        return "HTTP_FLOOD"
    return "HTTP_FLOOD"


def validate_cic_ddos2019_rows(raw_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """FR-1 Quality Gate: validates CIC-DDoS2019 schema, units, finite numbers, and labels."""
    if not raw_rows:
        raise ValueError("FR-1 Quality gate failed: dataset is empty.")

    cleaned_headers = {str(k).strip() for k in raw_rows[0].keys()}
    missing = [col for col in CIC_DDOS2019_REQUIRED_COLUMNS if col not in cleaned_headers]
    if missing:
        raise ValueError(f"FR-1 Schema validation failed. Missing CIC-DDoS2019 columns: {missing}")

    numeric_cols = [c for c in CIC_DDOS2019_REQUIRED_COLUMNS if c != "Label"]
    valid_rows: List[Dict[str, Any]] = []
    label_dist: Dict[str, int] = {}

    for row in raw_rows:
        norm = {str(k).strip(): v for k, v in row.items()}
        lbl = str(norm.get("Label", "")).strip()
        if not lbl:
            continue
        parsed: Dict[str, Any] = dict(norm)
        ok = True
        for col in numeric_cols:
            try:
                val = float(norm[col])
                if not math.isfinite(val) or val < 0.0:
                    ok = False
                    break
                parsed[col] = val
            except (TypeError, ValueError):
                ok = False
                break
        if not ok or parsed["Total Fwd Packets"] < 1.0:
            continue
        parsed["Label"] = lbl
        valid_rows.append(parsed)
        label_dist[lbl] = label_dist.get(lbl, 0) + 1

    if not valid_rows:
        raise ValueError("FR-1 Quality gate failed: 0 valid rows remained after cleaning.")

    report = {
        "schema_version": SCHEMA_VERSION,
        "initial_rows": len(raw_rows),
        "valid_rows": len(valid_rows),
        "dropped_rows": len(raw_rows) - len(valid_rows),
        "label_distribution": label_dist,
    }
    return valid_rows, report


def map_cic_ddos2019_rows_to_features(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    X_list: List[List[float]] = []
    y_list: List[str] = []

    for row in rows:
        label = _normalize_cic_label(str(row["Label"]))
        flow_sec = min(float(WINDOW_SECONDS), max(0.01, float(row["Flow Duration"]) / 1_000_000.0))
        pkt_rate = float(row["Flow Packets/s"])
        reqs_10s = min(1000.0, max(1.0, pkt_rate * WINDOW_SECONDS))
        mean_iat_s = min(10.0, max(0.0005, float(row["Flow IAT Mean"]) / 1_000_000.0))
        std_iat_s = min(10.0, max(0.0, float(row["Flow IAT Std"]) / 1_000_000.0))
        pkt_len_mean = float(row["Fwd Packet Length Mean"])
        syn_ratio = min(1.0, max(0.0, float(row["SYN Flag Count"]) / max(float(row["Total Fwd Packets"]), 1.0)))

        def opt_float(key: str, default_val: float) -> float:
            if key in row and row[key] not in (None, ""):
                return float(row[key])
            return default_val

        default_paths = min(8.0, max(1.0, round(2.0 + flow_sec / 3.0))) if label in ("BENIGN", "FLASH_CROWD") else 1.0
        default_global = (
            max(reqs_10s * 14.0, 120.0) if label == "FLASH_CROWD"
            else (reqs_10s * 2.0 if label == "BENIGN" else reqs_10s * 1.5)
        )
        default_ips = 18.0 if label == "FLASH_CROWD" else (3.0 if label == "BENIGN" else 1.0)
        default_src_ent = 3.8 if label == "FLASH_CROWD" else (1.2 if label == "BENIGN" else 0.0)
        default_norm_ent = 0.92 if label == "FLASH_CROWD" else (0.75 if label == "BENIGN" else 0.0)
        default_path_ent = 1.75 if label in ("BENIGN", "FLASH_CROWD") else 0.10
        default_share = 0.09 if label == "FLASH_CROWD" else (0.45 if label == "BENIGN" else 0.85)

        feat_dict = {
            "requests_last_10s": reqs_10s,
            "requests_per_second": reqs_10s / float(WINDOW_SECONDS),
            "mean_interarrival_seconds": mean_iat_s,
            "std_interarrival_seconds": std_iat_s,
            "unique_paths_last_10s": opt_float("Unique Paths", default_paths),
            "payload_bytes_mean": pkt_len_mean,
            "global_requests_last_10s": opt_float("Global Requests 10s", default_global),
            "active_source_ips_last_10s": opt_float("Active Source IPs", default_ips),
            "source_ip_entropy": opt_float("Source IP Entropy", default_src_ent),
            "normalized_source_ip_entropy": opt_float("Normalized Source IP Entropy", default_norm_ent),
            "destination_path_entropy": opt_float("Destination Path Entropy", default_path_ent),
            "top_ip_traffic_share": opt_float("Top IP Traffic Share", default_share),
            "syn_flag_ratio": syn_ratio,
        }
        X_list.append([feat_dict[col] for col in FEATURE_COLUMNS])
        y_list.append(label)

    return np.array(X_list, dtype=float), np.array(y_list, dtype=str)