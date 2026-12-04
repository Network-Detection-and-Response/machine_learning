"""Live HTTP smoke against a running ML service. No fabricated probabilities."""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def flow(**overrides):
    base = {
        "flow_id": str(uuid.uuid4()),
        "src_ip": "192.0.2.10",
        "dst_ip": "198.51.100.5",
        "src_port": 54321,
        "dst_port": 443,
        "protocol": "TCP",
        "duration_ms": 1500,
        "total_packets": 45,
        "total_bytes": 35000,
        "tcp_flags": {"syn": 1, "ack": 40, "rst": 0},
    }
    base.update(overrides)
    return base


def check_probs(p: dict) -> None:
    classes = ("Normal", "PortScan", "DDoS", "BruteForce")
    assert set(p) >= set(classes)
    vals = [p[c] for c in classes]
    assert all(isinstance(v, (int, float)) for v in vals)
    assert all(0 <= float(v) <= 1 for v in vals)
    assert abs(sum(float(v) for v in vals) - 1) < 1e-5


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--out", type=Path, default=Path("reports/live_api_smoke.json"))
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    results = {"base_url": base, "checks": {}}

    with httpx.Client(timeout=10.0) as client:
        h = client.get(f"{base}/health")
        results["checks"]["health"] = {"status": h.status_code, "body": h.json()}
        assert h.status_code == 200 and h.json().get("model_loaded") is True

        r = client.get(f"{base}/ready")
        results["checks"]["ready"] = {"status": r.status_code, "body": r.json()}
        assert r.status_code == 200

        body = {"flows": [flow()]}
        t0 = time.perf_counter()
        p = client.post(f"{base}/predict", json=body)
        pred_ms = (time.perf_counter() - t0) * 1000
        assert p.status_code == 200, p.text
        pred = p.json()["predictions"][0]
        check_probs(pred["probabilities"])
        results["checks"]["predict"] = {
            "status": p.status_code,
            "latency_ms": round(pred_ms, 2),
            "predicted_class": pred["predicted_class"],
            "probabilities": pred["probabilities"],
            "ml_confidence": pred["ml_confidence"],
        }

        batch = {"flows": [flow(), flow(protocol="UDP", tcp_flags={"syn": 0, "ack": 0, "rst": 0},
                                        total_packets=10, total_bytes=1200, duration_ms=200)]}
        b = client.post(f"{base}/predict_batch", json=batch)
        assert b.status_code == 200
        assert len(b.json()["predictions"]) == 2
        for item in b.json()["predictions"]:
            check_probs(item["probabilities"])
        results["checks"]["predict_batch"] = {"status": b.status_code, "n": 2}

        bad = client.post(f"{base}/predict", json={"flows": [{"flow_id": "not-uuid"}]})
        results["checks"]["invalid_schema"] = {"status": bad.status_code}
        assert bad.status_code == 422

        # Extra unknown top-level field should not silently change schema (pydantic ignores extras by default
        # on Flow nested; ensure required fields still drive classification).
        extra = flow()
        payload = {"flows": [{**extra, "mystery_feature": 999}]}
        e = client.post(f"{base}/predict", json=payload)
        results["checks"]["extra_field"] = {"status": e.status_code}
        assert e.status_code == 200
        check_probs(e.json()["predictions"][0]["probabilities"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
