"""Bounded HTTP smoke/load check against an already running ML service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
from uuid import UUID
from urllib.parse import urlparse
import httpx


def flows(count):
    return [dict(flow_id=str(UUID(int=i+1)), src_ip="192.0.2.10", dst_ip="198.51.100.5",
                 src_port=54321, dst_port=443, protocol="TCP", duration_ms=1500,
                 total_packets=45, total_bytes=35000, tcp_flags=dict(syn=1, ack=40, rst=0))
            for i in range(count)]


def run(base_url, iterations, concurrency):
    local = urlparse(base_url).hostname in {"127.0.0.1", "localhost", "::1"}
    with httpx.Client(base_url=base_url, timeout=60, trust_env=not local) as client:
        client.get("/ready").raise_for_status()
        result = []
        for batch_size in (1, 32, 128, 500):
            request = {"flows": flows(batch_size)}
            def send(_):
                start = time.perf_counter()
                response = client.post("/predict", json=request)
                response.raise_for_status()
                predictions = response.json()["predictions"]
                assert [p["flow_id"] for p in predictions] == [f["flow_id"] for f in request["flows"]]
                for p in predictions:
                    assert set(p["probabilities"]) == {"Normal", "PortScan", "DDoS", "BruteForce"}
                    assert abs(sum(p["probabilities"].values()) - 1) < 1e-6
                    assert abs(p["ml_confidence"] - (1-p["probabilities"]["Normal"])) < 1e-6
                return (time.perf_counter() - start) * 1000
            send(0)
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                latencies = list(pool.map(send, range(iterations)))
            elapsed = time.perf_counter() - start
            result.append(dict(batch_size=batch_size, requests=iterations,
                               concurrency=concurrency, p50_ms=statistics.median(latencies),
                               p95_ms=sorted(latencies)[max(0, int(len(latencies)*0.95+0.999)-1)],
                               flows_per_second=batch_size*iterations/elapsed))
        return {"scope": "local HTTP smoke/load; repeated synthetic payload; no detection-quality claim",
                "batches": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("reports/http_benchmark.json"))
    args = parser.parse_args()
    if not 1 <= args.iterations <= 1000 or not 1 <= args.concurrency <= 16:
        parser.error("iterations must be 1..1000 and concurrency 1..16")
    report = run(args.base_url, args.iterations, args.concurrency)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
