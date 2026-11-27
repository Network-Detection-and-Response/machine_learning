"""Package a trusted local model and its evaluation with SHA-256 checksums."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def package(model: Path, metrics: Path, requirements: Path, output: Path):
    files = {"ndr_classifier_v2.joblib": model, "metrics_v2.json": metrics,
             "requirements.lock": requirements}
    payloads = {name: path.read_bytes() for name, path in files.items()}
    report = json.loads(payloads["metrics_v2.json"])
    manifest = {"format_version": 1, "model_file": "ndr_classifier_v2.joblib",
                "validation_type": report.get("validation_type"),
                "files": {name: {"sha256": hashlib.sha256(data).hexdigest(),
                                  "size_bytes": len(data)}
                          for name, data in payloads.items()}}
    payloads["manifest.json"] = json.dumps(manifest, indent=2).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in payloads.items():
            archive.writestr(name, data)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{digest}  {output.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "sha256": digest}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/ndr_classifier_v2.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("models/metrics_v2.json"))
    parser.add_argument("--requirements", type=Path, default=Path("requirements.lock"))
    parser.add_argument("--out", type=Path, default=Path("dist/ndr-model-v2.zip"))
    args = parser.parse_args()
    package(args.model, args.metrics, args.requirements, args.out)
