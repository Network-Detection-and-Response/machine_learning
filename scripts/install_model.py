"""Verify and install a model archive obtained from a trusted source.

The supplied SHA-256 must come from the sender through a trusted channel.
Checksums detect corruption; they do not make untrusted joblib files safe.
This installer does not deserialize or execute the model.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

EXPECTED = {"ndr_classifier_v2.joblib", "metrics_v2.json", "requirements.lock"}


def install(archive: Path, sha256: str, destination: Path):
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256.lower():
        raise ValueError("Archive checksum mismatch; nothing installed")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if len(z.namelist()) != 4 or set(z.namelist()) != EXPECTED | {"manifest.json"}:
            raise ValueError("Unexpected or duplicate archive members")
        if any(entry.file_size > 256 * 1024 * 1024 for entry in z.infolist()):
            raise ValueError("Archive member exceeds size limit")
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("format_version") != 1 or set(manifest.get("files", {})) != EXPECTED:
            raise ValueError("Unsupported manifest")
        payloads = {name: z.read(name) for name in EXPECTED}
        for name, content in payloads.items():
            expected = manifest["files"][name]
            if len(content) != expected["size_bytes"] or hashlib.sha256(content).hexdigest() != expected["sha256"]:
                raise ValueError(f"Invalid file checksum: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as tmp:
            tmp.write(content)
            temporary = Path(tmp.name)
        try:
            os.replace(temporary, destination / name)
        finally:
            temporary.unlink(missing_ok=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified model installed in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--destination", type=Path, default=Path("models"))
    args = parser.parse_args()
    install(args.archive, args.sha256, args.destination)

