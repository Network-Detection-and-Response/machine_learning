import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile
import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_verified_artifact_roundtrip_and_corruption(tmp_path):
    model = tmp_path / "input.joblib"
    model.write_bytes(b"opaque model bytes, not deserialized by installer")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"validation_type": "feature_group_holdout"}))
    requirements = tmp_path / "requirements.lock"
    requirements.write_text("joblib==1.6.0\n")
    archive = tmp_path / "release.zip"
    module("package_model").package(model, metrics, requirements, archive)
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    installer = module("install_model")
    installer.install(archive, sha, tmp_path / "installed")
    assert (tmp_path / "installed/ndr_classifier_v2.joblib").read_bytes() == model.read_bytes()
    with pytest.raises(ValueError, match="checksum"):
        installer.install(archive, "0" * 64, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_archive_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.joblib", b"bad")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="members"):
        module("install_model").install(archive, sha, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()
