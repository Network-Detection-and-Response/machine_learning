import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from ndr_ml.evaluate import evaluate, file_sha256
from ndr_ml.features import FEATURE_NAMES
from ndr_ml.train import CLASSES


class InferenceOnlyModel:
    classes_ = np.asarray(sorted(CLASSES))
    n_features_in_ = len(FEATURE_NAMES)

    def fit(self, *args, **kwargs):
        raise AssertionError('Evaluation must never fit the model')

    def predict_proba(self, matrix):
        return np.full((len(matrix), len(CLASSES)), .25)


def write_csv(path, offset=0, capture='train-capture'):
    rows = [dict(dst_port=80, duration_ms=10+i+offset, total_packets=3+i,
                 total_bytes=100*(i+1), syn=1, ack=1, rst=0, label=label)
            for i, label in enumerate(CLASSES)]
    if capture is not None:
        for row in rows:
            row['capture_id'] = capture
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def evaluation_case(tmp_path):
    reference, evaluation_csv, artifact = (tmp_path / name for name in
                                          ('reference.csv', 'evaluation.csv', 'model.joblib'))
    write_csv(reference)
    write_csv(evaluation_csv, offset=100, capture='new-capture')
    joblib.dump(dict(model=InferenceOnlyModel(), feature_names=FEATURE_NAMES, classes=CLASSES,
                     metadata=dict(artifact_version='2', feature_profile='no_ports',
                                   source_sha256=file_sha256(reference)),
                     versions=dict(scikit_learn=sklearn.__version__)), artifact)
    return artifact, evaluation_csv, reference


def test_evaluate_without_fitting_and_with_disjoint_provenance(evaluation_case):
    report = evaluate(*evaluation_case)
    assert report['reference_source_verified'] is True
    assert report['independent_capture_validation'] is True
    assert report['deployment_domain_verified'] is False
    assert report['shared_capture_ids'] == 0
    assert report['feature_overlap']['shared_unique_vectors'] == 0
    assert report['metrics']['log_loss'] == pytest.approx(np.log(4))
    assert report['metrics']['brier_multiclass'] == pytest.approx(.75)


def test_wrong_reference_hash_is_rejected(evaluation_case):
    artifact, evaluation_csv, reference = evaluation_case
    write_csv(reference, offset=999)
    with pytest.raises(ValueError, match='SHA-256'):
        evaluate(artifact, evaluation_csv, reference)


def test_same_source_is_explicitly_not_independent(evaluation_case):
    artifact, _, reference = evaluation_case
    report = evaluate(artifact, reference, reference)
    assert report['same_source_as_training'] is True
    assert report['independent_capture_validation'] is False
    assert report['feature_overlap']['evaluation_row_fraction'] == 1


def test_port_changes_and_renamed_captures_do_not_hide_feature_overlap(evaluation_case):
    artifact, evaluation_csv, reference = evaluation_case
    frame = pd.read_csv(reference)
    frame['dst_port'] = 65535
    frame['capture_id'] = 'renamed-capture'
    frame.to_csv(evaluation_csv, index=False)
    report = evaluate(artifact, evaluation_csv, reference)
    assert report['same_source_as_training'] is False
    assert report['shared_capture_ids'] == 0
    assert report['feature_overlap']['evaluation_rows'] == 4
    assert report['independent_capture_validation'] is False


@pytest.mark.parametrize('capture', [None, '', 'train-capture'])
def test_missing_or_repeated_capture_provenance_is_not_independent(evaluation_case, capture):
    artifact, evaluation_csv, reference = evaluation_case
    write_csv(evaluation_csv, offset=100, capture=capture)
    report = evaluate(artifact, evaluation_csv, reference)
    assert report['feature_overlap']['evaluation_rows'] == 0
    assert report['independent_capture_validation'] is False


def test_invalid_model_probabilities_are_rejected(evaluation_case, monkeypatch):
    monkeypatch.setattr(InferenceOnlyModel, 'predict_proba',
                        lambda self, matrix: np.full((len(matrix), 4), np.nan))
    with pytest.raises(ValueError, match='invalid probability'):
        evaluate(*evaluation_case)


def test_metrics_respect_non_alphabetical_model_class_order(evaluation_case, monkeypatch):
    monkeypatch.setattr(InferenceOnlyModel, 'classes_', np.asarray(CLASSES))
    monkeypatch.setattr(InferenceOnlyModel, 'predict_proba',
                        lambda self, matrix: .96 * np.eye(4) + .01)
    report = evaluate(*evaluation_case)
    assert report['metrics']['f1_macro'] == pytest.approx(1)
    assert report['metrics']['log_loss'] == pytest.approx(-np.log(.97))
