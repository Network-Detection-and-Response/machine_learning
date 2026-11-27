import joblib
import numpy as np
import pandas as pd
import pytest

from ndr_ml.features import FEATURE_NAMES, feature_matrix
from ndr_ml.train import CLASSES, read_training_data, train_bundle
from ndr_ml.validation import (combined_capture_groups, feature_groups,
                               overlap_counts, partition_rows)


def sample_data():
    rows = [dict(dst_port=80, duration_ms=10+i, total_packets=3+i,
                 total_bytes=100*(i+1), tcp_flags={'syn': 1, 'ack': 1, 'rst': 0})
            for i in range(160)]
    matrix = feature_matrix(rows)
    labels = np.asarray([CLASSES[i // 40] for i in range(160)])
    return matrix, labels


def test_duplicate_inputs_never_cross_partitions_and_split_is_deterministic():
    matrix, labels = sample_data()
    duplicate = matrix.copy()
    duplicate[:, 3] = 65535  # ports cannot distinguish model inputs
    duplicate[:, 13] = 0
    matrix = np.vstack([matrix, duplicate])
    labels = np.tile(labels, 2)
    groups = feature_groups(matrix)
    np.testing.assert_array_equal(groups[:160], groups[160:])
    first, seed = partition_rows(labels, groups)
    second, other_seed = partition_rows(labels, groups)
    assert seed == other_seed
    assert set(np.concatenate(list(first.values()))) == set(range(320))
    assert sum(map(len, first.values())) == 320
    assert all(value == 0 for value in overlap_counts(first, groups).values())
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
        assert set(labels[first[name]]) == set(CLASSES)


def test_float32_equivalent_inputs_are_grouped():
    matrix, _ = sample_data()
    matrix = matrix[:2].copy()
    matrix[1] = matrix[0]
    matrix[1, 2] += 1e-7
    assert feature_groups(matrix)[0] == feature_groups(matrix)[1]


def test_capture_components_preserve_cross_capture_duplicates():
    groups = combined_capture_groups(np.array([0, 1, 1, 2, 3]), ['a', 'a', 'b', 'b', 'c'])
    assert len(set(groups[:4])) == 1
    assert groups[4] != groups[0]


def test_impossible_capture_holdout_fails_without_row_split_fallback():
    matrix, labels = sample_data()
    with pytest.raises(ValueError, match='independent groups'):
        train_bundle(matrix, labels, np.asarray(['single'] * len(labels)), split='capture')
    with pytest.raises(ValueError, match='capture_id'):
        train_bundle(matrix, labels, split='capture')


def test_calibrated_pipeline_roundtrip_and_port_invariance(tmp_path):
    matrix, labels = sample_data()
    bundle, metrics = train_bundle(matrix, labels, n_estimators=8, n_jobs=1)
    path = tmp_path / 'model.joblib'
    joblib.dump(bundle, path)
    model = joblib.load(path)['model']
    probabilities = model.predict_proba(matrix)
    assert model.n_features_in_ == len(FEATURE_NAMES)
    assert model.named_steps['classifier'].calibrated_classifiers_[0].estimator.__class__.__name__ == 'FrozenEstimator'
    assert metrics['independent_capture_validation'] is False
    assert all(v == 0 for v in metrics['feature_group_overlap'].values())
    assert metrics['calibration_after']['log_loss'] >= 0
    assert metrics['calibration_after']['brier_multiclass'] >= 0
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    changed = matrix.copy()
    changed[:, 3] = 22
    changed[:, 13] = 1
    np.testing.assert_allclose(probabilities, model.predict_proba(changed), atol=1e-12)
    assert metrics['port_shift_max_probability_difference'] <= 1e-12


@pytest.mark.parametrize('invalid', [np.inf, np.nan, -1, 1.5])
def test_training_rejects_invalid_counts_instead_of_silent_truncation(tmp_path, invalid):
    rows = [dict(dst_port=80, duration_ms=10, total_packets=3,
                 total_bytes=100, syn=1, ack=1, rst=0, label=c) for c in CLASSES]
    rows[0]['total_packets'] = invalid
    path = tmp_path / 'bad.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_training_data(path)
