from uuid import UUID, uuid4

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from ndr_ml.api import app, CLASSES, MAX_COUNTER, load_model
from ndr_ml.features import extract_features, feature_matrix, FEATURE_NAMES


FLOW = dict(flow_id='e3cedfae-6b9b-457f-b8a2-e43272ae58d3',
            src_ip='192.168.1.50', dst_ip='10.0.0.5',
            src_port=54321, dst_port=443, protocol='TCP', duration_ms=1500,
            total_packets=45, total_bytes=35000,
            tcp_flags=dict(syn=1, ack=40, rst=0))


class Model:
    # Deliberately different from the public class order.
    classes_ = np.array(['DDoS', 'Normal', 'BruteForce', 'PortScan'])

    def predict_proba(self, x):
        self.seen_matrix = x.copy()
        return np.tile(np.array([.1, .1, .1, .7]), (len(x), 1))


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv('MODEL_PATH', str(tmp_path / 'missing.joblib'))
    with TestClient(app) as client:
        yield client


def test_features():
    x = extract_features(FLOW)
    assert len(x) == len(FEATURE_NAMES)
    assert x[7] == 35000 / 45
    assert x[8] == 30


def test_untrained_returns_503(client):
    assert client.get('/health').json()['model_loaded'] is False
    assert client.get('/ready').status_code == 503
    for endpoint in ('/predict', '/predict_batch'):
        assert client.post(endpoint, json={'flows': [FLOW]}).status_code == 503


@pytest.mark.parametrize('changes', [
    {'total_packets': 1},
    {'total_packets': 0, 'tcp_flags': {}},
    {'duration_ms': -1},
    {'total_bytes': MAX_COUNTER + 1},
    {'total_bytes': True},
    {'total_bytes': 1.5},
    {'dst_port': 65536},
    {'src_port': -1},
    {'flow_id': 'not-a-uuid'},
    {'src_ip': 'not-an-address'},
    {'protocol': 'UNKNOWN'},
    {'protocol': 'UDP'},
    {'tcp_flags': {'syn': -1}},
])
def test_schema_validation(client, changes):
    assert client.post('/predict', json={'flows': [{**FLOW, **changes}]}).status_code == 422


@pytest.mark.parametrize('endpoint', ['/predict', '/predict_batch'])
def test_batch_preserves_order_class_mapping_and_feature_parity(client, endpoint):
    model = Model()
    app.state.model = model
    flows = [FLOW, {**FLOW, 'flow_id': str(uuid4()), 'duration_ms': 0},
             {**FLOW, 'flow_id': str(uuid4()), 'protocol': 'udp', 'tcp_flags': {}}]
    response = client.post(endpoint, json={'flows': flows})
    assert response.status_code == 200
    results = response.json()['predictions']
    assert [item['flow_id'] for item in results] == [flow['flow_id'] for flow in flows]
    assert len(results) == len(flows)
    for result in results:
        assert result['predicted_class'] == 'PortScan'
        assert result['probabilities'] == {'Normal': .1, 'PortScan': .7, 'DDoS': .1, 'BruteForce': .1}
        assert result['ml_confidence'] == pytest.approx(.9)
        assert sum(result['probabilities'].values()) == pytest.approx(1)
    np.testing.assert_array_equal(model.seen_matrix, feature_matrix(flows))


def test_duplicate_normalized_uuids_are_rejected(client):
    alternate = {**FLOW, 'flow_id': UUID(FLOW['flow_id']).hex.upper()}
    response = client.post('/predict', json={'flows': [FLOW, alternate]})
    assert response.status_code == 422


def test_batch_limits(client):
    app.state.model = Model()
    assert client.post('/predict', json={'flows': []}).status_code == 422
    flows = [{**FLOW, 'flow_id': str(uuid4())} for _ in range(501)]
    assert client.post('/predict', json={'flows': flows}).status_code == 422
    response = client.post('/predict', json={'flows': flows[:500]})
    assert response.status_code == 200
    assert len(response.json()['predictions']) == 500


@pytest.mark.parametrize('output', [
    [[float('nan'), .2, .3, .5]],
    [[float('inf'), .2, .3, .5]],
    [[-.1, .2, .3, .6]],
    [[1.1, -.1, 0, 0]],
    [[.2, .2, .2, .2]],
    [[.1, .2, .7]],
    [[.1, .2, .3, .4], [.1, .2, .3, .4]],
    ['not probabilities'],
    None,
])
def test_invalid_model_output_fails_closed(client, output):
    class InvalidModel(Model):
        def predict_proba(self, x):
            return output
    app.state.model = InvalidModel()
    assert client.post('/predict', json={'flows': [FLOW]}).status_code == 503


def test_inference_exception_is_503_without_internal_details(client):
    class BrokenModel(Model):
        def predict_proba(self, x):
            raise RuntimeError('private model implementation detail')
    app.state.model = BrokenModel()
    response = client.post('/predict', json={'flows': [FLOW]})
    assert response.status_code == 503
    assert 'private model' not in response.text


def test_changed_class_schema_is_rejected(client):
    model = Model()
    model.classes_ = np.array(['Normal'] * 4)
    app.state.model = model
    assert client.post('/predict', json={'flows': [FLOW]}).status_code == 503


def fitted_bundle():
    x = np.random.default_rng(42).uniform(size=(12, len(FEATURE_NAMES)))
    model = RandomForestClassifier(n_estimators=2, random_state=42, n_jobs=1)
    model.fit(x, list(CLASSES) * 3)
    return {'model': model, 'feature_names': FEATURE_NAMES, 'classes': CLASSES,
            'metadata': {'artifact_version': '2', 'feature_profile': 'no_ports',
                         'validation_type': 'feature_group_holdout',
                         'calibration_method': 'sigmoid', 'private_key': 'not-public'}}


def test_load_artifact_readiness_and_prediction(tmp_path, monkeypatch):
    path = tmp_path / 'model.joblib'
    joblib.dump(fitted_bundle(), path)
    monkeypatch.setenv('MODEL_PATH', str(path))
    with TestClient(app) as client:
        response = client.get('/ready')
        assert response.status_code == 200
        ready = response.json()
        assert ready['feature_count'] == len(FEATURE_NAMES)
        assert ready['model']['artifact_version'] == '2'
        assert 'private_key' not in ready['model']
        assert client.get('/health').json()['model_loaded'] is True
        assert client.post('/predict', json={'flows': [FLOW]}).status_code == 200


@pytest.mark.parametrize('broken', ['corrupt', 'schema', 'class', 'width', 'not_bundle'])
def test_bad_artifact_keeps_liveness_but_not_readiness(tmp_path, monkeypatch, broken):
    path = tmp_path / 'broken.joblib'
    bundle = fitted_bundle()
    if broken == 'corrupt':
        path.write_bytes(b'not a model')
    else:
        if broken == 'schema':
            bundle['feature_names'] = tuple(reversed(FEATURE_NAMES))
        elif broken == 'class':
            bundle['model'].classes_ = np.array(['Normal'] * 4)
        elif broken == 'width':
            bundle['model'].n_features_in_ = 3
        elif broken == 'not_bundle':
            bundle = ['invalid']
        joblib.dump(bundle, path)
    monkeypatch.setenv('MODEL_PATH', str(path))
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/health').json()['model_loaded'] is False
        assert client.get('/ready').status_code == 503
        assert client.post('/predict', json={'flows': [FLOW]}).status_code == 503


def test_load_model_compatibility(tmp_path):
    assert load_model(tmp_path / 'absent.joblib') is None
    path = tmp_path / 'model.joblib'
    joblib.dump(fitted_bundle(), path)
    assert set(load_model(path).classes_) == set(CLASSES)
