"""Go-backend compatible, fail-closed ML inference API."""
import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path
import ipaddress
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator
from .features import FEATURE_NAMES, feature_matrix

CLASSES = ('Normal', 'PortScan', 'DDoS', 'BruteForce')
MAX_COUNTER = 2**53 - 1  # Integers remain exact when converted to float64 features.
logger = logging.getLogger(__name__)

class TCPFlags(BaseModel):
    syn: int = Field(default=0, ge=0, le=MAX_COUNTER, strict=True)
    ack: int = Field(default=0, ge=0, le=MAX_COUNTER, strict=True)
    rst: int = Field(default=0, ge=0, le=MAX_COUNTER, strict=True)

class Flow(BaseModel):
    flow_id: str
    src_ip: str
    dst_ip: str
    src_mac: str | None = None
    dst_mac: str | None = None
    src_port: int = Field(ge=0, le=65535, strict=True)
    dst_port: int = Field(ge=0, le=65535, strict=True)
    protocol: str
    duration_ms: int = Field(ge=0, le=MAX_COUNTER, strict=True)
    total_packets: int = Field(ge=0, le=MAX_COUNTER, strict=True)
    total_bytes: int = Field(ge=0, le=MAX_COUNTER, strict=True)
    tcp_flags: TCPFlags = Field(default_factory=TCPFlags)

    @field_validator('flow_id')
    @classmethod
    def valid_id(cls, value: str) -> str:
        from uuid import UUID
        return str(UUID(value))

    @field_validator('src_ip', 'dst_ip')
    @classmethod
    def valid_ip(cls, value: str) -> str:
        return str(ipaddress.ip_address(value))

    @field_validator('protocol')
    @classmethod
    def valid_protocol(cls, value: str) -> str:
        proto = value.upper()
        if proto not in {'TCP', 'UDP', 'ICMP'}:
            raise ValueError('protocol must be TCP, UDP or ICMP')
        return proto

    @model_validator(mode='after')
    def valid_flags(self):
        if self.total_packets == 0 and self.total_bytes:
            raise ValueError('bytes without packets')
        flags = self.tcp_flags
        if max(flags.syn, flags.ack, flags.rst) > self.total_packets:
            raise ValueError('TCP flag count exceeds packets')
        if self.protocol != 'TCP' and any((flags.syn, flags.ack, flags.rst)):
            raise ValueError('non-TCP flow has TCP flags')
        return self

class PredictRequest(BaseModel):
    flows: list[Flow] = Field(min_length=1, max_length=500)

    @model_validator(mode='after')
    def unique_ids(self):
        if len({flow.flow_id for flow in self.flows}) != len(self.flows):
            raise ValueError('flow_id must be unique within a batch')
        return self

class Prediction(BaseModel):
    flow_id: str
    probabilities: dict[str, float]
    predicted_class: str
    ml_confidence: float
    anomaly_indicators: list[str]

class PredictResponse(BaseModel):
    predictions: list[Prediction]


def explain(flow: Flow) -> list[str]:
    p = max(flow.total_packets, 1)
    f = flow.tcp_flags
    factors = []
    if f.syn / p > 0.7 and f.ack / p < 0.1 and flow.protocol == 'TCP':
        factors.append('high_syn_low_ack_ratio')
    if f.rst / p > 0.3 and flow.protocol == 'TCP':
        factors.append('high_rst_ratio')
    if flow.total_packets and flow.total_bytes / p < 60:
        factors.append('small_packets')
    if flow.total_packets > 100 and flow.duration_ms > 0 and flow.total_packets * 1000 / flow.duration_ms > 1000:
        factors.append('high_packets_per_second')
    return factors


def load_bundle(path: Path):
    if not path.is_file():
        return None
    bundle = joblib.load(path)  # Load ONLY locally trained, trusted artifacts.
    if not isinstance(bundle, dict):
        raise RuntimeError('Invalid model bundle')
    if tuple(bundle.get('feature_names', [])) != FEATURE_NAMES:
        raise RuntimeError('Feature schema mismatch')
    model = bundle.get('model')
    classes = tuple(getattr(model, 'classes_', ()))
    if len(classes) != len(CLASSES) or set(classes) != set(CLASSES):
        raise RuntimeError('Model class schema mismatch')
    if not callable(getattr(model, 'predict_proba', None)):
        raise RuntimeError('Model does not support probability inference')
    if getattr(model, 'n_features_in_', len(FEATURE_NAMES)) != len(FEATURE_NAMES):
        raise RuntimeError('Model input width mismatch')
    return bundle


def load_model(path: Path):
    bundle = load_bundle(path)
    return None if bundle is None else bundle['model']

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_metadata = {}
    try:
        bundle = load_bundle(Path(os.getenv('MODEL_PATH', 'models/ndr_classifier_v2.joblib')))
        if bundle is not None:
            app.state.model = bundle['model']
            metadata = bundle.get('metadata', {})
            if isinstance(metadata, dict):
                app.state.model_metadata = {
                    key: metadata[key] for key in (
                        'artifact_version', 'feature_profile', 'validation_type',
                        'calibration_method', 'trained_at_utc',
                    ) if isinstance(metadata.get(key), str)
                }
    except Exception:
        # Keep liveness available to operators, but never serve a broken artifact.
        logger.exception('Model artifact could not be loaded')
    yield

app = FastAPI(title='NDR ML Detector', version='2.0.0', lifespan=lifespan)

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': app.state.model is not None}

@app.get('/ready')
def ready():
    if app.state.model is None:
        raise HTTPException(503, 'Model unavailable: check MODEL_PATH and the server log')
    return {'status': 'ready', 'model': app.state.model_metadata,
            'classes': list(CLASSES), 'feature_count': len(FEATURE_NAMES)}

@app.post('/predict', response_model=PredictResponse)
def predict(request: PredictRequest):
    model = app.state.model
    if model is None:
        raise HTTPException(503, 'Model unavailable')
    flows = request.flows
    try:
        matrix = feature_matrix([f.model_dump() for f in flows])
        raw = np.asarray(model.predict_proba(matrix), dtype=np.float64)
        classes = tuple(model.classes_)
    except Exception as exc:
        logger.exception('Model inference failed')
        raise HTTPException(503, 'Model inference failed') from exc
    if (raw.shape != (len(flows), len(CLASSES)) or not np.isfinite(raw).all()
            or len(classes) != len(CLASSES) or set(classes) != set(CLASSES)):
        raise HTTPException(503, 'Invalid model output')
    order = {name: idx for idx, name in enumerate(classes)}
    predictions = []
    for flow, values in zip(flows, raw):
        probs = {name: float(values[order[name]]) for name in CLASSES}
        if any(not 0 <= v <= 1 for v in probs.values()) or abs(sum(probs.values()) - 1) > 1e-6:
            raise HTTPException(503, 'Invalid probability distribution')
        top = max(probs, key=probs.get)
        predictions.append(Prediction(flow_id=flow.flow_id, probabilities=probs,
                          predicted_class=top, ml_confidence=1 - probs['Normal'],
                          anomaly_indicators=explain(flow)))
    return PredictResponse(predictions=predictions)

@app.post('/predict_batch', response_model=PredictResponse)
def predict_batch(request: PredictRequest):
    return predict(request)
