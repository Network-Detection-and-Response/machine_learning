"""Evaluate a trusted v2 model on labelled flows without fitting any estimator."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from .api import load_bundle
from .train import CLASSES, probability_metrics, read_training_data
from .validation import feature_groups


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def capture_values(frame):
    if 'capture_id' not in frame or frame.capture_id.isna().any():
        return None
    values = frame.capture_id.astype(str).str.strip().to_numpy()
    return values if all(values) else None


def evaluate(model_path, csv_path, reference_csv):
    """Audit against the entire source dataset, not just its fitted partition.

    The reference hash must match the source bound into the artifact during
    training. Capture identifiers are supplied provenance, not independently
    authenticated evidence of capture origin or deployment-domain equivalence.
    """
    model_path, csv_path, reference_csv = map(Path, (model_path, csv_path, reference_csv))
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        bundle = load_bundle(model_path)
    if bundle is None:
        raise FileNotFoundError(f'Model artifact not found: {model_path}')
    metadata = bundle.get('metadata', {})
    if metadata.get('artifact_version') != '2' or metadata.get('feature_profile') != 'no_ports':
        raise ValueError('Evaluation requires a v2 no_ports artifact with training provenance')
    if bundle.get('versions', {}).get('scikit_learn') != sklearn.__version__:
        raise ValueError('Artifact scikit-learn version must match the evaluation environment')
    reference_hash = file_sha256(reference_csv)
    if reference_hash != metadata.get('source_sha256'):
        raise ValueError('Reference CSV SHA-256 does not match the artifact training source')
    evaluation_hash = file_sha256(csv_path)
    reference_frame, reference_matrix, _ = read_training_data(reference_csv)
    frame, matrix, labels = read_training_data(csv_path)
    combined = feature_groups(np.vstack([reference_matrix, matrix]))
    reference_groups = combined[:len(reference_matrix)]
    evaluation_groups = combined[len(reference_matrix):]
    repeated = np.isin(evaluation_groups, np.unique(reference_groups))
    shared_vectors = len(set(reference_groups) & set(evaluation_groups))
    reference_captures, evaluation_captures = capture_values(reference_frame), capture_values(frame)
    captures_available = reference_captures is not None and evaluation_captures is not None
    capture_overlap = (len(set(reference_captures) & set(evaluation_captures))
                       if captures_available else None)
    same_source = evaluation_hash == reference_hash
    checks_passed = bool(captures_available and capture_overlap == 0
                         and shared_vectors == 0 and not same_source)
    model = bundle['model']
    classes = tuple(model.classes_)
    probabilities = np.asarray(model.predict_proba(matrix), dtype=np.float64)
    if (probabilities.shape != (len(matrix), len(CLASSES))
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError('Model returned an invalid probability distribution')
    # sklearn log_loss assumes alphabetically ordered probability columns even
    # when labels= is provided. Respect an artifact's arbitrary class ordering.
    ordered_classes = tuple(sorted(CLASSES))
    probabilities = probabilities[:, [classes.index(name) for name in ordered_classes]]
    return dict(evaluation_type='external_labelled_flows_without_refitting',
                evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
                rows=len(frame), classes={c: int(np.sum(labels == c)) for c in CLASSES},
                artifact_sha256=file_sha256(model_path), source_sha256=evaluation_hash,
                reference_source_sha256=reference_hash,
                reference_source_verified=True, same_source_as_training=same_source,
                feature_profile='no_ports',
                feature_overlap=dict(shared_unique_vectors=shared_vectors,
                                     evaluation_rows=int(repeated.sum()),
                                     evaluation_row_fraction=float(repeated.mean()),
                                     precision='float32_no_port_model_inputs'),
                capture_provenance_available=captures_available,
                shared_capture_ids=capture_overlap,
                independent_capture_validation=checks_passed,
                deployment_domain_verified=False,
                metrics=probability_metrics(labels, probabilities, ordered_classes),
                limitations=[
                    'Capture independence relies on the supplied capture_id provenance; it is not authenticated.',
                    'Zero overlap does not establish independence from related sessions or matching sensor semantics.',
                    'Matching the deployment domain, labels, and class prevalence still requires external validation.',
                    'When independent_capture_validation is false, these scores are not an independent evaluation.',
                ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='models/ndr_classifier_v2.joblib',
                        help='Trusted, locally trained artifact only')
    parser.add_argument('--csv', required=True, help='Labelled evaluation CSV with all four classes')
    parser.add_argument('--reference-csv', required=True,
                        help='Exact source CSV identified by the artifact source_sha256')
    parser.add_argument('--out', default='reports/independent_evaluation.json')
    args = parser.parse_args(argv)
    report = evaluate(args.model, args.csv, args.reference_csv)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(f1_macro=report['metrics']['f1_macro'],
                         independent_capture_validation=report['independent_capture_validation'],
                         report=str(output)), indent=2))


if __name__ == '__main__':
    main()
