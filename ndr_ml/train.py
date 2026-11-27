"""Train, calibrate and evaluate on disjoint groups of labelled flow rows."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import Pipeline

from .features import FEATURE_NAMES, feature_matrix
from .validation import (NO_PORT_INDICES, combined_capture_groups, feature_groups,
                         overlap_counts, partition_rows)

CLASSES = ('Normal', 'PortScan', 'DDoS', 'BruteForce')
NUMERIC_FIELDS = ('dst_port', 'duration_ms', 'total_packets', 'total_bytes', 'syn', 'ack', 'rst')


def read_training_data(path):
    df = pd.read_csv(path)
    missing = set(NUMERIC_FIELDS + ('label',)) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if df.empty or df.label.isna().any() or set(df.label) != set(CLASSES):
        raise ValueError('Training requires nonempty rows with exactly the four supported classes')
    for name in NUMERIC_FIELDS:
        numeric = pd.to_numeric(df[name], errors='raise').to_numpy(dtype=float)
        if (not np.isfinite(numeric).all() or (numeric < 0).any()
                or (numeric > 2**53 - 1).any() or (numeric != np.floor(numeric)).any()):
            raise ValueError(f'{name} must contain finite nonnegative integers <=2**53-1')
        df[name] = numeric.astype(np.int64)
    flows = [dict(dst_port=row.dst_port, duration_ms=row.duration_ms,
                  total_packets=row.total_packets, total_bytes=row.total_bytes,
                  tcp_flags=dict(syn=row.syn, ack=row.ack, rst=row.rst))
             for row in df.itertuples()]
    return df, feature_matrix(flows), df.label.to_numpy()


def probability_metrics(labels, probabilities, model_classes):
    classes = list(model_classes)
    pred = np.asarray(classes)[np.argmax(probabilities, axis=1)]
    one_hot = np.column_stack([labels == c for c in classes])
    confidence = probabilities.max(axis=1)
    correct = pred == labels
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(float((bins == b).mean()) * abs(float(correct[bins == b].mean())
              - float(confidence[bins == b].mean())) for b in range(10) if (bins == b).any())
    return dict(f1_macro=float(f1_score(labels, pred, labels=CLASSES, average='macro')),
                log_loss=float(log_loss(labels, probabilities, labels=classes)),
                brier_multiclass=float(np.square(probabilities - one_hot).sum(axis=1).mean()),
                ece_10_bins=ece, classes=list(CLASSES),
                confusion_matrix=confusion_matrix(labels, pred, labels=CLASSES).tolist(),
                report=classification_report(labels, pred, labels=CLASSES,
                                             output_dict=True, zero_division=0))


def train_bundle(matrix, labels, captures=None, *, split='feature', seed=42,
                 n_estimators=120, n_jobs=2):
    """Freeze RF before calibration; the held-out test is used only for reporting."""
    vector_ids = feature_groups(matrix)
    if split == 'capture':
        if captures is None or pd.isna(captures).any() or any(not str(c).strip() for c in captures):
            raise ValueError('Capture split requires nonempty capture_id for every row')
        groups = combined_capture_groups(vector_ids, captures)
    elif split == 'feature':
        groups = vector_ids
    else:
        raise ValueError('split must be feature or capture')
    parts, selected_seed = partition_rows(labels, groups, seed)
    overlaps = overlap_counts(parts, vector_ids)
    if any(overlaps.values()):
        raise RuntimeError('Unexpected feature leakage across partitions')
    train, calibration, test = (parts[name] for name in ('train', 'calibration', 'test'))
    select = ColumnTransformer([('no_ports', 'passthrough', list(NO_PORT_INDICES))],
                               remainder='drop', verbose_feature_names_out=False)
    train_x = select.fit_transform(matrix[train])
    forest = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=2,
                                    max_depth=22, class_weight='balanced_subsample',
                                    n_jobs=n_jobs, random_state=seed)
    forest.fit(train_x, labels[train])
    calibrated = CalibratedClassifierCV(FrozenEstimator(forest), method='sigmoid')
    calibrated.fit(select.transform(matrix[calibration]), labels[calibration])
    model = Pipeline([('select', select), ('classifier', calibrated)])
    test_x = select.transform(matrix[test])
    before = probability_metrics(labels[test], forest.predict_proba(test_x), forest.classes_)
    after = probability_metrics(labels[test], model.predict_proba(matrix[test]), model.classes_)
    shifted = matrix[test].copy()
    shifted[:, FEATURE_NAMES.index('dst_port')] = 65535
    shifted[:, FEATURE_NAMES.index('is_well_known_port')] = 0
    port_difference = float(np.max(np.abs(model.predict_proba(matrix[test]) - model.predict_proba(shifted))))
    metadata = dict(artifact_version='2', feature_profile='no_ports',
                    validation_type=f'{split}_group_holdout', calibration_method='sigmoid',
                    trained_at_utc=datetime.now(timezone.utc).isoformat())
    versions = dict(python=platform.python_version(), scikit_learn=sklearn.__version__,
                    numpy=np.__version__, pandas=pd.__version__, joblib=joblib.__version__)
    metrics = dict(**metadata, seed=seed, split_seed=selected_seed, versions=versions,
                   feature_names=list(FEATURE_NAMES),
                   selected_feature_names=[FEATURE_NAMES[i] for i in NO_PORT_INDICES],
                   partitions={name: dict(rows=len(idx), groups=len(np.unique(groups[idx])),
                               classes={c: int(np.sum(labels[idx] == c)) for c in CLASSES},
                               row_indices_sha256=hashlib.sha256(np.asarray(idx, dtype='<i8').tobytes()).hexdigest())
                               for name, idx in parts.items()},
                   feature_group_overlap=overlaps,
                   calibration_before=before, calibration_after=after,
                   f1_macro=after['f1_macro'],
                   port_shift_max_probability_difference=port_difference,
                   forest_parameters=forest.get_params(),
                   important_features=sorted(zip([FEATURE_NAMES[i] for i in NO_PORT_INDICES],
                                                 map(float, forest.feature_importances_)), key=lambda x: -x[1]),
                   independent_capture_validation=split == 'capture',
                   deployment_validated=False,
                   limitations=['CICIDS2017 flow byte and TCP flag semantics may differ from the sensor.',
                                'Feature grouping prevents exact-vector leakage, not capture/session leakage.',
                                'DDoS label combines DoS and DDoS; flow-only BruteForce identification is limited.',
                                'Probabilities are calibrated on the sampled dataset, not deployment prevalence.',
                                'The model is a research candidate; independent sensor capture validation is still required.'])
    if captures is not None:
        metrics['capture_overlap'] = overlap_counts(parts, np.asarray(captures, dtype=str))
    return dict(model=model, feature_names=FEATURE_NAMES, classes=CLASSES,
                metadata=metadata, versions=versions), metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--out', default='models/ndr_classifier_v2.joblib')
    parser.add_argument('--metrics', default='models/metrics_v2.json')
    parser.add_argument('--split', choices=('feature', 'capture'), default='feature')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-jobs', type=int, default=2)
    parser.add_argument('--trees', type=int, default=120)
    args = parser.parse_args(argv)
    if not 1 <= args.n_jobs <= 4 or args.trees < 1:
        parser.error('--n-jobs must be 1..4 and --trees must be positive')
    df, matrix, labels = read_training_data(args.csv)
    print(f'Training {len(labels):,} rows using {args.split} groups; no port features.', flush=True)
    bundle, metrics = train_bundle(matrix, labels, df.get('capture_id'), split=args.split,
                                  seed=args.seed, n_estimators=args.trees, n_jobs=args.n_jobs)
    metrics['source_sha256'] = hashlib.sha256(Path(args.csv).read_bytes()).hexdigest()
    metrics['source_file'] = Path(args.csv).name
    bundle['metadata']['source_sha256'] = metrics['source_sha256']
    out, report = Path(args.out), Path(args.metrics)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    metrics['artifact_sha256'] = hashlib.sha256(out.read_bytes()).hexdigest()
    report.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({key: metrics[key] for key in ('validation_type', 'f1_macro',
                     'feature_group_overlap', 'port_shift_max_probability_difference')}, indent=2))
    print(f'Model: {out}\nMetrics: {report}')


if __name__ == '__main__':
    main()
