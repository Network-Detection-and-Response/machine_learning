"""Deterministic partitions with no repeated model input across partitions."""
from itertools import combinations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .features import FEATURE_NAMES

NO_PORT_INDICES = tuple(i for i, name in enumerate(FEATURE_NAMES)
                        if name not in {'dst_port', 'is_well_known_port'})


def feature_groups(matrix, indices=NO_PORT_INDICES):
    # RF converts inputs to float32: group vectors at that precision as well.
    values = np.asarray(matrix[:, indices], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Features must be finite at model float32 precision')
    return np.unique(values, axis=0, return_inverse=True)[1]


def combined_capture_groups(vectors, captures):
    """Union captures sharing an input vector; both separation rules then hold."""
    _, capture_ids = np.unique(np.asarray(captures, dtype=str), return_inverse=True)
    parents = np.arange(capture_ids.max() + 1)

    def root(value):
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    first_capture = {}
    for vector, capture in zip(vectors, capture_ids):
        if vector in first_capture:
            parents[root(capture)] = root(first_capture[vector])
        else:
            first_capture[vector] = capture
    return np.asarray([root(capture) for capture in capture_ids])


def partition_rows(labels, groups, seed=42):
    """Approximately 60/20/20 by group; all classes must occur in each part.

    Candidate seeds are accepted using class coverage only, never model scores.
    Group fractions can produce uneven row counts for highly repeated vectors.
    """
    labels, groups = np.asarray(labels), np.asarray(groups)
    classes = set(labels)
    support = {str(c): len(np.unique(groups[labels == c])) for c in classes}
    if any(value < 3 for value in support.values()):
        raise ValueError(f'Each class needs >=3 independent groups for train/calibration/test; '
                         f'found {support}. Collect more independent captures/groups.')
    for attempt in range(128):
        candidate_seed = seed + attempt
        train_cal, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                              random_state=candidate_seed).split(labels, labels, groups))
        train_local, cal_local = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                                    random_state=candidate_seed).split(
                                        labels[train_cal], labels[train_cal], groups[train_cal]))
        parts = {'train': train_cal[train_local], 'calibration': train_cal[cal_local], 'test': test}
        if all(set(labels[idx]) == classes for idx in parts.values()):
            return parts, candidate_seed
    raise ValueError('Cannot split groups with all classes present. Collect more independent groups.')


def overlap_counts(parts, groups):
    return {f'{left}_{right}': len(set(groups[parts[left]]) & set(groups[parts[right]]))
            for left, right in combinations(parts, 2)}
