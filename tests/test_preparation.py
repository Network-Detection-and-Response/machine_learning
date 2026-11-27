import importlib.util
from pathlib import Path
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('prepare', Path(__file__).parents[1] / 'scripts/prepare_cicids2017.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def row():
    return dict(zip(prepare.INPUT, [80, 1501, 2, 3, 120, 180, 1, 1, 0, 'BENIGN']))


def test_conversion_units_and_counters():
    result = prepare.convert(pd.DataFrame([row()])).iloc[0]
    assert result.duration_ms == 2
    assert result.total_packets == 5
    assert result.total_bytes == 300
    assert result.label == 'Normal'


@pytest.mark.parametrize('field,value', [('Total Fwd Packets', -1),
    ('Total Length of Fwd Packets', -10), ('Destination Port', 80.5),
    ('SYN Flag Count', .5), ('Flow Duration', 1e30)])
def test_invalid_original_counters_cannot_cancel_or_truncate(field, value):
    invalid = row()
    invalid[field] = value
    assert prepare.convert(pd.DataFrame([invalid])).empty
