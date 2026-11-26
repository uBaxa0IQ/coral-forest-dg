import importlib.util
from pathlib import Path
import zipfile
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('intake', Path(__file__).parents[1] / 'tools/run_cross_collection_intake.py')
intake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(intake)


def sample():
    return pd.DataFrame({'LCLid': ['a'] * 5 + ['b'], 'stdorToU': ['Std'] * 6,
                         'DateTime': ['2013-01-01 00:00:00', '2013-01-01 00:30:00',
                                      '2013-01-01 01:00:00', 'bad', '2013-01-01 01:31:00', '2013-01-01 00:00:00'],
                         'KWH/hh (per half hour) ': ['0', 'Null', '-1', 'inf', '2', '1']})


def test_missing_infinite_and_negative_are_not_zero_measurements():
    a = intake.summarize_chunk(sample()).set_index('LCLid').loc['a']
    assert a.rows == 5 and a.valid == 2 and a.invalid_value == 3
    assert a.zero == 1 and a.negative == 1 and a.invalid_timestamp == 1
    assert a.off_half_hour_grid == 1


def test_chunk_boundaries_do_not_change_availability():
    frame = sample()
    whole = intake.summarize_chunk(frame)
    split = intake.combine([intake.summarize_chunk(frame.iloc[:2]), intake.summarize_chunk(frame.iloc[2:])])
    pd.testing.assert_frame_equal(whole, split)


def test_changed_schema_fails_instead_of_guessing():
    with pytest.raises(ValueError, match='schema'):
        intake.summarize_chunk(sample().rename(columns={'DateTime': 'unknown'}))


def test_archives_reject_html_and_incomplete_body(tmp_path):
    path = tmp_path / 'test.zip'
    path.write_bytes(b'<html>download failed</html>')
    with pytest.raises(ValueError, match='ZIP'):
        intake.validate_file(path, dict(kind='zip', name='test.zip'))
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('test.csv', 'a,b\n1,2\n')
    with pytest.raises(ValueError, match='size'):
        intake.validate_file(path, dict(kind='zip', name='test.zip', bytes=1))


def test_reservation_is_stable_and_independent_of_measurements():
    homes = ['MAC000001', 'MAC000002', 'MAC000003']
    assignments = {home: intake.reserved(home) for home in homes}
    assert assignments == {home: intake.reserved(home) for home in reversed(homes)}


def test_partition_checkpoints_reproduce_audit(tmp_path):
    archive = tmp_path / 'lcl.zip'
    frame = sample()
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('part1.csv', frame.iloc[:2].to_csv(index=False))
        z.writestr('part2.csv', frame.iloc[2:].to_csv(index=False))
    run, report = tmp_path / 'run', tmp_path / 'report'
    run.mkdir(); report.mkdir()
    config = dict(maximum_zip_member_bytes=10000, lcl_chunk_rows=1)
    first = intake.audit_lcl(archive, run, report, config, lambda **kw: None)
    second = intake.audit_lcl(archive, run, report, config, lambda **kw: None)
    assert first == second
    assert first['rows'] == 6 and first['invalid_values'] == 3 and first['households'] == 2
    assert first['exact_duplicates_checked'] is False
