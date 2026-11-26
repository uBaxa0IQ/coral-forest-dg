"""Checkpointed public-data intake and descriptive availability audit. No models."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import zipfile

import numpy as np
import pandas as pd
import requests

WORKSPACE = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def reserved(home):
    return int(sha256(('cross_collection_v1:lcl:' + str(home)).encode()).hexdigest(), 16) % 5 == 0


def validate_file(path, spec):
    if spec.get('bytes') is not None and path.stat().st_size != spec['bytes']:
        raise ValueError('Published/probed size differs: ' + spec['name'])
    with path.open('rb') as stream:
        prefix = stream.read(16)
    if spec['kind'] == 'zip' and not zipfile.is_zipfile(path):
        raise ValueError('Not a ZIP archive')
    if spec['kind'] == '7z' and not prefix.startswith(b'7z\xbc\xaf\x27\x1c'):
        raise ValueError('Not a 7z archive')
    if spec['kind'] == 'text' and b'REFIT' not in path.read_bytes()[:100]:
        raise ValueError('Unexpected REFIT documentation')


def download(spec, root, maximum, progress):
    path = root / spec['name']
    receipt = path.with_suffix(path.suffix + '.receipt.json')
    if path.exists() and receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        if saved['requested_url'] != spec['url'] or digest(path) != saved['sha256']:
            raise ValueError('Existing artifact changed: ' + path.name)
        validate_file(path, spec)
        return saved
    temporary = path.with_suffix(path.suffix + '.partial')
    with requests.get(spec['url'], stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        advertised = response.headers.get('Content-Length')
        if advertised is not None and int(advertised) > maximum:
            raise ValueError('Remote file exceeds configured limit')
        count, last = 0, time.monotonic()
        h = sha256()
        with temporary.open('wb') as stream:
            for block in response.iter_content(2**20):
                count += len(block)
                if count > maximum:
                    raise ValueError('Download exceeds configured limit')
                stream.write(block)
                h.update(block)
                if time.monotonic() - last > 10:
                    progress(file=path.name, bytes=count, total_bytes=spec.get('bytes'))
                    print(f'{path.name}: {count / 1e6:.1f} MB', flush=True)
                    last = time.monotonic()
        if advertised is not None and count != int(advertised):
            raise ValueError('Incomplete HTTP body')
        validate_file(temporary, spec)
        saved = dict(requested_url=spec['url'], final_url=response.url,
                     bytes=count, sha256=h.hexdigest(), acquired_at_utc=now(),
                     etag=response.headers.get('ETag'), last_modified=response.headers.get('Last-Modified'),
                     checksum_scope='Locally computed SHA256; not a publisher-supplied checksum')
    temporary.replace(path)
    write_json(receipt, saved)
    return saved


def summarize_chunk(frame):
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    required = ['LCLid', 'stdorToU', 'DateTime', 'KWH/hh (per half hour)']
    if not set(required).issubset(frame.columns):
        raise ValueError('Unexpected LCL schema: ' + repr(list(frame.columns)))
    if frame.LCLid.isna().any() or frame.stdorToU.isna().any():
        raise ValueError('Missing household or tariff identifier')
    dates = pd.to_datetime(frame.DateTime, errors='coerce', format='mixed')
    values = pd.to_numeric(frame['KWH/hh (per half hour)'], errors='coerce').astype('float64')
    valid = np.isfinite(values) & values.ge(0)
    frame['valid'] = valid.astype(int)
    frame['invalid_value'] = (~valid).astype(int)
    frame['negative'] = values.lt(0).astype(int)
    frame['zero'] = values.eq(0).astype(int)
    frame['invalid_timestamp'] = dates.isna().astype(int)
    frame['off_half_hour_grid'] = (dates.notna() & ((dates.dt.minute % 30 != 0) | dates.dt.second.ne(0) | dates.dt.microsecond.ne(0))).astype(int)
    frame['first_timestamp'] = dates
    frame['last_timestamp'] = dates
    return frame.groupby(['LCLid', 'stdorToU'], dropna=False).agg(
        rows=('LCLid', 'size'), valid=('valid', 'sum'), invalid_value=('invalid_value', 'sum'),
        negative=('negative', 'sum'), zero=('zero', 'sum'),
        invalid_timestamp=('invalid_timestamp', 'sum'), off_half_hour_grid=('off_half_hour_grid', 'sum'),
        first_timestamp=('first_timestamp', 'min'), last_timestamp=('last_timestamp', 'max')).reset_index()


def combine(frames):
    joined = pd.concat(frames, ignore_index=True)
    keys = ['LCLid', 'stdorToU']
    counts = [c for c in joined if c not in keys + ['first_timestamp', 'last_timestamp']]
    return joined.groupby(keys, dropna=False).agg({**{c: 'sum' for c in counts},
                                                  'first_timestamp': 'min', 'last_timestamp': 'max'}).reset_index()


def audit_lcl(path, run, report, config, progress):
    parts = run / 'lcl_parts'
    parts.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        entries = sorted((i for i in archive.infolist() if i.filename.lower().endswith('.csv')), key=lambda i: i.filename)
        if not entries:
            raise ValueError('LCL ZIP contains no CSV')
        write_json(report / 'lcl_archive_inventory.json', [dict(name=i.filename, bytes=i.file_size, crc=i.CRC) for i in entries])
        for index, info in enumerate(entries):
            checkpoint = parts / f'{index:04d}.parquet'
            if checkpoint.exists():
                continue
            if info.file_size > config['maximum_zip_member_bytes']:
                raise ValueError('Unexpectedly large ZIP member')
            batches = []
            with archive.open(info) as stream:
                for frame in pd.read_csv(stream, chunksize=config['lcl_chunk_rows'], dtype='string'):
                    batches.append(summarize_chunk(frame))
            result = combine(batches)
            temporary = checkpoint.with_suffix('.partial')
            result.to_parquet(temporary, index=False)
            temporary.replace(checkpoint)
            progress(member=info.filename, completed_partitions=index + 1, partitions=len(entries))
            print(f'LCL audit: {index + 1}/{len(entries)} partitions', flush=True)
    result = combine([pd.read_parquet(parts / f'{index:04d}.parquet') for index in range(len(entries))])
    result['reserved_for_later_household_confirmation'] = result.LCLid.map(reserved)
    result.to_csv(report / 'lcl_household_availability.csv', index=False)
    facts = dict(households=int(result.LCLid.nunique()), rows=int(result.rows.sum()),
                 invalid_values=int(result.invalid_value.sum()), invalid_timestamps=int(result.invalid_timestamp.sum()),
                 negative_values=int(result.negative.sum()), off_grid=int(result.off_half_hour_grid.sum()),
                 household_tariff_rows=len(result), partitions=len(entries),
                 reserved_households=int(result.loc[result.reserved_for_later_household_confirmation, 'LCLid'].nunique()),
                 exact_duplicates_checked=False, timezone_and_interval_semantics_confirmed=False,
                 training_eligibility_established=False, model_fits=0)
    write_json(report / 'lcl_audit.json', facts)
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=WORKSPACE / 'configs/cross_collection_intake.json')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    run_id = config['run_id']
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):
        raise ValueError('Invalid run ID')
    report = WORKSPACE.parent / 'vkr/results' / run_id
    run = WORKSPACE / 'runs' / run_id
    root = WORKSPACE / 'data/cross_collection_v1'
    for directory in [report, run, root]:
        directory.mkdir(parents=True, exist_ok=True)
    lock = run / 'coordinator.lock'
    # OS advisory lock releases on process exit, including crashes.
    import msvcrt
    lock_stream = lock.open('a+b')
    lock_stream.seek(0)
    if not lock_stream.read(1):
        lock_stream.write(b'0'); lock_stream.flush()
    lock_stream.seek(0)
    msvcrt.locking(lock_stream.fileno(), msvcrt.LK_NBLCK, 1)
    signature = dict(config=config, script_sha256=digest(Path(__file__)), pandas=pd.__version__, numpy=np.__version__)
    frozen = run / 'frozen.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8')) != signature:
        raise ValueError('Code/config/environment changed; use a new run ID')
    write_json(frozen, signature)
    write_json(report / 'protocol_snapshot.json', signature)
    shutil.copyfile(__file__, run / 'run_cross_collection_intake.snapshot.py')

    def progress(**extra):
        write_json(report / 'status.json', dict(state='running', updated_at_utc=now(), pid=os.getpid(), **extra))

    progress(phase='download')
    try:
        if shutil.disk_usage(root).free < 5_000_000_000:
            raise ValueError('Less than 5 GB disk space remains')
        receipts = []
        for spec in config['files']:
            for attempt in range(3):
                try:
                    receipts.append(download(spec, root, config['maximum_file_bytes'], progress))
                    break
                except (requests.RequestException, OSError) as error:
                    print(f'{spec["name"]}: attempt {attempt + 1} failed: {error}', flush=True)
                    if attempt == 2:
                        raise
                    time.sleep(5)
            write_json(report / 'download_manifest.json', receipts)
        progress(phase='lcl_availability_audit')
        facts = audit_lcl(root / 'lcl_partitioned.zip', run, report, config, progress)
        (report / 'results_brief.md').write_text(
            '# Первичный аудит реальных коллекций\n\n'
            f'Загрузка исходных LCL/REFIT и документации IDEAL завершена. LCL: {facts["households"]} домов, '
            f'{facts["rows"]} строк; зарезервировано {facts["reserved_households"]} домов по хешу ID.\n\n'
            'Обучений нет. Проверены счётчики наличия/невалидности и диапазоны времени, без заполнения пропусков. '
            'Дубликаты, часовые пояса, метки интервалов и пригодность к прогнозированию ещё требуют проверки. '
            'Резерв домов не является новым независимым доменом. HEAPO не оценивался.\n\n'
            'REFIT получен в исходном 7z: распаковка и аудит рядов ещё не выполнены. '
            'Даже исходный REFIT Part1 кодирует недоступные сенсоры нулями; нельзя считать их измеренным потреблением. '
            'IDEAL: получены только документация и метаданные, без большого архива сенсоров.\n', encoding='utf-8')
        write_json(report / 'status.json', dict(state='complete', phase='availability_audit', completed_at_utc=now(), model_fits=0))
        print('COMPLETE. No model training or forecast-error evaluation performed.', flush=True)
    except BaseException as error:
        write_json(report / 'status.json', dict(state='failed', updated_at_utc=now(), error=str(error), model_fits=0))
        traceback.print_exc()
        raise
    finally:
        lock_stream.close()


if __name__ == '__main__':
    main()
