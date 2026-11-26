"""Prepare bounded development LCL and raw REFIT Part2 hourly panels."""
from pathlib import Path
from hashlib import sha256
import json
import os
import re
import shutil
import sys
import traceback
import zipfile
import msvcrt
import numpy as np
import pandas as pd
import py7zr

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / 'src'))
from vkr_energy.hourly_audit import energy_halfhours, power_to_hourly
from run_cross_collection_intake import digest, now, reserved, write_json

RUN_ID = 'real_hourly_v1'
CONFIG = dict(run_id=RUN_ID, lcl_homes=256, lcl_start='2013-01-01', lcl_end='2014-01-01',
              lcl_minimum_complete_fraction=.95, refit_hold_seconds=16,
              lcl_ranking_prefix='real_hourly_v1:lcl:', model_fits=0)


def save_panel(path, frame):
    temp = path.with_suffix('.partial')
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def prepare_lcl(root, run, report, progress):
    availability = pd.read_csv(WORKSPACE.parent / 'vkr/results/cross_collection_intake_v1/lcl_household_availability.csv')
    candidates = availability[availability.stdorToU.eq('Std')].copy()
    candidates = candidates[~candidates.LCLid.map(reserved)]
    candidates = candidates[(pd.to_datetime(candidates.first_timestamp) <= CONFIG['lcl_start']) &
                            (pd.to_datetime(candidates.last_timestamp) >= CONFIG['lcl_end'])]
    candidates['rank_hash'] = candidates.LCLid.map(lambda h: sha256((CONFIG['lcl_ranking_prefix'] + h).encode()).hexdigest())
    selected = candidates.sort_values('rank_hash').head(CONFIG['lcl_homes'])
    if len(selected) != CONFIG['lcl_homes']:
        raise ValueError('Insufficient LCL candidates under frozen metadata rule')
    selected.to_csv(report / 'lcl_selected_homes.csv', index=False)
    ids = set(selected.LCLid)
    parts = run / 'lcl_selected_parts'
    parts.mkdir(exist_ok=True)
    with zipfile.ZipFile(root / 'lcl_partitioned.zip') as archive:
        members = sorted(i for i in archive.namelist() if i.lower().endswith('.csv'))
        for index, name in enumerate(members):
            path = parts / f'{index:04d}.parquet'
            if path.exists():
                continue
            chunks = []
            with archive.open(name) as stream:
                for frame in pd.read_csv(stream, chunksize=200000, dtype='string'):
                    frame.columns = frame.columns.str.strip()
                    subset = frame.loc[frame.LCLid.isin(ids), ['LCLid', 'DateTime', 'KWH/hh (per half hour)']]
                    dates = pd.to_datetime(subset.DateTime, format='mixed', errors='coerce', utc=True)
                    subset = subset.loc[(dates > pd.Timestamp(CONFIG['lcl_start'], tz='UTC')) &
                                        (dates <= pd.Timestamp(CONFIG['lcl_end'], tz='UTC'))]
                    chunks.append(subset)
            save_panel(path, pd.concat(chunks, ignore_index=True))
            progress(phase='select_lcl', completed=index + 1, total=len(members))
            print(f'LCL selection {index + 1}/{len(members)}', flush=True)
    full = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob('*.parquet'))], ignore_index=True)
    rows = []
    out = root / RUN_ID / 'lcl'
    out.mkdir(parents=True, exist_ok=True)
    for home, frame in full.groupby('LCLid', sort=True):
        hourly, facts = energy_halfhours(frame, CONFIG['lcl_start'], CONFIG['lcl_end'])
        hourly['building_id'] = home
        save_panel(out / f'{home}.parquet', hourly)
        rows.append(dict(building_id=home, **facts,
                         eligible=bool(facts['complete_fraction'] >= CONFIG['lcl_minimum_complete_fraction'])))
    pd.DataFrame(rows).to_csv(report / 'lcl_quality.csv', index=False)
    return rows


def prepare_refit(root, run, report, progress):
    target = root / RUN_ID / 'refit_raw_part2'
    target.mkdir(parents=True, exist_ok=True)
    marker = run / 'refit_extraction.json'
    with py7zr.SevenZipFile(root / 'refit_raw.7z') as archive:
        entries = [i for i in archive.list() if re.fullmatch(r'RAW_House_?\d+_Part2\.csv', i.filename)]
        if len(entries) != 20 or sum(i.uncompressed for i in entries) > 6_000_000_000:
            raise ValueError('Unexpected REFIT Part2 inventory')
        inventory = [dict(name=i.filename, bytes=i.uncompressed) for i in entries]
        write_json(report / 'refit_part2_inventory.json', inventory)
        complete = marker.exists() and all((target / i['name']).exists() and (target / i['name']).stat().st_size == i['bytes'] for i in inventory)
        if not complete:
            if shutil.disk_usage(root).free < 12_000_000_000:
                raise ValueError('Insufficient free disk for selected extraction')
            progress(phase='extract_refit_part2', files=len(entries), extracted_bytes=sum(i.uncompressed for i in entries))
            print('Extracting 20 REFIT Part2 members; solid archive may require decoding preceding members.', flush=True)
            archive.extract(path=target, targets=[i.filename for i in entries])
            if not all((target / i['name']).stat().st_size == i['bytes'] for i in inventory):
                raise ValueError('Extracted size mismatch')
            write_json(marker, dict(completed_at_utc=now(), files=inventory))
    rows = []
    output = root / RUN_ID / 'refit'
    output.mkdir(parents=True, exist_ok=True)
    for i, entry in enumerate(inventory):
        home = re.search(r'House_?(\d+)', entry['name']).group(1)
        checkpoint = run / f'refit_{home}.json'
        panel_path = output / f'{home}.parquet'
        if checkpoint.exists() and panel_path.exists():
            rows.append(json.loads(checkpoint.read_text(encoding='utf-8')))
            continue
        frame = pd.read_csv(target / entry['name'], usecols=['Time', 'Unix', 'Aggregate'])
        utc = pd.to_datetime(frame.Unix, unit='s', utc=True, errors='coerce')
        display = pd.to_datetime(frame.Time, utc=True, errors='coerce', format='mixed')
        differences = (display - utc).dt.total_seconds().round().value_counts().head(8)
        hourly, facts = power_to_hourly(frame, CONFIG['refit_hold_seconds'])
        hourly['building_id'] = 'refit_' + home
        save_panel(panel_path, hourly)
        row = dict(building_id='refit_' + home, raw_sha256=digest(target / entry['name']), **facts,
                   display_minus_unix_seconds={str(k): int(v) for k, v in differences.items()},
                   eligibility='not_yet_selected_for_a_fixed_comparison_window')
        write_json(checkpoint, row)
        rows.append(row)
        progress(phase='integrate_refit', completed=i + 1, total=len(inventory))
        print(f'REFIT {i + 1}/{len(inventory)}: {facts["complete_hours"]}/{facts["expected_hours"]} full hours', flush=True)
    pd.DataFrame(rows).to_csv(report / 'refit_quality.csv', index=False)
    return rows


def main():
    root = WORKSPACE / 'data/cross_collection_v1'
    run = WORKSPACE / 'runs' / RUN_ID
    report = WORKSPACE.parent / 'vkr/results' / RUN_ID
    for folder in [run, report]:
        folder.mkdir(parents=True, exist_ok=True)
    lock = (run / 'coordinator.lock').open('a+b')
    lock.seek(0)
    if not lock.read(1):
        lock.write(b'0'); lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    def progress(**kw):
        write_json(report / 'status.json', dict(state='running', pid=os.getpid(), updated_at_utc=now(), **kw))
    try:
        progress(phase='verify_inputs')
        files = [Path(__file__), WORKSPACE / 'src/vkr_energy/hourly_audit.py',
                 WORKSPACE / 'tools/run_cross_collection_intake.py', WORKSPACE / 'uv.lock',
                 WORKSPACE.parent / 'vkr/results/cross_collection_intake_v1/lcl_household_availability.csv']
        signature = dict(config=CONFIG, files={str(p.relative_to(WORKSPACE.parent)): digest(p) for p in files},
                         numpy=np.__version__, pandas=pd.__version__, py7zr=py7zr.__version__)
        frozen = run / 'frozen.json'
        if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8')) != signature:
            raise ValueError('Changed code/configuration: use a new run ID')
        write_json(frozen, signature)
        write_json(report / 'protocol_snapshot.json', signature)
        for path in files[:3]:
            shutil.copyfile(path, run / (path.name + '.snapshot'))
        for name in ['lcl_partitioned.zip', 'refit_raw.7z']:
            receipt = json.loads((root / (name + '.receipt.json')).read_text(encoding='utf-8'))
            if digest(root / name) != receipt['sha256']:
                raise ValueError('Raw archive differs from acquired bytes')
        lcl = prepare_lcl(root, run, report, progress)
        refit = prepare_refit(root, run, report, progress)
        result = dict(lcl_selected=len(lcl), lcl_eligible=sum(r['eligible'] for r in lcl),
                      refit_homes=len(refit), refit_complete_hours=sum(r['complete_hours'] for r in refit),
                      model_fits=0, next_step='Review physical compatibility and coverage, then freeze model protocol')
        write_json(report / 'summary.json', result)
        (report / 'results_brief.md').write_text(
            '# Подготовка часовых рядов\n\n'
            f'LCL: {len(lcl)} разработочных домов; {result["lcl_eligible"]} имеют не менее 95% полных часов 2013 года. '
            f'REFIT Part2: {len(refit)} домов, {result["refit_complete_hours"]} полных часов суммарно.\n\n'
            'Противоречивые дубликаты оставлены пропусками. LCL суммирует две получасовые энергии. '
            'REFIT интегрируется с причинным удержанием мощности не более 16 секунд; неполный час не получает целевое значение. '
            'Извлечение Part2 не устраняет все исходные приборные артефакты. Окно окончательного сравнения REFIT ещё не выбрано.\n\n'
            'IDEAL не включён: основной канал описан авторами как apparent power. Обучений нет; '
            'эти результаты ещё не устанавливают ни величину доменного сдвига, ни выигрыш метода.\n', encoding='utf-8')
        write_json(report / 'status.json', dict(state='complete', completed_at_utc=now(), **result))
        print('COMPLETE: hourly preparation finished; no models trained.', flush=True)
    except BaseException as error:
        write_json(report / 'status.json', dict(state='failed', updated_at_utc=now(), error=str(error)))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
