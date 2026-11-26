"""Verify the supplied notebook and run frozen ordinary cold-start controls."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import importlib.metadata
import json
import msvcrt
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.cold_start import (HOURS, build, select_days, row_hash, OrdinaryModel,
                                   candidates, errors, macro_nmae)
from vkr_energy.study.common import read, write, digest, digest_file, now

DATA = ROOT / 'data/notebook_shift'
RELEASE = DATA / 'yuan/Cross_Building_Energy_Forecasting_v1.0'
CONFIG_PATH = ROOT / 'configs/notebook_cold_start.json'
NOTEBOOK = Path(r'C:\Users\uBaxa\Downloads\Building_Energy_Distribution_Shift.ipynb')
RUN = ROOT / 'runs/notebook_cold_start_v1'
REPORT = ROOT.parent / 'vkr/results/notebook_cold_start_v1'


def status(state='running', **kw):
    write(REPORT / 'status.json', dict(state=state, pid=os.getpid(), updated_at_utc=now(), **kw))


def load_inputs():
    assign = pd.read_csv(RELEASE / 'data/sample_assignment.csv').set_index('building_id')
    source = sorted(assign.index[assign.in_source_pool])
    targets = sorted(assign.index[assign.target_role.eq('validation')])
    if len(source) != 171 or len(targets) != 30 or set(source) & set(targets):
        raise ValueError('Unexpected/disjoint release roles')
    load = pd.read_csv(RELEASE / 'data/inputs/electricity_raw.csv.gz', index_col='timestamp', parse_dates=True,
                       usecols=['timestamp'] + source + targets)
    met = pd.read_csv(RELEASE / 'data/inputs/weather.csv.gz', parse_dates=['timestamp'])
    weather = met.pivot(index='timestamp', columns='site_id', values='airTemperature').reindex(load.index)
    if not load.index.equals(pd.date_range('2016-01-01', '2017-12-31 23:00', freq='h')):
        raise ValueError('Unexpected release time grid')
    return assign, source, targets, load, weather


def freeze(config):
    RUN.mkdir(parents=True, exist_ok=True)
    snapshot = RUN / 'input_notebook.ipynb'
    if not snapshot.exists():
        shutil.copyfile(NOTEBOOK, snapshot)
    elif digest_file(snapshot) != digest_file(NOTEBOOK):
        raise ValueError('Supplied notebook changed')
    paths = [Path(__file__), ROOT / 'src/vkr_energy/cold_start.py', ROOT / 'src/vkr_energy/study/common.py',
             CONFIG_PATH, ROOT / 'uv.lock', ROOT.parent / 'vkr/notebook_cold_start_protocol.md',
             snapshot, DATA / 'yuan.zip', RELEASE / 'data/sample_assignment.csv',
             RELEASE / 'data/inputs/electricity_raw.csv.gz', RELEASE / 'data/inputs/weather.csv.gz']
    fingerprint = dict(config=config, files={str(p): digest_file(p) for p in paths},
        packages={name: importlib.metadata.version(name) for name in
                  ['numpy', 'pandas', 'catboost', 'lightgbm', 'pyarrow', 'joblib']})
    path = RUN / 'frozen.json'
    if path.exists() and read(path) != fingerprint:
        raise ValueError('Frozen inputs/code/environment changed')
    write(path, fingerprint)
    write(REPORT / 'protocol_snapshot.json', fingerprint)


def prepare(config):
    if (RUN / 'prepared.json').exists():
        info = read(RUN / 'prepared.json')
        for path, sha in info['files'].items():
            if digest_file(path) != sha:
                raise ValueError('Prepared data changed')
        return info
    status(phase='prepare')
    assign, source, targets, load, weather = load_inputs()
    pieces = {h: [] for h in HOURS}
    native_zero = []
    coverage = []
    for n, bid in enumerate(source + targets, 1):
        print(f'prepare {n}/201 {bid}', flush=True)
        meta = dict(assign.loc[bid], building_id=bid)
        version = {h: build(load[bid], weather[meta['site_id']], meta, h, '2016-01-01', '2018-01-01') for h in HOURS}
        ref = version[168]
        common = ref.eligible.to_numpy()
        is_source = bid in source
        for h, frame in version.items():
            if not np.array_equal(frame.timestamp.to_numpy(), ref.timestamp.to_numpy()):
                raise ValueError('History grids differ')
            if is_source:
                frame = frame[(frame.timestamp < config['train_end']) & common].copy()
                # Select on the same keys for all H; never reject measured zeros.
                frame = select_days(frame, config['days_per_source_building'], config['cv_seed'])
            else:
                window = ((frame.timestamp.dt.year == 2017) & frame.month.isin(config['test_months'])
                          & frame.timestamp.dt.day.between(config['test_first_day'], config['test_last_day']))
                if h == 0:
                    native_zero.append(frame[window & frame.eligible].copy())
                frame = frame[window & common].copy()
            pieces[h].append(frame)
            coverage.append(dict(building=bid, role='source' if is_source else 'validation', hours=h, rows=len(frame)))
    files = {}
    hashes = {}
    for h in HOURS:
        frame = pd.concat(pieces[h], ignore_index=True)
        train = frame[frame.timestamp < config['train_end']].copy()
        target = frame[frame.timestamp >= config['test_start']].copy()
        # Admit whole building-season episodes identically for every H.
        groups = target.groupby(['building', 'month']).y.agg(['size', 'sum'])
        permitted = groups[(groups['size'] >= config['minimum_episode_hours'])].index
        keep = pd.MultiIndex.from_frame(target[['building', 'month']]).isin(permitted)
        target = target[keep].copy()
        for name, values in [('train', train), ('target', target)]:
            path = RUN / f'prepared/h{h}_{name}.parquet'
            path.parent.mkdir(exist_ok=True)
            values.to_parquet(path, index=False)
            files[str(path)] = digest_file(path)
            hashes[f'{h}_{name}'] = row_hash(values)
        if set(train.building) & set(target.building):
            raise ValueError('Target building leakage')
    for name in ['train', 'target']:
        if len({hashes[f'{h}_{name}'] for h in HOURS}) != 1:
            raise ValueError('Different rows across context lengths')
    zero = pd.concat(native_zero, ignore_index=True)
    groups = zero.groupby(['building', 'month']).size()
    zero = zero[pd.MultiIndex.from_frame(zero[['building', 'month']]).isin(groups[groups >= config['minimum_episode_hours']].index)]
    path = RUN / 'prepared/h0_native_target.parquet'
    zero.to_parquet(path, index=False)
    files[str(path)] = digest_file(path)
    sites = sorted(assign.loc[targets].site_id.unique())
    plan = {}
    for outer in sites:
        other_sites = sorted(set(assign.loc[source].site_id) - {outer}, key=lambda s: digest([outer, s, 'inner']))
        plan[outer] = dict(inner_sites=other_sites[:config['inner_folds']], versions={})
        same = [b for b in source if assign.at[b, 'site_id'] == outer]
        other = [b for b in source if assign.at[b, 'site_id'] != outer]
        for seed in config['seeds']:
            discarded = set(np.random.default_rng(seed).choice(other, len(same), replace=False))
            seen = sorted(same + [b for b in other if b not in discarded])
            if len(seen) != len(other) or set(seen) & set(targets):
                raise ValueError('Bad paired portfolio')
            plan[outer]['versions'][str(seed)] = dict(seen=seen, unseen=other)
    write(REPORT / 'split_plan.json', plan)
    files[str(REPORT / 'split_plan.json')] = digest_file(REPORT / 'split_plan.json')
    pd.DataFrame(coverage).to_csv(REPORT / 'coverage.csv', index=False)
    overlap = {}
    previous = pd.read_csv(ROOT.parent / 'vkr/results/baseline_source_v1/by_building.csv')
    for role in ['validation', 'test']:
        ids = set(assign.index[assign.target_role.eq(role)])
        overlap[role] = dict(total=len(ids), previously_evaluated=len(ids & set(previous.building_id)))
    write(REPORT / 'prior_target_overlap.json', overlap)
    released = pd.read_csv(RELEASE / 'results/cross_site_summary.csv')
    released.to_csv(REPORT / 'publisher_cross_site_summary.csv', index=False)
    info = dict(files=files, row_hashes=hashes, sites=sites, source=source, targets=targets,
                planned_cv_fits=512, planned_final_fits=384, planned_notebook_fits=32,
                scope='development; ordinary baselines only')
    write(RUN / 'prepared.json', info)
    write(REPORT / 'preflight.json', info)
    return info


def replay(config):
    notebook = read(RUN / 'input_notebook.ipynb')
    folder = RUN / '.research'
    folder.mkdir(exist_ok=True)
    for cell, label in [(10, 'week'), (12, 'zero')]:
        receipt = RUN / f'notebook_{label}.json'
        filename = 'pilot_quick_results.csv' if label == 'week' else 'pilot_quick_no_history_results.csv'
        output = folder / filename
        if receipt.exists():
            if digest_file(output) != read(receipt)['csv_sha256']:
                raise ValueError('Notebook result changed')
            continue
        status(phase=f'notebook_{label}', total=32)
        code = ''.join(notebook['cells'][cell]['source'])
        old = "ROOT = Path('.research/Cross_Building_Energy_Forecasting_v1.0')"
        if code.count(old) != 1:
            raise ValueError('Unexpected notebook source')
        code = code.replace(old, f'ROOT = Path({str(RELEASE)!r})')
        (RUN / f'notebook_{label}_executed.py').write_text(code, encoding='utf-8')
        started = time.perf_counter()
        before = Path.cwd()
        try:
            os.chdir(RUN)
            with (RUN / f'notebook_{label}.log').open('w', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
                exec(compile(code, f'notebook_cell_{cell}', 'exec'), {'__name__': '__main__'})
        finally:
            os.chdir(before)
        write(receipt, dict(csv_sha256=digest_file(output), seconds=time.perf_counter()-started))
        shutil.copyfile(output, REPORT / filename)
        print(f'notebook {label} complete', flush=True)
    rows = []
    for label, filename in [('week', 'pilot_quick_results.csv'), ('zero', 'pilot_quick_no_history_results.csv')]:
        frame = pd.read_csv(folder / filename)
        building = frame.groupby(['site', 'building', 'model']).nmae.mean().reset_index()
        for method, part in building.groupby('model'):
            rows.append(dict(history=label, model=method, mean_pct=100*part.nmae.mean(),
                median_pct=100*part.nmae.median(), p90_pct=100*part.nmae.quantile(.9), buildings=len(part),
                windows=len(frame[frame.model.eq(method)]), hours=int(frame[frame.model.eq(method)].n.sum())))
        building.to_csv(REPORT / f'notebook_{label}_by_building.csv', index=False)
        building.groupby(['site', 'model']).nmae.mean().unstack().to_csv(REPORT / f'notebook_{label}_by_site.csv')
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT / 'notebook_reproduction.csv', index=False)
    expected = {('week', 'seen_site'): [12.39, 10.39, 27.16], ('week', 'unseen_site'): [12.39, 10.43, 26.42],
                ('zero', 'seen_site'): [107.24, 48.30, 180.33], ('zero', 'unseen_site'): [131.19, 62.86, 390.17]}
    checks = []
    for (h, m), numbers in expected.items():
        actual = summary[summary.history.eq(h) & summary.model.eq(m)].iloc[0]
        delta = actual[['mean_pct', 'median_pct', 'p90_pct']].to_numpy(dtype=float) - numbers
        checks.append(dict(history=h, model=m, expected=numbers, actual=actual.to_dict(),
                           max_abs_difference_pp=float(np.abs(delta).max()), matches_rounding=bool((np.abs(delta) < .015).all())))
    write(REPORT / 'notebook_reproduction_checks.json', checks)


def run_study(config, info):
    plan = read(REPORT / 'split_plan.json')
    all_selections = {}
    completed = len(list((RUN / 'jobs').glob('*.json'))) if (RUN / 'jobs').exists() else 0
    started = time.perf_counter()

    def fit(key, task, train, validation, rounds):
        nonlocal completed
        receipt = RUN / 'jobs' / (key + '.json')
        model_path = RUN / 'models' / (key + '.joblib')
        fingerprint = dict(task=task, train_hash=row_hash(train), rows=len(train), rounds=int(rounds),
                           validation_hash=row_hash(validation) if validation is not None else None)
        if receipt.exists():
            saved = read(receipt)
            if saved['fingerprint'] != fingerprint:
                raise ValueError('Job changed: ' + key)
            if validation is None:
                if digest_file(model_path) != saved['model_sha256']:
                    raise ValueError('Model changed: ' + key)
                return saved, joblib.load(model_path)
            return saved, None
        status(phase=task['phase'], job=key, completed=completed, total=896)
        tick = time.perf_counter()
        model = OrdinaryModel(task['method'], task['hours'], task['specification'], task['seed'], config['threads'])
        model.fit(train, validation, rounds)
        saved = dict(fingerprint=fingerprint, rounds=model.rounds_, seconds=time.perf_counter()-tick)
        if validation is not None:
            saved['score'] = macro_nmae(validation, model.predict(validation))
        else:
            model_path.parent.mkdir(exist_ok=True)
            joblib.dump(model, model_path)
            np.testing.assert_array_equal(model.predict(train.head(32)), joblib.load(model_path).predict(train.head(32)))
            saved['model_sha256'] = digest_file(model_path)
        write(receipt, saved)
        completed += 1
        print(f'{completed}/896 {key}: {saved["seconds"]:.2f}s', flush=True)
        # Informational only: jobs differ in size and stopping time.
        if completed % 8 == 0:
            write(REPORT / 'runtime_observation.json', dict(completed=completed,
                seconds_this_process=time.perf_counter()-started, last_fit_seconds=saved['seconds'],
                note='Measured timings only; not a deadline or guaranteed ETA'))
        return saved, model

    for h in HOURS:
        train = pd.read_parquet(RUN / f'prepared/h{h}_train.parquet')
        target = pd.read_parquet(RUN / f'prepared/h{h}_target.parquet')
        native = pd.read_parquet(RUN / 'prepared/h0_native_target.parquet') if h == 0 else None
        for outer in info['sites']:
            for method in config['methods']:
                selection = RUN / f'selections/h{h}_{outer}_{method}.json'
                if selection.exists():
                    choice = read(selection)
                else:
                    trials = []
                    for spec in candidates(h):
                        folds = []
                        for inner in plan[outer]['inner_sites']:
                            cutoff = pd.Timestamp(config['cv_train_end']) - pd.Timedelta(hours=24)
                            learning = train[(~train.site.isin([outer, inner])) & (train.timestamp < cutoff)]
                            validation = train[train.site.eq(inner) & (train.timestamp >= config['cv_train_end'])]
                            if set(learning.building) & set(validation.building) or outer in set(learning.site):
                                raise ValueError('CV building/domain leakage')
                            if learning.timestamp.max() >= validation.issue.min():
                                raise ValueError('CV temporal leakage')
                            task = dict(phase='cv', method=method, hours=h, outer=outer, inner=inner,
                                        specification=spec, seed=config['cv_seed'])
                            result, _ = fit(f'cv_h{h}_{outer}_{method}_{spec["id"]}_{inner}', task,
                                            learning, validation, config['maximum_rounds'])
                            folds.append(result)
                        trials.append(dict(specification=spec, score=float(np.mean([f['score'] for f in folds])),
                                           rounds=max(1, int(np.median([f['rounds'] for f in folds])))))
                    choice = min(trials, key=lambda t: (t['score'], t['specification']['id']))
                    write(selection, choice)
                all_selections[f'h{h}_{outer}_{method}'] = choice
        # No external errors opened until all H-specific source selections are frozen.
        write(REPORT / f'selection_h{h}.json', {k: v for k, v in all_selections.items() if k.startswith(f'h{h}_')})
        for outer in info['sites']:
            evaluation = target[target.site.eq(outer)].copy()
            for seed in config['seeds']:
                pair = plan[outer]['versions'][str(seed)]
                known = train[train.building.isin(pair['seen'])]
                unknown = train[train.building.isin(pair['unseen'])]
                if len(known) != len(unknown) or known.building.nunique() != unknown.building.nunique():
                    raise ValueError('Unequal paired training budgets')
                if outer in set(unknown.site) or set(train.building) & set(target.building):
                    raise ValueError('Outer leakage')
                for method in config['methods']:
                    choice = all_selections[f'h{h}_{outer}_{method}']
                    for mode, learning in [('seen', known), ('unseen', unknown)]:
                        key = f'final_h{h}_{outer}_{method}_{seed}_{mode}'
                        task = dict(phase='final', method=method, hours=h, outer=outer, seed=seed,
                                    mode=mode, specification=choice['specification'])
                        _, model = fit(key, task, learning, None, choice['rounds'])
                        for mask, values in [('common', evaluation)] + ([('native', native[native.site.eq(outer)])] if h == 0 else []):
                            path = RUN / 'predictions' / f'{key}_{mask}.parquet'
                            if path.exists():
                                # Verify independently below during final report.
                                continue
                            prediction = model.predict(values)
                            saved = values[['building', 'site', 'timestamp', 'y']].copy()
                            saved['prediction'] = prediction
                            if h:
                                saved['baseline'] = values.raw_profile.to_numpy()
                            else:
                                saved['baseline'] = model.scale(values)
                            path.parent.mkdir(exist_ok=True)
                            saved.to_parquet(path, index=False)
                            write(path.with_suffix('.json'), dict(task=task, mask=mask,
                                prediction_sha256=digest_file(path), evaluation_hash=row_hash(values)))
    summarize(config, info)


def summarize(config, info):
    rows, baselines, coverage = [], [], []
    for h in HOURS:
        for outer in info['sites']:
            for method in config['methods']:
                for seed in config['seeds']:
                    pairs = {}
                    for mode in ['seen', 'unseen']:
                        key = f'final_h{h}_{outer}_{method}_{seed}_{mode}'
                        for mask in ['common'] + (['native'] if h == 0 else []):
                            path = RUN / 'predictions' / f'{key}_{mask}.parquet'
                            meta = read(path.with_suffix('.json'))
                            if digest_file(path) != meta['prediction_sha256']:
                                raise ValueError('Prediction file changed')
                            frame = pd.read_parquet(path)
                            if frame.duplicated(['building', 'timestamp']).any() or not np.isfinite(frame.prediction).all():
                                raise ValueError('Invalid prediction keys/values')
                            if mask == 'common':
                                pairs[mode] = frame[['building', 'timestamp', 'y']].reset_index(drop=True)
                            scores = errors(frame, frame.prediction)
                            scores = scores.assign(hours=h, method=method, seed=seed, mode=mode, mask=mask)
                            rows.append(scores)
                            base = errors(frame, frame.baseline)
                            baselines.append(base.assign(hours=h, method=method, seed=seed, mode=mode, mask=mask))
                            coverage.append(dict(hours=h, site=outer, method=method, seed=seed, mode=mode,
                                mask=mask, rows=len(frame), zero_sum_windows=int((scores.sum_y == 0).sum())))
                    pd.testing.assert_frame_equal(pairs['seen'], pairs['unseen'])
    windows = pd.concat(rows, ignore_index=True)
    windows.to_csv(REPORT / 'by_window.csv', index=False)
    pd.concat(baselines).to_csv(REPORT / 'baselines_by_window.csv', index=False)
    pd.DataFrame(coverage).to_csv(REPORT / 'evaluation_coverage.csv', index=False)
    keys = ['hours', 'method', 'seed', 'mode', 'mask']
    building = windows.groupby(keys + ['site', 'building']).agg(nmae=('nmae', 'mean'),
        sum_absolute=('sum_absolute', 'sum'), n=('n', 'sum')).reset_index()
    building['mae_kwh'] = building.sum_absolute / building.n
    building.to_csv(REPORT / 'by_building.csv', index=False)
    building.groupby(keys + ['site']).agg(mean_nmae=('nmae', 'mean'), median_nmae=('nmae', 'median'),
        p90_nmae=('nmae', lambda s: s.quantile(.9)), mae_kwh=('mae_kwh', 'mean')).to_csv(REPORT / 'by_site.csv')
    building.groupby(keys).agg(mean_nmae=('nmae', 'mean'), median_nmae=('nmae', 'median'),
        p90_nmae=('nmae', lambda s: s.quantile(.9)), mae_kwh=('mae_kwh', 'mean'),
        buildings=('building', 'nunique')).to_csv(REPORT / 'summary.csv')
    paired = building.pivot(index=['hours', 'method', 'seed', 'mask', 'site', 'building'], columns='mode', values='nmae').reset_index()
    paired['gap_pp'] = 100 * (paired.unseen - paired.seen)
    paired.to_csv(REPORT / 'paired_building_gaps.csv', index=False)
    paired.groupby(['hours', 'method', 'mask', 'site']).gap_pp.agg(['mean', 'median', 'min', 'max']).to_csv(REPORT / 'site_gaps.csv')
    fits = [read(p) for p in sorted((RUN / 'jobs').glob('*.json'))]
    if len(fits) != 896:
        raise ValueError(f'Expected 896 study fits, got {len(fits)}')
    write(REPORT / 'integrity.json', dict(fits=len(fits), expected_fits=896,
        notebook_fits=32, paired_target_keys_equal=True, prediction_files_verified=True,
        external_target_buildings_never_trained=True, development_only=True))
    (REPORT / 'results_brief.md').write_text(
        '# Проверка холодного старта завершена\n\n'
        'Выполнены 32 обучения воспроизведения и 896 обучений обычных контролей. '
        'Числа: notebook_reproduction.csv, summary.csv, by_site.csv, paired_building_gaps.csv. '
        'NMAE хранится долей, разрывы gap_pp — процентными пунктами. '
        'Это разработочная проверка 30 ранее исследованных зданий. '
        'Собственный метод не реализован; следующие эксперименты автоматически не запускаются.\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['prepare', 'replay', 'study', 'all'], default='all')
    args = parser.parse_args()
    config = read(CONFIG_PATH)
    for folder in [RUN, REPORT, RUN / 'jobs', RUN / 'models', RUN / 'predictions', RUN / 'selections']:
        folder.mkdir(parents=True, exist_ok=True)
    with (RUN / 'coordinator.lock').open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            freeze(config)
            info = prepare(config)
            if args.phase in ['replay', 'all']:
                replay(config)
            if args.phase in ['study', 'all']:
                run_study(config, info)
            status('complete' if args.phase == 'all' else 'phase_complete', phase=args.phase,
                   completed=928 if args.phase == 'all' else None)
            print('COMPLETE ' + args.phase, flush=True)
        except BaseException as exc:
            status('failed', phase=args.phase, error=str(exc))
            traceback.print_exc()
            raise


if __name__ == '__main__':
    main()
