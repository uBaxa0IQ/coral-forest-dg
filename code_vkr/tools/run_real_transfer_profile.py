"""Checkpointed ordinary-baseline strengthening on the frozen real-transfer split."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import msvcrt
import joblib
import numpy as np
import pandas as pd

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / 'src'))
from vkr_energy.real_transfer import balanced_days, complete_blocks, normalized_error
from vkr_energy.profile_transfer import VARIANTS, add_profile, candidates, columns, fit, predict, selected_rounds
from run_cross_collection_intake import digest, now, write_json

RUN = 'real_transfer_profile_v1'
OLD_REPORT = W.parent / 'vkr/results/real_transfer_pilot_v1'
OLD_RUN = W / 'runs/real_transfer_pilot_v1'
CONFIG = dict(run_id=RUN, variants=VARIANTS, source_homes=128, target_homes=40,
    portfolios=[11, 29], seeds=[11, 29], final_days_per_home=32, cv_days_per_home=16,
    validation_homes=24, maximum_rounds=600, threads=4, maximum_estimated_hours_per_variant=12,
    train_end='2013-03-30T00:00:00Z', test_start='2013-04-01T00:00:00Z', test_end='2013-07-01T00:00:00Z',
    scope='Exploratory ordinary profile features and CatBoost controls; not a novel DG method')


def prepare(plan):
    parts = []
    for collection, split in plan.items():
        homes = set(split['targets']).union(*[set(s) for s in split['sources'].values()])
        if any(set(split['targets']) & set(s) for s in split['sources'].values()):
            raise ValueError('Target/source household overlap')
        for home in sorted(homes):
            frame = pd.read_parquet(W / 'data/real_transfer_pilot_v1' / f'{collection}_{home}.parquet')
            if not frame.home.eq(home).all() or not frame.collection.eq(collection).all():
                raise ValueError('Cache identifier mismatch')
            parts.append(add_profile(frame))
    return pd.concat(parts, ignore_index=True)


def main():
    run, report = W / 'runs' / RUN, W.parent / 'vkr/results' / RUN
    for directory in [run, report, run/'models', run/'predictions', run/'jobs']:
        directory.mkdir(parents=True, exist_ok=True)
    lock = (run/'coordinator.lock').open('a+b'); lock.seek(0)
    if not lock.read(1): lock.write(b'0'); lock.flush()
    lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    def progress(**kw):
        write_json(report/'status.json', dict(state='running', pid=os.getpid(), updated_at_utc=now(), **kw))
    try:
        progress(phase='freeze')
        if json.loads((OLD_REPORT/'status.json').read_text())['state'] != 'complete':
            raise ValueError('Original run incomplete')
        plan = json.loads((OLD_REPORT/'split_plan.json').read_text())
        paths = [Path(__file__), W/'src/vkr_energy/profile_transfer.py', W/'src/vkr_energy/real_transfer.py',
                 W/'tools/run_cross_collection_intake.py', W/'uv.lock', OLD_RUN/'frozen.json',
                 OLD_REPORT/'split_plan.json', OLD_REPORT/'summary.csv',
                 W.parent/'vkr/real_transfer_profile_protocol.md']
        for collection, split in plan.items():
            homes = set(split['targets']).union(*[set(s) for s in split['sources'].values()])
            paths += [W/'data/real_transfer_pilot_v1'/f'{collection}_{home}.parquet' for home in sorted(homes)]
        paths += sorted((OLD_RUN/'predictions').glob('final_*.parquet'))
        signature = dict(config=CONFIG, candidates={v:candidates(v) for v in VARIANTS},
                         hashes={str(p.relative_to(W.parent)):digest(p) for p in paths})
        frozen = run/'frozen.json'
        if frozen.exists() and json.loads(frozen.read_text()) != signature:
            raise ValueError('Changed code/inputs/config under same run ID')
        write_json(frozen, signature); write_json(report/'protocol_snapshot.json', signature)
        write_json(report/'split_plan.json', plan)
        for path in paths[:4]: shutil.copyfile(path, run/(path.name+'.snapshot'))
        progress(phase='load_frozen_features')
        full = prepare(plan)
        # Fail before costly fits if the reused evaluation population has drifted.
        keys = ['home','issue','timestamp','y','scale','day_anchor','week_anchor']
        order = ['home','issue','timestamp']
        for destination in ['lcl','ausgrid']:
            target = complete_blocks(full[full.collection.eq(destination) & full.home.isin(plan[destination]['targets']) &
                (full.issue >= CONFIG['test_start']) & (full.timestamp <= CONFIG['test_end'])])
            for old_path in sorted((OLD_RUN/'predictions').glob(f'final_{destination}_*.parquet')):
                previous = pd.read_parquet(old_path)
                pd.testing.assert_frame_equal(target[keys].sort_values(order).reset_index(drop=True),
                                              previous[keys].sort_values(order).reset_index(drop=True))
        print('Preflight: all original final prediction keys and targets match', flush=True)
        selections, cv_records = {}, []
        # No new external predictions until every variant/source/portfolio is selected.
        for variant in VARIANTS:
            calibrated = False
            for collection in ['lcl', 'ausgrid']:
                source = full[full.collection.eq(collection)]
                for portfolio in CONFIG['portfolios']:
                    ids = plan[collection]['sources'][str(portfolio)]
                    validation_ids, training_ids = ids[:24], ids[24:]
                    rows = []
                    for candidate in candidates(variant):
                        for fold, (start, end) in enumerate([('2013-02-01','2013-03-01'), ('2013-03-01','2013-03-30')]):
                            key = f'cv_{variant}_{collection}_{portfolio}_{candidate["id"]}_{fold}'
                            checkpoint = run/'jobs'/f'{key}.json'
                            if checkpoint.exists():
                                row = json.loads(checkpoint.read_text())
                            else:
                                train = complete_blocks(source[source.timestamp < pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=1)])
                                train = balanced_days(train, training_ids, 16, f'{portfolio}:{fold}')
                                valid = complete_blocks(source[source.home.isin(validation_ids) &
                                    (source.issue >= pd.Timestamp(start,tz='UTC')) & (source.timestamp < pd.Timestamp(end,tz='UTC'))])
                                if set(valid.home) != set(validation_ids) or train.timestamp.max() >= valid.issue.min():
                                    raise ValueError('Invalid inner time/household split')
                                progress(phase='source_selection', job=key)
                                started = time.monotonic()
                                model = fit(train, variant, candidate, portfolio, CONFIG['maximum_rounds'], valid, CONFIG['threads'])
                                score = normalized_error(valid, predict(model, valid, variant, candidate))
                                row = dict(variant=variant, collection=collection, portfolio=portfolio,
                                    candidate=candidate['id'], fold=fold, score=score, rounds=selected_rounds(model, variant),
                                    seconds=time.monotonic()-started, train_rows=len(train))
                                write_json(checkpoint, row)
                                print(key, round(score,5), f'{row["seconds"]:.1f}s', flush=True)
                            rows.append(row)
                            if not calibrated:
                                estimate = row['seconds'] * (48+16*3) * 2 / 3600
                                write_json(report/f'runtime_{variant}.json', dict(first_fit_seconds=row['seconds'],
                                    planning_hours=estimate, planned_fits=64, caveat='Rough estimate, not guaranteed runtime'))
                                if estimate > CONFIG['maximum_estimated_hours_per_variant']:
                                    raise RuntimeError(f'Runtime estimate exceeds limit: {variant}')
                                calibrated = True
                    cv_records.extend(rows)
                    best = int(pd.DataFrame(rows).groupby('candidate').score.mean().idxmin())
                    selections[f'{variant}_{collection}_{portfolio}'] = dict(candidate=candidates(variant)[best],
                        rounds=int(np.median([r['rounds'] for r in rows if r['candidate']==best])))
        pd.DataFrame(cv_records).to_csv(report/'source_selection.csv', index=False)
        write_json(report/'frozen_selections.json', selections)
        outcomes = []
        for variant in VARIANTS:
            for destination, external in [('lcl','ausgrid'), ('ausgrid','lcl')]:
                targets = complete_blocks(full[full.collection.eq(destination) & full.home.isin(plan[destination]['targets']) &
                    (full.issue >= CONFIG['test_start']) & (full.timestamp <= CONFIG['test_end'])]).copy()
                for portfolio in CONFIG['portfolios']:
                    selected = selections[f'{variant}_{external}_{portfolio}']
                    for seed in CONFIG['seeds']:
                        for mode, collection in [('unseen',external), ('known',destination)]:
                            suffix = f'{destination}_{portfolio}_{seed}_{mode}'
                            key = f'final_{variant}_{suffix}'
                            checkpoint = run/'jobs'/f'{key}.json'
                            if checkpoint.exists():
                                outcomes.append(json.loads(checkpoint.read_text())); continue
                            ids = plan[collection]['sources'][str(portfolio)]
                            train = complete_blocks(full[full.collection.eq(collection) & (full.timestamp < CONFIG['train_end'])])
                            train = balanced_days(train, ids, 32, f'final:{portfolio}')
                            if train.timestamp.max() >= targets.issue.min(): raise ValueError('Future training data')
                            keys = ['home','issue','timestamp','y','scale','day_anchor','week_anchor']
                            previous = pd.read_parquet(OLD_RUN/'predictions'/f'final_{suffix}.parquet')
                            order = ['home','issue','timestamp']
                            pd.testing.assert_frame_equal(targets[keys].sort_values(order).reset_index(drop=True),
                                                          previous[keys].sort_values(order).reset_index(drop=True))
                            progress(phase='external_evaluation', job=key)
                            started = time.monotonic()
                            model = fit(train, variant, selected['candidate'], seed, selected['rounds'], threads=CONFIG['threads'])
                            prediction = predict(model, targets, variant, selected['candidate'])
                            joblib.dump(model, run/'models'/f'{key}.joblib')
                            probe = targets[columns(variant)].iloc[:128]
                            np.testing.assert_array_equal(model.predict(probe), joblib.load(run/'models'/f'{key}.joblib').predict(probe))
                            saved = targets[keys].copy(); saved['prediction'] = prediction
                            saved.to_parquet(run/'predictions'/f'{key}.parquet', index=False)
                            error = np.abs(targets.y.to_numpy()-prediction)
                            row = dict(variant=variant, destination=destination, portfolio=portfolio, seed=seed, mode=mode,
                                mae=float(error.mean()), wape=float(error.sum()/targets.y.sum()),
                                macro_scaled_mae=normalized_error(targets,prediction), train_rows=len(train),
                                train_homes=len(ids), test_rows=len(targets), test_homes=targets.home.nunique(),
                                seconds=time.monotonic()-started)
                            write_json(checkpoint,row); outcomes.append(row)
                            print(key,'complete',flush=True)
        summary = pd.DataFrame(outcomes)
        if len(summary)!=48 or not summary.train_rows.eq(128*32*24).all() or not summary.test_homes.eq(40).all():
            raise AssertionError('Final count or matched budgets failed')
        summary.to_csv(report/'summary.csv',index=False)
        write_json(report/'integrity.json',dict(cv_jobs=len(cv_records),final_jobs=len(summary),
            same_test_keys_and_values_as_original=True, all_selection_precedes_external_evaluation=True,
            model_replay_checked=True, custom_method=False))
        write_json(report/'status.json',dict(state='complete',completed_at_utc=now(),fits=192))
    except BaseException as error:
        write_json(report/'status.json',dict(state='failed',updated_at_utc=now(),error=str(error)))
        traceback.print_exc(); raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
