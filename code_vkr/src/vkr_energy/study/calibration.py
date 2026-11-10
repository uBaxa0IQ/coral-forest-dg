"""Bounded source-only timings and a transparent pre-launch runtime estimate."""
import multiprocessing as mp
from pathlib import Path
import time
import pandas as pd
from .common import read, write, now
from .design import candidates
from .engine import execute_job


def estimate(checks, config, info):
    by_key = {(r['task']['method'], r['task']['training_cap']): r for r in checks}
    small, large = config['calibration']['training_sizes']
    fits_per_method = len(info['sites']) * config['search']['candidates_per_method'] * 3
    search_seconds, final_seconds = 0., 0.
    average_test_rows = sum(n for k, n in info['counts'].items() if k.endswith('_2017')) / len(info['sites'])
    for method in config['methods']:
        low, high = by_key[(method, small)], by_key[(method, large)]
        search_seconds += fits_per_method * low['wall_seconds']
        # The large timing includes prediction/scoring on 100k source rows.
        # Scale that portion to the average complete external site, plus disk/replay allowance.
        post_fit = max(high['seconds'] - high['fit_seconds'], .1)
        validation_ratio = average_test_rows / high['metrics']['rows']
        per_final = high['fit_seconds'] + post_fit * validation_ratio + 15.
        copies = 2 if method in config['paired_controls'] else 1
        final_seconds += len(info['sites']) * len(config['final_seeds']) * copies * per_final
    core_hours = (search_seconds/config['execution']['search_workers'] + final_seconds/config['execution']['final_workers']) / 3600
    # Timings are one configuration/site split, not a guarantee for the whole search.
    lower, central, upper = core_hours, core_hours * 1.5, core_hours * 2.5 + .5
    return dict(estimated_lower_hours=lower, estimated_central_hours=central, estimated_upper_hours=upper,
                budget_ceiling_hours=config['calibration']['maximum_estimated_upper_hours'],
                passed=upper <= config['calibration']['maximum_estimated_upper_hours'],
                search_fits=len(config['methods'])*fits_per_method,
                final_fits=len(info['sites'])*len(config['final_seeds'])*(len(config['methods'])+len(config['paired_controls'])),
                assumptions='One high-complexity 100-tree configuration per method and size; measured standalone timings, 1.5x central/2.5x upper allowance, 15s extra per final for storage and replay. No hard completion-time guarantee.',
                generated_at_utc=now())


def calibrate(run, report, config, info):
    run, report = Path(run), Path(report)
    checkpoint = report / 'calibration.json'
    if checkpoint.exists() and read(checkpoint).get('completed'):
        previous = read(checkpoint)
        if not previous['estimate']['passed']: raise RuntimeError('Measured budget gate is closed; no large run allowed')
        return previous['estimate']
    checks = []
    outer, inner = info['sites'][0], info['sites'][1]
    for method in config['methods']:
        for n in config['calibration']['training_sizes']:
            p = candidates(method, 1, config['search']['seed'], config['search']['space'])[0]
            task = dict(key=f'calibration__{method}__n{n}', phase='calibration', run=str(run), outer=outer,
                        inner=inner, window=1, stage=0, method=method, parameters=p, seed=11,
                        training_cap=n, validation_cap=5000 if n==min(config['calibration']['training_sizes']) else 100000)
            print(f'CALIBRATION {len(checks)+1}/12 | {method} | train cap={n:,} | 100 rounds', flush=True)
            started = time.perf_counter()
            process = mp.get_context('spawn').Process(target=execute_job, args=(task,))
            process.start()
            process.join(config['calibration']['maximum_probe_seconds'])
            if process.is_alive():
                process.terminate(); process.join(10)
                if process.is_alive(): process.kill(); process.join()
                write(checkpoint, dict(completed=False, checks=checks, timed_out_task=task, automatic_launch_allowed=False))
                raise RuntimeError(f'Calibration timeout for {method}/{n}; larger run withheld')
            path = run/'job_results'/(task['key']+'.json')
            if not path.exists(): raise RuntimeError(f'Calibration worker exited without receipt: {method}/{n}')
            result = read(path)
            result['wall_seconds'] = time.perf_counter() - started
            checks.append(result)
            write(checkpoint, dict(completed=False, checks=checks))
            if result['status'] != 'ok': raise RuntimeError(result['traceback'])
            print(f"CALIBRATION OK | {method} | {result['training_rows']:,} rows | {result['wall_seconds']:.1f}s", flush=True)
    prediction = estimate(checks, config, info)
    write(checkpoint, dict(completed=True, checks=checks, estimate=prediction))
    write(report/'runtime_estimate.json', prediction)
    pd.DataFrame([dict(method=r['task']['method'], training_rows=r['training_rows'], rounds=100,
                       validation_rows=r['metrics']['rows'], fit_seconds=r['fit_seconds'],
                       total_seconds=r['seconds'], wall_seconds=r['wall_seconds']) for r in checks]).to_csv(report/'timings.csv',index=False)
    print(f"ESTIMATE: {prediction['estimated_central_hours']:.1f} hours; upper planning allowance {prediction['estimated_upper_hours']:.1f} hours", flush=True)
    if not prediction['passed']: raise RuntimeError('Estimated duration exceeds agreed ceiling; large run withheld')
    return prediction
