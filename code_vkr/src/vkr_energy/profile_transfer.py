"""Ordinary causal profile features and boosting controls; no proposed DG method."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from .real_transfer import feature_columns


VARIANTS = ['lightgbm_profile', 'catboost_base', 'catboost_profile']


def profile_columns():
    return [f'aligned_day_{d}' for d in range(1, 8)] + [
        'profile_mean', 'profile_median', 'profile_std', 'profile_min', 'profile_max']


def columns(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return feature_columns() + (profile_columns() if variant.endswith('_profile') else [])


def add_profile(frame):
    """For lead h, previous d-day observation is lag (24*d-h), already scaled.

    These are elapsed-hour alignments. Across a past DST transition they need
    not be the same civil-clock hour; no new timezone inference is introduced.
    No labels, household IDs, collection IDs or future observations are read.
    """
    lead = frame.lead.to_numpy()
    if not (np.isfinite(lead).all() and np.equal(lead, lead.astype(int)).all()
            and ((lead >= 1) & (lead <= 24)).all()):
        raise ValueError('Expected integer lead 1..24')
    history = frame[[f'lag_{i}' for i in range(168)]].to_numpy()
    indices = 24 * np.arange(1, 8)[None, :] - lead.astype(int)[:, None]
    aligned = np.take_along_axis(history, indices, axis=1)
    if not np.isfinite(aligned).all():
        raise ValueError('Missing profile history')
    values = np.column_stack([aligned, aligned.mean(axis=1), np.median(aligned, axis=1),
                              aligned.std(axis=1), aligned.min(axis=1), aligned.max(axis=1)])
    return pd.concat([frame, pd.DataFrame(values.astype(np.float32), index=frame.index,
                                         columns=profile_columns())], axis=1)


def candidates(variant):
    columns(variant)
    settings = [('day', 'l1', 0), ('day', 'l1', 1), ('direct', 'l1', 1),
                ('week', 'l1', 1), ('day', 'l2', 0), ('direct', 'l2', 1)]
    return [dict(id=i, target=t, loss=loss, capacity=capacity)
            for i, (t, loss, capacity) in enumerate(settings)]


def offset(frame, candidate):
    return np.zeros(len(frame)) if candidate['target'] == 'direct' else frame[candidate['target'] + '_anchor'].to_numpy()


def fit(frame, variant, candidate, seed, rounds, validation=None, threads=4):
    features = columns(variant)
    y = (frame.y.to_numpy() - offset(frame, candidate)) / frame.scale.to_numpy()
    kw = {}
    if validation is not None:
        vy = (validation.y.to_numpy() - offset(validation, candidate)) / validation.scale.to_numpy()
    if variant.startswith('lightgbm'):
        model = LGBMRegressor(objective='regression_l1' if candidate['loss'] == 'l1' else 'regression',
            n_estimators=rounds, learning_rate=.05, num_leaves=[31, 63][candidate['capacity']],
            min_child_samples=40, reg_lambda=1., max_bin=128, metric='l1', feature_fraction=.9,
            bagging_fraction=.9, bagging_freq=1, n_jobs=threads, deterministic=True,
            force_col_wise=True, random_state=seed, verbosity=-1)
        if validation is not None:
            kw = dict(eval_set=[(validation[features], vy)], eval_metric='l1',
                      callbacks=[early_stopping(40, first_metric_only=True, verbose=False), log_evaluation(0)])
    else:
        model = CatBoostRegressor(iterations=rounds, learning_rate=.05,
            depth=[6, 8][candidate['capacity']], loss_function='MAE' if candidate['loss'] == 'l1' else 'RMSE',
            eval_metric='MAE', l2_leaf_reg=3., border_count=128, thread_count=threads,
            random_seed=seed, verbose=False, allow_writing_files=False,
            bootstrap_type='Bernoulli', subsample=.9, rsm=.9, task_type='CPU')
        if validation is not None:
            kw = dict(eval_set=(validation[features], vy), early_stopping_rounds=40, use_best_model=True)
    model.fit(frame[features], y, **kw)
    return model


def selected_rounds(model, variant):
    return int(model.best_iteration_ or model.n_estimators) if variant.startswith('lightgbm') else int(model.tree_count_)


def predict(model, frame, variant, candidate):
    result = np.maximum(0, model.predict(frame[columns(variant)]) * frame.scale.to_numpy() + offset(frame, candidate))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite prediction')
    return result
