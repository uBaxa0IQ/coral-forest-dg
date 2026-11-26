"""Ordinary, source-selected day-ahead controls with bounded meter context."""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from threadpoolctl import threadpool_limits

HOURS = (0, 24, 72, 168)
STATIC = ['hour', 'weekday', 'month', 'usage', 'area', 'temp_d1', 'temp_mean24']


def features(hours):
    if hours not in HOURS:
        raise ValueError(hours)
    names = STATIC.copy()
    if hours:
        names += ['log_scale', 'recent_mean', 'recent_std', 'recent_min', 'recent_max', 'profile']
        names += [f'd{d}' for d in range(1, hours // 24 + 1)]
    return names


def build(profile, temperature, metadata, hours, start, end):
    """All context stops at 23:00 before the predicted calendar day."""
    features(hours)
    if profile.index.has_duplicates or not profile.index.is_monotonic_increasing:
        raise ValueError('Load index must be unique and ordered')
    index = pd.date_range(profile.index.min(), profile.index.max(), freq='h')
    profile = profile.reindex(index).astype(float)
    profile = profile.where(np.isfinite(profile) & (profile >= 0))
    temperature = temperature.reindex(index).astype(float)
    issue = index.floor('D') - pd.Timedelta(hours=1)
    area = float(metadata['sqm'])
    if not np.isfinite(area) or area <= 0:
        raise ValueError('Missing/invalid floor area')
    frame = pd.DataFrame(dict(timestamp=index, issue=issue, y=profile.to_numpy(),
        building=str(metadata['building_id']), site=str(metadata['site_id']),
        usage=str(metadata['primaryspaceusage']), sqm=area,
        area=np.log1p(area), hour=index.hour, weekday=index.dayofweek, month=index.month,
        temp_d1=temperature.shift(24).to_numpy(),
        temp_mean24=temperature.rolling(24, min_periods=1).mean().reindex(issue).to_numpy()))
    frame['eligible'] = frame.y.notna()
    if hours:
        # Reduce each permitted window afresh: rolling variance can retain
        # numerical cancellation from large values outside the permitted window.
        origins, inverse = np.unique(issue.to_numpy(), return_inverse=True)
        positions = index.get_indexer(pd.DatetimeIndex(origins))
        indices = positions[:, None] - np.arange(hours - 1, -1, -1)[None, :]
        history = profile.to_numpy()[np.maximum(indices, 0)].copy()
        history[indices < 0] = np.nan
        for key, values in [('hist_mean', history.mean(axis=1)), ('hist_std', history.std(axis=1)),
                            ('hist_min', history.min(axis=1)), ('hist_max', history.max(axis=1))]:
            frame[key] = values[inverse]
        raw = []
        for d in range(1, hours // 24 + 1):
            name = f'raw_d{d}'
            frame[name] = profile.shift(24 * d).to_numpy()
            raw.append(name)
        frame['raw_profile'] = frame[raw].mean(axis=1)
        frame['eligible'] &= frame[['hist_mean'] + raw].notna().all(axis=1)
    else:
        frame['raw_profile'] = 0.
    return frame[(frame.timestamp >= start) & (frame.timestamp < end)].reset_index(drop=True)


def select_days(frame, maximum, seed):
    """Choose complete days evenly over calendar quarters, independently per building."""
    output = []
    work = frame[frame.eligible].copy()
    work['day'] = work.timestamp.dt.floor('D')
    for bid, part in work.groupby('building', sort=True):
        days = part.groupby('day').size()
        days = days[days == 24].index
        ranked = sorted(days, key=lambda day: hashlib.sha256(f'{seed}|{bid}|{day}'.encode()).hexdigest())
        chosen = []
        for q in range(1, 5):
            chosen += [day for day in ranked if day.quarter == q][:maximum // 4]
        if len(chosen) != maximum:
            raise ValueError(f'{bid}: need {maximum} complete season-balanced days, got {len(chosen)}')
        output.append(part[part.day.isin(chosen)])
    if not output:
        raise ValueError('Empty sample')
    return pd.concat(output, ignore_index=True).drop(columns='day')


def row_hash(frame):
    keys = frame[['building', 'timestamp']].astype(str).sort_values(['building', 'timestamp'])
    return hashlib.sha256(keys.to_csv(index=False).encode()).hexdigest()


class OrdinaryModel:
    """Fixed ordinary losses; no domain weighting or custom learning mechanism."""
    def __init__(self, method, hours, specification, seed=412, threads=4):
        self.method, self.hours, self.specification = method, hours, dict(specification)
        self.seed, self.threads = seed, threads

    def scale(self, frame):
        if self.hours:
            return np.maximum(frame.hist_mean.to_numpy(), self.floor_)
        intensity = frame.usage.map(self.intensities_).fillna(self.global_intensity_).to_numpy()
        return np.maximum(frame.sqm.to_numpy() * intensity, self.floor_)

    def matrix(self, frame):
        result = frame[STATIC].copy()
        if self.hours:
            scale = self.scale(frame)
            result['log_scale'] = np.log1p(scale)
            for key in ['mean', 'std', 'min', 'max']:
                result['recent_' + key] = frame['hist_' + key].to_numpy() / scale
            result['profile'] = frame.raw_profile.to_numpy() / scale
            for d in range(1, self.hours // 24 + 1):
                result[f'd{d}'] = frame[f'raw_d{d}'].to_numpy() / scale
        if self.method == 'lightgbm':
            result['usage'] = pd.Categorical(result.usage, categories=self.categories_)
        return result[features(self.hours)]

    def target(self, frame):
        offset = frame.raw_profile.to_numpy() if self.specification['target'] == 'residual' else 0.
        values = (frame.y.to_numpy() - offset) / self.scale(frame)
        return np.log1p(values) if self.specification['target'] == 'log' else values

    def fit(self, train, validation=None, rounds=800):
        if not len(train) or not train.eligible.all():
            raise ValueError('Ineligible or empty training rows')
        self.categories_ = sorted(train.usage.unique())
        # For H=0, metadata scales are estimated from SOURCE TRAINING labels only.
        stats = train.assign(intensity=train.y / train.sqm).groupby(['building', 'usage'], observed=True).intensity.mean().reset_index()
        self.global_intensity_ = max(float(stats.intensity.median()), 1e-6)
        self.intensities_ = stats.groupby('usage', observed=True).intensity.median().clip(lower=1e-6).to_dict()
        self.floor_ = max(1e-4, float(train.drop_duplicates(['building', 'issue']).hist_mean.quantile(.01))) if self.hours else 1e-4
        X, y = self.matrix(train), self.target(train)
        if not np.isfinite(y).all():
            raise ValueError('Nonfinite training target')
        spec = self.specification
        with threadpool_limits(limits=self.threads):
            if self.method == 'catboost':
                self.estimator_ = CatBoostRegressor(iterations=int(rounds), depth=spec['depth'],
                    learning_rate=.05, loss_function='MAE' if spec['loss'] == 'l1' else 'RMSE',
                    l2_leaf_reg=3., random_seed=self.seed, thread_count=self.threads,
                    verbose=False, allow_writing_files=False)
                kw = dict(eval_set=(self.matrix(validation), self.target(validation)),
                          early_stopping_rounds=60, use_best_model=True) if validation is not None else {}
                self.estimator_.fit(X, y, cat_features=['usage'], **kw)
                self.rounds_ = self.estimator_.tree_count_
            elif self.method == 'lightgbm':
                self.estimator_ = LGBMRegressor(n_estimators=int(rounds), num_leaves=2**spec['depth']-1,
                    learning_rate=.05, objective='regression_l1' if spec['loss'] == 'l1' else 'regression',
                    min_child_samples=40, reg_lambda=3., max_bin=128, n_jobs=self.threads,
                    deterministic=True, force_col_wise=True, random_state=self.seed, verbosity=-1)
                kw = dict(eval_set=[(self.matrix(validation), self.target(validation))],
                          callbacks=[early_stopping(60, verbose=False), log_evaluation(0)]) if validation is not None else {}
                self.estimator_.fit(X, y, **kw)
                self.rounds_ = int(self.estimator_.best_iteration_ or rounds)
            else:
                raise ValueError(self.method)
        return self

    def predict(self, frame):
        with threadpool_limits(limits=self.threads):
            values = self.estimator_.predict(self.matrix(frame))
        if self.specification['target'] == 'log':
            values = np.expm1(values)
        result = values * self.scale(frame)
        if self.specification['target'] == 'residual':
            result += frame.raw_profile.to_numpy()
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite prediction')
        return np.maximum(result, 0.)


def candidates(hours):
    target = 'residual' if hours else 'direct'
    return [dict(id=0, target=target, loss='l1', depth=6),
            dict(id=1, target='direct', loss='l1', depth=8),
            dict(id=2, target=target, loss='l2', depth=6),
            dict(id=3, target='log', loss='l1', depth=6)]


def errors(frame, prediction):
    values = frame[['building', 'site', 'timestamp', 'y']].copy()
    values['absolute'] = np.abs(values.y - np.asarray(prediction))
    values['month'] = values.timestamp.dt.month
    by_window = values.groupby(['site', 'building', 'month']).agg(n=('y', 'size'),
        sum_y=('y', 'sum'), sum_absolute=('absolute', 'sum')).reset_index()
    by_window['nmae'] = by_window.sum_absolute / by_window.sum_y.replace(0, np.nan)
    return by_window


def macro_nmae(frame, prediction):
    # Equal seasons per building, then equal buildings, matching notebook aggregation.
    return float(errors(frame, prediction).groupby('building').nmae.mean().mean())
