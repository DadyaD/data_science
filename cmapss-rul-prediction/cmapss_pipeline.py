"""Пайплайн предиктивного обслуживания для данных NASA CMAPSS.

Компоненты:
- выделение рабочих режимов (округление os к номиналам + k-means по тяге);
- z-нормировка внутри режимов (статистики по здоровым строкам train);
- детектор начала деградации (персональный эталон + устойчивый дрейф);
- модель RUL (LightGBM, GroupKFold по двигателям).

Использование:
    from cmapss_pipeline import run_dataset
    run_dataset('FD001')

Запуск из терминала:
    python cmapss_pipeline.py FD001
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, cross_val_score

CONFIG = dict(first_n=30, k=5, sustain=5, clip=125, n_thr_levels=2,
              std_thresh=0.01, random_state=42)


def load_cmapss(dataset='FD001'):
    """Загружает train/test/RUL для поднабора CMAPSS (файлы рядом с модулем)."""
    cols = ['engine_id', 'cycle'] + [f'os_{i}' for i in range(1, 4)] + \
           [f'sensor_{i}' for i in range(1, 22)]
    train = pd.read_csv(f'train_{dataset}.txt', sep=r'\s+', header=None, names=cols)
    test = pd.read_csv(f'test_{dataset}.txt', sep=r'\s+', header=None, names=cols)
    rul = pd.read_csv(f'RUL_{dataset}.txt', sep=r'\s+', header=None,
                      names=['RUL_true'])
    return train, test, rul


def clean_const(train, test, thresh=CONFIG['std_thresh']):
    """Отбрасывает почти-константные колонки. os_* НЕ трогаем —
    они нужны для выделения режимов. Пересчитывается для каждого набора."""
    std = train.std(numeric_only=True)
    const_cols = [c for c in std[std < thresh].index if not c.startswith('os_')]
    sensors = [c for c in train.columns
               if c.startswith('sensor') and c not in const_cols]
    return train.drop(columns=const_cols), test.drop(columns=const_cols), sensors


def add_rul(train, config=CONFIG):
    """Таргет RUL = (макс. цикл − текущий), клип сверху 125 (кусочно-линейная
    модель деградации NASA)."""
    train = train.copy()
    max_cycle = train.groupby('engine_id')['cycle'].transform('max')
    train['RUL'] = (max_cycle - train['cycle']).clip(upper=config['clip'])
    return train


def build_regimes(train, test, config=CONFIG):
    """Режимы: округление os к номиналам + k-means по os_3 (обучается на train).
    Для одно-режимных наборов (FD001/FD003) — одна ячейка, k-means пропускается."""
    train, test = train.copy(), test.copy()
    for df in (train, test):
        df['alt'] = df['os_1'].round(1)
        df['mach'] = df['os_2'].round(2)

    pairs = train[['alt', 'mach']].drop_duplicates().sort_values(['alt', 'mach'])
    pair_ids = {tuple(p): i for i, p in enumerate(pairs.values)}

    if train['os_3'].nunique() <= config['n_thr_levels']:
        # тяга константна (FD001/FD003) — уровень один, k-means не нужен
        for df in (train, test):
            df['thr_level'] = 0
    else:
        km_thr = KMeans(n_clusters=config['n_thr_levels'],
                        random_state=config['random_state'], n_init=10)
        km_thr.fit(train[['os_3']])
        for df in (train, test):
            df['thr_level'] = km_thr.predict(df[['os_3']])

    for df in (train, test):
        df['regime'] = [pair_ids[(a, b)] for a, b in zip(df['alt'], df['mach'])]
        df['regime_full'] = df['regime'] * 10 + df['thr_level']
    return train, test


def z_normalize(train, test, sensors, config=CONFIG):
    """z-нормировка внутри regime_full; статистики — по здоровым строкам train.
    Защита от σ≈0: z обнуляется («нет информации» честнее взрыва)."""
    healthy = train[train['RUL'] >= config['clip']]
    zcols = []
    for s in sensors:
        mu = healthy.groupby('regime_full')[s].mean()
        sd = healthy.groupby('regime_full')[s].std()
        for df in (train, test):
            v = (df[s] - df['regime_full'].map(mu)) / df['regime_full'].map(sd)
            df[f'{s}_z'] = v.where(df['regime_full'].map(sd) >= 1e-6, 0.0)
        zcols.append(f'{s}_z')
    return train, test, zcols


def apply_detector(df, sensors, first_n=30, k=5, sustain=5):
    """Детектор T: персональный эталон (первые first_n циклов), коридор 2σ,
    тревога при уходе скользящего среднего (окно k) с удержанием sustain."""
    df = df.sort_values(['engine_id', 'cycle']).copy()
    trend_cols = []
    for s in sensors:
        col = f'{s}_trend'
        df[col] = False
        for eng, g in df.groupby('engine_id'):
            base = g.loc[g['cycle'] <= first_n, s]
            mu = base.mean()
            sd = base.std()
            if sd < 1e-6:
                sd = df[s].std()
            idx = g.index[g['cycle'] > first_n]
            ma = g.loc[idx, s].rolling(k, min_periods=1).mean()
            drift = (ma - mu).abs() > 2 * sd
            df.loc[idx, col] = (drift.rolling(sustain).sum() >= sustain).values
        trend_cols.append(col)
    return df, trend_cols


def detector_metrics(test_det, trend_cols, rul, healthy_rul=125):
    """Метрики детектора на тесте с учётом цензурирования: обнаружение,
    медианный запас, ложные тревоги в здоровой зоне, strict/soft-подгруппы."""
    eng_ids = sorted(test_det['engine_id'].unique())
    assert len(rul) == len(eng_ids), f'длина не совпала: {len(rul)} vs {len(eng_ids)}'

    r = pd.Series(rul['RUL_true'].values, index=eng_ids)
    fail_cycle = test_det.groupby('engine_id')['cycle'].max() + r
    test_det = test_det.copy()
    test_det['true_rul'] = test_det['engine_id'].map(fail_cycle) - test_det['cycle']

    alarm_row = test_det[trend_cols].any(axis=1)
    det = alarm_row.groupby(test_det['engine_id']).any()
    first_alarm = test_det.loc[alarm_row].groupby('engine_id')['true_rul'].max()

    hz = test_det[(test_det['true_rul'] >= healthy_rul) & (test_det['cycle'] > 30)]
    false_rate = hz[trend_cols].any(axis=1).mean()

    rul_s = pd.Series(rul['RUL_true'].values, index=eng_ids)
    q25, q75 = first_alarm.quantile([0.25, 0.75])
    strict_obs = rul_s <= q25
    soft_obs = rul_s <= q75

    print('Обнаружено:', round(float(det.mean()), 4))
    print(first_alarm.describe())
    print('Ложные тревоги:', round(float(false_rate), 4))
    print(f'строгий: обнаружено {det[strict_obs].mean():.0%} из {strict_obs.sum()}')
    print(f'мягкий: обнаружено {det[soft_obs].mean():.0%} из {soft_obs.sum()}')
    print('с тревогой:', int(det.sum()), '| валидный first_alarm:',
          int(first_alarm.notna().sum()))
    print('NaN в true_rul:', int(test_det['true_rul'].isna().sum()))

    return det, first_alarm, test_det


def run_nasa_pipeline(train, test, rul, config=CONFIG):
    """Полный пайплайн для набора формата NASA CMAPSS.
    Модель: CV RMSE (GroupKFold по двигателям, сырые сенсоры).
    Детектор: дрейф на z-значениях. Возвращает словарь метрик."""
    train, test, sensors = clean_const(train, test)
    train = add_rul(train, config)
    train, test = build_regimes(train, test, config)
    train, test, zcols = z_normalize(train, test, sensors, config)

    model = lgb.LGBMRegressor(learning_rate=0.03, n_estimators=300,
                              num_leaves=31, random_state=config['random_state'],
                              verbose=-1)
    gkf = GroupKFold(n_splits=5)
    s = -cross_val_score(model, train[sensors], train['RUL'],
                         groups=train['engine_id'],
                         scoring='neg_root_mean_squared_error',
                         cv=gkf, n_jobs=-1)

    test_det, trend_cols = apply_detector(test, zcols,
                                          first_n=config['first_n'],
                                          k=config['k'],
                                          sustain=config['sustain'])
    det, first_alarm, test_det = detector_metrics(test_det, trend_cols, rul)

    return {'model_cv_rmse': round(float(s.mean()), 2),
            'model_cv_std': round(float(s.std()), 2),
            'detector_observed': round(float(det.mean()), 4),
            'detector_lead_median': round(float(first_alarm.median()), 1)}


def run_dataset(name, config=CONFIG):
    """Загрузить набор и прогнать пайплайн. Требует файлы train_*/test_*/RUL_*."""
    train, test, rul = load_cmapss(name)
    return run_nasa_pipeline(train, test, rul, config)


if __name__ == '__main__':
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'FD001'
    print(dataset, run_dataset(dataset))