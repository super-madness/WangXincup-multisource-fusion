"""Iteration 6: geometry-aware local grouping, fusion and association on the v5 rolling blocks.

Stages
  cache                 read each v5 validation block once (with sensor/target heights) and cache it
  diagnose              purity of segments / chains / objects for the frozen legacy pipeline
  run --methods a,b     evaluate object methods on all three blocks, store metrics per method

Models are the per-block `trained.joblib` bundles from iteration 5 (fit only on rows before each cutoff).
"""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from b04_pipeline import KEYS, parse_time, predict, prepare_observations
from iterate_v4 import evaluate, save_json

ROOT = Path(__file__).resolve().parents[2]
V5 = ROOT / 'work/02_algorithm/experiments/iteration5'
OUT = ROOT / 'work/02_algorithm/experiments/iteration6'
TRAIN = ROOT / 'B04赛题初赛A榜训练数据'
A = TRAIN / '初赛数据_A榜_A类传感器训练数据.csv'
B = TRAIN / '初赛数据_A榜_B类传感器训练数据.csv'
FOLDS = {
    'block_0300': ('2026-11-10 09:03:00', '2026-11-10 09:04:00'),
    'block_0400': ('2026-11-10 09:04:00', '2026-11-10 09:05:00'),
    'block_0500': ('2026-11-10 09:05:00', '2026-11-10 09:06:10'),
}


def load_tracks_full(path, start, end):
    """B tracks of one period, with height and type (labels removed)."""
    frame = pd.read_csv(path, dtype={'track_id': str, 'scenario_id': str, 'data_version': str, 'target_type': str})
    frame = frame.loc[frame.datetime.ge(start) & frame.datetime.lt(end)]
    frame = frame.rename(columns={'target_lontitude': 'lon', 'target_latitude': 'lat', 'target_height': 'height',
                                  'target_type': 'type'})
    frame['time'] = parse_time(frame.datetime, 'p1a')
    frame = frame.drop(columns=['target_id', 'target_class']).sort_values('time')
    return dict(tuple(frame.groupby('track_id', sort=True)))


def cache():
    identifiers = [*KEYS, 'platform_id', 'datetime', 'target_id', 'target_class', 'target_state']
    numeric = ['toa', 'param1', 'param2', 'param3', 'doa', 'sensor_lontitude', 'sensor_latitude', 'sensor_height']
    first = min(start for start, _ in FOLDS.values())
    parts = []
    for frame in pd.read_csv(A, usecols=identifiers + numeric,
                             dtype={**dict.fromkeys(identifiers, str),
                                    **dict.fromkeys(['param1', 'param2', 'param3', 'doa'], np.float32)},
                             keep_default_na=False, chunksize=500_000):
        frame = frame.loc[frame.datetime.ge(first)]
        if len(frame):
            parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    truth_b_all = pd.read_csv(B, dtype=str, keep_default_na=False)
    for name, (start, end) in FOLDS.items():
        rows = data.loc[data.datetime.ge(start) & data.datetime.lt(end)].reset_index(drop=True)
        rows['time'] = parse_time(rows.pop('datetime'), 'p1a')
        truth = rows[[*KEYS, 'target_id', 'target_class', 'target_state']].copy()
        obs = rows.drop(columns=['target_id', 'target_class', 'target_state'])
        mask = truth_b_all.datetime.ge(start) & truth_b_all.datetime.lt(end)
        truth_b = truth_b_all.loc[mask, ['target_id', 'track_id']].drop_duplicates()
        value = dict(observations=obs, truth=truth, tracks=load_tracks_full(B, start, end), truth_b=truth_b)
        (OUT / name).mkdir(parents=True, exist_ok=True)
        joblib.dump(value, OUT / name / 'value.joblib', compress=0)
        print('cached', name, len(obs), flush=True)


def load(name):
    value = joblib.load(OUT / name / 'value.joblib')
    bundle = joblib.load(V5 / name / 'trained.joblib')
    models = (bundle['category'], bundle['plain'], bundle['states']['multiscale'])
    return value, models


def summary(m):
    return {'local': m['local']['f1'], 'fusion': m['fusion']['f1'], 'association': m['association']['f1'],
            'class_macro': m['class']['macro_f1'], 'no_match_recall': m['association'].get('no_match_recall')}


def run(methods):
    from fusion_v6 import predict_v6
    for name in FOLDS:
        value, models = load(name)
        path = OUT / name / 'metrics.json'
        report = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        for method in methods:
            started = perf_counter()
            if method == 'legacy':
                pulses, links, _ = predict(value['observations'], value['tracks'], models, 'p1a',
                                           variant='fusion', policy='balanced')
            else:
                pulses, links, _ = predict_v6(value['observations'], value['tracks'], models, method)
            metrics = evaluate(value, pulses, links)
            metrics['objects'] = int(links.object_id.nunique())
            metrics['matched'] = int((links.link_status == 'matched').sum())
            metrics['seconds'] = round(perf_counter() - started, 1)
            report[method] = metrics
            print(name, method, {k: (round(v, 4) if v is not None else None) for k, v in summary(metrics).items()},
                  'objects', metrics['objects'], 'matched', metrics['matched'], metrics['seconds'], 's', flush=True)
            del pulses, links
            gc.collect()
            save_json(path, report)


def table(methods):
    rows = []
    for name in FOLDS:
        report = json.loads((OUT / name / 'metrics.json').read_text(encoding='utf-8'))
        for method in methods:
            if method in report:
                rows.append({'block': name, 'method': method, **summary(report[method]),
                             'objects': report[method]['objects'], 'matched': report[method]['matched']})
    frame = pd.DataFrame(rows)
    frame['proxy4'] = frame[['local', 'fusion', 'association', 'class_macro']].mean(axis=1)
    pd.set_option('display.width', 250)
    print(frame.round(4).to_string(index=False))
    print(frame.groupby('method', sort=False)[['local', 'fusion', 'association', 'class_macro', 'no_match_recall',
                                               'proxy4']].mean().round(4).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['cache', 'run', 'table'])
    parser.add_argument('--methods', default='legacy')
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        if args.stage == 'cache':
            cache()
        elif args.stage == 'run':
            run(args.methods.split(','))
        else:
            table(args.methods.split(','))
