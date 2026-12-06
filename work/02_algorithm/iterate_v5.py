"""Expanding-window validation, predeclared selection and complete-period refit."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from b04_pipeline import KEYS, WAVEFORM, load_tracks, predict, prepare_observations, training_sample
from iterate_v4 import read_period, observations_and_truth, evaluate, save_json
from score_validation import classification_metrics
from state_v5 import fit_states

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/02_algorithm/experiments/iteration5'
TRAIN = ROOT / 'B04赛题初赛A榜训练数据'
A = TRAIN / '初赛数据_A榜_A类传感器训练数据.csv'
B = TRAIN / '初赛数据_A榜_B类传感器训练数据.csv'
FOLDS = {
    'block_0300': ('2026-11-10 09:03:00', '2026-11-10 09:04:00'),
    'block_0400': ('2026-11-10 09:04:00', '2026-11-10 09:05:00'),
    'block_0500': ('2026-11-10 09:05:00', '2026-11-10 09:06:10'),
}
WEIGHTS = (1.5, 3., 5.)
FUSIONS = ('legacy', 'chain_split', 'chain_profile')
PROTOCOL = {
    'folds': FOLDS, 'training': 'all rows strictly before cutoff; no 40-second temporal subsampling',
    'validation': 'A and B restricted to [cutoff,end); truth removed before features',
    'fit_sampling': 'seed42; at most30000 per class/state stratum; all rows supply state context',
    'state_weights': WEIGHTS, 'fusion_candidates': FUSIONS,
    'reference_state': 'multiscale_w3.0',
    'fusion_selection': 'Each block: local/fusion/link F1 and class macro F1 >= legacy -0.005. Max mean of these four; retain legacy unless gain >0.001.',
    'state_selection': 'Each block: accuracy and macro F1 >= reference -0.005; state1 precision/recall >= reference -0.02. Highest mean macro F1; retain reference unless gain >0.001.',
    'historical_holdout': '>=09:06:10; evaluate only after config freeze; already used in previous iterations, not an independent blind test',
    'shared_target_instances': True, 'official_score_estimated': False,
}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fit_bundle(data, modes=('multiscale', 'extended')):
    sample = training_sample(data)
    category = HistGradientBoostingClassifier(max_iter=65, random_state=42)
    category.fit(data[['param1', 'param2']].iloc[sample], data.target_class.iloc[sample])
    plain = HistGradientBoostingClassifier(max_iter=65, random_state=42)
    plain.fit(data[WAVEFORM].iloc[sample], data.target_state.iloc[sample])
    states = fit_states(data, category, modes)
    metadata = {'context_rows': len(data), 'estimator_fit_rows': len(sample),
                'time_min': float(data.time.min()), 'time_max': float(data.time.max()),
                'stratum_counts': {f'{c}/{s}': int(n) for (c,s),n in data.groupby(['target_class','target_state']).size().items()},
                'temporal_subsampling': False, 'seed': 42}
    return {'category': category, 'plain': plain, 'states': states, 'training': metadata}


def validation_data(start, end=None):
    frame = read_period(A, start=start, end=end, sampled=False)
    obs, truth = observations_and_truth(frame)
    del frame
    tracks = load_tracks(B, tuple(obs[KEYS[:2]].iloc[0]), 'p1a')
    lo, hi = pd.Timestamp(start).timestamp(), pd.Timestamp(end).timestamp() if end else np.inf
    tracks = {k: t.loc[(t.time >= lo) & (t.time < hi)].copy() for k,t in tracks.items()}
    tracks = {k:t for k,t in tracks.items() if len(t)}
    truth_b = pd.read_csv(B, dtype=str, keep_default_na=False)
    mask = truth_b.datetime.ge(start)
    if end:
        mask &= truth_b.datetime.lt(end)
    truth_b = truth_b.loc[mask, ['target_id','track_id']].drop_duplicates()
    return dict(observations=obs, truth=truth, tracks=tracks, truth_b=truth_b)


def state_metrics(truth, prediction):
    counts = Counter(pd.DataFrame({'truth': truth, 'pred': prediction}).groupby(['truth','pred']).size().to_dict())
    return classification_metrics(counts)


def run_fold(name):
    started = perf_counter()
    cutoff, end = FOLDS[name]
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / 'trained.joblib'
    if cache.exists():
        bundle = joblib.load(cache)
    else:
        fit = read_period(A, end=cutoff, sampled=False)
        print(name, 'full training rows', len(fit), flush=True)
        bundle = fit_bundle(fit)
        joblib.dump(bundle, cache, compress=3)
        del fit
        gc.collect()
    value = validation_data(cutoff, end)
    obs = value['observations']
    prepared = prepare_observations(obs, value['tracks'], bundle['category'], 'p1a')
    models = (bundle['category'], bundle['plain'], bundle['states']['multiscale'])
    fusion_trials = {}
    for method in FUSIONS:
        pulses, links, _ = predict(obs, value['tracks'], models, 'p1a', variant='fusion',
                                  policy='balanced', prepared=prepared, fusion_mode=method)
        fusion_trials[method] = evaluate(value, pulses, links)
        print(name, method, {k: round(fusion_trials[method][k]['f1'],4) for k in ('local','fusion','association')}, flush=True)
        del pulses, links
    del prepared
    state_trials = {}
    for mode, model in bundle['states'].items():
        probability = model.probabilities(obs)
        for weight in WEIGHTS:
            model.state_one_weight = weight
            metrics = state_metrics(value['truth'].target_state, model.labels(probability))
            state_trials[f'{mode}_w{weight}'] = metrics
            print(name, mode, weight, 'accuracy', round(metrics['accuracy'],4),
                  'macroF1', round(metrics['macro_f1'],4), 'state1', metrics['per_label'].get('1'), flush=True)
        del probability
    report = {'cutoff': cutoff, 'end': end, 'training': bundle['training'],
              'validation_rows': len(obs), 'validation_b_rows': sum(len(t) for t in value['tracks'].values()),
              'fusion': fusion_trials, 'state': state_trials, 'seconds': round(perf_counter()-started,2)}
    save_json(folder / 'metrics.json', report)
    print('COMPLETED', name, report['seconds'], flush=True)


def select():
    from refine_v5 import REFINEMENTS, COHERENT
    methods = (*FUSIONS, *REFINEMENTS, *COHERENT)
    reports = {name: json.loads((OUT/name/'metrics.json').read_text(encoding='utf-8')) for name in FOLDS}
    def object_vector(trial):
        return np.array([trial['local']['f1'],trial['fusion']['f1'],trial['association']['f1'],trial['class']['macro_f1']])
    fusion_eligible = [m for m in methods if all(np.all(object_vector(r['fusion'][m]) >= object_vector(r['fusion']['legacy'])-.005) for r in reports.values())]
    object_score = lambda m: float(np.mean([object_vector(r['fusion'][m]).mean() for r in reports.values()]))
    fusion = max(fusion_eligible, key=object_score)
    if object_score(fusion) - object_score('legacy') <= .001:
        fusion = 'legacy'
    reference = 'multiscale_w3.0'
    def admissible(trial, baseline):
        return (trial['accuracy'] >= baseline['accuracy']-.005
                and trial['macro_f1'] >= baseline['macro_f1']-.005
                and all((trial['per_label'].get('1',{}).get(k) or 0) >= (baseline['per_label'].get('1',{}).get(k) or 0)-.02 for k in ('precision','recall')))
    names = sorted(set.intersection(*(set(r['state']) for r in reports.values())))
    state_eligible = [m for m in names if all(admissible(r['state'][m],r['state'][reference]) for r in reports.values())]
    state_score = lambda m: float(np.mean([r['state'][m]['macro_f1'] for r in reports.values()]))
    selected = max(state_eligible, key=state_score)
    if state_score(selected) - state_score(reference) <= .001:
        selected = reference
    mode, weight = selected.rsplit('_w',1)
    config = {'variant':'full','policy':'balanced','state_mode':'aligned','fusion_mode':fusion,
              'state_candidate':mode, 'state_one_weight':float(weight), 'selected_on': list(FOLDS),
              'fusion_eligible':fusion_eligible, 'state_eligible':state_eligible,
              'fusion_proxy_mean':{m:object_score(m) for m in methods},
              'state_macro_mean':{m:state_score(m) for m in names},
              'protocol_sha256':sha256(OUT/'protocol.json'), 'official_score_estimated':False,
              'refinement_protocol_sha256':sha256(OUT/'refinement_protocol.json'),
              'coherent_protocol_sha256':sha256(OUT/'coherent_protocol.json'),
              'historical_holdout_used_for_selection':False}
    save_json(OUT/'selected_config.json', config)
    print('FROZEN', config, flush=True)


def refit(final):
    config = json.loads((OUT/'selected_config.json').read_text(encoding='utf-8'))
    folder = OUT / ('final' if final else 'historical_holdout')
    folder.mkdir(parents=True,exist_ok=True)
    model_path = folder/'model.joblib'
    if model_path.exists():
        package = joblib.load(model_path)
    else:
        data = read_period(A, end=None if final else '2026-11-10 09:06:10', sampled=False)
        bundle = fit_bundle(data, modes=(config['state_candidate'],))
        state = bundle['states'][config['state_candidate']]
        state.state_one_weight = config['state_one_weight']
        metadata = {**bundle['training'],'full_public_training':final,
                    'config_sha256':sha256(OUT/'selected_config.json'),
                    'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    'input_a_sha256':sha256(A),'input_b_sha256':sha256(B)}
        package = {'mode':'p1a','models':(bundle['category'],bundle['plain'],state),'config':config,'training':metadata}
        joblib.dump(package,model_path,compress=3)
        save_json(folder/'training.json',metadata)
        del data, bundle
        gc.collect()
    if not final:
        value = validation_data('2026-11-10 09:06:10')
        pulses,links,_ = predict(value['observations'],value['tracks'],package['models'],'p1a',
                                 policy=config['policy'],state_mode=config['state_mode'],fusion_mode=config['fusion_mode'])
        result = evaluate(value,pulses,links)
        result['validation_rows'] = len(pulses)
        result['independent_blind_test'] = False
        save_json(folder/'metrics.json',result)
        print('HISTORICAL CHECK',result,flush=True)
    print('SAVED',model_path,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['protocol','fold','select','holdout','final'])
    parser.add_argument('--fold',choices=list(FOLDS))
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=4):
        if args.stage=='protocol': save_json(OUT/'protocol.json',PROTOCOL)
        elif args.stage=='fold': run_fold(args.fold)
        elif args.stage=='select': select()
        else: refit(args.stage=='final')
