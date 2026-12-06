"""Reproducible training-only time-block experiments for iteration 4."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from b04_pipeline import KEYS, fit_models, load_a, load_tracks, parse_time, predict, prepare_observations
from calibrate import quality
from score_validation import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "02_algorithm/experiments/iteration4"
SPLIT = ROOT / "02_algorithm/experiments/calibration_split"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_period(path, start=None, end=None, sampled=False):
    parts = []
    identifiers = [*KEYS, "platform_id", "datetime", "target_id", "target_class", "target_state"]
    numeric = ["toa", "param1", "param2", "param3", "doa", "sensor_lontitude", "sensor_latitude"]
    for frame in pd.read_csv(path, usecols=identifiers + numeric,
                             dtype={**dict.fromkeys(identifiers, str),
                                    **dict.fromkeys(["param1", "param2", "param3", "doa"], np.float32)},
                             keep_default_na=False, chunksize=250_000):
        mask = np.ones(len(frame), dtype=bool)
        if start:
            mask &= frame.datetime.ge(start).to_numpy()
        if end:
            mask &= frame.datetime.lt(end).to_numpy()
        seconds = parse_time(frame.datetime, "p1a")
        if sampled:
            mask &= (seconds.astype(np.int64) % 40) < 16
        selected = frame.loc[mask].drop(columns="datetime").copy()
        selected["time"] = seconds[mask]
        parts.append(selected)
    return pd.concat(parts, ignore_index=True)


def observations_and_truth(frame):
    truth = frame[[*KEYS, "target_id", "target_class", "target_state"]].copy()
    return frame.drop(columns=["target_id", "target_class", "target_state"]), truth


def fold_data(name):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "prepared.joblib"
    if cache.is_file():
        return joblib.load(cache)
    cutoff = "2026-11-10 09:04:00" if name == "block_0400" else "2026-11-10 09:05:00"
    end = "2026-11-10 09:05:00" if name == "block_0400" else "2026-11-10 09:06:10"
    if name == "block_0400":
        fit = read_period(SPLIT / "fit/A.csv", end=cutoff, sampled=True)
        print(name, "training", len(fit), flush=True)
        models = fit_models(fit)
        joblib.dump({"mode": "p1a", "models": models}, folder / "legacy.joblib", compress=3)
        del fit
        frame = read_period(SPLIT / "fit/A.csv", start=cutoff, end=end)
        b = SPLIT / "fit/B.csv"
    else:
        models = joblib.load(ROOT / "02_algorithm/experiments/p1a-calibration.joblib")["models"]
        frame = read_period(SPLIT / "check/A.csv")
        b = SPLIT / "check/B.csv"
    obs, truth = observations_and_truth(frame)
    del frame
    tracks = load_tracks(b, tuple(obs[KEYS[:2]].iloc[0]), "p1a")
    # Restrict B to the same validation time interval, including neither training observations nor labels.
    lo, hi = pd.Timestamp(cutoff).timestamp(), pd.Timestamp(end).timestamp()
    tracks = {k: t.loc[(t.time >= lo) & (t.time < hi)].copy() for k, t in tracks.items()}
    tracks = {k: t for k, t in tracks.items() if len(t)}
    truth_b = pd.read_csv(b, dtype=str, keep_default_na=False)
    truth_b = truth_b.loc[truth_b.datetime.ge(cutoff) & truth_b.datetime.lt(end), ["target_id", "track_id"]].drop_duplicates()
    prepared = prepare_observations(obs, tracks, models[0], "p1a")
    value = dict(observations=obs, truth=truth, tracks=tracks, truth_b=truth_b,
                 models=models, prepared=prepared, cutoff=cutoff, end=end)
    save_json(folder / "split.json", {"training_before": cutoff, "validation_start_inclusive": cutoff,
                                      "validation_end_exclusive": end, "validation_pulses": len(obs),
                                      "validation_b_rows": sum(len(t) for t in tracks.values()),
                                      "shared_target_instances": True})
    joblib.dump(value, cache, compress=0)
    return value


def evaluate(value, pulses, links):
    metrics = quality(value["observations"], value["truth"], pulses, links, value["truth_b"])
    classes = Counter(pd.DataFrame({"truth": value["truth"].target_class, "pred": pulses.target_class})
                      .groupby(["truth", "pred"]).size().to_dict())
    metrics["class"] = classification_metrics(classes)
    return metrics


def fusion_experiments(stage="fusion"):
    report = OUT / (stage + "_trials.json")
    all_results = {}
    for name in ("block_0400", "block_0500"):
        value = fold_data(name)
        trials = {}
        methods = {"fusion": ("legacy", "guarded", "joint", "joint_strict"),
                   "waveform": ("waveform_legacy", "waveform_guarded", "waveform_joint"),
                   "selective": ("selective_legacy", "selective_guarded", "selective_joint"),
                   "angular": ("fine_legacy", "fine_guarded", "fine_joint", "medium_legacy")}[stage]
        previous = "legacy"
        for method in methods:
            segmentation = method.split("_")[0] if "_" in method and method != "joint_strict" else "legacy"
            if segmentation != previous:
                prepared_path = OUT / name / (segmentation + ".joblib")
                if prepared_path.is_file():
                    value["prepared"] = joblib.load(prepared_path)
                else:
                    value["prepared"] = prepare_observations(value["observations"], value["tracks"], value["models"][0], "p1a", segmentation)
                    joblib.dump(value["prepared"], prepared_path, compress=0)
                previous = segmentation
            started = perf_counter()
            pulses, links, _ = predict(value["observations"], value["tracks"], value["models"], "p1a",
                                       variant="fusion", policy="balanced", prepared=value["prepared"], fusion_mode=method)
            trial = evaluate(value, pulses, links)
            trial["seconds"] = round(perf_counter() - started, 2)
            trials[method] = trial
            print(name, method, "local", round(trial["local"]["f1"], 4),
                  "fusion", round(trial["fusion"]["f1"], 4), "link", round(trial["association"]["f1"], 4),
                  "class", round(trial["class"]["macro_f1"], 4), "objects", trial["association"]["predicted_objects"], flush=True)
            del pulses, links
        all_results[name] = trials
        save_json(report, all_results)
        del value
        gc.collect()
    return all_results


def state_experiments(fusion_mode, weights=(.75, 1.0, 1.5), candidate_names=None):
    from state_v4 import chain_codes, features, fit_candidates
    report_path = OUT / "state_trials.json"
    existing = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    results = existing.get("blocks", {}) if existing.get("fusion_mode") == fusion_mode else {}
    for name in ("block_0400", "block_0500"):
        value = fold_data(name)
        model_path = OUT / name / "state_candidates.joblib"
        if model_path.is_file():
            models = joblib.load(model_path)
        else:
            fit = read_period(SPLIT / "fit/A.csv", end=value["cutoff"], sampled=True)
            models = fit_candidates(fit, value["models"][0])
            joblib.dump(models, model_path, compress=3)
            del fit
            gc.collect()
        segmentation = fusion_mode.split("_")[0] if "_" in fusion_mode else "legacy"
        if segmentation != "legacy":
            value["prepared"] = joblib.load(OUT / name / (segmentation + ".joblib"))
        trials = results.get(name, {})
        if "baseline" not in trials:
            pulses, links, _ = predict(value["observations"], value["tracks"], value["models"], "p1a",
                                       policy="balanced", state_mode="weighted", prepared=value["prepared"], fusion_mode=fusion_mode)
            trials["baseline"] = evaluate(value, pulses, links)["state"]
            del pulses, links
        from b04_pipeline import waveform_probabilities
        cat = value["models"][0]
        labels = cat.classes_[waveform_probabilities(cat, value["observations"]).argmax(axis=1)]
        codes = chain_codes(value["observations"], waveform_labels=labels)
        previous, matrix = None, None
        for mode, model in models.items():
            if candidate_names and mode not in candidate_names:
                continue
            if model.feature_mode != previous:
                matrix = features(value["observations"], codes, model.feature_mode)
                previous = model.feature_mode
            probabilities = model.classifier.predict_proba(matrix).astype(np.float32)
            for weight in weights:
                model.state_one_weight = weight
                predicted = model.labels(probabilities)
                counts = Counter(pd.DataFrame({"truth": value["truth"].target_state, "pred": predicted})
                                 .groupby(["truth", "pred"]).size().to_dict())
                metrics = classification_metrics(counts)
                trials[f"{mode}_w{weight}"] = metrics
                print(name, mode, weight, "state accuracy", round(metrics["accuracy"], 4),
                      "macro", round(metrics["macro_f1"], 4), "one precision", round(metrics["per_label"]["1"]["precision"] or 0, 4),
                      "one recall", round(metrics["per_label"]["1"]["recall"] or 0, 4), flush=True)
        results[name] = trials
        save_json(OUT / "state_trials.json", {"fusion_mode": fusion_mode, "blocks": results})
        del value, models, matrix, probabilities, codes, labels
        gc.collect()
    return results


def finalize():
    from state_v4 import fit_candidates
    report = json.loads((OUT / "state_trials.json").read_text(encoding="utf-8"))
    blocks = report["blocks"]
    if set(blocks) != {"block_0400", "block_0500"}:
        raise ValueError("Both training-only validation blocks must finish before configuration selection")
    names = set.intersection(*(set(trials) for trials in blocks.values())) - {"baseline"}
    eligible = []
    for name in names:
        good = True
        for trials in blocks.values():
            trial, baseline = trials[name], trials["baseline"]
            good &= trial["accuracy"] >= baseline["accuracy"] and trial["macro_f1"] >= baseline["macro_f1"]
            good &= trial["per_label"]["1"]["precision"] >= baseline["per_label"]["1"]["precision"]
            good &= trial["per_label"]["1"]["recall"] >= baseline["per_label"]["1"]["recall"]
        if good:
            eligible.append(name)
    if not eligible:
        raise ValueError("No state candidate improves both time blocks without sacrificing state-1 precision/recall")
    selected = max(sorted(eligible), key=lambda n: np.mean([trials[n]["macro_f1"] for trials in blocks.values()]))
    candidate, weight = selected.rsplit("_w", 1)
    config = {"policy": "balanced", "state_mode": "aligned", "fusion_mode": "legacy",
              "state_candidate": candidate, "state_one_weight": float(weight),
              "selected_on": list(blocks), "eligible_candidates": sorted(eligible),
              "criterion": "Per-block non-regression in accuracy, macro F1 and state-1 precision/recall; highest mean macro F1",
              "official_score_estimated": False, "historical_holdout_used_for_selection": False}
    save_json(OUT / "selected_config.json", config)
    print("FROZEN CONFIG", selected, flush=True)
    trained = read_period(ROOT / "01_baseline/p1a_time_split/train/A.csv", sampled=True)
    original = joblib.load(ROOT / "02_algorithm/experiments/p1a-dev.joblib")
    candidates = fit_candidates(trained, original["models"][0], modes=(candidate,))
    state = candidates[candidate]
    state.state_one_weight = float(weight)
    package = {"mode": "p1a", "models": (*original["models"][:2], state), "iteration4_config": config}
    joblib.dump(package, OUT / "p1a-dev-v4.joblib", compress=3)
    print("Saved p1a-dev-v4.joblib; historical validation has not yet been evaluated", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fusion", "waveform", "angular", "selective", "state", "finalize"])
    parser.add_argument("--fusion-mode", default="legacy")
    parser.add_argument("--weights", type=float, nargs="+", default=[.75, 1.0, 1.5])
    parser.add_argument("--state-candidates", nargs="+")
    parser.add_argument("--output-root", type=Path, default=OUT, help="更换数据或实现后使用新的实验目录")
    args = parser.parse_args()
    OUT = args.output_root.resolve()
    with threadpool_limits(limits=4):
        if args.stage == "finalize":
            finalize()
        elif args.stage == "state":
            state_experiments(args.fusion_mode, args.weights, args.state_candidates)
        else:
            fusion_experiments(args.stage)
