"""Compare association and state choices on a held-out part of the training period."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from b04_pipeline import (ASSOCIATION_POLICIES, KEYS, load_a, load_tracks,
                          predict, prepare_observations)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_baseline"))
from score_validation import association_metrics, classification_metrics, clustering_metrics


def quality(data, truth, pulses, links, tracks):
    table = pd.DataFrame({
        "platform": data.platform_id, "target": truth.target_id,
        "cluster": pulses.local_cluster_id, "object": pulses.object_id,
        "true_state": truth.target_state, "state": pulses.target_state,
    })
    local = Counter(table.groupby(["platform", "target", "cluster"]).size().to_dict())
    fusion = Counter(table.groupby(["platform", "target", "object"]).size().to_dict())
    states = classification_metrics(Counter(table.groupby(["true_state", "state"]).size().to_dict()))
    local, cross = clustering_metrics(local, fusion)
    return {
        "local": local, "fusion": cross, "association": association_metrics(fusion, tracks, links),
        "state": states,
    }


def run(train_holdout, model_path):
    stored = joblib.load(model_path)
    models = stored["models"]
    a_path, b_path = train_holdout / "A.csv", train_holdout / "B.csv"
    obs = load_a(a_path, "p1a")
    tracks = load_tracks(b_path, tuple(obs[KEYS[:2]].iloc[0]), "p1a")
    prepared = prepare_observations(obs, tracks, models[0], "p1a")
    truth = pd.read_csv(a_path, usecols=["pulse_id", "target_id", "target_state"], dtype=str)
    assert obs.pulse_id.equals(truth.pulse_id)
    truth_b = pd.read_csv(b_path, usecols=["target_id", "track_id"], dtype=str).drop_duplicates()
    trials = {}
    for policy in ASSOCIATION_POLICIES:
        pulses, links, _ = predict(obs, tracks, models, "p1a", "fusion", policy, prepared=prepared)
        trials[policy] = quality(obs, truth, pulses, links, truth_b)
        del pulses, links
        print(policy, "fusion", trials[policy]["fusion"]["f1"],
              "association", trials[policy]["association"]["f1"], flush=True)
    # Retain fusion and link precision/recall in the choice, plus the ability to decline a link.
    def policy_score(name):
        trial = trials[name]
        association = trial["association"]
        return 0.45 * trial["fusion"]["f1"] + 0.45 * association["f1"] + 0.10 * (association["no_match_recall"] or 0)

    policy = max(trials, key=policy_score)
    local_pulses, local_links, _ = predict(obs, tracks, models, "p1a", "local", policy, prepared=prepared)
    local = quality(obs, truth, local_pulses, local_links, truth_b)
    del local_pulses, local_links
    state_trials = {"plain": trials[policy]["state"]}
    for mode in ("context", "weighted", "smoothed"):
        pulses, _, _ = predict(obs, tracks, models, "p1a", "full", policy, mode, prepared)
        state = Counter(pd.DataFrame({"truth": truth.target_state, "pred": pulses.target_state})
                        .groupby(["truth", "pred"]).size().to_dict())
        state_trials[mode] = classification_metrics(state)
        del pulses
        print(mode, "state macro F1", state_trials[mode]["macro_f1"],
              "state 1 recall", state_trials[mode]["per_label"]["1"]["recall"], flush=True)
    def state_score(mode):
        trial = state_trials[mode]
        return 0.8 * trial["macro_f1"] + 0.2 * (trial["per_label"]["1"]["f1"] or 0)

    state_mode = max(state_trials, key=state_score)
    return {
        "rows": len(obs), "policy": policy, "state_mode": state_mode,
        "local_only": local, "association_trials": trials, "state_trials": state_trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-holdout", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        result = run(args.train_holdout, args.model)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("selected", result["policy"], result["state_mode"], flush=True)


if __name__ == "__main__":
    main()
