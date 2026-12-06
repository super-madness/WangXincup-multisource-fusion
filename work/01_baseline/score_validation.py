"""Compute the local B04 metrics after generating validated predictions."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from run_baseline import CHUNK_SIZE, PULSE_KEYS


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def overlap_metrics(shared, predicted, actual):
    return {
        "precision": fraction(shared, predicted),
        "recall": fraction(shared, actual),
        "f1": fraction(2 * shared, predicted + actual),
        "true_positives": shared,
        "predicted_positives": predicted,
        "actual_positives": actual,
    }


def classification_metrics(counts):
    actual, predicted = Counter(), Counter()
    for (truth, prediction), count in counts.items():
        actual[truth] += count
        predicted[prediction] += count
    per_label = {
        label: overlap_metrics(counts[label, label], predicted[label], actual[label])
        for label in sorted(actual.keys() | predicted.keys())
    }
    f1_scores = [metrics["f1"] for metrics in per_label.values() if metrics["f1"] is not None]
    return {
        "accuracy": fraction(sum(counts[label, label] for label in per_label), sum(actual.values())),
        "macro_f1": fraction(sum(f1_scores), len(f1_scores)),
        "per_label": per_label,
    }


def aggregate(counts, positions):
    merged = Counter()
    for key, count in counts.items():
        merged[tuple(key[index] for index in positions)] += count
    return merged


def pairs(counts):
    return sum(count * (count - 1) // 2 for count in counts.values())


def clustering_metrics(local_counts, fusion_counts):
    # Each key is (platform, true target, predicted cluster or object).
    local = overlap_metrics(
        pairs(local_counts), pairs(aggregate(local_counts, [0, 2])), pairs(aggregate(local_counts, [0, 1])),
    )
    fusion = overlap_metrics(
        pairs(aggregate(fusion_counts, [1, 2])) - pairs(fusion_counts),
        pairs(aggregate(fusion_counts, [2])) - pairs(aggregate(fusion_counts, [0, 2])),
        pairs(aggregate(fusion_counts, [1])) - pairs(aggregate(fusion_counts, [0, 1])),
    )
    return local, fusion


def association_metrics(fusion_counts, truth_b, links):
    intersections = aggregate(fusion_counts, [1, 2])
    targets = sorted({target for target, _ in intersections})
    objects = sorted({object_id for _, object_id in intersections})
    matrix = np.array([[intersections[target, object_id] for object_id in objects] for target in targets])
    rows, columns = linear_sum_assignment(matrix, maximize=True)
    aligned = {objects[j]: targets[i] for i, j in zip(rows, columns, strict=True) if matrix[i, j] > 0}

    true_edges = {(row.target_id, row.track_id) for row in truth_b.itertuples(index=False)
                  if row.target_id in targets}
    matched = links[links.link_status == "matched"]
    correct_matches = sum((aligned.get(row.object_id), row.track_id) in true_edges
                          for row in matched.itertuples(index=False))
    no_match_targets = set(targets) - {target for target, _ in true_edges}
    declared_no_match = {aligned.get(object_id) for object_id in links.loc[links.link_status == "no_match", "object_id"]}
    no_match_correct = len(no_match_targets & declared_no_match)
    return {
        **overlap_metrics(correct_matches, len(matched), len(true_edges)),
        "no_match_recall": fraction(no_match_correct, len(no_match_targets)),
        "correct_no_match_objects": no_match_correct,
        "true_no_match_objects": len(no_match_targets),
        "true_objects": len(targets),
        "predicted_objects": len(objects),
        "aligned_objects": len(aligned),
    }


def score(input_a, truth_a, predictions, truth_b, links):
    local, fusion, classes, states = Counter(), Counter(), Counter(), Counter()
    total = 0
    for key in ("target_class", "target_state"):
        # Fix the label universe to the B04 categories and states for comparable metrics.
        labels = [f"R{i:02}" for i in range(1, 9)] if key == "target_class" else list("012")
        target_counts = classes if key == "target_class" else states
        target_counts.update(dict.fromkeys(product(labels, repeat=2), 0))
    options = {"dtype": str, "keep_default_na": False, "chunksize": CHUNK_SIZE}
    sources = (
        pd.read_csv(input_a, usecols=[*PULSE_KEYS, "platform_id"], **options),
        pd.read_csv(truth_a, usecols=[*PULSE_KEYS, "target_id", "target_class", "target_state"], **options),
        pd.read_csv(predictions, **options),
    )
    for observed, truth, predicted in zip(*sources, strict=True):
        if not (observed[PULSE_KEYS].equals(truth[PULSE_KEYS]) and observed[PULSE_KEYS].equals(predicted[PULSE_KEYS])):
            raise ValueError("验证观测、真值与预测的脉冲顺序不同。评分器需要基线生成的原顺序 CSV。")
        table = pd.DataFrame({
            "platform": observed.platform_id, "target": truth.target_id,
            "cluster": predicted.local_cluster_id, "object": predicted.object_id,
            "true_class": truth.target_class, "predicted_class": predicted.target_class,
            "true_state": truth.target_state, "predicted_state": predicted.target_state,
        })
        for fields, counts in [
            (["platform", "target", "cluster"], local), (["platform", "target", "object"], fusion),
            (["true_class", "predicted_class"], classes), (["true_state", "predicted_state"], states),
        ]:
            counts.update(table.groupby(fields).size().to_dict())
        total += len(table)
    if not total:
        raise ValueError("没有可评分的验证脉冲。")

    local_metrics, fusion_metrics = clustering_metrics(local, fusion)
    return {
        "pulses": total,
        "local_clustering": local_metrics,
        "target_class": classification_metrics(classes),
        "target_state": classification_metrics(states),
        "cross_platform_fusion": fusion_metrics,
        "object_track_link": association_metrics(
            fusion, pd.read_csv(truth_b, dtype=str, keep_default_na=False),
            pd.read_csv(links, dtype=str, keep_default_na=False),
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True, help="已有的 P1A 时间划分目录")
    parser.add_argument("--results", type=Path, required=True, help="已校验的 P1A 基线结果目录")
    args = parser.parse_args()
    report = score(
        args.split / "validation" / "A.csv", args.split / "truth" / "A.csv",
        args.results / "P1A_train_pulse_predictions.csv", args.split / "truth" / "B.csv",
        args.results / "P1A_train_object_track_links.csv",
    )
    serialized = json.dumps(report, indent=2) + "\n"
    path = args.results / "local_metrics.json"
    staging = path.with_suffix(".tmp")
    staging.write_text(serialized, encoding="utf-8")
    staging.replace(path)
    print(serialized, end="")


if __name__ == "__main__":
    main()
