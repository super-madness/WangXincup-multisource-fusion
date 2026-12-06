"""Audit labelled validation errors without passing truth into inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_baseline"))
from score_validation import classification_metrics


def diagnose(split, results, output):
    options = dict(dtype=str, keep_default_na=False, chunksize=250_000)
    streams = [pd.read_csv(path, **options) for path in (
        split / "validation/A.csv", split / "truth/A.csv",
        results / "P1A_train_pulse_predictions.csv")]
    overlap, class_counts, state_counts = Counter(), Counter(), Counter()
    grouped = {name: Counter() for name in ("platform", "minute", "target")}
    target_classes = {}
    for observed, truth, pred in zip(*streams, strict=True):
        keys = ["scenario_id", "data_version", "pulse_id"]
        if not observed[keys].equals(truth[keys]) or not truth[keys].equals(pred[keys]):
            raise ValueError("Validation keys/order differ")
        frame = pd.DataFrame({
            "target": truth.target_id, "object": pred.object_id,
            "platform": observed.platform_id, "minute": observed.datetime.str[:16],
            "class_true": truth.target_class, "class_pred": pred.target_class,
            "state_true": truth.target_state, "state_pred": pred.target_state,
        })
        overlap.update(frame.groupby(["target", "object"]).size().to_dict())
        class_counts.update(frame.groupby(["class_true", "class_pred"]).size().to_dict())
        state_counts.update(frame.groupby(["state_true", "state_pred"]).size().to_dict())
        for key in grouped:
            grouped[key].update(frame.groupby([key, "state_true", "state_pred"]).size().to_dict())
        target_classes.update(zip(truth.target_id, truth.target_class))
    targets = sorted({key[0] for key in overlap})
    objects = sorted({key[1] for key in overlap})
    matrix = np.array([[overlap[t, o] for o in objects] for t in targets])
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    aligned = {objects[j]: targets[i] for i, j in zip(rows, cols, strict=True) if matrix[i, j] > 0}
    truth_b = pd.read_csv(split / "truth/B.csv", dtype=str, keep_default_na=False)
    expected = dict(zip(truth_b.target_id, truth_b.track_id))
    links = pd.read_csv(results / "P1A_train_object_track_links.csv", dtype=str, keep_default_na=False)
    actual = dict(zip(links.object_id, links.track_id))
    object_records = []
    for j, obj in enumerate(objects):
        counts = {targets[i]: int(matrix[i, j]) for i in range(len(targets)) if matrix[i, j]}
        dominant = max(counts, key=counts.get)
        target = aligned.get(obj)
        object_records.append({
            "object_id": obj, "pulses": sum(counts.values()), "members": counts,
            "dominant_target": dominant, "purity": counts[dominant] / sum(counts.values()),
            "aligned_target": target, "predicted_track": actual[obj],
            "expected_track": expected.get(target, "") if target else None,
            "link_correct": target is not None and actual[obj] == expected.get(target, ""),
        })
    target_records = []
    for i, target in enumerate(targets):
        counts = {objects[j]: int(matrix[i, j]) for j in range(len(objects)) if matrix[i, j]}
        total = sum(counts.values())
        target_records.append({"target_id": target, "target_class": target_classes[target],
                               "pulses": total, "objects": counts,
                               "largest_object_share": max(counts.values()) / total,
                               "fragments_over_one_percent": sum(v / total >= .01 for v in counts.values())})
    breakdown = {}
    for key, counts in grouped.items():
        breakdown[key] = {group: classification_metrics(Counter({(t, p): n for (g, t, p), n in counts.items() if g == group}))
                          for group in sorted({k[0] for k in counts})}
    report = {"class_confusion": [{"truth": t, "predicted": p, "count": n} for (t, p), n in sorted(class_counts.items())],
              "state_confusion": [{"truth": t, "predicted": p, "count": n} for (t, p), n in sorted(state_counts.items())],
              "objects": object_records, "targets": target_records, "state_breakdown": breakdown}
    output.mkdir(parents=True, exist_ok=True)
    (output / "errors.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 验证错误分解", "", "仅分析已有本地验证真值，不代表官方分项得分。", "",
             "| 预测对象 | 脉冲数 | 主目标纯度 | 对齐目标 | 预测航迹 | 真值航迹 |", "|---|---:|---:|---|---|---|"]
    for r in sorted(object_records, key=lambda r: r["purity"]):
        lines.append(f'| {r["object_id"]} | {r["pulses"]:,} | {r["purity"]:.2%} | {r["aligned_target"] or "未对齐"} | {r["predicted_track"] or "无"} | {r["expected_track"] or "无"} |')
    lines += ["", "| 真值目标 | 类别 | 最大对象覆盖率 | ≥1% 的碎片数 |", "|---|---|---:|---:|"]
    for r in target_records:
        lines.append(f'| {r["target_id"]} | {r["target_class"]} | {r["largest_object_share"]:.2%} | {r["fragments_over_one_percent"]} |')
    lines += ["", "## 状态混淆", "", "| 真值 | 预测 | 脉冲数 |", "|---|---|---:|"]
    for (t, p), n in sorted(state_counts.items()):
        lines.append(f"| {t} | {p} | {n:,} |")
    (output / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"objects": len(objects), "targets": len(targets),
                      "impure_objects_below_90_percent": [r["object_id"] for r in object_records if r["purity"] < .9]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("split", "results", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    diagnose(args.split, args.results, args.output)
