"""Train, run and audit the offline B04 pipeline."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from b04_pipeline import ASSOCIATION_POLICIES, KEYS, PULSE_FIELDS, fit_models, load_a, load_tracks, predict


def train(path, mode, destination):
    with threadpool_limits(limits=4):
        observations = load_a(path, mode, training=True)
        print(f"训练观测采样 {len(observations):,} 条。", flush=True)
        models = fit_models(observations)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        joblib.dump({"mode": mode, "models": models}, staged, compress=3)
        staged.replace(destination)


def audit(input_a, input_b, pulses, links, filename_style="prefixed"):
    candidates = [
        Path(__file__).with_name("validate_results.py"),
        Path(__file__).resolve().parents[1] / "00_data_contract" / "validate_results.py",
    ]
    validator = next(path for path in candidates if path.is_file())
    checked = subprocess.run([
        sys.executable, "-X", "utf8", str(validator), "--input-a", str(input_a), "--input-b", str(input_b),
        "--pulses", str(pulses), "--links", str(links), "--strict-filenames",
        "--filename-style", filename_style,
    ], capture_output=True, text=True, encoding="utf-8")
    print(checked.stdout + checked.stderr, end="", flush=True)
    checked.check_returncode()
    return checked.stdout + checked.stderr


def report_markdown(scope, evidence):
    lines = [
        "# B04 对象与关联证据摘要", "",
        f"场景 `{scope[0]}`，数据版本 `{scope[1]}`。以下是自动分析结果。",
        "候选支持率是方位和时间门限内的脉冲比例，类别支持度是模型的平均输出。", "",
        "| 对象 | 类别 | 航迹 | 脉冲数 | 平台 |", "| --- | --- | --- | ---: | --- |",
    ]
    for record in evidence:
        platforms = "、".join(sorted({row["platform_id"] for row in record["observations"]}))
        track = record["track_id"] or "未匹配"
        lines.append(f'| {record["object_id"]} | {record["target_class"]} | {track} | {record["pulse_count"]:,} | {platforms} |')
    lines += ["", "## 复核线索", ""]
    for record in evidence:
        member = max(record["observations"], key=lambda item: item["pulse_count"])
        choices = member["candidate_tracks"]
        candidates = "、".join(f'{item["track_id"]}（支持率 {item["support"]:.0%}）' for item in choices) or "无覆盖候选"
        lines.append(
            f'- `{record["object_id"]}` 的代表观测来自平台 `{member["platform_id"]}`，'
            f'时间为 {member["start"]} 至 {member["end"]}，代表脉冲为 `{member["example_pulse_id"]}`。'
            f'该段候选航迹为 {candidates}。'
        )
    return "\n".join(lines) + "\n"


def run(input_a, input_b, model_path, out, variant="full", policy="initial", state_mode="context",
        evidence_dir=None, filename_style="prefixed", fusion_mode="legacy"):
    stored = joblib.load(model_path)
    mode, models = stored["mode"], stored["models"]
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with TemporaryDirectory(prefix="b04-", dir=out) as directory:
        stage = Path(directory)
        with threadpool_limits(limits=4):
            observations = load_a(input_a, mode)
            scope = tuple(observations[KEYS[:2]].iloc[0])
            tracks = load_tracks(input_b, scope, mode)
            pulses, links, evidence = predict(observations, tracks, models, mode, variant, policy, state_mode,
                                              fusion_mode=fusion_mode)
            del observations
        print(f"推理完成，输出 {len(pulses):,} 条脉冲和 {len(links):,} 个对象。", flush=True)
        prefix = {"prefixed": "_".join(scope) + "_", "platform": ""}[filename_style]
        pulse_file = stage / f"{prefix}pulse_predictions.csv"
        link_file = stage / f"{prefix}object_track_links.csv"
        pulses.to_csv(pulse_file, columns=PULSE_FIELDS, index=False)
        links.to_csv(link_file, index=False)
        state_counts = pulses.groupby(["object_id", "target_state"]).size()
        for record in evidence:
            if "object_id" in record:
                record["states"] = {
                    str(state): int(count) for state, count in state_counts.loc[record["object_id"]].items()
                }
        del pulses, links
        elapsed = perf_counter() - started
        log = audit(input_a, input_b, pulse_file, link_file, filename_style)
        (stage / "validation.log").write_text(log, encoding="utf-8")
        (stage / "object_evidence.json").write_text(json.dumps({
            "scenario_id": scope[0], "data_version": scope[1], "objects": evidence,
        }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        try:
            (stage / "evidence_summary.md").write_text(report_markdown(scope, evidence), encoding="utf-8")
        except (KeyError, TypeError, ValueError):
            (stage / "evidence_summary.md").write_text(
                f"# B04 对象与关联证据摘要\n\n场景 `{scope[0]}`，数据版本 `{scope[1]}`。"
                f"生成 {len(evidence)} 条对象证据记录。\n", encoding="utf-8")
        (stage / "run.json").write_text(json.dumps({
            "mode": mode, "variant": variant, "association_policy": policy, "state_mode": state_mode,
            "filename_style": filename_style,
            "fusion_mode": fusion_mode,
            "input_a": str(input_a), "input_b": str(input_b),
            "model": str(model_path), "prediction_seconds": round(elapsed, 2),
            "audit_seconds": round(perf_counter() - started - elapsed, 2),
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if evidence_dir is not None:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        for path in stage.iterdir():
            target = out if path.suffix == ".csv" or evidence_dir is None else evidence_dir
            path.replace(target / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("train")
    fitting.add_argument("--mode", choices=("p1a", "v2"), required=True)
    fitting.add_argument("--train-a", type=Path, required=True)
    fitting.add_argument("--model", type=Path, required=True)
    running = commands.add_parser("predict")
    for name in ("input-a", "input-b", "model", "out-dir"):
        running.add_argument(f"--{name}", type=Path, required=True)
    running.add_argument("--variant", choices=("local", "fusion", "full"), default="full")
    running.add_argument("--policy", choices=tuple(ASSOCIATION_POLICIES), default="initial")
    running.add_argument("--state-mode", choices=("plain", "context", "weighted", "smoothed", "aligned"), default="context")
    running.add_argument("--fusion-mode", default="legacy", help="legacy 或本地消融实验中的融合方式")
    running.add_argument("--filename-style", choices=("prefixed", "platform"), default="prefixed")
    args = parser.parse_args()
    if args.command == "train":
        train(args.train_a, args.mode, args.model)
    else:
        run(args.input_a, args.input_b, args.model, args.out_dir, args.variant, args.policy, args.state_mode,
            filename_style=args.filename_style, fusion_mode=args.fusion_mode)


if __name__ == "__main__":
    main()
