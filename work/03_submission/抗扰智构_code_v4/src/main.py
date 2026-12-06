"""Entry point for the B04 Docker judging contract."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from run_iteration import run


def discover_inputs(root):
    found = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.rglob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            fields = next(rows, ())
            required = {"scenario_id", "data_version", "datetime"}
            if not required.issubset(fields):
                continue
            if {"pulse_id", "platform_id", "toa", "doa"}.issubset(fields):
                kind = "a"
            elif "track_id" in fields and {"target_lontitude", "target_longitude", "lontitude"}.intersection(fields):
                kind = "b"
            else:
                continue
            sample = next(rows, ())
            if len(sample) != len(fields):
                continue
            scope = tuple(sample[fields.index(name)] for name in ("scenario_id", "data_version"))
            found[scope][kind].append(path)
    pairs = [(scope, files) for scope, files in found.items() if "a" in files and "b" in files]
    test = [pair for pair in pairs if pair[0][1].lower() == "test"]
    selected = test or pairs
    if len(selected) != 1 or any(len(paths) != 1 for paths in selected[0][1].values()):
        raise ValueError("无法唯一确定同一场景、同一版本的 A/B 文件。可显式指定 --input-a 和 --input-b。")
    files = selected[0][1]
    return files["a"][0], files["b"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="all", help="评测服务传入的任务参数")
    parser.add_argument("--test", action="store_true", help="兼容评测模板的测试参数")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", "/input")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "/output")))
    parser.add_argument("--input-a", type=Path)
    parser.add_argument("--input-b", type=Path)
    parser.add_argument("--evidence-dir", type=Path)
    args = parser.parse_args()
    if (args.input_a is None) != (args.input_b is None):
        parser.error("请同时提供 --input-a 和 --input-b。")
    input_a, input_b = (args.input_a, args.input_b) if args.input_a else discover_inputs(args.data_root)
    package = Path(__file__).resolve().parents[1]
    config = json.loads((package / "config" / "pipeline.json").read_text(encoding="utf-8"))
    model = package / "model.joblib"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="b04-evidence-", dir=args.out_dir) as scratch:
        evidence_dir = args.evidence_dir or Path(scratch)
        run(input_a, input_b, model, args.out_dir, variant=config.get("variant", "full"),
            policy=config["policy"], state_mode=config["state_mode"], evidence_dir=evidence_dir,
            filename_style="platform", agent_context={"task": args.task, "test": args.test})


if __name__ == "__main__":
    main()
