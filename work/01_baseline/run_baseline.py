"""Fit a first B04 baseline and generate validated result CSVs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


CHUNK_SIZE = 250_000
FIT_SAMPLE_PER_STRATUM = 120_000
FIT_SAMPLE_PER_CHUNK = 3_000
SEED = 42
LINK_LIMIT_DEGREES = 12
SCOPE = ["scenario_id", "data_version"]
PULSE_KEYS = [*SCOPE, "pulse_id"]
PULSE_FIELDS = [*PULSE_KEYS, "local_cluster_id", "object_id", "target_class", "target_state"]
LINK_FIELDS = [*SCOPE, "object_id", "track_id", "link_status"]
CLASS_FEATURES = ["param1", "param2"]
STATE_FEATURES = [*CLASS_FEATURES, "param3"]
LABELS = ["target_class", "target_state"]


def fit_models(path):
    samples = []
    rng = np.random.default_rng(SEED)
    for chunk in pd.read_csv(path, usecols=[*STATE_FEATURES, *LABELS],
                             dtype={label: str for label in LABELS}, chunksize=CHUNK_SIZE):
        groups = chunk.groupby(LABELS).indices
        for indices in groups.values():
            chosen = rng.choice(indices, min(len(indices), FIT_SAMPLE_PER_CHUNK), replace=False)
            samples.append(chunk.iloc[chosen])
    if not samples:
        raise ValueError("训练表缺少类别或状态标签。")
    sample = pd.concat(samples, ignore_index=True)
    indices = [
        rng.choice(group, min(len(group), FIT_SAMPLE_PER_STRATUM), replace=False)
        for group in sample.groupby(LABELS).indices.values()
    ]
    sample = sample.iloc[np.concatenate(indices)]
    class_model = HistGradientBoostingClassifier(max_iter=60, random_state=SEED)
    state_model = HistGradientBoostingClassifier(max_iter=60, random_state=SEED)
    class_model.fit(sample[CLASS_FEATURES], sample.target_class)
    state_model.fit(sample[STATE_FEATURES], sample.target_state)
    return class_model, state_model, len(sample)


def time_seconds(values, mode):
    if mode == "p1a":
        return pd.to_datetime(values).dt.as_unit("ms").astype("int64").to_numpy() // 1000
    minutes, seconds = values.str.split(":", n=1, expand=True).to_numpy().T
    return (minutes.astype(int) * 60 + seconds.astype(float)).astype(int)


def write_pulses(path, folder, models, mode):
    class_model, state_model, _ = models
    summaries = []
    total = 0
    scope = None
    destination = None
    features = [*PULSE_KEYS, "platform_id", "datetime", *STATE_FEATURES, "doa",
                "sensor_lontitude", "sensor_latitude"]
    for chunk in pd.read_csv(path, usecols=features, dtype=dict.fromkeys(
            [*PULSE_KEYS, "platform_id", "datetime"], str), chunksize=CHUNK_SIZE):
        if chunk.empty:
            continue
        scopes = list(chunk[SCOPE].drop_duplicates().itertuples(index=False, name=None))
        if len(scopes) != 1 or (scope is not None and scopes[0] != scope):
            raise ValueError("此基线每次处理一个场景和数据版本。")
        if destination is None:
            scope = scopes[0]
            destination = folder / ("_".join(scope) + "_pulse_predictions.csv")
        chunk["target_class"] = class_model.predict(chunk[CLASS_FEATURES])
        chunk["target_state"] = state_model.predict(chunk[STATE_FEATURES])
        chunk["local_cluster_id"] = "C_" + chunk.target_class
        chunk["object_id"] = "O_" + chunk.target_class
        chunk.to_csv(destination, columns=PULSE_FIELDS, index=False,
                     mode="a", header=total == 0)
        total += len(chunk)

        chunk["time_bin"] = time_seconds(chunk.datetime, mode) // 2 * 2
        angles = np.deg2rad(chunk.doa)
        chunk["sin_doa"], chunk["cos_doa"] = np.sin(angles), np.cos(angles)
        groups = chunk.groupby(["object_id", "platform_id", "time_bin"])
        summary = groups[["sensor_lontitude", "sensor_latitude", "sin_doa", "cos_doa"]].sum()
        summary["count"] = groups.size()
        summaries.append(summary)
    if destination is None:
        raise ValueError("推理 A 表没有观测。")
    evidence = pd.concat(summaries).groupby(level=[0, 1, 2]).sum().reset_index()
    return scope, destination, total, evidence


def angular_error(observed, sensor_lon, sensor_lat, target_lon, target_lat):
    delta_lon = np.deg2rad(target_lon - sensor_lon)
    lat1, lat2 = np.deg2rad(sensor_lat), np.deg2rad(target_lat)
    x = np.sin(delta_lon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    expected = np.rad2deg(np.arctan2(x, y))
    return np.abs((observed - expected + 180) % 360 - 180)


def track_cost(observations, track, mode):
    sensor_lon = (observations.sensor_lontitude / observations["count"]).to_numpy()
    sensor_lat = (observations.sensor_latitude / observations["count"]).to_numpy()
    observed = np.rad2deg(np.arctan2(observations.sin_doa, observations.cos_doa)).to_numpy()
    lon, lat = track.lon.to_numpy(), track.lat.to_numpy()
    if mode == "v2":
        # V2 has no documented common clock. Compare the observed bearings to the
        # track positions without claiming that the observation times align.
        distances = angular_error(observed[:, None], sensor_lon[:, None], sensor_lat[:, None], lon, lat)
        return float(np.median(distances.min(axis=1)))
    track_time = track.time.to_numpy()
    differences = np.abs(observations.time_bin.to_numpy()[:, None] + 1 - track_time)
    nearest = differences.argmin(axis=1)
    valid = differences.min(axis=1) <= 3
    if int(valid.sum()) < 3:
        return np.inf
    residuals = angular_error(
        observed[valid], sensor_lon[valid], sensor_lat[valid], lon[nearest[valid]], lat[nearest[valid]],
    )
    return float(np.median(residuals))


def write_links(path, output, scope, evidence, mode):
    lon_col, lat_col = ("lontitude", "latitude") if mode == "v2" else ("target_lontitude", "target_latitude")
    tracks = pd.read_csv(path, usecols=[*SCOPE, "track_id", "datetime", lon_col, lat_col],
                         dtype=dict.fromkeys([*SCOPE, "track_id", "datetime"], str))
    if not ((tracks.scenario_id == scope[0]) & (tracks.data_version == scope[1])).all():
        raise ValueError("A 类和 B 类推理输入应使用同一场景与版本。")
    tracks = tracks.rename(columns={lon_col: "lon", lat_col: "lat"})
    if mode == "p1a":
        tracks["time"] = time_seconds(tracks.datetime, mode)
    track_groups = list(tracks.groupby("track_id", sort=True))
    object_groups = list(evidence.groupby("object_id", sort=True))
    n_objects, n_tracks = len(object_groups), len(track_groups)
    costs = np.full((n_objects, n_tracks + n_objects), LINK_LIMIT_DEGREES, dtype=float)
    for i, (_, observations) in enumerate(object_groups):
        for j, (_, track) in enumerate(track_groups):
            costs[i, j] = track_cost(observations, track, mode)
    rows, columns = linear_sum_assignment(costs)
    links = []
    for i, j in zip(rows, columns, strict=True):
        track_id = track_groups[j][0] if j < n_tracks and costs[i, j] < LINK_LIMIT_DEGREES else ""
        links.append((*scope, object_groups[i][0], track_id, "matched" if track_id else "no_match"))
    pd.DataFrame(links, columns=LINK_FIELDS).to_csv(output, index=False)
    return n_objects, sum(bool(row[3]) for row in links)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("v2", "p1a"))
    for flag in ("train-a", "input-a", "input-b", "out-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error(f"请为本次运行指定新输出目录。{args.out_dir}")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)

    validator = Path(__file__).resolve().parents[1] / "00_data_contract" / "validate_results.py"
    started = perf_counter()
    with TemporaryDirectory(prefix="baseline-", dir=args.out_dir.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        with threadpool_limits(limits=4):
            models = fit_models(args.train_a)
            print(f"训练完成。使用 {models[2]:,} 条采样脉冲。", flush=True)
            scope, pulses, row_count, evidence = write_pulses(args.input_a, stage, models, args.mode)
            links = stage / ("_".join(scope) + "_object_track_links.csv")
            object_count, matched_count = write_links(args.input_b, links, scope, evidence, args.mode)
        prediction_seconds = perf_counter() - started
        check = subprocess.run([
            sys.executable, "-X", "utf8", str(validator), "--input-a", str(args.input_a),
            "--input-b", str(args.input_b), "--pulses", str(pulses), "--links", str(links),
            "--strict-filenames",
        ], capture_output=True, text=True, encoding="utf-8")
        print(check.stdout + check.stderr, end="", flush=True)
        check.check_returncode()
        (stage / "validation.log").write_text(check.stdout + check.stderr, encoding="utf-8")
        run = {
            "mode": args.mode, "train_a": str(args.train_a), "input_a": str(args.input_a),
            "input_b": str(args.input_b), "training_sample": models[2], "prediction_rows": row_count,
            "objects": object_count, "matched_objects": matched_count, "seed": SEED,
            "association_threshold_degrees": LINK_LIMIT_DEGREES,
            "fit_and_predict_seconds": round(prediction_seconds, 2),
            "validation_seconds": round(perf_counter() - started - prediction_seconds, 2),
        }
        (stage / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.out_dir)


if __name__ == "__main__":
    main()
