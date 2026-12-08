"""Offline fusion for the B04 competition observations."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier


KEYS = ["scenario_id", "data_version", "pulse_id"]
PULSE_FIELDS = [*KEYS, "local_cluster_id", "object_id", "target_class", "target_state"]
LINK_FIELDS = ["scenario_id", "data_version", "object_id", "track_id", "link_status"]
WAVEFORM = ["param1", "param2", "param3"]
WINDOW = 0.5
SEED = 42
ANCHOR_LIMIT = 4.5
ASSOCIATION_POLICIES = {
    "initial": (0.60, 0.0, 3),
    "balanced": (0.70, 0.35, 8),
    "strict": (0.82, 0.65, 12),
}


@dataclass
class Segment:
    rows: np.ndarray
    time: float
    angle: float
    lon: float
    lat: float


def parse_time(values, mode):
    if mode == "p1a":
        return pd.to_datetime(values).dt.as_unit("ms").astype("int64").to_numpy() / 1000
    minutes, seconds = values.str.split(":", n=1, expand=True).to_numpy().T
    return minutes.astype(int) * 60 + seconds.astype(float)


def load_a(path, mode, training=False):
    header = pd.read_csv(path, nrows=0).columns
    longitude = "sensor_lontitude" if "sensor_lontitude" in header else "sensor_longitude"
    columns = [*KEYS, "platform_id", "datetime", "toa", "doa", *WAVEFORM,
               longitude, "sensor_latitude"]
    if "sensor_height" in header:
        columns.append("sensor_height")
    identifiers = [*KEYS, "platform_id", "datetime"]
    if training:
        columns += ["target_id", "target_class", "target_state"]
        identifiers += ["target_id", "target_class", "target_state"]
    dtypes = {**dict.fromkeys(identifiers, str), **dict.fromkeys([*WAVEFORM, "doa"], np.float32)}
    options = dict(usecols=columns, dtype=dtypes, keep_default_na=False)
    if training and mode == "p1a":
        parts = []
        for chunk in pd.read_csv(path, chunksize=250_000, **options):
            seconds = parse_time(chunk.pop("datetime"), mode)
            sample = (seconds.astype(np.int64) % 40) < 16
            selected = chunk.loc[sample].copy()
            selected["time"] = seconds[sample]
            parts.append(selected)
        data = pd.concat(parts, ignore_index=True)
    else:
        data = pd.read_csv(path, **options)
        data["time"] = parse_time(data.pop("datetime"), mode)
    scopes = data[KEYS[:2]].drop_duplicates()
    if len(scopes) != 1:
        raise ValueError("每次运行需要一个非空的 A 类场景和数据版本。")
    return data.rename(columns={longitude: "sensor_lontitude"})


def angle_delta(first, second):
    return (first - second + 180) % 360 - 180


def bearing(lon, lat, target_lon, target_lat):
    delta = np.deg2rad(target_lon - lon)
    lat, target_lat = np.deg2rad(lat), np.deg2rad(target_lat)
    y = np.sin(delta) * np.cos(target_lat)
    x = np.cos(lat) * np.sin(target_lat) - np.sin(lat) * np.cos(target_lat) * np.cos(delta)
    return np.rad2deg(np.arctan2(y, x)) % 360


def same_key_ranges(*keys):
    order = np.lexsort(keys[::-1])
    changes = np.zeros(max(len(order) - 1, 0), dtype=bool)
    for key in keys:
        ordered = key[order]
        changes |= ordered[1:] != ordered[:-1]
    return np.split(order, np.flatnonzero(changes) + 1)


def waveform_probabilities(model, data):
    parts = [
        model.predict_proba(data[["param1", "param2"]].iloc[start:start + 250_000]).astype(np.float32)
        for start in range(0, len(data), 250_000)
    ]
    return np.concatenate(parts)


def segment_observations(data, waveform_labels=None, angular_resolution=.5):
    platform, platform_names = pd.factorize(data.platform_id, sort=True)
    timestamps = data.time.to_numpy()
    windows = np.floor(timestamps / WINDOW).astype(np.int64)
    band = np.rint(data.param1.to_numpy() / 1000).astype(np.int16)
    if waveform_labels is not None:
        # Keep waveform classes separate when their arrival bearings overlap.
        codes, _ = pd.factorize(waveform_labels, sort=True)
        band = band.astype(np.int32) * 16 + codes
    angles = data.doa.to_numpy() % 360
    lon, lat = data.sensor_lontitude.to_numpy(), data.sensor_latitude.to_numpy()
    segments = defaultdict(list)
    for indices in same_key_ranges(platform, band, windows):
        first = indices[0]
        bins = round(360 / angular_resolution)
        histogram = np.bincount((angles[indices] / angular_resolution).astype(int).clip(0, bins - 1), minlength=bins)
        density = gaussian_filter1d(histogram.astype(float), 2.0, mode="wrap")
        padded = np.pad(density, 12, mode="wrap")
        peaks, _ = find_peaks(padded, prominence=max(1.5, density.max() * 0.08), distance=8)
        peaks = peaks[(peaks >= 12) & (peaks < bins + 12)] - 12
        if not len(peaks):
            peaks = np.array([density.argmax()])
        codes = np.abs(angle_delta(angles[indices, None], peaks[None, :] * angular_resolution)).argmin(axis=1)
        for code in np.unique(codes):
            rows = indices[codes == code]
            rad = np.deg2rad(angles[rows])
            center = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
            segments[platform_names[platform[first]], int(band[first])].append(
                Segment(rows, float(np.median(timestamps[rows])), float(center),
                        float(lon[rows].mean()), float(lat[rows].mean()))
            )
    return segments


def link_local(segments):
    result = []
    for (platform, band), items in sorted(segments.items()):
        windows = defaultdict(list)
        for item in items:
            windows[int(item.time // WINDOW)].append(item)
        active = []
        for _, current in sorted(windows.items()):
            now = min(item.time for item in current)
            active = [index for index in active if now - result[index][2][-1].time <= 8]
            previous = [result[index][2][-1] for index in active]
            costs = np.full((len(current), len(previous) + len(current)), 6.0)
            for i, item in enumerate(current):
                for j, former in enumerate(previous):
                    gap = item.time - former.time
                    delta = abs(angle_delta(item.angle, former.angle))
                    if gap > 0 and delta <= min(9.0, 3.0 + gap):
                        costs[i, j] = delta + min(2.0, gap * 0.20)
            rows, columns = linear_sum_assignment(costs)
            for i, j in zip(rows, columns, strict=True):
                if j < len(previous) and costs[i, j] < 6.0:
                    result[active[j]][2].append(current[i])
                else:
                    active.append(len(result))
                    result.append((platform, band, [current[i]]))
    return result


def load_tracks(path, scope, mode):
    header = pd.read_csv(path, nrows=0).columns
    lon = next(name for name in ("target_lontitude", "target_longitude", "lontitude") if name in header)
    lat = "target_latitude" if "target_latitude" in header else "latitude"
    fields = [*KEYS[:2], "track_id", "datetime", lon, lat]
    if "target_height" in header:
        fields.append("target_height")
    tracks = pd.read_csv(path, usecols=fields, dtype=dict.fromkeys(fields[:4], str))
    if not tracks[KEYS[:2]].eq(scope).all().all():
        raise ValueError("A/B 的场景或版本不匹配。")
    tracks = tracks.rename(columns={lon: "lon", lat: "lat", **({"target_height": "height"} if "target_height" in header else {})})
    if mode == "p1a":
        tracks["time"] = parse_time(tracks.datetime, mode)
        tracks = tracks.sort_values("time")
    return dict(tuple(tracks.groupby("track_id", sort=True)))


def candidate_residuals(time, angle, lon, lat, track, mode):
    if mode == "v2":
        expected = bearing(lon[:, None], lat[:, None], track.lon.to_numpy(), track.lat.to_numpy())
        return np.abs(angle_delta(angle[:, None], expected)).min(axis=1), np.ones(len(time), dtype=bool)
    stamps = track.time.to_numpy()
    right = np.searchsorted(stamps, time).clip(0, len(stamps) - 1)
    left = (right - 1).clip(0)
    nearest = np.minimum(abs(stamps[right] - time), abs(stamps[left] - time))
    expected = bearing(lon, lat, np.interp(time, stamps, track.lon), np.interp(time, stamps, track.lat))
    return np.abs(angle_delta(angle, expected)), nearest <= 2


def describe_chains(chains, probability, labels, tracks, mode):
    descriptions = []
    for index, (platform, band, segments) in enumerate(chains):
        rows = np.concatenate([item.rows for item in segments])
        time, angle, lon, lat = np.array([[s.time, s.angle, s.lon, s.lat] for s in segments]).T
        counts = np.array([len(item.rows) for item in segments])
        scores = probability[rows].mean(axis=0)
        candidates = []
        for track_id, track in tracks.items():
            error, covered = candidate_residuals(time, angle, lon, lat, track, mode)
            close = covered & (error <= ANCHOR_LIMIT)
            if covered.any():
                candidates.append({
                    "track_id": track_id, "median_error_deg": float(np.median(error[covered])),
                    "coverage": float(counts[covered].sum() / len(rows)),
                    "support": float(counts[close].sum() / len(rows)),
                    "support_windows": int(close.sum()),
                })
        candidates.sort(key=lambda item: (-item["support"], item["median_error_deg"], item["track_id"]))
        descriptions.append({
            "id": f"C{index + 1:05d}", "platform": str(platform), "band": band, "rows": rows,
            "start": float(time.min()), "end": float(time.max()), "scores": scores,
            "label": str(labels[scores.argmax()]), "candidates": candidates, "segments": segments,
        })
    return descriptions


def assign_objects(descriptions, variant, policy):
    objects = defaultdict(list)
    anchors = {}
    minimum_support, minimum_margin, minimum_windows = ASSOCIATION_POLICIES[policy]
    if variant != "local":
        ordered = sorted(descriptions, key=lambda chain: (
            -chain["candidates"][0]["support"] if chain["candidates"] else 0,
            -len(chain["rows"]),
        ))
        for chain in ordered:
            choices = chain["candidates"]
            if not choices:
                continue
            best = choices[0]
            runner_up = choices[1]["support"] if len(choices) > 1 else 0
            competitors = [choice["median_error_deg"] for choice in choices[1:]
                           if choice["support"] >= best["support"] - 0.15]
            margin = min(competitors, default=np.inf) - best["median_error_deg"]
            if (best["support"] < minimum_support or best["support_windows"] < minimum_windows
                    or (minimum_margin > 0 and margin < minimum_margin)
                    or (best["support"] - runner_up < 0.12 and best["median_error_deg"] > 1.5)):
                continue
            anchor = best["track_id"]
            key = "track_" + anchor
            overlapping = any(
                member["platform"] == chain["platform"]
                and min(member["end"], chain["end"]) - max(member["start"], chain["start"]) > 2
                for member in objects[key]
            )
            if not overlapping:
                objects[key].append(chain)
                anchors[chain["id"]] = key

    for chain in sorted(descriptions, key=lambda item: -len(item["rows"])):
        if chain["id"] in anchors:
            continue
        if variant != "local" and chain["candidates"]:
            best = chain["candidates"][0]
            key = "track_" + best["track_id"]
            if key in objects and best["support"] >= 0.50 and best["median_error_deg"] <= 3.5:
                members = objects[key]
                closest = max(np.dot(member["scores"], chain["scores"]) for member in members)
                if closest >= 0.20:
                    objects[key].append(chain)
                    continue
        if variant == "local":
            objects["local_" + chain["id"]].append(chain)
            continue
        key = "unlinked_" + chain["label"]
        objects[key].append(chain)
    return {key: value for key, value in sorted(objects.items()) if value}


def context_features(data, group_codes):
    toa = data.toa.to_numpy(dtype=float)
    order = np.lexsort((toa, group_codes))
    sorted_toa = toa[order]
    group = group_codes[order]
    delta = np.diff(sorted_toa, prepend=sorted_toa[0])
    starts = np.r_[True, group[1:] != group[:-1]]
    delta[starts] = np.nan
    millisecond_gap = starts | (delta > 2000)
    positions = np.arange(len(order))
    previous = positions - np.maximum.accumulate(np.where(millisecond_gap, positions, 0))
    end = np.r_[millisecond_gap[1:], True]
    following = np.minimum.accumulate(np.where(end, positions, len(order) - 1)[::-1])[::-1] - positions
    wave = data[WAVEFORM].to_numpy(copy=False)[order]
    difference = np.abs(np.diff(wave, axis=0, prepend=wave[:1]))
    difference[starts] = np.nan
    ahead = np.roll(delta, -1)
    ahead[-1] = np.nan
    time_bins = np.floor(data.time.to_numpy()[order] / WINDOW).astype(np.int64)
    windows = pd.DataFrame({
        "group": group, "time": time_bins, "param2": wave[:, 1], "param3": wave[:, 2],
        "short": (delta < 100).astype(np.float32),
    })
    grouped = windows.groupby(["group", "time"], sort=False)
    short_fraction = grouped.short.transform("mean").to_numpy()
    width_variance = grouped.param2.transform("std").to_numpy()
    strength_variance = grouped.param3.transform("std").to_numpy()
    ordered = np.column_stack((
        wave, np.log1p(delta), np.log1p(ahead), np.minimum(previous, 128), np.minimum(following, 128),
        difference[:, 0], difference[:, 1], short_fraction, width_variance, strength_variance,
    )).astype(np.float32)
    features = np.empty_like(ordered)
    features[order] = ordered
    return features


def training_sample(data):
    generator = np.random.default_rng(SEED)
    keys = [data.target_class, data.target_state]
    strata = data.groupby(keys).indices
    return np.concatenate([generator.choice(rows, min(30_000, len(rows)), replace=False)
                           for rows in strata.values()])


def fit_models(data):
    sample = training_sample(data)
    train = data.iloc[sample]
    category = HistGradientBoostingClassifier(max_iter=65, random_state=SEED)
    plain_state = HistGradientBoostingClassifier(max_iter=65, random_state=SEED)
    contextual_state = HistGradientBoostingClassifier(max_iter=85, random_state=SEED)
    category.fit(train[["param1", "param2"]], train.target_class)
    plain_state.fit(train[WAVEFORM], train.target_state)
    groups = data.groupby(["platform_id", "target_id"]).ngroup().to_numpy()
    features = context_features(data, groups)
    contextual_state.fit(features[sample], train.target_state)
    return category, plain_state, contextual_state


def format_time(seconds, mode):
    return pd.to_datetime(seconds, unit="s").isoformat(sep=" ", timespec="milliseconds") if mode == "p1a" else round(seconds, 3)


def prepare_observations(data, tracks, category, mode, segmentation="legacy"):
    probability = waveform_probabilities(category, data)
    labels = category.classes_[probability.argmax(axis=1)] if segmentation in ("waveform", "selective") else None
    if segmentation == "selective":
        labels = np.where(np.isin(labels, ["R07", "R08"]), labels, "shared")
    resolution = {"fine": .1, "medium": .25}.get(segmentation, .5)
    segments = segment_observations(data, labels, resolution)
    chains = link_local(segments)
    descriptions = describe_chains(chains, probability, category.classes_, tracks, mode)
    return probability, descriptions


def predict_states(model, data, group_codes, features, state_mode):
    if state_mode == "context":
        return model.predict(features)
    probability = model.predict_proba(features)
    if "1" in model.classes_:
        probability[:, model.classes_ == "1"] *= 1.5
    predicted = model.classes_[probability.argmax(axis=1)]
    if state_mode == "weighted":
        return predicted
    toa = data.toa.to_numpy()
    order = np.lexsort((toa, group_codes))
    before, current, after = order[:-2], order[1:-1], order[2:]
    eligible = ((group_codes[before] == group_codes[after])
                & (toa[after] - toa[before] <= 2000) & (predicted[before] == predicted[after])
                & (predicted[current] != "1") & (probability.max(axis=1)[current] < 0.65))
    predicted[current[eligible]] = predicted[before[eligible]]
    return predicted


def predict(data, tracks, models, mode, variant="full", policy="initial", state_mode="context",
            prepared=None, fusion_mode="legacy"):
    category, plain_state, contextual_state = models
    segmentation = next((name for name in ("waveform", "selective", "fine", "medium") if fusion_mode.startswith(name + "_")), "legacy")
    if segmentation != "legacy":
        fusion_mode = fusion_mode.removeprefix(segmentation + "_")
    probability, descriptions = prepared if prepared is not None else prepare_observations(data, tracks, category, mode, segmentation)
    if fusion_mode in ('chain_split', 'chain_profile', 'chain_geo', 'chain_geo_strict', 'chain_coherent'):
        from fusion_v5 import split_chains
        descriptions = split_chains(data, probability, descriptions, tracks, category.classes_, mode,
                                    minimum_separation={'chain_geo': .25, 'chain_geo_strict': .5, 'chain_coherent': .25}.get(fusion_mode))
    objects = assign_objects(descriptions, variant, policy)
    if fusion_mode == 'chain_coherent' and variant != 'local':
        from fusion_v5 import assign_coherent
        objects = assign_coherent(descriptions)
    elif fusion_mode == 'chain_profile' and variant != 'local':
        from fusion_v5 import assign_waveform_tracks
        objects = assign_waveform_tracks(descriptions)
    elif fusion_mode.startswith('v6_'):
        from fusion_v6 import predict_v6
        return predict_v6(data, tracks, models, fusion_mode[3:])
    elif fusion_mode not in ('legacy', 'chain_split', 'chain_geo', 'chain_geo_strict') and variant != "local":
        from fusion_v4 import assign_joint, guard_existing
        if fusion_mode == "guarded":
            objects = guard_existing(descriptions, objects)
        elif fusion_mode in ("joint", "joint_strict"):
            objects = assign_joint(descriptions, error_scale=2.0 if fusion_mode == "joint" else 1.0)
        else:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")
    local = np.empty(len(data), dtype=object)
    global_id = np.empty(len(data), dtype=object)
    labels = category.classes_[probability.argmax(axis=1)]
    group_codes = np.empty(len(data), dtype=np.int32)
    evidence = []
    scope = tuple(data[KEYS[:2]].iloc[0])
    links = []
    for ordinal, (key, members) in enumerate(objects.items(), start=1):
        object_id = f"O{ordinal:04d}"
        track_id = key[len("track_"):] if key.startswith("track_") else ""
        link_status = "matched" if track_id else "no_match"
        object_rows = np.concatenate([member["rows"] for member in members])
        distribution = probability[object_rows].mean(axis=0)
        if variant != "local":
            labels[object_rows] = category.classes_[distribution.argmax()]
        for member in members:
            rows = member["rows"]
            local[rows] = f"L_{object_id}" if track_id else member["id"]
            global_id[rows] = object_id
        for group_ordinal, platform in enumerate(sorted({member["platform"] for member in members})):
            for member in members:
                if platform == member["platform"]:
                    group_codes[member["rows"]] = ordinal * 100 + group_ordinal
        links.append((*scope, object_id, track_id, link_status))
        evidence.append({
            "object_id": object_id, "target_class": str(category.classes_[distribution.argmax()]),
            "class_support": round(float(distribution.max()), 4),
            "track_id": track_id, "link_status": link_status, "pulse_count": len(object_rows),
            "observations": [{
                "platform_id": m["platform"], "local_cluster_id": f"L_{object_id}" if track_id else m["id"],
                "start": format_time(m["start"], mode), "end": format_time(m["end"], mode),
                "pulse_count": len(m["rows"]), "example_pulse_id": str(data.pulse_id.iloc[m["rows"][0]]),
                "candidate_tracks": m["candidates"][:2],
            } for m in members],
        })
    if variant == "full" and state_mode == "aligned":
        state = contextual_state.predict_observations(data, descriptions)
    elif variant == "full" and state_mode != "plain":
        state_features = context_features(data, group_codes)
        state = predict_states(contextual_state, data, group_codes, state_features, state_mode)
    else:
        state = plain_state.predict(data[WAVEFORM])
    pulses = data[KEYS].assign(local_cluster_id=local, object_id=global_id,
                              target_class=labels, target_state=state)
    return pulses, pd.DataFrame(links, columns=LINK_FIELDS), evidence
