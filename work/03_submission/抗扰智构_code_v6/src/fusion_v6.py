"""Iteration 6 object methods: CPI-level local grouping, geometric fusion, rule-constrained association.

A method is a '+'-joined set of flags, applied on top of the legacy pipeline:
  cpi    local grouping on CPI-averaged bearings (pulses sharing platform, 20 ms block and RF within 2 MHz)
  geo    same-platform overlap guard everywhere; unlinked chains merged only with bearing-intersection support
  assoc  node-type and range adaptive bearing tolerance, B time +0.5 s, D2 domain / scattering-size rules
  enu    WGS84 local ENU azimuth instead of the spherical great-circle bearing
No target ids, counts or validation labels are used. Rules come from the public D2/D3 documents.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from b04_pipeline import (KEYS, LINK_FIELDS, WAVEFORM, WINDOW, ANCHOR_LIMIT, ASSOCIATION_POLICIES, Segment,
                          angle_delta, assign_objects, bearing, link_local, segment_observations,
                          waveform_probabilities)

CPI_BLOCK_US = 20_000
CPI_RF_GAP = 2.0
# CPI-bearing histogram smoothing sigma and minimum peak distance (deg): air sigma, sea sigma, air dist, sea dist
SEG = (.2, .4, .6, 1.0)
# D2: domain and scattering-size candidates per detector model ([rule] entries).
AIR_CLASSES = {'R01', 'R02', 'R03', 'R04'}
SIZE_CLASSES = {
    'small': {'R01', 'R02', 'R05', 'R06'},
    'medium': {'R01', 'R02', 'R03', 'R04', 'R05', 'R06', 'R07', 'R08'},
    'large': {'R03', 'R04', 'R07', 'R08'},
}
# D2 [tendency] cruise speeds, used only as a loose plausibility bound for bearing intersections.
MAX_SPEED = {'air': 200.0, 'sea': 25.0}
WGS_A, WGS_E2 = 6378137.0, 6.69437999014e-3


def node_bounds(data):
    """D3 DOA half-width per platform: air nodes +-1.5 deg, sea nodes +-3 deg (node type from sensor height)."""
    if 'sensor_height' not in data.columns:
        return {p: 3.0 for p in data.platform_id.unique()}
    height = data.groupby('platform_id').sensor_height.median()
    return {p: (1.5 if h > 0 else 3.0) for p, h in height.items()}


# ---------------------------------------------------------------- local grouping
def cpi_ids(data, bounds):
    """Pulses of one platform, one 20 ms block and one RF cluster; split again at DOA gaps wider than the
    documented half-width, so two emitters that happen to share an RF value are not averaged together."""
    platform = pd.factorize(data.platform_id)[0]
    block = np.floor(data.toa.to_numpy(float) / CPI_BLOCK_US).astype(np.int64)
    rf = data.param1.to_numpy(float)
    order = np.lexsort((rf, block, platform))
    new = np.r_[True, (platform[order][1:] != platform[order][:-1]) | (block[order][1:] != block[order][:-1])
                | (np.diff(rf[order]) > CPI_RF_GAP)]
    first = np.empty(len(data), np.int64)
    first[order] = np.cumsum(new) - 1
    doa = data.doa.to_numpy(float) % 360
    half = data.platform_id.map(bounds).to_numpy(float)
    order = np.lexsort((doa, first))
    new = np.r_[True, (first[order][1:] != first[order][:-1]) | (np.diff(doa[order]) > half[order][1:])]
    ids = np.empty(len(data), np.int64)
    ids[order] = np.cumsum(new) - 1
    return ids


def segment_cpi(data, bounds, resolution=.1):
    ids = cpi_ids(data, bounds)
    rad = np.deg2rad(data.doa.to_numpy(float))
    frame = pd.DataFrame({'cpi': ids, 's': np.sin(rad), 'c': np.cos(rad), 'time': data.time.to_numpy(),
                          'platform': data.platform_id.to_numpy(),
                          'band': np.rint(data.param1.to_numpy() / 1000).astype(np.int16)})
    cpi = frame.groupby('cpi').agg(s=('s', 'mean'), c=('c', 'mean'), n=('s', 'size'), time=('time', 'median'),
                                   platform=('platform', 'first'), band=('band', 'first'))
    cpi['angle'] = np.rad2deg(np.arctan2(cpi.s, cpi.c)) % 360
    cpi['window'] = np.floor(cpi.time / WINDOW).astype(np.int64)
    members = pd.Series(np.arange(len(data))).groupby(ids).apply(np.asarray)
    timestamps = data.time.to_numpy()
    lon, lat = data.sensor_lontitude.to_numpy(), data.sensor_latitude.to_numpy()
    bins = round(360 / resolution)
    segments = defaultdict(list)
    for (platform, band, _), group in cpi.groupby(['platform', 'band', 'window'], sort=True):
        air = bounds[platform] < 2
        sigma = (SEG[0] if air else SEG[1]) / resolution
        distance = max(1, round((SEG[2] if air else SEG[3]) / resolution))
        histogram = np.bincount((group.angle.to_numpy() / resolution).astype(int).clip(0, bins - 1),
                                weights=group.n.to_numpy(float), minlength=bins)
        density = gaussian_filter1d(histogram, sigma, mode='wrap')
        pad = 3 * distance
        padded = np.pad(density, pad, mode='wrap')
        peaks, _ = find_peaks(padded, prominence=max(1.5, density.max() * .08), distance=distance)
        peaks = peaks[(peaks >= pad) & (peaks < bins + pad)] - pad
        if not len(peaks):
            peaks = np.array([density.argmax()])
        codes = np.abs(angle_delta(group.angle.to_numpy()[:, None], peaks[None, :] * resolution)).argmin(axis=1)
        for code in np.unique(codes):
            rows = np.concatenate(members.loc[group.index[codes == code]].to_numpy())
            r = rad[rows]
            center = np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360
            segments[platform, int(band)].append(Segment(np.sort(rows), float(np.median(timestamps[rows])),
                                                         float(center), float(lon[rows].mean()),
                                                         float(lat[rows].mean())))
    return segments


GEO = {'guard': False, 'tri': True}
LINK = {'class_weight': 4.0, 'min_seconds': 3.0, 'min_segments': 4}


def link_v6(segments, probability):
    """Window-to-window assignment with predicted bearing and class-profile cost; short fragments absorbed."""
    from scipy.optimize import linear_sum_assignment
    result = []
    for (platform, band), items in sorted(segments.items()):
        profile = {id(s): probability[s.rows].mean(axis=0) for s in items}
        windows = defaultdict(list)
        for item in items:
            windows[int(item.time // WINDOW)].append(item)
        active = []
        for _, current in sorted(windows.items()):
            now = min(item.time for item in current)
            active = [i for i in active if now - result[i][2][-1].time <= 8]
            costs = np.full((len(current), len(active) + len(current)), 6.0)
            for j, index in enumerate(active):
                chain = result[index][2]
                last = chain[-1]
                rate = 0.
                if len(chain) >= 4 and chain[-1].time - chain[-4].time > 0:
                    rate = np.clip(angle_delta(chain[-1].angle, chain[-4].angle) / (chain[-1].time - chain[-4].time),
                                   -2, 2)
                recent = np.mean([profile[id(s)] for s in chain[-6:]], axis=0)
                for i, item in enumerate(current):
                    gap = item.time - last.time
                    delta = abs(angle_delta(item.angle, last.angle + rate * gap))
                    if gap > 0 and delta <= min(9.0, 3.0 + gap):
                        similarity = float(np.dot(profile[id(item)], recent)
                                           / (np.linalg.norm(profile[id(item)]) * np.linalg.norm(recent) + 1e-9))
                        costs[i, j] = delta + min(2.0, gap * .2) + LINK['class_weight'] * (1 - similarity)
            rows, columns = linear_sum_assignment(costs)
            for i, j in zip(rows, columns):
                if j < len(active) and costs[i, j] < 6.0:
                    result[active[j]][2].append(current[i])
                else:
                    active.append(len(result))
                    result.append((platform, band, [current[i]]))
    # absorb short fragments into the nearest simultaneous long chain of the same platform and band
    long = [c for c in result if c[2][-1].time - c[2][0].time >= LINK['min_seconds']
            and len(c[2]) >= LINK['min_segments']]
    short = [c for c in result if not (c[2][-1].time - c[2][0].time >= LINK['min_seconds']
                                       and len(c[2]) >= LINK['min_segments'])]
    kept = list(long)
    for platform, band, segs in short:
        best, best_cost = None, np.inf
        for chain in long:
            if chain[0] != platform or chain[1] != band:
                continue
            times = np.array([s.time for s in chain[2]])
            if times.min() - 8 > segs[-1].time or times.max() + 8 < segs[0].time:
                continue
            angles = np.array([s.angle for s in chain[2]])
            cost = np.median([abs(angle_delta(s.angle, angles[np.abs(times - s.time).argmin()])) for s in segs])
            if cost < best_cost:
                best, best_cost = chain, cost
        if best is not None and best_cost <= 3.0:
            best[2].extend(segs)
            best[2].sort(key=lambda s: s.time)
        else:
            kept.append((platform, band, segs))
    return kept


# ---------------------------------------------------------------- geometry helpers
def ecef(lon, lat, h):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    n = WGS_A / np.sqrt(1 - WGS_E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
                     (n * (1 - WGS_E2) + h) * np.sin(lat)])


def enu_bearing_range(lon0, lat0, lon1, lat1, h0=0., h1=0.):
    d = ecef(lon1, lat1, h1) - ecef(lon0, lat0, h0)
    lo, la = np.deg2rad(lon0), np.deg2rad(lat0)
    e = -np.sin(lo) * d[0] + np.cos(lo) * d[1]
    n = -np.sin(la) * np.cos(lo) * d[0] - np.sin(la) * np.sin(lo) * d[1] + np.cos(la) * d[2]
    return np.rad2deg(np.arctan2(e, n)) % 360, np.hypot(e, n)


def local_xy(lon, lat, lon0, lat0):
    return (np.asarray(lon) - lon0) * 111320 * np.cos(np.deg2rad(lat0)), (np.asarray(lat) - lat0) * 110540


# ---------------------------------------------------------------- chain descriptions
def describe(chains, probability, labels, tracks, bounds, flags):
    assoc = {f for f in flags if f == 'assoc' or f.startswith('assoc_')}
    shift = .5 if assoc & {'assoc', 'assoc_time'} else 0.
    descriptions = []
    for index, (platform, band, segments) in enumerate(chains):
        rows = np.concatenate([item.rows for item in segments])
        time, angle, lon, lat = np.array([[s.time, s.angle, s.lon, s.lat] for s in segments]).T
        counts = np.array([len(item.rows) for item in segments])
        scores = probability[rows].mean(axis=0)
        half = bounds[platform]
        candidates = []
        for track_id, track in tracks.items():
            stamps = track.time.to_numpy() + shift
            right = np.searchsorted(stamps, time).clip(0, len(stamps) - 1)
            left = (right - 1).clip(0)
            nearest = np.minimum(abs(stamps[right] - time), abs(stamps[left] - time))
            covered = nearest <= 2
            if not covered.any():
                continue
            tlon, tlat = np.interp(time, stamps, track.lon), np.interp(time, stamps, track.lat)
            if 'enu' in flags:
                expected, distance = enu_bearing_range(lon, lat, tlon, tlat)
            else:
                expected = bearing(lon, lat, tlon, tlat)
                _, distance = enu_bearing_range(lon, lat, tlon, tlat)
            error = np.abs(angle_delta(angle, expected))
            if assoc & {'assoc', 'assoc_tol'}:
                # 1.5x the documented half-width plus the angle subtended by ~100 m of track position error.
                limit = 1.5 * half + np.rad2deg(np.arctan2(100., np.maximum(distance, 1.)))
            else:
                limit = ANCHOR_LIMIT
            close = covered & (error <= limit)
            entry = {'track_id': track_id, 'median_error_deg': float(np.median(error[covered])),
                     'coverage': float(counts[covered].sum() / len(rows)),
                     'support': float(counts[close].sum() / len(rows)), 'support_windows': int(close.sum())}
            if assoc & {'assoc', 'assoc_domain'}:
                entry['median_error_deg'] = float(np.median((error / limit)[covered]) * ANCHOR_LIMIT) if (assoc & {'assoc'}) else float(np.median(error[covered]))

                if 'height' in track.columns:
                    height = float(track.height.median())
                    allowed = AIR_CLASSES if height > 0 else set(labels) - AIR_CLASSES
                    entry['compatible'] = float(scores[np.isin(labels, list(allowed))].sum())
                    if entry['compatible'] < .5:
                        continue
            candidates.append(entry)
        candidates.sort(key=lambda item: (-item['support'], item['median_error_deg'], item['track_id']))
        descriptions.append({
            'id': f'C{index + 1:05d}', 'platform': str(platform), 'band': band, 'rows': rows,
            'start': float(time.min()), 'end': float(time.max()), 'scores': scores,
            'label': str(labels[scores.argmax()]), 'candidates': candidates, 'segments': segments,
        })
    return descriptions


# ---------------------------------------------------------------- object assignment
def overlaps(a, b, slack=2.):
    return a['platform'] == b['platform'] and min(a['end'], b['end']) - max(a['start'], b['start']) > slack


def intersection_consistent(a, b, domain):
    """Two chains on different platforms: do their bearings intersect plausibly over the shared windows?

    Returns None when there is not enough informative overlap, else True/False.
    """
    first = {int(s.time // WINDOW): s for s in a['segments']}
    second = {int(s.time // WINDOW): s for s in b['segments']}
    shared = sorted(first.keys() & second.keys())
    if len(shared) < 6:
        return None
    lon0 = np.mean([first[k].lon for k in shared])
    lat0 = np.mean([first[k].lat for k in shared])
    points, times, valid = [], [], []
    for k in shared:
        s1, s2 = first[k], second[k]
        x1, y1 = local_xy(s1.lon, s1.lat, lon0, lat0)
        x2, y2 = local_xy(s2.lon, s2.lat, lon0, lat0)
        d1 = np.array([np.sin(np.deg2rad(s1.angle)), np.cos(np.deg2rad(s1.angle))])
        d2 = np.array([np.sin(np.deg2rad(s2.angle)), np.cos(np.deg2rad(s2.angle))])
        det = d1[0] * -d2[1] - d1[1] * -d2[0]
        if abs(det) < np.sin(np.deg2rad(5)):
            continue  # nearly parallel bearings: uninformative
        rhs = np.array([x2 - x1, y2 - y1])
        r1 = (rhs[0] * -d2[1] - rhs[1] * -d2[0]) / det
        r2 = (d1[0] * rhs[1] - d1[1] * rhs[0]) / det
        ok = 0 < r1 < 80_000 and 0 < r2 < 80_000
        valid.append(ok)
        if ok:
            points.append((x1 + r1 * d1[0], y1 + r1 * d1[1]))
            times.append(.5 * (s1.time + s2.time))
    if len(valid) < 6:
        return None
    if np.mean(valid) < .8:
        return False
    points, times = np.array(points), np.array(times)
    if times.max() - times.min() < 5:
        return None
    vx = np.polyfit(times - times.mean(), points[:, 0], 1)[0]
    vy = np.polyfit(times - times.mean(), points[:, 1], 1)[0]
    return bool(np.hypot(vx, vy) <= MAX_SPEED[domain])


def assign_v6(descriptions, flags, policy='balanced'):
    if 'geo' not in flags and 'assoc' not in flags:
        return assign_objects(descriptions, 'fusion', policy)
    objects = defaultdict(list)
    anchors = set()
    minimum_support, minimum_margin, minimum_windows = ASSOCIATION_POLICIES[policy]
    ordered = sorted(descriptions, key=lambda c: (-c['candidates'][0]['support'] if c['candidates'] else 0,
                                                  -len(c['rows'])))
    for chain in ordered:
        choices = chain['candidates']
        if not choices:
            continue
        best = choices[0]
        runner_up = choices[1]['support'] if len(choices) > 1 else 0
        competitors = [c['median_error_deg'] for c in choices[1:] if c['support'] >= best['support'] - .15]
        margin = min(competitors, default=np.inf) - best['median_error_deg']
        if (best['support'] < minimum_support or best['support_windows'] < minimum_windows
                or (minimum_margin > 0 and margin < minimum_margin)
                or (best['support'] - runner_up < .12 and best['median_error_deg'] > 1.5)):
            continue
        key = 'track_' + best['track_id']
        if not any(overlaps(m, chain) for m in objects[key]):
            objects[key].append(chain)
            anchors.add(chain['id'])
    leftovers = []
    for chain in sorted(descriptions, key=lambda c: -len(c['rows'])):
        if chain['id'] in anchors:
            continue
        placed = False
        for choice in chain['candidates'][:1]:
            key = 'track_' + choice['track_id']
            if key in objects and choice['support'] >= .5 and choice['median_error_deg'] <= 3.5:
                members = objects[key]
                if (max(np.dot(m['scores'], chain['scores']) for m in members) >= .2
                        and not ('geo' in flags and GEO['guard'] and any(overlaps(m, chain) for m in members))):
                    members.append(chain)
                    placed = True
        if not placed:
            leftovers.append(chain)
    if 'geo' not in flags:
        for chain in leftovers:
            objects['unlinked_' + chain['label']].append(chain)
        return {k: v for k, v in sorted(objects.items()) if v}
    unlinked = []
    for chain in leftovers:
        domain = 'air' if chain['label'] in AIR_CLASSES else 'sea'
        target = None
        for group in unlinked:
            if group[0]['label'] != chain['label'] or (GEO['guard'] and any(overlaps(m, chain) for m in group)):
                continue
            verdicts = [intersection_consistent(m, chain, domain) for m in group if m['platform'] != chain['platform']]
            if GEO['tri'] and False in verdicts:
                continue
            target = group
            break
        if target is None:
            unlinked.append([chain])
        else:
            target.append(chain)
    for index, group in enumerate(unlinked):
        objects[f'unlinked_{group[0]["label"]}_{index:03d}'] = group
    return {k: v for k, v in sorted(objects.items()) if v}


# ---------------------------------------------------------------- driver
def outputs(data, objects, probability, classes, plain_model):
    local = np.empty(len(data), dtype=object)
    global_id = np.empty(len(data), dtype=object)
    labels = classes[probability.argmax(axis=1)]
    scope = tuple(data[KEYS[:2]].iloc[0])
    links, evidence = [], []
    for ordinal, (key, members) in enumerate(objects.items(), start=1):
        object_id = f'O{ordinal:04d}'
        track_id = key[len('track_'):] if key.startswith('track_') else ''
        rows = np.concatenate([m['rows'] for m in members])
        labels[rows] = classes[probability[rows].mean(axis=0).argmax()]
        for m in members:
            local[m['rows']] = f'L_{object_id}' if track_id else m['id']
            global_id[m['rows']] = object_id
        links.append((*scope, object_id, track_id, 'matched' if track_id else 'no_match'))
        evidence.append({'object_id': object_id, 'track_id': track_id, 'pulse_count': len(rows),
                         'chains': [m['id'] for m in members]})
    state = plain_model.predict(data[WAVEFORM])
    pulses = data[KEYS].assign(local_cluster_id=local, object_id=global_id, target_class=labels, target_state=state)
    return pulses, pd.DataFrame(links, columns=LINK_FIELDS), evidence


def prepare_v6(data, tracks, category, flags):
    probability = waveform_probabilities(category, data)
    bounds = node_bounds(data)
    if 'cpi' in flags:
        chains = link_v6(segment_cpi(data, bounds), probability)
    else:
        chains = link_local(segment_observations(data))
    return probability, describe(chains, probability, category.classes_, tracks, bounds, flags)


def predict_v6(data, tracks, models, method):
    flags = set(method.split('+'))
    category, plain, _ = models
    probability, descriptions = prepare_v6(data, tracks, category, flags)
    objects = assign_v6(descriptions, flags)
    return outputs(data, objects, probability, category.classes_, plain)
