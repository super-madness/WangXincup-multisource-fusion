"""Observation-only chain separation and waveform-aware track assignment."""
from collections import defaultdict

import numpy as np


def distinct_bearings(parts, minimum_separation):
    """Require repeated independent geometric evidence before waveform splitting."""
    from b04_pipeline import angle_delta, WINDOW
    windows = [{int(s.time // WINDOW): s.angle for s in segments if len(s.rows) >= 8}
               for _, _, segments in parts]
    for i, first in enumerate(windows):
        for second in windows[i+1:]:
            shared = sorted(first.keys() & second.keys())
            if len(shared) < 3:
                return False
            delta = np.array([angle_delta(first[k], second[k]) for k in shared])
            if np.median(np.abs(delta)) < minimum_separation or max(np.mean(delta > 0), np.mean(delta < 0)) < .75:
                return False
    return True


def split_chains(data, probability, descriptions, tracks, labels, mode, minimum_share=.12,
                 minimum_separation=None):
    """Split a complete chain only when multiple waveform classes have support.

    Unlike per-window class splitting this preserves the original long time chain.
    Recompute the bearings/candidates from the retained pulses, not the mixed chain.
    """
    from b04_pipeline import Segment, describe_chains
    predicted = probability.argmax(axis=1)
    confidence = probability.max(axis=1)
    result = []
    angles = data.doa.to_numpy()
    times = data.time.to_numpy()
    lon, lat = data.sensor_lontitude.to_numpy(), data.sensor_latitude.to_numpy()
    mapping = np.full(len(data), -1, dtype=np.int16)
    for chain in descriptions:
        rows = chain['rows']
        counts = np.bincount(predicted[rows], minlength=len(labels))
        strong = np.bincount(predicted[rows], weights=confidence[rows] >= .80, minlength=len(labels))
        eligible = np.flatnonzero((counts >= max(64, len(rows) * minimum_share)) & (strong >= counts * .5))
        if len(eligible) < 2:
            result.append((chain['platform'], chain['band'], chain['segments']))
            continue
        membership = eligible[probability[rows][:, eligible].argmax(axis=1)]
        mapping[rows] = membership
        proposed = []
        for label in eligible:
            parts = []
            for segment in chain['segments']:
                subset = segment.rows[mapping[segment.rows] == label]
                if not len(subset):
                    continue
                rad = np.deg2rad(angles[subset])
                angle = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
                parts.append(Segment(subset, float(np.median(times[subset])), float(angle),
                                     float(lon[subset].mean()), float(lat[subset].mean())))
            proposed.append((chain['platform'], chain['band'], parts))
        if minimum_separation is None or distinct_bearings(proposed, minimum_separation):
            result.extend(proposed)
        else:
            result.append((chain['platform'], chain['band'], chain['segments']))
    return describe_chains(result, probability, labels, tracks, mode)


def assign_waveform_tracks(descriptions, class_strength=2.):
    """Use clear angular anchors to infer track class, then rescore ambiguous chains.

    Track profiles are estimated from the current unlabelled input. No target IDs,
    B labels, validation truth or fixed target counts enter the assignment.
    """
    profiles = {}
    accum = defaultdict(list)
    for c in descriptions:
        if not c['candidates']:
            continue
        choices = sorted(c['candidates'], key=lambda x: x['median_error_deg'])
        best = choices[0]
        margin = choices[1]['median_error_deg'] - best['median_error_deg'] if len(choices) > 1 else 10.
        if best['support'] >= .7 and best['median_error_deg'] <= 1.5 and margin >= .5:
            accum[best['track_id']].append((c['scores'], len(c['rows'])))
    for track, members in accum.items():
        weights = np.sqrt([n for _, n in members])
        profiles[track] = np.average([s for s, _ in members], axis=0, weights=weights)
    groups = defaultdict(list)
    leftovers = []
    for c in sorted(descriptions, key=lambda c: (-len(c['rows']), c['id'])):
        options = []
        for x in c['candidates']:
            if x['support'] < .7 or x['support_windows'] < 3 or x['median_error_deg'] > 2.5:
                continue
            incompatible = any(m['platform'] == c['platform']
                               and min(m['end'], c['end']) - max(m['start'], c['start']) > 2
                               and np.dot(m['scores'], c['scores']) < .2
                               for m in groups.get('track_' + x['track_id'], []))
            if incompatible:
                continue
            profile = profiles.get(x['track_id'])
            agreement = float(np.dot(c['scores'], profile)) if profile is not None else .5
            cost = x['median_error_deg'] + class_strength * (1 - agreement)
            options.append((cost, x['track_id']))
        options.sort()
        if options and options[0][0] <= 2.5:
            groups['track_' + options[0][1]].append(c)
        else:
            leftovers.append(c)
    # Keep the baseline's class-level unmatched grouping as an explicit ablation.
    for c in leftovers:
        groups['unlinked_' + c['label']].append(c)
    return dict(sorted(groups.items()))


def assign_coherent(descriptions):
    """Joint track assignment with a shared predicted class across platforms."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    from fusion_v4 import overlaps
    edges, utilities = [], []
    for i, c in enumerate(descriptions):
        for choice in c['candidates']:
            if choice['support'] < .55 or choice['support_windows'] < 3:
                continue
            gain = choice['support'] * np.exp(-choice['median_error_deg'] / 2.) - .35
            if gain > 0:
                edges.append((i,choice['track_id']))
                utilities.append(gain*np.sqrt(len(c['rows'])))
    groups=defaultdict(list)
    chosen=set()
    if edges:
        classes=sorted({c['label'] for c in descriptions})
        tracks=sorted({t for _,t in edges})
        track_class={(t,c):len(edges)+j for j,(t,c) in enumerate((t,c) for t in tracks for c in classes)}
        constraints=[]
        by_chain,by_slot=defaultdict(list),defaultdict(list)
        for j,(i,t) in enumerate(edges):
            by_chain[i].append(j)
            by_slot[descriptions[i]['platform'],t].append(j)
            constraints.append(({j:1,track_class[t,descriptions[i]['label']]:-1},0))
        constraints.extend(({j:1 for j in indices},1) for indices in by_chain.values())
        constraints.extend(({track_class[t,c]:1 for c in classes},1) for t in tracks)
        for indices in by_slot.values():
            for k,left in enumerate(indices):
                for right in indices[k+1:]:
                    if overlaps(descriptions[edges[left][0]],descriptions[edges[right][0]]):
                        constraints.append(({left:1,right:1},1))
        count=len(edges)+len(track_class)
        matrix=lil_matrix((len(constraints),count))
        for row,(coefficients,_) in enumerate(constraints):
            for col,coefficient in coefficients.items(): matrix[row,col]=coefficient
        objective=np.r_[-np.array(utilities),np.zeros(len(track_class))]
        solution=milp(objective,integrality=np.ones(count),bounds=Bounds(0,1),
                      constraints=LinearConstraint(matrix.tocsr(),-np.inf,[b for _,b in constraints]),
                      options={'time_limit':20,'mip_rel_gap':.001})
        if solution.x is None:
            raise RuntimeError(f'Coherent association failed: {solution.message}')
        for j in np.flatnonzero(solution.x[:len(edges)]>.5):
            i,t=edges[j]; groups['track_'+t].append(descriptions[i]);chosen.add(i)
    for i,c in enumerate(descriptions):
        if i not in chosen: groups['unlinked_'+c['label']].append(c)
    return dict(sorted(groups.items()))
