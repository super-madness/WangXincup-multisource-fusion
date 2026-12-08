"""Where does local-grouping error come from? Purity at segment / chain / object level (legacy pipeline)."""
import sys
from collections import Counter

import numpy as np
import pandas as pd

from b04_pipeline import assign_objects, prepare_observations
from iterate_v6 import FOLDS, load


def purity(groups, target):
    """Pulse-weighted share of the dominant true target, and pair precision, over a list of row arrays."""
    dominant, pairs_same, pairs_all = 0, 0, 0
    for rows in groups:
        counts = np.array(list(Counter(target[rows]).values()), dtype=float)
        dominant += counts.max()
        pairs_same += (counts * (counts - 1)).sum() / 2
        pairs_all += len(rows) * (len(rows) - 1) / 2
    return round(dominant / sum(len(r) for r in groups), 4), round(pairs_same / pairs_all, 4)


def main(names):
    for name in names:
        value, models = load(name)
        obs, truth = value['observations'], value['truth']
        target = truth.target_id.to_numpy()
        _, descriptions = prepare_observations(obs, value['tracks'], models[0], 'p1a')
        segments = [s.rows for d in descriptions for s in d['segments']]
        chains = [d['rows'] for d in descriptions]
        objects = assign_objects(descriptions, 'fusion', 'balanced')
        per_platform = []
        for members in objects.values():
            for platform in {m['platform'] for m in members}:
                per_platform.append(np.concatenate([m['rows'] for m in members if m['platform'] == platform]))
        print(name, 'segments', len(segments), 'purity/pairprec', purity(segments, target),
              '| chains', len(chains), purity(chains, target),
              '| object x platform', len(per_platform), purity(per_platform, target), flush=True)
        # recall side: how many chains does one (platform,target) spread over (fragmentation)
        frag = pd.DataFrame({'platform': obs.platform_id, 'target': target})
        chain_of = np.empty(len(obs), dtype=np.int32)
        for i, rows in enumerate(chains):
            chain_of[rows] = i
        frag['chain'] = chain_of
        spread = frag.groupby(['platform', 'target']).chain.agg(lambda x: x.value_counts(normalize=True).iloc[0])
        print('  largest-chain share per (platform,target): median', round(spread.median(), 3), 'min', round(spread.min(), 3))
        # nature of mixed segments: bearing separation of the top-2 targets inside impure segments
        doa = obs.doa.to_numpy()
        seps, node = [], []
        for d in descriptions:
            for s in d['segments']:
                c = Counter(target[s.rows]).most_common(2)
                if len(c) == 2 and c[1][1] >= 0.15 * len(s.rows):
                    a = doa[s.rows][target[s.rows] == c[0][0]]
                    b = doa[s.rows][target[s.rows] == c[1][0]]
                    seps.append(abs(((np.median(a) - np.median(b)) + 180) % 360 - 180))
                    node.append(d['platform'])
        seps = np.array(seps)
        if len(seps):
            print('  mixed segments (2nd target >=15%):', len(seps), 'bearing sep quantiles',
                  np.round(np.quantile(seps, [.1, .5, .9]), 2), Counter(node))


if __name__ == '__main__':
    main(sys.argv[1:] or list(FOLDS))
