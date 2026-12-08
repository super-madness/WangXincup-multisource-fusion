import sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
import fusion_v6 as F
from iterate_v6 import load
from b04_pipeline import link_local, segment_observations
def pair_f1(o, tid, chains):
    c = np.empty(len(o), int)
    for i, (_, _, segs) in enumerate(chains):
        for s in segs: c[s.rows] = i
    f = pd.DataFrame({'p': o.platform_id.values, 't': tid, 'c': c})
    n = f.groupby(['p','t','c']).size().astype(float); tp = (n*(n-1)/2).sum()
    pc = f.groupby(['p','c']).size().astype(float); pt = f.groupby(['p','t']).size().astype(float)
    prec = tp/(pc*(pc-1)/2).sum(); rec = tp/(pt*(pt-1)/2).sum()
    return round(float(prec),4), round(float(rec),4), round(float(2*prec*rec/(prec+rec)),4), len(chains)
if __name__ == '__main__':
    linker = getattr(F, sys.argv[2]) if len(sys.argv) > 2 else link_local
    for block in sys.argv[1].split(','):
        value, models = load(block); o = value['observations']; tid = value['truth'].target_id.to_numpy()
        b = F.node_bounds(o)
        for seg in [(.2,.4,.6,1.0),(.3,.6,1.0,1.5),(.4,.8,1.5,2.5),(.6,1.0,2.0,3.5)]:
            F.SEG = seg
            print(block, seg, pair_f1(o, tid, linker(F.segment_cpi(o, b))), flush=True)
