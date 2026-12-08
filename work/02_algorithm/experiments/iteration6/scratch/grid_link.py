import sys
sys.path.insert(0, '.')
import numpy as np
import fusion_v6 as F
from iterate_v6 import load
from b04_pipeline import link_local, waveform_probabilities
from grid_seg import pair_f1
for block in sys.argv[1].split(','):
    value, models = load(block); o = value['observations']; tid = value['truth'].target_id.to_numpy()
    b = F.node_bounds(o); prob = waveform_probabilities(models[0], o)
    for seg in [(.2,.4,.6,1.0),(.3,.6,1.0,1.5),(.4,.8,1.5,2.5)]:
        F.SEG = seg
        s = F.segment_cpi(o, b)
        print(block, seg, 'legacy-link', pair_f1(o, tid, link_local(s)), 'v6-link', pair_f1(o, tid, F.link_v6(s, prob)), flush=True)
