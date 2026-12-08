import sys
sys.path.insert(0, '.')
import fusion_v6 as F
from iterate_v6 import load, FOLDS
from iterate_v4 import evaluate
for block in FOLDS:
    value, models = load(block)
    for guard, tri in [(True, False), (False, True), (False, False)]:
        F.GEO.update(guard=guard, tri=tri)
        p, l, _ = F.predict_v6(value['observations'], value['tracks'], models, 'cpi+geo')
        m = evaluate(value, p, l)
        print(block, 'guard', guard, 'tri', tri, {k: round(m[k]['f1'], 4) for k in ('local', 'fusion', 'association')}, 'objects', l.object_id.nunique(), flush=True)
