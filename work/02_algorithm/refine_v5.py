"""Second development stage: reject waveform splits without repeated geometry."""
import gc
import json
import joblib
from threadpoolctl import threadpool_limits
from b04_pipeline import prepare_observations, predict
from iterate_v5 import OUT, FOLDS, validation_data, evaluate, save_json

REFINEMENTS = ('chain_geo', 'chain_geo_strict')
PROTOCOL = {
    'stage':2, 'reason':'Development block_0500 showed severe false splits of one target into several predicted classes; first-stage candidates failed robustness constraints.',
    'diagnostic_data':'block_0500 only; historical final holdout not inspected',
    'candidates':REFINEMENTS, 'geometry_thresholds_deg':[.25,.5],
    'minimum_shared_windows':3,'minimum_pulses_per_child_window':8,'minimum_sign_consistency':.75,
    'selection_criteria':'unchanged from protocol.json; same three rolling blocks',
    'adaptive_development':True, 'independent_blind_test':False,
}


def run():
    for name,(cutoff,end) in FOLDS.items():
        folder=OUT/name
        report=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        bundle=joblib.load(folder/'trained.joblib')
        value=validation_data(cutoff,end)
        prepared=prepare_observations(value['observations'],value['tracks'],bundle['category'],'p1a')
        models=(bundle['category'],bundle['plain'],bundle['states']['multiscale'])
        for method in REFINEMENTS:
            pulses,links,_=predict(value['observations'],value['tracks'],models,'p1a',variant='fusion',
                         policy='balanced',prepared=prepared,fusion_mode=method)
            m=evaluate(value,pulses,links)
            report['fusion'][method]=m
            print(name,method,{k:round(m[k]['f1'],4) for k in ('local','fusion','association')},
                  'class',round(m['class']['macro_f1'],4),flush=True)
            del pulses,links
        save_json(folder/'metrics.json',report)
        del bundle,value,prepared,models
        gc.collect()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['protocol','run'])
    args=p.parse_args()
    if args.stage=='protocol': save_json(OUT/'refinement_protocol.json',PROTOCOL)
    else:
        with threadpool_limits(limits=4): run()
