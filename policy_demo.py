"""Bundle both frozen networks and the 160 acquisition traces for classroom replay."""
import json
import numpy as np
from policy_results import pt, read, DATASETS, METHODS, get_rows, Path
from routing_layout import ATLAS

def export_demo():
    db={}
    scores={(r['dataset'],int(r['seed']),int(r['budget']),r['method']):round(float(r['acc']),5)
            for r in get_rows('trials.csv')+get_rows('extension_trials.csv')
            if r.get('group','fresh')=='fresh' and r.get('split','test')=='test'}
    for d in DATASETS:
        model=pt.load_model(pt.SOURCE[d])
        runs={}
        for rec in read(d+'_extended.json'):
            if rec['method']!=METHODS[-1]:
                continue
            seed=rec['seed']
            rows=[]
            for i,r in enumerate(rec['rounds']):
                k=r['budget']
                if i:
                    q=pt.q_values(np.array(r['state']),model)
                    np.testing.assert_allclose(q,r['q'],atol=1e-9,rtol=0)
                    assert np.argmax(q)==r['action']
                acc=[scores[d,seed,k,m] for m in METHODS] if (d,seed,k,METHODS[0]) in scores else []
                rows.append(dict(k=k,a=r['action'],s=r['state'],counts=r['counts'],acc=acc))
            assert len(rows)==7 and sum(bool(r['acc']) for r in rows)==3
            runs[seed]=rows
        assert sorted(runs)==list(pt.FRESH)
        db[d]=dict(names=[t for _,t in ATLAS[d]],w={k:v.tolist() for k,v in model.items()},runs=runs)
    src=Path('docs/policy-replay.tpl').read_text('utf8')
    dest=Path('docs/replay.html')
    assert src.count('/*RECORDS*/')==1
    dest.write_text(src.replace('/*RECORDS*/',json.dumps(db,ensure_ascii=False,separators=(',',':'))),'utf8')
    print(dest,dest.stat().st_size,'bytes')
if __name__=='__main__':
    export_demo()
