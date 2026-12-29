"""Exploratory diagnostic designed after viewing the main results.
No labels are acquired for the main fits. Other-draw weights are diagnostic only.
"""
from five_protocol import *
from five_agent import features,experts
from five_score import metrics
from threadpoolctl import threadpool_limits

def replay(d):
    blocks=features(d);ep=episodes(d)
    dec=rows(OUT/(d+'_decisions.csv'))
    pred=[]
    with np.load(bundle(d,'agent')) as f:own=f['pred']
    for j,r in enumerate(ep):
        z=experts(blocks,np.array(r['local']),np.array(r['labels']),None)
        w=np.array([[float(rr[m]) for m in EXPERTS] for rr in dec if int(rr['shot'])==r['shot']])
        p=np.stack([(z@a).argmax(1) for a in w]).astype(np.uint8)
        assert np.array_equal(p[r['seed']],own[j])
        pred.append(p)
    np.savez_compressed(bundle(d,'swapped'),pred=np.array(pred))
def score():
    values=[];summary=[]
    for d,c in CL.items():
        with np.load(target(d)) as f:y=f['test_labels'].reshape(-1)
        with np.load(bundle(d,'swapped')) as f:p=f['pred']
        for j,r in enumerate(episodes(d)):
            for other in range(10):
                m,_=metrics(y,p[j,other],c)
                values.append(dict(dataset=d,shot=r['shot'],seed=r['seed'],weights_from_seed=other,**m))
        for k in SHOTS:
            mat=np.array([r['ba'] for r in values if r['dataset']==d and r['shot']==k]).reshape(10,10)
            diag=np.diag(mat)
            other=(mat.sum(1)-diag)/9
            orig=next(r for r in rows(OUT/'summary.csv') if r['dataset']==d and int(r['shot'])==k and r['method']=='agent')
            assert np.isclose(diag.mean(),float(orig['ba']))
            summary.append(dict(dataset=d,shot=k,own=diag.mean(),other=other.mean(),delta=(diag-other).mean(),positive=int((diag>other).sum())))
    save(OUT/'swap_trials.csv',values);save(OUT/'swap_summary.csv',summary)
    print([(v['dataset'],v['shot'],round(float(v['delta']),3)) for v in summary])
if __name__=='__main__':
    dump(OUT/'swap_design.json',dict(status='Exploratory after main evaluation. All 9 alternative weight vectors at the same task and budget are evaluated separately. Their accuracies are averaged. Draws overlap and share the test data. Other-draw labels cost extra. No inference of equivalence.',main=sha(OUT/'summary.csv'),code=sha(__file__)))
    with threadpool_limits(limits=6):
        for d in CL:replay(d)
        score()
