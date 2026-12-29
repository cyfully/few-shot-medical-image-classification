"""Blind replay and paired score checks for the post hoc extension."""
import numpy as np
from threading import current_thread
from threadpoolctl import threadpool_limits
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from scipy.stats import t
import policy_train as pt
from policy_train import ap,OUT,TEST,MAIN,FRESH,SOURCE,METHODS,ACTIONS,DATASETS,read,write,save_rows,get_rows
import policy_extend as pe
import policy_acquire as pa

def audit():
    pa.locked()
    for p,h in read('extension_design.json')['hashes'].items():assert ap.digest(p)==h
    for f,h in read('extension_sealed.json').items():assert ap.digest(OUT/f)==h
    data={(r['dataset'],r['method'],int(r['budget']),int(r['seed'])):r for r in get_rows('extension_trials.csv')}
    assert len(data)==1280
    switches=[]
    for ds in DATASETS:
        ids,z,typ=pt.cached(ds)
        c=ap.CLASSES[ds]
        m=pt.load_model(SOURCE[ds])
        refs={(r['seed'],r['method']):r for r in read(ds+'_queries.json')['records']}
        with np.load('data/'+ds+'_128.npz') as f:
            tr=f['train_labels'].ravel()[ids];test=f['test_labels'].ravel()
        hist=read(ds+'_extended.json')
        assert {(r['seed'],r['method']) for r in hist}=={(s,a) for s in FRESH for a in METHODS}
        # Reproduce the full trajectory using the original primary acquisition code;
        # this change only selects the full schedule for all seeds in this process.
        prior=pa.MAIN
        try:
            pa.MAIN=MAIN+FRESH
            for r in hist:
                seed,mode=r['seed'],r['method']
                assert r['rounds'][:3]==refs[seed,mode]['rounds']
                steps=iter(r['rounds'])
                def oracle(take):
                    step=next(steps)
                    assert np.array_equal(take,step['positions'])
                    assert np.array_equal(tr[take],step['labels'])
                    return np.array(step['labels'])
                assert pa.play(mode,seed,z,typ,c,m,oracle)==r
        finally:pa.MAIN=prior
        eps,order=pe.inputs(ds)
        assert read(ds+'_extend_order.json')==order
        with np.load(OUT/f'{ds}_extend_predictions.npz') as f:pred=f['predictions']
        assert len(pred)==len(eps)
        for a in order:
            p=pred[a['row']]
            u=data[ds,a['method'],a['budget'],a['seed']]
            vals=100*np.array([accuracy_score(test,p),balanced_accuracy_score(test,p),f1_score(test,p,average='macro')])
            assert np.allclose(vals,[float(u[key]) for key in ('acc','ba','macro_f1')],atol=1e-8,rtol=0)
        for j in range(1,7):
            acts=[r['rounds'][j]['action'] for r in hist if r['method']==METHODS[-1]]
            switches.append(dict(dataset=ds,start=TEST[j-1]*c,end=TEST[j]*c,**{a:acts.count(k) for k,a in enumerate(ACTIONS)}))
    def seq(r,m,key='acc'):return np.array([float(data[r['dataset'],m,int(r['budget']),s][key]) for s in FRESH])
    for r in get_rows('extension_summary.csv'):
        for k in ('acc','ba','macro_f1'):
            assert np.isclose(seq(r,r['method'],k).mean(),float(r[k]))
    for r in get_rows('extension_paired.csv'):
        d=seq(r,METHODS[-1])-seq(r,r['reference'])
        h=d.std(ddof=1)*t.ppf(.975,79)/np.sqrt(80)
        assert np.allclose([d.mean(),d.mean()-h,d.mean()+h],[float(r[k]) for k in ['delta','low','high']])
        assert [int((d>0).sum()),int((d==0).sum()),int((d<0).sum())]==[int(r[k]) for k in ('wins','ties','losses')]
    save_rows('extension_actions.csv',switches)
    result=dict(exploratory=True,matched_prefixes=640,additional_batches=640*4,metrics=1280*3,intervals=12)
    write('extension_verification.json',result)
    print(result)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit()
