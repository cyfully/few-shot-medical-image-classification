"""Check labels, predictions and tables independently of the fitted classifiers."""
from feature_study import F,ap,read,dump,BALANCED,FEATS,write
import numpy as np
import json,csv
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from scipy.stats import t
from pathlib import Path
def records(name):
    with (F/name).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def verify():
    for f,h in read('design.json')['hashes'].items():assert ap.digest(f)==h,f
    batches=overlap=n=ng=0
    tab={(r['dataset'],r['feature'],r['policy'],int(r['seed']),int(r['budget'])):r for r in records('trials.csv')}
    assert len(tab)==840
    for ds,c in ap.CLASSES.items():
        ids=ap.pool_rows(ds)[0]
        with np.load(f'data/{ds}_128.npz') as raw:
            true=raw['test_labels'].ravel(); lab=raw['train_labels'].ravel()
        assert len(ids)==len(set(ids))
        old=json.loads((ap.OUT/f'{ds}_queries.json').read_text())
        assert old['train_ids']==ids.tolist()
        original={(r['policy'],r['seed']):r['rounds'] for r in old['records']}
        for r in read(ds+'_support.json'):
            b=r['budget'];q=r['train_ids'];s=r['seed']
            assert len(q)==len(set(q))==b and np.isin(q,ids).all()
            if r['policy']=='Balanced':
                assert np.all(np.bincount(lab[q],minlength=c)==b//c)
                rng=np.random.default_rng(s)
                rebuilt=np.concatenate([rng.choice(ids[lab[ids]==i],20,replace=False)[:b//c] for i in range(c)])
                assert np.array_equal(q,rebuilt)
            else:
                rounds=original[r['policy'],s]
                assert q==[int(ids[i]) for h in rounds if h['budget']<=b for i in h['positions']]
            batches+=1
        with np.load(ap.OUT/f'{ds}_predictions.npz') as raw:prev=raw['predictions'][:,int(raw['nval']):]
        old={(v['seed'],v['policy'],v['budget']):a for v,a in zip(json.loads((ap.OUT/f'{ds}_order.json').read_text()),prev)}
        for r,v in zip(read(ds+'_order.json'),np.load(F/f'{ds}_predictions.npz')['predictions'],strict=True):
            a=tab[ds,r['feature'],r['policy'],r['seed'],r['budget']]
            if r['feature']=='Fusion' and r['policy']!='Balanced':
                assert np.array_equal(v,old[r['seed'],r['policy'],r['budget']])
                overlap+=len(v)
            scores=np.array([accuracy_score(true,v),balanced_accuracy_score(true,v),f1_score(true,v,average='macro')])*100
            assert np.allclose([float(a[k]) for k in ['acc','ba','macro_f1']],scores,rtol=0,atol=1e-8)
            n+=1
        proto={(int(r['seed']),int(r['budget'])):r for r in records('prototype_trials.csv') if r['dataset']==ds}
        for r,v in zip(read(ds+'_prototype_order.json'),np.load(F/f'{ds}_prototype.npz')['predictions'],strict=True):
            a=proto[r['seed'],r['budget']]
            assert np.allclose([float(a['acc']),float(a['ba'])],100*np.array([accuracy_score(true,v),balanced_accuracy_score(true,v)]))
            ng+=1
        for row in records('prototype_summary.csv'):
            if row['dataset']==ds:
                assert np.isclose(float(row['ba']),np.mean([float(proto[s,int(row['budget'])]['ba']) for s in BALANCED]))
        for row in records('examples.csv'):
            if row['dataset']==ds:assert Path(row['file']).exists() and int(row['train_id']) in ids
    def array(r,feat,m,metric):
        return np.array([float(tab[r['dataset'],feat,m,seed,int(r['budget'])][metric]) for seed in (BALANCED if m=='Balanced' else ap.SEEDS)])
    for r in records('summary.csv'):
        for key in ('acc','ba','macro_f1'):
            assert np.isclose(array(r,r['feature'],r['policy'],key).mean(),float(r[key]))
    for r in records('contrasts.csv'):
        v=array(r,'Fusion',r['policy'],r['metric'])-array(r,r['base_feature'],r['base_policy'],r['metric'])
        hw=t.ppf(.975,19)*v.std(ddof=1)/np.sqrt(20)
        assert np.allclose([v.mean(),v.mean()-hw,v.mean()+hw],[float(r[k]) for k in ('delta','lo','hi')])
    assert n==840 and ng==120 and batches==360
    audit=dict(support_checks=batches,feature_runs=n,prototype_runs=ng,metrics=3*n+2*ng,
      identical_predictions=overlap,paired_intervals=len(records('contrasts.csv')))
    dump('verification.json',audit)
    print(audit)
if __name__=='__main__':
    verify()
