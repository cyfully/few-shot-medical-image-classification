"""Verify same-prefix selection, requested labels, fresh starts, metrics and image provenance."""
import csv,json
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits
from coverage_guard import DS,C,OUT,MODES,TEST,ORIG,EXTRA,ap,read,dump,cache,rollout,write_csv,missing

def table(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def audit():
    design=read('design.json')
    for f,h in {**design['hashes'],**read('scoring.json')}.items():
        assert ap.digest(f)==h, f
    assert tuple(design['prediction_seeds'])==TEST==ORIG+EXTRA[:200]
    assert len(set(ORIG+EXTRA))==1020 and len(EXTRA)==1000
    ids,z,typ=cache()
    ledger=read('trajectories.json')
    assert list(ids)==ledger['train_ids']
    with np.load('data/pathmnist_128.npz') as src:
        y=src['train_labels'].ravel()[ids]; test=src['test_labels'].ravel().astype(int)
    orig=json.loads((ap.OUT/f'{DS}_queries.json').read_text(encoding='utf-8'))
    assert ledger['train_ids']==orig['train_ids']
    prev={(r['seed'],r['policy']):r['rounds'][:3] for r in orig['records']}
    rec={(r['seed'],r['policy']):r for r in ledger['records']}
    assert len(rec)==len(ledger['records'])==1020*4
    summary=Counter()
    rows=table('coverage.csv')
    coverage={(int(v['seed']),v['policy']):v for v in rows}
    assert len(rows)==len(coverage)==len(rec)
    for seed in ORIG+EXTRA:
        for i,name in enumerate(MODES):
            r=rec[seed,name]
            key=MODES[i//2*2]
            base=rec[seed,key]
            rounds=r['rounds'];known=[]
            assert rounds[0]==rec[seed,'Random']['rounds'][0]
            assert rounds[:2]==base['rounds'][:2]
            if seed in ORIG and i%2==0: assert rounds==prev[seed,name]
            trigger=i%2==1 and 0 in rounds[1]['counts']
            assert r['triggered']==trigger
            if not trigger:assert rounds==base['rounds']
            iterator=iter(rounds)
            def pay(proposal):
                a=next(iterator)
                assert a['positions']==proposal.tolist()
                return np.asarray(a['labels'])
            trial=rollout(seed,key,bool(i%2),z,typ,pay)
            assert dict(**trial,policy=name)==r
            for b,stage in zip((18,27,45),rounds,strict=True):
                idx=stage['positions']
                assert np.array_equal(y[idx],stage['labels'])
                known+=idx
                assert len(known)==len(set(known))==b
                assert np.bincount(y[known],minlength=C).tolist()==stage['counts']
            absent=[k for k in range(C) if k not in y[known]]
            assert r['missing']==absent
            assert r['status']==('incomplete_coverage' if absent else 'all_observed')
            line=coverage[seed,name]
            assert int(line['covered45'])==9-len(absent)
            assert int(line['mucosa45'])==int(np.sum(y[known]==6))
            assert line['status']==r['status'] and int(line['intervened'])==int(trigger)
            group='original' if seed in ORIG else 'additional'
            for event,cond in [('missing_any',bool(absent)),('missing_mucosa',6 in absent),('trigger',trigger),('missing_any27',0 in rounds[1]['counts']),('missing_mucosa27',not rounds[1]['counts'][6])]:
                if cond:summary[group,name,event]+=1
    write_csv('coverage_summary.csv',[dict(group=group,policy=p,n=n,**{k:summary[group,p,k] for k in ('missing_any27','missing_mucosa27','trigger','missing_any','missing_mucosa')}) for group,n in [('original',20),('additional',1000)] for p in MODES])
    print('4080 trajectories, 12240 batches replayed; all indices, labels and prefixes checked.',flush=True)
    old=json.loads((ap.OUT/'pathmnist_order.json').read_text())
    with np.load(ap.OUT/'pathmnist_predictions.npz') as f:oldpred=f['predictions'][:,int(f['nval']):]
    oldtest={(r['seed'],r['policy']):a for r,a in zip(old,oldpred) if r['budget']==45}
    pred=np.load(OUT/'predictions.npz')['predictions']
    order=read('order.json')
    rows=table('trials.csv')
    assert len(rows)==len(order)==4*len(TEST)
    assert {(int(r['seed']),r['policy']) for r in rows}=={(s,p) for s in TEST for p in MODES}
    values={}
    for a,r in zip(order,rows,strict=True):
        s,p=a['seed'],a['policy']
        assert int(r['seed'])==s and r['policy']==p and int(r['row'])==a['row']
        z=pred[a['row']]
        if (s,p) in oldtest:assert np.array_equal(z,oldtest[s,p])
        cm=np.bincount(test*C+z,minlength=C*C).reshape(C,C)
        ms=dict(acc=100*np.trace(cm)/cm.sum(),ba=100*(cm.diagonal()/cm.sum(1)).mean(),
            recall=100*cm[6,6]/cm[6].sum(),correct_mucosa=cm[6,6],mucosa_as_tumor=cm[6,8])
        for k,v in ms.items():
            assert abs(float(r[k])-v)<1e-8
            values[s,p,k]=v
    for r in table('contrasts.csv'):
        draws=ORIG if r['group']=='original' else EXTRA[:200]
        v=np.array([values[s,r['method'],r['metric']]-values[s,r['reference'],r['metric']] for s in draws])
        h=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        assert np.allclose([v.mean(),v.mean()-h,v.mean()+h],[float(r[k]) for k in ('delta','lo','hi')],atol=1e-9)
    for r in table('summary.csv'):
        draws=ORIG if r['group']=='original' else EXTRA[:200]
        for k in ['acc','ba','recall','correct_mucosa']:
            assert abs(np.mean([values[s,r['policy'],k] for s in draws])-float(r[k]))<1e-8
    verified=dict(trajectories=len(rec),batches=3*len(rec),evaluations=len(rows),paired_intervals=len(table('contrasts.csv')),
            original_predictions_checked=40*7180,all_original_predictions_identical=True)
    dump('verification.json',verified)
    print(verified)
    assert missing(np.array([0,0,1,3]),4)==[2] and missing(np.arange(9),9)==[]
    assert rec[41003,'Random']['missing']==[6]
    assert not rec[41003,MODES[1]]['missing']
    case=rec[41003,MODES[1]]['rounds'][2]
    which=[int(ids[i]) for i,k in zip(case['positions'],case['labels']) if k==6]
    assert which==[5370,15047]
    with np.load('data/pathmnist_128.npz') as src:
        x=src['train_images']
        for idx in which: Image.fromarray(x[idx]).save(OUT/f'train_{idx}.png')

if __name__=='__main__':
    with threadpool_limits(limits=3):audit()
