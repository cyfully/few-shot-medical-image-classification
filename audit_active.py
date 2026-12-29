"""Verify the label ledger, blind replay, metrics and pairing. No training or new label acquisition."""
import csv,json
import numpy as np
from scipy.stats import t
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from active_pool import *
from active_evaluate import write_csv,episodes

def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))

def check_design():
    design=json.loads((OUT/'evaluation_design.json').read_text())
    for item,h in design['hashes'].items():
        assert digest(item)==h
    assert digest('active_pool.py')==design['acquisition_sha256']

def verify_sampling(ds):
    with np.load(CACHE/f"{ds}.npz") as cache:
        z=cache['z']; ids=cache['ids'];typ=cache['typ']
        clusters={int(b):[np.array(v,dtype=int) for v in groups] for b,groups in json.loads(str(cache['clusters'])).items()}
    obj=json.loads((OUT/f"{ds}_queries.json").read_text(encoding='utf-8'))
    assert np.array_equal(ids,obj['train_ids'])
    with np.load(f"data/{ds}_128.npz") as f:
        y=f["train_labels"].ravel()[ids]
    C=CLASSES[ds]
    sequences=set()
    for rec in obj["records"]:
        seed=rec['seed'];name=rec['policy']
        assert (name,seed) not in sequences
        sequences.add((name,seed))
        initial=np.random.default_rng(seed).choice(len(ids),2*C,replace=False)
        # Replay receives only answers recorded in that particular rollout.
        # It has no access to the other training labels.
        stream=iter(rec['rounds'])
        def pay(idx):
            recorded=next(stream)
            assert idx.tolist()==recorded["positions"]
            return np.array(recorded["labels"])
        rebuilt=rollout(name,seed,initial,z,typ,clusters,C,pay)
        assert rec==rebuilt
        seen=[]
        for step,r in zip(STAGES,rec["rounds"],strict=True):
            assert np.array_equal(y[r["positions"]],r["labels"])
            seen+=r["positions"]
            assert len(seen)==len(set(seen))==step*C==r['budget']
            assert np.array_equal(np.bincount(y[seen],minlength=C),r["counts"])
    assert sequences==set((name,seed) for name in POLICIES for seed in SEEDS)
    print(ds,len(sequences),'blind policy replays verified',flush=True)
    return len(sequences)

def verify_metrics(ds):
    with np.load(f"data/{ds}_128.npz") as src:
        y={p:src[p+"_labels"].ravel() for p in ('val','test')}
    with np.load(OUT/f'{ds}_predictions.npz') as f:
        predictions=f['predictions'];nval=int(f['nval'])
    order=json.loads((OUT/f"{ds}_order.json").read_text(encoding="utf-8"))
    assert order==[a for a,b,c in episodes(ds)]
    table={(int(r["seed"]),r["policy"],int(r["budget"]),r["split"]):r for r in read('trials.csv') if r['dataset']==ds}
    assert len(table)==len(order)*2
    for j,r in enumerate(order):
        for split,z in (("val",predictions[j,:nval]),("test",predictions[j,nval:])):
            a=table[r['seed'],r['policy'],r['budget'],split]
            true=y[split]
            assert np.allclose([float(a["acc"]),float(a["ba"]),float(a["f1"])],100*np.array(
              [accuracy_score(true,z),balanced_accuracy_score(true,z),f1_score(true,z,average='macro')]),atol=1e-8,rtol=0.)
    for r in read('paired.csv'):
        if r['dataset']!=ds:continue
        def arr(name):
            return np.array([float(table[seed,name,int(r["budget"]),r["split"]]['acc']) for seed in SEEDS])
        d=arr(AGENT)-arr(r["reference"])
        e=t.ppf(.975,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d))
        assert np.allclose([d.mean(),d.mean()-e,d.mean()+e],[float(r[i]) for i in ('delta','lo','hi')])
        assert int(r['wins'])==int((d>0).sum())
    return len(table)

if __name__=="__main__":
    check_design()
    with threadpool_limits(limits=3):
        runs=sum(verify_sampling(ds) for ds in CLASSES)
        n=sum(verify_metrics(ds) for ds in CLASSES)
    stats=dict(blind_replays=runs,batches=runs*len(STAGES),evaluations=n,metrics=n*3,paired_intervals=len(read('paired.csv')))
    (OUT/"verification.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(stats)

