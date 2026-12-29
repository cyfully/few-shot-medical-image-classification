"""PathMNIST 45-label study. Simulate policies without passing hidden labels to selectors."""
from pathlib import Path
import csv, json, itertools
import numpy as np
from threadpoolctl import threadpool_limits
import active_pool as ap

DS='pathmnist'
C=ap.CLASSES[DS]
BUDGETS=(2*C,3*C,5*C)
OUT=Path('results/coverage_guard')
ORIG=tuple(ap.SEEDS)
EXTRA=tuple(range(52000,62000,10))
TEST=ORIG+EXTRA[:200]
MODES=('Random','Random + guard',ap.AGENT,'Agent + guard')
CACHE=ap.CACHE/'pathmnist.npz'

def write_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')),encoding='utf-8')

def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))

def missing(labels,classes):
    return np.flatnonzero(np.bincount(labels,minlength=classes)==0).tolist()

def last_batch(base,guard,z,typ,paid,observed,classes,n,rng):
    """Use greedy coverage when the paid sample still lacks any class. No class ID is privileged."""
    if len(paid)!=len(observed) or len(set(paid))!=len(paid):
        raise ValueError('Need exactly one label per acquired image.')
    if n<=0 or n>len(z)-len(paid):
        raise ValueError('Invalid remaining budget.')
    use_coverage=guard and bool(missing(observed,classes))
    rule=ap.ABLATION if use_coverage else base
    # Updates minimum distance after each choice, gets no feedback inside the batch.
    return ap.choose(rule,z,typ,None,paid,observed,classes,n,rng),use_coverage

def rollout(seed,base,guard,z,typ,annotate):
    if base not in ('Random',ap.AGENT):
        raise ValueError(base)
    query=np.random.default_rng(seed).choice(len(z),BUDGETS[0],replace=False)
    rng=np.random.default_rng(seed+445)
    hist=[]
    paid=np.array([],dtype=int)
    known=np.array([],dtype=int)
    for i,b in enumerate(BUDGETS):
        if i==1:
            query=ap.choose(base,z,typ,None,paid,known,C,b-len(paid),rng)
        elif i==2:
            query,used=last_batch(base,guard,z,typ,paid,known,C,b-len(paid),rng)
        assert len(query)+len(paid)==b
        assert len(set(query))==len(query) and not set(query).intersection(paid)
        ids=query.tolist()
        answers=annotate(query)
        assert ids==query.tolist() and len(answers)==len(query)
        paid=np.r_[paid,query];known=np.r_[known,answers]
        hist.append(dict(positions=ids,labels=answers.tolist(),counts=np.bincount(known,minlength=C).tolist(),budget=b))
    left=missing(known,C)
    return dict(seed=seed,base=base,guard=guard,triggered=used,rounds=hist,missing=left,
                status='incomplete_coverage' if left else 'all_observed')

def cache():
    with np.load(CACHE) as f:
        return f['ids'],np.ascontiguousarray(f['z']),f['typ']

def acquire():
    ids,z,typ=cache()
    # This vector is used only by the annotation simulator.
    with np.load("data/pathmnist_128.npz") as src:
        labels=src['train_labels'].ravel()[ids]
    history=[];summary=[]
    for j,seed in enumerate(ORIG+EXTRA,1):
        for mode,(base,enabled) in zip(MODES,itertools.product(('Random',ap.AGENT),(False,True)),strict=True):
            oracle=ap.Oracle(labels,5*C)
            rec=rollout(seed,base,enabled,z,typ,oracle.query)
            rec['policy']=mode
            history.append(rec)
            h=rec['rounds'];before=h[1]['counts'];after=h[2]['counts']
            summary.append(dict(seed=seed,group='original' if seed in ORIG else 'additional',policy=mode,
                    covered27=C-before.count(0),mucosa27=before[6],intervened=int(rec['triggered']),
                    covered45=C-after.count(0),mucosa45=after[6],status=rec['status'],
                    missing45=' '.join(map(str,rec['missing']))))
        if j%200==0:print('completed starts',j,flush=True)
    dump('trajectories.json',dict(train_ids=ids.tolist(),records=history))
    write_csv('coverage.csv',summary)
    for group in ('original','additional'):
        for p in MODES:
            rows=[r for r in summary if r['policy']==p and r['group']==group]
            print(group,p,len(rows),'triggered,missing_any,missing_mucosa',sum(r['intervened'] for r in rows),
                   sum(r['covered45']<C for r in rows),sum(r['mucosa45']==0 for r in rows),flush=True)
    print([r for r in summary if r['seed']==41003],flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    dump('design.json',dict(original=ORIG,extra=EXTRA,prediction_seeds=TEST,budgets=BUDGETS,policies=MODES,
        primary='Any missing class and missing normal mucosa at 45 labels in 1000 additional starts. Compare each guarded policy with its unmodified base.',
        secondary='Original 20 starts and first 200 additional starts evaluated separately for test ACC and mucosa recall. No fresh test images.',
        rule='Identical through 27. If at least one class absent, use coverage-only for final 18 with no additional labels. Record any remaining absence at 45.',
        hashes={str(p):ap.digest(p) for p in ['coverage_guard.py','active_pool.py','active_evaluate.py','routing_study.py','graph_study.py',CACHE.as_posix()]}))
    with threadpool_limits(limits=3):
        acquire()

