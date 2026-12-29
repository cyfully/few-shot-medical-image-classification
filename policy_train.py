"""Finite-horizon fitted Q iteration, trained from archived source-task training labels only.

Run this module before policy_acquire.py. No validation/test data or target-task
rewards are used. The source for deployment on Blood is Path and vice versa.
"""
from pathlib import Path
import json, csv
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import active_pool as ap

OUT=Path('results/learned_policy')
DATASETS=tuple(ap.CLASSES)
SOURCE={DATASETS[0]:DATASETS[1],DATASETS[1]:DATASETS[0]}
ACTIONS=(ap.AGENT,ap.ABLATION,'Margin','BADGE')
METHODS=('Random','Rule','Uniform switch','Learned Q')
TRAIN=(2,3,5,7,9,11,13)
TEST=ap.STAGES
MAIN=ap.SEEDS
FRESH=tuple(range(80101,80181))
SEED=96241
EPISODES=300
GAMMA=.80
STATE=('remaining_rounds','covered','count_cv','singleton_or_missing','minimum_over_mean',
       'mean_margin','small_margin','mean_nearest_distance','upper_nearest_distance')
def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def read(name):
    return json.loads((OUT/name).read_text(encoding='utf8'))
def save_rows(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def get_rows(name):
    with (OUT/name).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def cached(ds):
    with np.load(ap.CACHE/f'{ds}.npz') as f:
        return f['ids'],np.ascontiguousarray(f['z']),f['typ']
def archive(ds):
    obj=json.loads((ap.OUT/f'{ds}_queries.json').read_text(encoding='utf-8'))
    # The first 200 distinct paid positions from previously recorded Random draws.
    labels={}
    for rec in obj['records']:
        if rec['policy']!='Random':continue
        for rnd in rec['rounds']:
            for i,a in zip(rnd['positions'],rnd['labels'],strict=True):
                labels.setdefault(i,a)
                if len(labels)==200:
                    return np.array(list(labels)), np.array(list(labels.values()))
    raise RuntimeError('need 200 source labels')

def observe(z,paid,known,c,round_id):
    # Everything here is computable at proposal time. No hidden labels in state.
    remain=np.ones(len(z),dtype=bool);remain[paid]=False
    counts=np.bincount(known,minlength=c)
    probs=ap.probabilities(z,paid,known,c)[remain]
    top=np.sort(probs,axis=1)
    gap=top[:,-1]-top[:,-2]
    d=1-(z[remain]@z[paid].T).max(1)
    return np.array([(6-round_id)/6,(counts>0).mean(),counts.std()/counts.mean(),
        (counts<=1).mean(),counts.min()/counts.mean(),gap.mean(),np.quantile(gap,.15),
        d.mean(),np.quantile(d,.85)],dtype=float)

def propose(a,z,typ,ix,known,c,n,seed,t):
    rng=np.random.default_rng(np.random.SeedSequence([seed,t,197]))
    return ap.choose(ACTIONS[a],z,typ,None,ix,known,c,n,rng)

def objective(q,truth,u,y,c):
    # Source-only surrogate for quick trials. Ridge predictions on a disjoint
    # reward fold in the cached 128-D embedding. Smooth tie-breaker, in points.
    labels=np.eye(c,dtype='f')[y]
    proj=np.linalg.solve(u@u.T+.5*np.eye(len(u),dtype='f'),labels)
    p=softmax(12*((q@u.T)@proj),axis=1)
    hit=(p.argmax(1)==truth).mean()
    return 100*(.70*hit+.30*p[np.arange(len(q)),truth].mean())

def simulate(ds,episodes):
    c=ap.CLASSES[ds];ids,z,typ=cached(ds);pos,y=archive(ds)
    assert len(pos)==200 and len(set(pos))==200
    order=np.random.default_rng(SEED).permutation(len(pos))
    write(ds+'_source.json',dict(train_ids=ids[pos].tolist(),positions=pos.tolist(),
        labels=y.tolist(),folds=order.reshape(5,40).tolist()))
    states=[];rewards=[];successors=[];terminal=[];action_log=[];initial=[]
    for ep in range(episodes):
        # Rotate the reward fold. In a particular episode no reward image
        # can enter the candidate set, model fit or acquired set.
        split=ep%5
        jq=order.reshape(5,40)[split]
        js=np.setdiff1d(np.arange(len(pos)),jq)
        zz=z[pos[js]];tt=typ[pos[js]];lab=y[js]
        query=z[pos[jq]];truth=y[jq]
        seed=SEED+ep+11
        rng=np.random.default_rng(seed)
        ix=rng.choice(len(js),TRAIN[0]*c,replace=False)
        current=objective(query,truth,zz[ix],lab[ix],c)
        initial.append(current)
        for t,stage in enumerate(TRAIN[1:]):
            state=observe(zz,ix,lab[ix],c,t)
            # Explore every candidate action in the simulator; carry one
            # uniformly sampled branch to the next decision.
            values=[];nxt=[];branches=[]
            for a in range(len(ACTIONS)):
                take=propose(a,zz,tt,ix,lab[ix],c,stage*c-len(ix),seed,t)
                new=np.r_[ix,take]
                assert len(new)==len(set(new))==stage*c
                values.append(objective(query,truth,zz[new],lab[new],c))
                nxt.append(observe(zz,new,lab[new],c,t+1) if t<5 else np.zeros(len(STATE)))
                branches.append(new)
            act=int(rng.integers(len(ACTIONS)))
            states.append(state);rewards.append(np.array(values)-current)
            successors.append(nxt);terminal.append(t==5);action_log.append(act)
            ix=branches[act];current=values[act]
        if (ep+1)%100==0:print(ds,'source episodes',ep+1,flush=True)
    memory=dict(s=np.array(states),r=np.array(rewards),next_s=np.array(successors),
        done=np.array(terminal),a=np.array(action_log),initial=np.array(initial))
    np.savez_compressed(OUT/f'{ds}_memory.npz',**memory)
    return memory

def forward(x,w):
    h=np.tanh(x@w['w1']+w['b1'])
    return h,h@w['w2']+w['b2']
def q_values(s,model):
    return forward(np.clip((s-model['mean'])/model['scale'],-2.5,2.5),model)[1]*10
def load_model(source):
    with np.load(OUT/f'{source}_q.npz') as f:return {k:f[k] for k in f.files}
def train(memory):
    states=memory['s'];n=len(states);h=16
    mean=states.mean(0);scale=np.maximum(states.std(0),.06)
    x=np.clip((states-mean)/scale,-2.5,2.5)
    xx=np.clip((memory['next_s']-mean)/scale,-2.5,2.5)
    rng=np.random.default_rng(SEED)
    w=dict(w1=rng.normal(0,.19,(x.shape[1],h)),b1=np.zeros(h),
           w2=rng.normal(0,.045,(h,len(ACTIONS))),b2=np.zeros(len(ACTIONS)))
    logs=[]
    for sweep in range(1,7):
        # Frozen Bellman targets for this sweep. The first sweep has zero bootstrap.
        future=forward(xx,w)[1].max(-1) if sweep>1 else np.zeros_like(memory['r'])
        target=memory['r']/10+GAMMA*(~memory['done'])[:,None]*future
        mu={k:np.zeros_like(v) for k,v in w.items()}
        v2={k:np.zeros_like(v) for k,v in w.items()}
        before=np.mean((forward(x,w)[1]-target)**2);step=0
        for epoch in range(40):
            perm=rng.permutation(n)
            for start in range(0,n,128):
                sl=perm[start:start+128];z=x[sl]
                hidden,est=forward(z,w);error=est-target[sl]
                grad=2*error/error.size
                dh=(grad@w['w2'].T)*(1-hidden**2)
                grads=dict(w2=hidden.T@grad,b2=grad.sum(0),w1=z.T@dh,b1=dh.sum(0))
                step+=1
                for k,g in grads.items():
                    mu[k]=.9*mu[k]+.1*g
                    v2[k]=.999*v2[k]+.001*g*g
                    w[k]-=(.004 if epoch<28 else .001)*(mu[k]/(1-.9**step))/(np.sqrt(v2[k]/(1-.999**step))+1e-8)
        out=forward(x,w)[1]
        assert np.isfinite(out).all()
        logs.append(dict(sweep=sweep,train_mse_before=before,train_mse_after=np.mean((out-target)**2),
            **{f'action_{j}':int((out.argmax(1)==j).sum()) for j in range(len(ACTIONS))}))
    return dict(**w,mean=mean,scale=scale),logs

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    files=['policy_train.py','active_pool.py','graph_study.py','active_evaluate.py','routing_study.py',
           *[(ap.CACHE/f'{d}.npz').as_posix() for d in DATASETS],
           *[(ap.OUT/f'{d}_queries.json').as_posix() for d in DATASETS]]
    spec=dict(source_for_target=SOURCE,source_labels=200,episodes=EPISODES,training=TRAIN,deployment=TEST,
          reward='100*(.7*accuracy+.3*mean true-class probability) after minus before. 40 held-out training images per source episode.',
          source_proxy='ridge on cached source training embeddings only',discount=GAMMA,states=STATE,actions=ACTIONS,
          methods=METHODS,primary='Paired official test accuracy difference Learned Q minus Rule at 5C, separately per dataset, on 80 fresh starts. Intervals are unadjusted, conditional on fixed images and learned weights.',
          secondary='Compare with Random and Uniform switch. Original 20 starts at all budgets for continuity. BA and macro F1 secondary.',
          original=MAIN,fresh=FRESH,hashes={f:ap.digest(f) for f in files})
    write('design.json',spec)
    with threadpool_limits(limits=1):
        for ds in DATASETS:
            memory=simulate(ds,EPISODES)
            model,curve=train(memory)
            np.savez(OUT/f'{ds}_q.npz',**model)
            save_rows(f'{ds}_learning.csv',curve)
            print(ds,curve[-1],flush=True)
    write('frozen.json',{f:ap.digest(OUT/f) for f in ['design.json',*[f'{d}_{ext}' for d in DATASETS for ext in ['q.npz','source.json','memory.npz','learning.csv']]]})

