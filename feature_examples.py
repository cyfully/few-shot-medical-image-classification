"""Descriptive nearest-neighbor check in the training pool and a fixed-prototype control."""
import numpy as np
from PIL import Image
from feature_study import ap,read,write,F,g,dump,threadpool_limits,BALANCED
from pathlib import Path
from routing_layout import ATLAS
from active_evaluate import paired
from scipy.stats import t
def nearest(z):
    out=[]
    for k in range(0,len(z),512):
        q=z[k:k+512]@z.T
        q[np.arange(len(q)),k+np.arange(len(q))]=-np.inf
        out.extend(q.argmax(1))
    return np.array(out)
def run():
    examples=[];agreement=[];summary=[];trials=[]
    for ds,c in ap.CLASSES.items():
        ids,x,_,qs,nv=ap.representations(ds,True)
        q=qs[nv:]
        with np.load(ap.paths(ds)[0]) as f: cut=f['train_cls'].shape[-1]*3
        with np.load('data/'+ds+'_128.npz') as f:
            y=f['train_labels'].ravel()[ids]
            test=f['test_labels'].ravel()
        nns=[nearest(g.norm(np.ascontiguousarray(x[:,:cut]))),nearest(x)]
        for j,z in enumerate(nns):
            for l in range(-1,c):
                subset=np.arange(len(y)) if l<0 else np.flatnonzero(y==l)
                agreement.append(dict(dataset=ds,feature=['DINOv2-S','Fusion'][j],label=l,n=len(subset),
                     same_pct=100*(y[z[subset]]==y[subset]).mean()))
        target=6 if c==9 else 5
        # Illustrative examples only: first case of the indicated class where the NN changes from incorrect to correct.
        candidates=np.flatnonzero((y==target)&(y[nns[0]]!=y)&(y[nns[1]]==y))
        if not len(candidates):candidates=np.flatnonzero((y[nns[0]]!=y)&(y[nns[1]]==y))
        i=candidates[ids[candidates].argmin()]
        chosen=[i,nns[0][i],nns[1][i]]
        with np.load('data/'+ds+'_128.npz') as f:raw=f['train_images']
        for j,k in enumerate(chosen):
            name=F/f'{ds}_{j}.png'
            Image.fromarray(raw[ids[k]]).save(name)
            examples.append(dict(dataset=ds,role=['anchor','generic','fused'][j],train_id=ids[k],name=ATLAS[ds][int(y[k])][1],file=name.as_posix()))
        del raw
        index={int(idx):i for i,idx in enumerate(ids)}
        predictions=[];order=[]
        for r in read(ds+'_support.json'):
            if r['policy']!='Balanced':continue
            support=[index[idx] for idx in r['train_ids']]
            centers=np.stack([x[np.array(support)[y[support]==j]].mean(0) for j in range(c)])
            pred=(2*q@centers.T-(centers**2).sum(1)).argmax(1).astype('uint8')
            predictions.append(pred)
            order.append(dict(seed=r['seed'],budget=r['budget']))
            trials.append(dict(dataset=ds,seed=r['seed'],budget=r['budget'],acc=100*(test==pred).mean(),ba=g.ba(test,pred)))
        dump(ds+'_prototype_order.json',order)
        np.savez_compressed(F/f'{ds}_prototype.npz',predictions=np.stack(predictions))
        for b in ap.BUDGETS:
            rows=[r for r in trials if r['dataset']==ds and r['budget']==c*b]
            assert tuple(v['seed'] for v in rows)==BALANCED
            summary.append(dict(dataset=ds,budget=b*c,acc=np.mean([r['acc'] for r in rows]),ba=np.mean([r['ba'] for r in rows])))
    for f,rows in [('examples',examples),('neighbors',agreement),('prototype_summary',summary),('prototype_trials',trials)]:
        write(f+'.csv',rows)
    print(examples)
    print([r for r in agreement if r['label']==-1],summary)
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
