"""Execute an archived Qwen choice straight from RGB without any image encoder.
Run with --check to compare independently against the counterfactual bank.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import itertools
import numpy as np
from five_protocol import target, CL, read_selected_images, save
from scale_plan import ROOT, OUT, TOOLS, read, write, digest
from pixel_tools import extract, TOOLS as FUNCTIONS
from threadpoolctl import threadpool_limits

def normal(a):
    return a/np.maximum(1.e-9,np.linalg.norm(a,axis=1,keepdims=True))

def run(ds,sizes,draw,check):
    tasks=[t for t in read(OUT/'design.json')['tasks']
           if t['dataset']==ds and (draw is None or draw==t['draw'])]
    if not tasks:raise ValueError('No training group matches requested index')
    records=read(ROOT/'results'/'pair_features'/f'{ds}_support.json')
    plans=[]
    for t,size in itertools.product(tasks,sizes):
        record=read(OUT/size/(t['name']+'.json'))
        assert all(t[k]==record[k] for k in t)
        codes=tuple(TOOLS.index(x) for x in record['tools'])
        assert len(set(codes))==len(codes)==3 and codes==tuple(sorted(codes))
        plans.append((t,size,codes))
    ids=np.unique([i for t in tasks for i in records[t['draw']]['ids']])
    with np.load(target(ds)) as f:
        x=read_selected_images(f,ids,128)
        labels=f['train_labels'].ravel()[ids].astype(int)
        test=f['test_images']
    needed=sorted({k for t,size,codes in plans for k in codes})
    # Shared execution across trials. For a single plan only its three tools run.
    vals=extract(np.concatenate((x,test)),[FUNCTIONS[k] for k in needed])
    feats={k:normal(vals.pop(FUNCTIONS[k])) for k in needed}
    results=[]
    for t,size,codes in plans:
        train=records[t['draw']]['ids']
        assert set(t['example_ids'])<=set(train)
        local=np.searchsorted(ids,train)
        assert np.all(np.bincount(labels[local])==5)
        blocks=[]
        for k in codes:
            x=feats[k]
            block=normal(x-x[local].mean(0))
            blocks.append((block[local],block[len(ids):]))
        kernel=sum((a@a.T)/3 for a,b in blocks)
        query=sum((b@a.T)/3 for a,b in blocks)
        w=np.linalg.solve(kernel+.30*np.eye(len(train)),np.eye(CL[ds])[labels[local]])
        results.append((query@w).argmax(1).astype('u1'))
    dest=OUT/'raw_direct'
    dest.mkdir(parents=True,exist_ok=True)
    name=f"{ds}_{'_'.join(sizes)}_{'all' if draw is None else draw}"
    path=dest/(name+'.npz')
    np.savez_compressed(path,pred=results,draws=[p[0]['draw'] for p in plans],sizes=[p[1] for p in plans])
    # The optional audit only opens the cached predictions after all inference is complete.
    if check:
        triplets=list(itertools.combinations(range(6),3))
        with np.load(OUT/f'{ds}_bank.npz') as f:
            draws=list(f['draws'])
            direct=f['direct']
        for pred,(t,size,codes) in zip(results,plans,strict=True):
            expected=direct[draws.index(t['draw']),triplets.index(codes)]
            np.testing.assert_array_equal(pred,expected,err_msg=f"{size} {t['name']}")
    report=dict(dataset=ds,sizes=sizes,groups=len(tasks),predictions=int(np.size(results)),
                check=check,script=digest(__file__),pred_file=digest(path))
    write(dest/(name+'.json'),report)
    print(name,len(tasks),'groups',np.size(results),'predictions','verified' if check else 'saved',flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--sizes',nargs='+',default=['2b','35b'])
    cli.add_argument('--dataset',choices=list(CL))
    cli.add_argument('--draw',type=int)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    with threadpool_limits(limits=4):
        for ds in ([args.dataset] if args.dataset else CL):
            run(ds,args.sizes,args.draw,args.check)
