"""Paired attribution of a feature-fusion experiment. Does not request new model calls."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import itertools
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
import astra_report as a
from scale_eval import (raw_bank,encoder_bank,combine,similarity,classify,SUPPORT,read,TRIPLETS)
from scale_plan import TOOLS,OUT as SCALE,ROOT,write,digest
from five_protocol import save,target,rows
from five_score import paired

OUT=ROOT/'results'/'agent_gain'
OUT.mkdir(parents=True,exist_ok=True)
D=a.D
S=a.S
G=a.GPT
LABELS=dict(zip(S,['千问 2B','千问 35B','GPT-6.3 Astra']))
FIELD=(0,1,2)
ALL=tuple(range(6))
def stats(x):
    x=np.asarray(x,dtype=float).copy()
    x[abs(x)<1.e-9]=0
    return paired(x)
def val(y,p):
    # Equal weight per class. Includes no fitted threshold.
    return np.array([(p[y==c]==c).mean()*100 for c in np.unique(y)])
def summary(y,base,pred):
    good0=(base==y)
    good1=(pred==y)
    righted=int((~good0&good1).sum())
    broken=int((good0&~good1).sum())
    assert righted-broken==int(good1.sum())-int(good0.sum())
    return dict(n=len(y),corrected=righted,spoiled=broken,net=righted-broken,
                original_wrong=int((~good0).sum()),original_right=int(good0.sum()),
                still_wrong=int((~good0&~good1).sum()),unchanged_correct=int((good0&good1).sum()))
def evaluate(ds,tables):
    with np.load(target(ds)) as z:
        truth=z['test_labels'].ravel().astype(int)
    labels=a.classes[ds]
    with np.load(SCALE/f'{ds}_bank.npz') as z:
        draws=z['draws']
        expected=z['base']
        archive=z['hybrid']
        direct=z['direct']
    records=read(SUPPORT/f'{ds}_support.json')
    ids,y,groups=raw_bank(ds)
    enc=encoder_bank(ds,ids,y)
    test=slice(len(ids),None)
    assert len(draws)==15
    per=defaultdict(list)
    simple=defaultdict(list)
    baseline=[]
    pred_all=defaultdict(list)
    confusions=defaultdict(list)
    for row,i in enumerate(draws):
        task=records[i]
        assert task['shot']==5 and task['group']=='fresh'
        ix=np.searchsorted(ids,task['ids'])
        assert np.array_equal(ids[ix],task['ids']) and np.all(np.bincount(y[ix])==5)
        raw=[similarity(g,ix,test) for g in groups]
        general=combine([similarity(e,ix,test) for e in enc],[.45,.35,.20])
        base=classify(general,y[ix])
        np.testing.assert_array_equal(base,expected[row])
        v0=val(truth,base)
        baseline.append(v0)
        # Lower quartile uses only the original classifier's scores (no test labels).
        k,q=general
        w=np.linalg.solve(k+.30*np.eye(len(ix)),np.eye(len(labels))[y[ix]])
        z=q@w
        np.testing.assert_array_equal(z.argmax(1),base)
        top=np.partition(z,-2,axis=1)[:,-2:]
        gap=top[:,1]-top[:,0]
        quartiles=np.array_split(np.argsort(gap,kind='stable'),4)
        preds={():base}
        values={():v0}
        def calc(sub):
            key=tuple(sorted(sub))
            if key not in values:
                block=combine([raw[c] for c in key],[1/len(key)]*len(key))
                pred=classify(combine([general,block],[.60,.40]),y[ix])
                if len(key) in (3,6):
                    idx=TRIPLETS.index(key) if len(key)==3 else -1
                    np.testing.assert_array_equal(pred,archive[row,idx])
                preds[key]=pred
                values[key]=val(truth,pred)
            return values[key]
        for keys in [*TRIPLETS,ALL]:calc(keys)
        random=np.mean([values[k] for k in TRIPLETS],axis=0)
        for c in range(6):
            v=calc((c,))
            simple[c].append(v-v0)
            tables['individual_trials'].append(dict(dataset=ds,draw=i,tool=TOOLS[c],
                dino=v0.mean(),with_one=v.mean(),delta=(v-v0).mean()))
        controls=dict(field=values[FIELD],all=values[ALL],random=random)
        for key,v in controls.items():
            tables['control_trials'].append(dict(dataset=ds,draw=i,control=key,dino=v0.mean(),
                             score=v.mean(),delta=(v-v0).mean()))
        # Exploratory offline test of selective fusion. Match the exact query count
        # for the random baseline and use only the original classifier's margin.
        alternatives={s:TRIPLETS[a.tool_index(a.rec[ds,i,s])] for s in S}
        alternatives.update(field=FIELD,all=ALL)
        for name,keys in alternatives.items():
            p=preds[keys]
            full=values[keys].mean()
            for fraction in (25,50,75,100):
                query=np.concatenate(quartiles[:fraction//25])
                selective=base.copy()
                selective[query]=p[query]
                selected_ba=val(truth,selective).mean()
                random_ba=v0.mean()+len(query)/len(truth)*(full-v0.mean())
                if fraction==100:np.testing.assert_allclose(selected_ba,full)
                tables['gating_trials'].append(dict(dataset=ds,agent=name,draw=i,
                    fraction=fraction,count=len(query),total=len(truth),base=v0.mean(),
                    full=full,selective=selected_ba,random=random_ba,gain=selected_ba-v0.mean(),
                    advantage=selected_ba-random_ba))
        for s in S:
            plan=a.rec[ds,i,s]
            keys=TRIPLETS[a.tool_index(plan)]
            v=calc(keys)
            p=preds[keys]
            orig_direct=val(truth,direct[row,TRIPLETS.index(keys)])
            only=calc(TRIPLETS[a.tool_index(a.text[ds,s])])
            pred_all[s].append(p)
            per[s].append(v)
            diff=v-v0
            t=dict(dataset=ds,draw=int(i),seed=task['seed'],agent=s,
                   tools='+'.join(plan['tools']),base=v0.mean(),direct=orig_direct.mean(),
                   direct_minus_base=(orig_direct-v0).mean(),hybrid=v.mean(),delta=diff.mean(),
                   random_gain=(random-v0).mean(),vs_random=(v-random).mean(),
                   vs_fixed=(v-values[FIELD]).mean(),vs_all=(v-values[ALL]).mean(),
                   vs_text=(v-only).mean(),**summary(truth,base,p))
            t['vs_other']=v.mean()-float(next(x['hybrid_'+s+'_other'] for x in a.trials
                                     if x['dataset']==ds and int(x['draw'])==i))
            assert abs(t['random_gain']+t['vs_random']-t['delta'])<1.e-8
            tables['trials'].append(t)
            for part,query in enumerate(quartiles):
                tables['by_margin_trials'].append(dict(dataset=ds,agent=s,draw=i,
                    quartile=part+1,**summary(truth[query],base[query],p[query])))
            # Exact over the six insertion orders of three tools. Each non-empty
            # subset retains the same 60/40 split with equal pixel-block weights.
            shap=np.zeros((6,len(labels)))
            for order in itertools.permutations(keys):
                prev=v0
                for j,c in enumerate(order):
                    now=calc(order[:j+1])
                    shap[c]+=(now-prev)/6
                    prev=now
            np.testing.assert_allclose(shap.sum(0),diff,atol=1.e-8)
            for c in range(6):
                without=calc(tuple(k for k in keys if k!=c))
                tables['attribution_trials'].append(dict(dataset=ds,draw=i,agent=s,tool=TOOLS[c],
                        used=int(c in keys),shapley=shap[c].mean(),drop=(v-without).mean()))
            # Corrected and newly introduced class-pair mistakes, both relative to DINO.
            C=len(labels)
            def matrix(q):return np.bincount(C*truth+q,minlength=C*C).reshape(C,C)
            confusions[s].append(matrix(base)-matrix(p))
    for name in (*S,'field','all'):
        for frac in (25,50,75,100):
            group=[x for x in tables['gating_trials'] if x['dataset']==ds and x['agent']==name and x['fraction']==frac]
            assert len(group)==15 and len({x['count'] for x in group})==1
            means={k:np.mean([x[k] for x in group]) for k in ('base','full','selective','random','gain')}
            tables['gating'].append(dict(dataset=ds,agent=name,fraction=frac,count=group[0]['count'],
                total=len(truth),**means,gain_retained=100*means['gain']/(means['full']-means['base']),
                **stats([x['advantage'] for x in group])))
    for c in range(6):
        x=np.array(simple[c])
        tables['individual'].append(dict(dataset=ds,tool=TOOLS[c],
            with_one=np.mean(baseline)+x.mean(),**stats(x.mean(1))))
    for s in S:
        pred=np.stack(pred_all[s])
        counts=summary(np.tile(truth,len(draws)),expected.ravel(),pred.ravel())
        values=np.array(per[s])
        base=np.array(baseline)
        stats0=stats((values-base).mean(1))
        assert abs(stats0['delta']-float(a.pairs[ds,'hybrid_'+s,'base']['delta']))<1.e-8
        experiments=[x for x in tables['trials'] if x['dataset']==ds and x['agent']==s]
        assert len(experiments)==15
        for name in ('direct_minus_base','delta','random_gain','vs_random','vs_fixed','vs_all','vs_text','vs_other'):
            summary_stats=stats([x[name] for x in experiments])
            if name=='vs_other':summary_stats.update(lo='',hi='')
            tables['contrasts'].append(dict(dataset=ds,agent=s,contrast=name,**summary_stats))
        tables['summary'].append(dict(dataset=ds,agent=s,base=base.mean(),hybrid=values.mean(),
                    direct=np.mean([x['direct'] for x in experiments]),**stats0,**counts,
                    corrected_per_draw=counts['corrected']/len(draws),
                    spoiled_per_draw=counts['spoiled']/len(draws),
                    net_per_draw=counts['net']/len(draws)))
        for j,name in enumerate(labels):
            mask=truth==j
            y0,y1=base[:,j],values[:,j]
            counts_j=summary(np.tile(truth[mask],len(draws)),expected[:,mask].ravel(),pred[:,mask].ravel())
            tables['classes'].append(dict(dataset=ds,agent=s,category=name,label=j,
              test_images=mask.sum(),base=y0.mean(),hybrid=y1.mean(),
              contribution=(y1-y0).mean()/len(labels),**stats(y1-y0),**counts_j))
            for k,other in enumerate(labels):
                if k==j:continue
                n0=int((expected[:,mask]==k).sum())
                n1=int((pred[:,mask]==k).sum())
                assert n0-n1==np.asarray(confusions[s])[:,j,k].sum()
                tables['confusions'].append(dict(dataset=ds,agent=s,truth=name,confused_with=other,
                     original_errors=n0,remaining_errors=n1,net_fewer=n0-n1,
                     fewer_per_draw=(n0-n1)/len(draws),class_rate_drop=100*(n0-n1)/(len(draws)*mask.sum())))
        for q in range(1,5):
            group=[x for x in tables['by_margin_trials'] if x['dataset']==ds and x['agent']==s and x['quartile']==q]
            agg={k:sum(x[k] for x in group) for k in counts}
            tables['by_margin'].append(dict(dataset=ds,agent=s,quartile=q,**agg,
                base_acc=100*agg['original_right']/agg['n'],acc_gain=100*agg['net']/agg['n'],
                hybrid_acc=100*(agg['original_right']+agg['net'])/agg['n']))
        shap_total=0
        for c in range(6):
            group=[x for x in tables['attribution_trials'] if x['dataset']==ds and x['agent']==s and x['tool']==TOOLS[c]]
            assert len(group)==15
            present=sum(x['used'] for x in group)
            shap_stats=stats([x['shapley'] for x in group])
            shap_total+=shap_stats['delta']
            tables['attribution'].append(dict(dataset=ds,agent=s,tool=TOOLS[c],draws_selected=present,
                **shap_stats,drop_when_used=sum(x['drop'] for x in group)/present if present else ''))
        assert abs(shap_total-stats0['delta'])<1.e-8
        print(ds,s,round(stats0['delta'],3),counts['corrected'],counts['spoiled'],flush=True)

def main():
    data=defaultdict(list)
    with threadpool_limits(limits=4):
        for ds in D:evaluate(ds,data)
    assert len(data['trials'])==90
    for name,table in data.items():
        save(OUT/(name+'.csv'),table)
    write(OUT/'audit.json',dict(script=digest(__file__),scoring=digest(ROOT/'scale_eval.py'),
          plans={s:digest(SCALE/s/'sealed_30.json') for s in S},banks=a.checks['inputs'],
          outputs={key:digest(OUT/(key+'.csv')) for key in data},
          baseline_predictions=15*(7180+3421),all_combinations_verified=21*30,
          checks=['DINO, 20 triplets and all-six reproduce archived predictions',
                  'Recomputed BA pairs match the 3-model experiment',
                  'Shapley values sum to gain in every group and class',
                  'Corrected minus spoiled = net correct',
                  'Control plus selection decomposes total gain']))
if __name__=='__main__':main()
