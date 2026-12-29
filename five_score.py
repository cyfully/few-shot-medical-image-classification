"""Freeze all predictions before official test labels are read in the scoring stage."""
from five_protocol import *
from scipy.stats import t

def metrics(y,p,c):
    m=np.bincount(y.astype('int64')*c+p,minlength=c*c).reshape(c,c)
    a=np.diag(m)
    return dict(acc=100*a.sum()/len(y),ba=100*np.mean(a/m.sum(1)),macro_f1=200*np.mean(a/(m.sum(0)+m.sum(1)))),m
def paired(d):
    x=np.asarray(d)
    avg=x.mean()
    ci=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(delta=avg,lo=avg-ci,hi=avg+ci,wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()))
def seal():
    files=[bundle(ds,m) for ds in CL for m in ALL]
    files+=list(OUT.glob('*_supports.json'))+list(OUT.glob('*_folds.npz'))+list(OUT.glob('*_training.csv'))+list(OUT.glob('*_decisions.csv'))
    files+=[OUT/'design.json']+[ROOT/('five_'+s+'.py') for s in ('protocol','deep','hand','agent','score')]
    for ds in CL:
        for m in ALL:
            with np.load(bundle(ds,m)) as f:
                assert f['pred'].shape==(30,7180 if ds==P else 3421) and f['pred'].max()<CL[ds]
    dump(OUT/'sealed.json',{f.relative_to(ROOT).as_posix():sha(f) for f in files})
def score():
    trials=[];cnn=[];deltas=[];summary=[];conf=[];decisions=[]
    for d,c in CL.items():
        with np.load(target(d)) as f:y=f['test_labels'].reshape(-1)
        eps=episodes(d)
        fit={(r['method'],int(r['seed']),int(r['shot']),int(r['epoch'])):float(r['train_acc']) for x in ('resnet','cnn') for r in rows(OUT/(d+'_'+x+'_training.csv'))}
        logs=rows(OUT/(d+'_decisions.csv'))
        for method in ALL:
            with np.load(bundle(d,method)) as f:
                pred=f['pred']
                if method==DEEP[0]:snap=f['snapshots'];epochs=f['epochs']
            counts=np.zeros((c,c),int)
            for j,(r,p) in enumerate(zip(eps,pred,strict=True)):
                a,cm=metrics(y,p,c)
                base=dict(dataset=d,seed=r['seed'],shot=r['shot'])
                trials.append(dict(**base,method=method,**a))
                if r['shot']==5:counts+=cm
                if method==DEEP[0]:
                    for epoch,pp in zip(epochs,snap[j]):
                        te=metrics(y,pp,c)[0]['acc']
                        tr=fit[method,r['seed'],r['shot'],int(epoch)]
                        cnn.append(dict(**base,epoch=epoch,train=tr,test=te,gap=tr-te))
            for i in range(c):
                conf.append(dict(dataset=d,method=method,shot=5,label=i,n=int(counts[i].sum()),recall=100*counts[i,i]/counts[i].sum(),counts=' '.join(map(str,counts[i]))))
        for k in SHOTS:
            group=[r for r in trials if r['dataset']==d and r['shot']==k]
            def values(m,field='ba'):return np.array([r[field] for r in group if r['method']==m])
            for m in ALL:
                rr=dict(dataset=d,shot=k,method=m)
                for field in ('ba','acc','macro_f1'):
                    v=values(m,field);assert len(v)==10
                    rr[field]=v.mean();rr[field+'_sd']=v.std(ddof=1)
                summary.append(rr)
            comparisons=[('agent',m) for m in ALL if m!='agent']+[('resnet18_tune','resnet18_probe'),('fusion_ridge','general_ridge'),('special_ridge','general_ridge'),('fusion_ridge','special_ridge')]
            for a,b in comparisons:
                deltas.append(dict(dataset=d,shot=k,model=a,control=b,**paired(values(a)-values(b))))
            ww=np.array([[float(j[m]) for m in EXPERTS] for j in logs if int(j['shot'])==k])
            decisions.append(dict(dataset=d,shot=k,**dict(zip(EXPERTS,ww.mean(0)))))
    for name,v in [('trials',trials),('summary',summary),('paired',deltas),('cnn_curve',cnn),('recall',conf),('mean_weights',decisions)]:save(OUT/(name+'.csv'),v)
    for d in CL:
        print(d)
        for m in ALL:print(m,*[round(r['ba'],2) for r in summary if r['method']==m and r['dataset']==d])
if __name__=='__main__':seal();score()
