"""Independent audit of stored predictions, experimental design and agent fits."""
from five_protocol import *
from five_agent import fit_agent
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from scipy.stats import t
from threadpoolctl import threadpool_limits
from five_literature import FEW
import argparse

def eq(a,b):
    np.testing.assert_allclose(float(a),float(b),atol=1e-7,rtol=0)
def check(raw=False):
    manifest=load(OUT/'sealed.json')
    for f,h in manifest.items():assert sha(ROOT/f)==h,f
    summary=rows(OUT/'summary.csv')
    trial=rows(OUT/'trials.csv')
    assert len(trial)==900 and len(summary)==90
    curves=rows(OUT/'cnn_curve.csv')
    test={(r['dataset'],r['method'],int(r['shot']),int(r['seed'])):r for r in trial}
    folds=0;recomputed=0
    for d,c in CL.items():
        ep=episodes(d)
        assert len(ep)==30
        logs=rows(OUT/(d+'_decisions.csv'))
        if raw:
            with np.load(target(d)) as f:
                y=f['test_labels'].reshape(-1)
                lab=f['train_labels'].reshape(-1)
            expected=make_episodes(lab,c)
        with np.load(OUT/(d+'_folds.npz')) as data:
            for j,(x,z) in enumerate(zip(ep,logs,strict=True)):
                ids=np.array(x['train_ids']);l=np.array(x['labels']);k=x['shot']
                assert int(z['seed'])==x['seed'] and int(z['shot'])==k
                assert len(set(ids))==k*c and np.all(np.bincount(l)==k)
                if k!=5:assert set(ep[j-1]['train_ids'])<=set(ids)
                if raw:
                    assert np.array_equal(expected[x['seed'],k],ids) and np.array_equal(lab[ids],l)
                f=data[f'folds{j}']
                for i in range(5):
                    assert np.all(np.bincount(l[f==i],minlength=c)==k//5)
                    folds+=1
                w,path=fit_agent(data[f'z{j}'],l)
                np.testing.assert_allclose(w,[float(z[a]) for a in EXPERTS],atol=1e-7)
                assert np.all(np.diff(path)<=2e-10)
                eq(z['initial'],path[0]);eq(z['final'],path[-1])
        tuning=rows(OUT/(d+'_resnet_training.csv'))
        assert len(tuning)==60
        for i in range(0,60,2):
            u,v=tuning[i:i+2]
            assert u['init']==v['init'] and float(u['layer4_change'])==0 and float(v['layer4_change'])>0
        for m in ALL:
            with np.load(bundle(d,m)) as p:
                assert len(p['pred'])==30
                if m==DEEP[0]:
                    assert np.array_equal(p['pred'],p['snapshots'][:,-1])
                    if raw:
                        for j,x in enumerate(ep):
                            for h,tick in enumerate(p['epochs']):
                                r=next(r for r in curves if r['dataset']==d and int(r['seed'])==x['seed'] and int(r['shot'])==x['shot'] and int(r['epoch'])==tick)
                                eq(accuracy_score(y,p['snapshots'][j,h])*100,r['test'])
                if raw:
                    for x,pr in zip(ep,p['pred'],strict=True):
                        row=test[d,m,x['shot'],x['seed']]
                        eq(row['acc'],100*accuracy_score(y,pr))
                        eq(row['ba'],100*balanced_accuracy_score(y,pr))
                        eq(row['macro_f1'],100*f1_score(y,pr,average='macro'))
                        recomputed+=3
    def seq(r,key,field='ba'):
        return np.array([float(test[r['dataset'],r[key],int(r['shot']),s][field]) for s in SEEDS])
    for r in summary:
        for key in ['ba','acc','macro_f1']:
            scores=seq(r,'method',key)
            eq(np.mean(scores),r[key]);eq(np.std(scores,ddof=1),r[key+'_sd'])
    diffs=rows(OUT/'paired.csv')
    for r in diffs:
        v=seq(r,'model')-seq(r,'control')
        ci=t.ppf(.975,9)*np.std(v,ddof=1)/np.sqrt(10)
        eq(r['delta'],v.mean());eq(r['lo'],v.mean()-ci);eq(r['hi'],v.mean()+ci)
        assert int(r['wins'])==int(np.sum(v>0))
    if raw:
        source=(ROOT/'.runtime/SPARSE.txt')
        if source.exists():
            s=source.read_text('utf8',errors='ignore')
            for (d,k),v in FEW.items():
                excerpt=s.split(f'datasets using {k}-shot learning.')[-1]
                vals=next(l for l in excerpt.splitlines()[:15] if l.startswith(d+' ')).split()[1:]
                np.testing.assert_allclose([float(x)*100 for x in vals],v)
    info=dict(methods=len(ALL),draws=len(test),fitted_gate_vectors=60,fold_checks=folds,
      summaries=len(summary),paired_intervals=len(diffs),official_metrics_recomputed=recomputed,
      prediction_files=len(CL)*len(ALL),cnn_checkpoints=len(curves),resnet_layer4_updates=60)
    if raw:dump(OUT/'verification.json',info)
    print(info)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',action='store_true')
    with threadpool_limits(limits=2):check(ap.parse_args().raw)
