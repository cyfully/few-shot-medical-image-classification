"""Paired, support-only evaluation. Configuration fixed before fitting."""
from pathlib import Path
import hashlib, csv, json, os, sys
import numpy as np
from features import make_episodes, SEEDS, SHOTS, read_selected_images

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'.runtime'/'five'
OUT=ROOT/'results'/'five'
for path in (WORK,OUT):path.mkdir(exist_ok=True,parents=True)
for sub in ('visionlibs','classlib','torchlocal','torchgpu'):
    if (ROOT/'.runtime'/sub).is_dir():sys.path.insert(0,str(ROOT/'.runtime'/sub))
DATA=ROOT/'data'
P,B='pathmnist','bloodmnist'
CL={P:9,B:8}
CN={P:'组织',B:'血液'}
EXPERTS=['general_ridge','special_ridge','fusion_ridge','general_proto','special_proto','fusion_proto']
HAND=['hog_svm','lbp_svm','glcm_svm','joint_svm']
DEEP=['scratch_cnn','resnet18_probe','resnet18_tune']
HEADS=EXPERTS+['uniform','agent']
ALL=HAND+DEEP+HEADS
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,x):Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def load(path):return json.loads(Path(path).read_text('utf8'))
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,values):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(values[0]))
        wr.writeheader();wr.writerows(values)
def episodes(ds):
    return load(OUT/(ds+'_supports.json'))
def target(ds):return DATA/(ds+'_128.npz')
def bundle(ds,name):return OUT/(ds+'_'+name+'.npz')
def prepare(ds):
    with np.load(target(ds)) as z:
        lab=z['train_labels'].reshape(-1)
        eps=make_episodes(lab,CL[ds])
        assert len(eps)==30
        ids=np.unique(np.concatenate(list(eps.values())))
        assert np.all(np.diff(ids)>0)
        rec=[]
        for (seed,k),idx in eps.items():
            assert np.all(np.bincount(lab[idx])==k)
            pos=np.searchsorted(ids,idx)
            rec.append(dict(seed=int(seed),shot=int(k),train_ids=idx.tolist(),local=pos.tolist(),labels=lab[idx].tolist()))
        dump(OUT/(ds+'_supports.json'),rec)
        x=read_selected_images(z,ids,128)
        np.save(WORK/(ds+'_train.npy'),x)
        t=z['test_images']
        np.save(WORK/(ds+'_test.npy'),t)
        print(ds,len(ids),x.shape,t.shape,flush=True)
    with np.load(next((DATA/'sota_features').glob(ds+'_128_dinov2_*.npz'))) as f:
        cache=json.loads(str(f['episodes']))
        assert all(cache[f"{r['seed']}:{r['shot']}"]==r['train_ids'] for r in rec)
def design():
    dump(OUT/'design.json',dict(datasets=CL,seeds=list(SEEDS),shots=list(SHOTS),methods=ALL,
      primary='BA (mean recall, percentage) at 5 shots, per task. Paired agent minus uniform and agent minus fixed fusion ridge. 95% t intervals across the ten paired draws.',
      secondary='10 and 20 shots, ACC, macro F1, training gap, each individual expert, hand features and CNN/ResNet baselines.',
      scope='Inductive. No extra source labels, no unlabelled images outside the support. Fixed pretrained visual encoders. No validation set. Old project has seen these test images.',
      agent='5-fold balanced support-only out-of-fold predictions of six experts. Fit one nonnegative unit-sum weight vector by minimizing cross entropy plus 0.02 times squared weight norm over 120 projected gradient steps. No test adaptation.',
      cnn='Three stages, random initialization, AdamW 60 epochs, checkpoints 1/10/30/60, no early stopping. ResNet18 ImageNet V1 with frozen stem through layer3, frozen BN statistics, train layer4+head for 15 epochs. Linear-only control uses the same initial head. Both use 128x128 images.',
      svm='HOG, uniform LBP, GLCM; each and joint using support-fitted StandardScaler and RBF SVC(C=10, gamma=scale).',
      fixed_labels='The support IDs reproduce earlier balanced draws. Blind evaluation refers only to this run, not an independent dataset.'))
if __name__=='__main__':
    design()
    for ds in (B,P):prepare(ds)
