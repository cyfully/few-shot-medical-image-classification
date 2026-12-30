"""Learn a feature-extraction plan per support set using a vision-language agent."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import io
import hashlib
import json
from PIL import Image
from glimpse_agent import (np,CL,OUT as OLD,CACHE as BANK,splits,load_blocks,loss,
                           kernels,classify,load,dump,sha,threadpool_limits)
from general_agent import BASE,QUOTA,extra,state
from five_protocol import ROOT,P,B,target
from sota_features import read_selected_images
from vlm_runtime import client, CODES, MODEL, VISION, HOSTED, HASHES

NAMES={P:'adipose, background, debris, lymphocytes, mucus, smooth muscle, normal mucosa, stroma, tumor epithelium',
       B:'basophil, eosinophil, erythroblast, immature granulocyte, lymphocyte, monocyte, neutrophil, platelet'}
MENU=('C=color histogram, T=local texture, L=spatial layout, P=combined color+texture+layout, '
      'Z=zoom into the most dark/violet patch with DINOv2, M=intermediate DINOv2 layers.')
LABELS=('color','texture','layout','pixel','zoom','mid')
SOURCES=('vlm_runtime.py','vlm_agent.py','general_agent.py','glimpse_agent.py','pixel_tools.py')

def store(backend):
    return ROOT/'results'/('qwen_visual' if backend=='local' else 'astra_visual')

def toolbank(ds):
    ids,labels,raw,n=load_blocks(ds)
    blocks={k:raw[k] for k in ('general','pixel','zoom','mid')}
    for r,key in enumerate(LABELS[:3]):
        blocks[key]=[(.5,raw['pixel'][i][1]) for i in [r,r+3]]
    return ids,labels,blocks,n

def montage(images,labels,idx,c):
    # One unmodified training image per class, in class order, as model input.
    picks=np.asarray([idx[np.flatnonzero(labels==i)[0]] for i in range(c)])
    cols=3 if c==9 else 4
    x=images[picks]
    grid=x.reshape(c//cols,cols,128,128,3).transpose(0,2,1,3,4).reshape(-1,cols*128,3)
    buf=io.BytesIO()
    Image.fromarray(grid).save(buf,format='PNG')
    return buf.getvalue(),picks

def feedback(blocks,ix,y,folds,c):
    # These labels belong exclusively to the current support set.
    gains=np.full((len(y),len(CODES)),np.nan)
    base=np.full(len(y),-1,dtype=int)
    for k in range(5):
        tr,va=folds!=k,folds==k
        assert not np.intersect1d(ix[tr],ix[va]).size and len(np.unique(y[va]))==c
        mats=kernels(blocks,ix[tr],ix[va])
        z=classify(mats,y[tr],BASE)
        base[va]=z.argmax(1)
        for t,key in enumerate(LABELS):
            gains[va,t]=loss(z,y[va])-loss(extra(mats,y[tr],key),y[va])
    assert (base>=0).all() and np.isfinite(gains).all()
    avg=gains.mean(0)
    # Two pseudo-observations shrink unstable per-predicted-class estimates.
    counts=np.bincount(base,minlength=c)
    shrunk=np.stack([(gains[base==k].sum(0)+2*avg)/(counts[k]+2) for k in range(c)])
    return dict(mean=avg.tolist(),by_class=shrunk.tolist(),count=counts.tolist())

def prompt(ds,previous=None,metrics=None):
    c=CL[ds]
    col=3 if c==9 else 4
    common=(f'Choose feature extraction tools for few-shot microscopy classification. '
        f'The training grid has {col} columns. In reading order each tile shows one class: {NAMES[ds]}. '
        'A frozen DINOv2 classifier makes a tentative prediction. For each predicted class choose ONE '
        'extra tool to resolve ambiguous images. '+MENU+' ')
    if previous is None:
        common+='Inspect each tile for useful visual cues. Choose a tool for each class based on the image. '
    else:
        header=' '.join(CODES)
        table='\n'.join(str(k+1)+' '+' '.join(f'{v:+.2f}' for v in row)
                        for k,row in enumerate(metrics['by_class']))
        common+=(f'Your first plan was {previous}. The tools were tested by five-fold cross-validation '
            f'on the training images. Estimated loss reduction by predicted class in the same order. '
            f'Higher is better. Reconsider the first plan using the visual cues and validation data.\n'
            f'row {header}\n{table}\n')
    return common+f'Return exactly {c} uppercase letters from {CODES}, one per class in order. No spaces or explanation.'

def codevec(s):
    return np.array([CODES.index(x) for x in s],dtype='i1')

def prepare(ds,indices,out,ask,text_only):
    ids,labels,blocks,n=toolbank(ds)
    with np.load(target(ds)) as f:
        examples=read_selected_images(f,ids,128)
    draws=splits(ds)
    for j in indices:
        d=draws[j]
        ix=np.searchsorted(ids,d['ids'])
        assert np.array_equal(ids[ix],d['ids']) and len(np.unique(ix))==len(ix)
        y=labels[ix].astype(int)
        c=CL[ds]
        assert np.all(np.bincount(y,minlength=c)==d['shot'])
        image,chosen=montage(examples,y,ix,c)
        rec=out/f'{ds}_{j:02d}.json'
        base=dict(dataset=ds,draw=j,group=d['group'],seed=d['seed'],shot=d['shot'],
                  example_ids=ids[chosen].tolist(),image_hash=hashlib.sha256(image).hexdigest())
        if rec.exists():
            prior=load(rec)
            assert all(prior[k]==v for k,v in base.items())
            continue
        def invoke(q):
            if text_only:
                q=q.replace(f'The training grid has {3 if c==9 else 4} columns. In reading order each tile shows one class: ', 'Class order: ')
                q=q.replace('Inspect each tile for useful visual cues. Choose a tool for each class based on the image.', 'Choose a tool for each class using its name.')
                q=q.replace('the visual cues and validation data','the class names and validation data')
            return ask(None if text_only else image,q,c)
        first=invoke(prompt(ds))
        metrics=feedback(blocks,ix,y,np.asarray(d['folds']),c)
        final=invoke(prompt(ds,first['actions'],metrics))
        record=dict(**base,first=first,feedback=metrics,final=final)
        tmp=rec.with_suffix('.tmp')
        dump(tmp,record)
        tmp.replace(rec)
        print(ds,j,first['actions'],'->',final['actions'],
              round(first['seconds']+final['seconds'],2),'s',flush=True)

def indices_for(ds,scope):
    return [i for i,r in enumerate(splits(ds)) if (scope=='all' or
        (r['shot']==5 and (scope=='five' or r['group']=='fresh')))]

def plan(backend,scope,engine,text_only=False):
    out=store(backend)
    if text_only:out=out/'text_only'
    out.mkdir(exist_ok=True,parents=True)
    for path,h in load(OLD/'sealed.json').items():
        assert sha(ROOT/path)==h
    design=dict(model=HOSTED if backend=='openai' else MODEL,vision=None if backend=='openai' or text_only else VISION,
        image_input=not text_only,
        weights={} if backend=='openai' else HASHES,tools=dict(zip(CODES,LABELS)),
        primary='15 repeat 5-shot draws per dataset. Exploratory, previously evaluated official tests.',
        budget='Lowest top-two probability margins, floor(N/4). One extra feature group per selected test image.',
        controls=['final layer','first visual plan','random tools same frequencies','always pixel','best CV tool',
                  'per-class CV maximum','fixed tools','same pipeline without the training image'],
        source={p:sha(ROOT/p) for p in SOURCES},upstream=sha(OLD/'sealed.json'))
    if (out/'design.json').exists():
        if load(out/'design.json')!=design:raise RuntimeError('Experiment design changed. Preserve previous output separately.')
    else:dump(out/'design.json',design)
    files=[out/'design.json']
    with threadpool_limits(limits=4),client(backend,engine,not text_only) as ask:
        for ds in (B,P):
            indices=indices_for(ds,scope)
            prepare(ds,indices,out,ask,text_only)
            files.extend(out/f'{ds}_{i:02d}.json' for i in indices)
    dump(out/f'sealed_{scope}.json',{p.name:sha(p) for p in files})

def options():
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['local','openai'],default='local',
                        help='openai explicitly uploads labeled public training examples and CV feedback to the API')
    parser.add_argument('--scope',choices=['primary','five','all'],default='primary')
    parser.add_argument('--engine',choices=['bin','cuda'],default='cuda')
    parser.add_argument('--text-only',action='store_true')
    return parser.parse_args()

if __name__=='__main__':
    opt=options()
    plan(opt.backend,opt.scope,opt.engine,opt.text_only)
