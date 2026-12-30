"""Model size x image feature source. Inference does not open any test labels."""
import argparse
import base64
import contextlib
import hashlib
import itertools
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vlm_runtime import CACHE, MODEL, VISION, HOSTED, ROOT, HASHES, digest, request

OUT=ROOT/'results'/'scale'
BANK=CACHE/'comparison'
P,B='pathmnist','bloodmnist'
TOOLS=('color','texture','layout','crop_color','crop_texture','crop_layout')
NAMES={P:'脂肪、背景、碎屑、淋巴细胞、黏液、平滑肌、正常黏膜、肿瘤基质、肿瘤上皮',
       B:'嗜碱粒细胞、嗜酸粒细胞、幼红细胞、未成熟粒细胞、淋巴细胞、单核细胞、中性粒细胞、血小板'}
FOLDER=Path.home()/'Desktop'/'qwen'
BIG='Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf'
PROJECTOR='mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf'
MODELS={'2b':(CACHE/MODEL,CACHE/VISION),'35b':(FOLDER/BIG,FOLDER/PROJECTOR),
        '7b':(CACHE/'7b'/'model.gguf',CACHE/'7b'/'vision.gguf')}

def write(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=1),encoding='utf8')
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text('utf8'))

def prompt(ds):
    return (f'图中每行{3 if ds==P else 4}张训练样图，按从左到右、从上到下依次为{NAMES[ds]}。'
        '为这组少样本分类任务设计一份通用特征提取方案。观察各类的染色、纹理和空间结构差异，'
        '从以下六个工具选互补且最能区分类别的三个，组合应用到全部图片。'
        'color 全图颜色，texture 全图纹理，layout 全图空间分布，crop_color 局部颜色，'
        'crop_texture 局部纹理，crop_layout 局部空间分布。局部窗口为深紫色信号最强的区域。'
        '只返回三个不重复的英文工具名，英文逗号分隔，不解释。')

def prepare():
    from vlm_agent import montage,read_selected_images,splits,np,CL,target
    BANK.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for ds in (B,P):
        group=[(j,d) for j,d in enumerate(splits(ds)) if d['shot']==5 and d['group']=='fresh']
        ids=np.unique(np.concatenate([d['ids'] for _,d in group]))
        assert len(group)==15 and len(ids)==15*5*CL[ds]
        with np.load(target(ds)) as f:
            images=read_selected_images(f,ids,128)
            y=f['train_labels'].ravel()[ids]
        for j,d in group:
            ix=np.searchsorted(ids,d['ids'])
            image,picks=montage(images,y[ix],ix,CL[ds])
            name=f'{ds}_{j:02d}'
            old=next(t for t in read(OUT/'design.json')['tasks'] if t['name']==name)
            h=hashlib.sha256(image).hexdigest()
            assert h==old['image_hash'] and ids[picks].tolist()==old['example_ids']
            (BANK/(name+'.png')).write_bytes(image)
            tasks.append(dict(dataset=ds,draw=j,seed=d['seed'],name=name,image_hash=h,
                       example_ids=ids[picks].tolist()))
    design=dict(tasks=sorted(tasks,key=lambda x:(x['draw'],x['dataset'])),
                prompts={ds:prompt(ds) for ds in (P,B)},tools=TOOLS,
                protocol='5-shot, 15 existing paired supports, one image/class, 3 distinct tools per task. '
                'Apply to every train/test image. Direct = tools only. Hybrid = 60% DINOv2-S, 40% tools. '
                'KRR 0.3. Compare all 20 triplets uniformly. Official test reused; exploratory.')
    if (OUT/'design.json').exists():
        assert json.loads(json.dumps(design))==read(OUT/'design.json')
    else:write(OUT/'design.json',design)
    print('Prepared',len(tasks),'training grids; all match previous training image IDs.')

@contextlib.contextmanager
def serve(size):
    if size=='astra':
        token=os.getenv('OPENAI_API_KEY')
        if not token:raise RuntimeError('Missing OPENAI_API_KEY. No hosted calls were made.')
        yield None,token,HOSTED
        return
    weights,proj=MODELS[size]
    for f in (weights,proj):
        if not f.is_file():raise FileNotFoundError(f)
        if size=='2b' and digest(f)!=HASHES[f.name]:raise ValueError('Unverified small model')
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    key=secrets.token_hex(24)
    url=f'http://127.0.0.1:{port}'
    args=[str(CACHE/'cuda'/'llama-server.exe'),'-m',str(weights),'--mmproj',str(proj),
          '--host','127.0.0.1','--port',str(port),'--no-webui','--api-key',key,
          '--alias',weights.stem,'-c','2048','-np','1','-t','6','--image-max-tokens','512',
          '--no-warmup','--reasoning','off','--fit','off','-b','512','-ub','512','--cache-ram','0']
    if size=='35b':args.extend(['-ngl','0'])
    with (CACHE/f'scale_{size}.log').open('wb') as log:
        p=subprocess.Popen(args,cwd=CACHE,stdout=log,stderr=subprocess.STDOUT,
                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            start=time.monotonic()
            while time.monotonic()-start<160:
                if p.poll() is not None:raise RuntimeError('llama-server stopped. Check scale log.')
                try:
                    if request(url+'/health',key,timeout=3).get('status')=='ok':break
                except (OSError,TimeoutError):pass
                time.sleep(.5)
            else:raise TimeoutError('Model load timed out')
            print('Loaded',weights.stem,'in',round(time.monotonic()-start,2),'seconds',flush=True)
            yield url,key,weights.stem
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill();p.wait()

def choose(api,row):
    url,key,model=api
    raw=(BANK/(row['name']+'.png')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row['image_hash']
    q=prompt(row['dataset'])
    data='data:image/png;base64,'+base64.b64encode(raw).decode()
    start=time.monotonic()
    if url:
        grammar='root ::= '+' | '.join(json.dumps(','.join(words)) for words in itertools.permutations(TOOLS,3))
        content=[dict(type='image_url',image_url={'url':data}),dict(type='text',text=q)]
        body=dict(model=model,temperature=0,seed=2026,max_tokens=40,grammar=grammar,
                  messages=[dict(role='user',content=content)])
        result=request(url+'/v1/chat/completions',key,body,timeout=320)
        reply=result['choices'][0]['message']['content'].strip()
    else:
        content=[dict(type='input_image',image_url=data),dict(type='input_text',text=q)]
        result=request('https://api.openai.com/v1/responses',key,dict(model=model,store=False,
                       input=[dict(role='user',content=content)]))
        reply=''.join(p['text'] for m in result['output'] if m['type']=='message'
                      for p in m['content'] if p['type']=='output_text').strip()
    words=[v.strip() for v in reply.split(',')]
    if len(words)!=3 or len(set(words))!=3 or not set(words)<=set(TOOLS):
        raise ValueError('Invalid model output; no default substitution: '+reply[:70])
    return dict(**row,model=result.get('model',model),prompt=q,answer=reply,
                tools=sorted(words,key=TOOLS.index),seconds=round(time.monotonic()-start,3),
                usage=result.get('usage',{}))

def run(size,limit):
    design=read(OUT/'design.json')
    dest=OUT/size
    tasks=design['tasks']
    if limit:tasks=tasks[:limit]
    assert all(design['prompts'][ds]==prompt(ds) for ds in (P,B))
    todo=[]
    for row in tasks:
        path=dest/(row['name']+'.json')
        if path.exists():
            r=read(path)
            assert all(r[k]==v for k,v in row.items()) and r['prompt']==prompt(row['dataset'])
        else:todo.append((row,path))
    if todo:
        with serve(size) as api:
            for row,path in todo:
                rec=choose(api,row)
                write(path,rec)
                print(size,row['name'],rec['answer'],rec['seconds'],flush=True)
    hashes={r['name']:digest(dest/(r['name']+'.json')) for r in tasks}
    write(dest/f'sealed_{len(tasks)}.json',dict(design=digest(OUT/'design.json'),files=hashes))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('size',choices=['prepare',*MODELS,'astra'])
    cli.add_argument('--limit',type=int)
    opt=cli.parse_args()
    if opt.size=='prepare':prepare()
    else:run(opt.size,opt.limit)
