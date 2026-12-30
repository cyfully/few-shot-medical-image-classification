"""Optional post-hoc control. One deterministic text-only instruction per dataset."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import json
import itertools
import time
from scale_plan import NAMES,OUT,TOOLS,serve,prompt,write,read,request,P,B,digest

def generate(api,ds):
    url,token,model=api
    q='本次只提供类别名称。分类任务的类别依次为'+NAMES[ds]+'。'+prompt(ds).split('。',1)[1].replace('观察各类的','考虑各类的')
    grammar='root ::= '+' | '.join(json.dumps(','.join(words)) for words in itertools.permutations(TOOLS,3))
    body=dict(model=model,temperature=0,seed=2026,max_tokens=40,grammar=grammar,
              messages=[dict(role='user',content=[dict(type='text',text=q)])])
    start=time.monotonic()
    result=request(url+'/v1/chat/completions',token,body,timeout=320)
    reply=result['choices'][0]['message']['content'].strip()
    words=reply.split(',')
    assert len(words)==3 and len(set(words))==3 and set(words)<=set(TOOLS)
    return dict(model=result.get('model',model),prompt=q,answer=reply,tools=sorted(words,key=TOOLS.index),
           seconds=round(time.monotonic()-start,3),usage=result.get('usage',{}))

if __name__=='__main__':
    for size in ('2b','35b'):
        dest=OUT/'text'/size
        paths={ds:dest/f'{ds}.json' for ds in (B,P)}
        if not all(p.is_file() for p in paths.values()):
            with serve(size) as api:
                for ds,path in paths.items():
                    if not path.is_file():
                        rec=generate(api,ds)
                        write(path,rec)
                        print(size,ds,rec['answer'],flush=True)
        write(dest/'sealed.json',dict(script=digest(__file__),**{ds:digest(p) for ds,p in paths.items()}))
