"""Isolated, read-only Codex CLI inference for the matched 5-shot comparison.
One fresh context per grid. Never open scores or test labels during inference.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,json,shutil,subprocess,time,tempfile
from scale_plan import BANK,OUT,HOSTED,P,B,TOOLS,read,write,digest,prompt,NAMES

SIZE='astra_cli'
DEST=OUT/SIZE
TEXT=OUT/'text'/SIZE
def parse(reply):
    names=[z.strip() for z in reply.strip().split(',')]
    if len(names)!=3 or len(set(names))!=3 or not set(names)<=set(TOOLS):
        raise ValueError('Unexpected reply, no substitution: '+reply[:140])
    return sorted(names,key=TOOLS.index)

def infer(q,image=None):
    exe=shutil.which('codex.exe')
    if not exe:raise RuntimeError('Codex CLI not installed')
    with tempfile.TemporaryDirectory(prefix='image-choice-') as folder:
        cmd=[exe,'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check',
             '--sandbox','read-only','--model',HOSTED,'--json','--color','never',
             '-c','features.shell_tool=false','-c','web_search="disabled"']
        if image:cmd+=['--image',str(image.resolve())]
        start=time.monotonic()
        run=subprocess.run([*cmd,'-'],cwd=folder,input=q.encode('utf8'),capture_output=True,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=180)
        elapsed=time.monotonic()-start
        logs=run.stdout.decode('utf8','replace').splitlines()
        events=[json.loads(x) for x in logs if x.startswith('{')]
        messages=[];used=None
        for ev in events:
            item=ev.get('item',{})
            if item and item.get('type') not in ('reasoning','agent_message'):
                raise RuntimeError('Rejected tool activity: '+str(item.get('type')))
            if ev['type']=='item.completed' and item.get('type')=='agent_message':
                messages.append(item['text'].strip())
            if ev['type']=='turn.completed':used=ev.get('usage',{})
        if run.returncode or len(messages)!=1 or used is None:
            errors=[e.get('message',str(e.get('error',''))) for e in events if e['type'] in ('error','turn.failed')]
            print('event types:',[e['type'] for e in events][-10:])
            if errors:print(str(errors[-1])[:260])
            else:print(run.stderr.decode('utf8','replace')[-420:])
            raise RuntimeError('Missing single final answer or incomplete inference')
        reply=messages[0]
        return dict(model=HOSTED,transport='codex exec',prompt=q,answer=reply,tools=parse(reply),
            seconds=round(elapsed,3),usage=used,cli_version=subprocess.check_output([exe,'--version'],
            cwd=folder,stderr=subprocess.DEVNULL).decode().strip(),tool_calls=0)

def run(limit,text):
    design=read(OUT/'design.json')
    assert 1<=limit<=len(design['tasks'])==30
    tasks=design['tasks'][:limit]
    hashes={}
    for task in tasks:
        image=BANK/(task['name']+'.png')
        ds=task['dataset']
        assert design['prompts'][ds]==prompt(ds) and digest(image)==task['image_hash']
        path=DEST/(task['name']+'.json')
        if not path.exists():
            r=infer(prompt(ds),image)
            write(path,dict(**task,**r))
            print(task['name'],r['answer'],r['seconds'],flush=True)
        rec=read(path)
        assert all(rec[k]==v for k,v in task.items()) and rec['prompt']==prompt(ds)
        assert rec['tools']==parse(rec['answer']) and rec['model']==HOSTED and rec['tool_calls']==0
        hashes[task['name']]=digest(path)
    write(DEST/f'sealed_{limit}.json',dict(design=digest(OUT/'design.json'),files=hashes,script=digest(__file__)))
    if text:
        assert limit==30
        h={}
        for ds in (B,P):
            q='本次只提供类别名称。分类任务的类别依次为'+NAMES[ds]+'。'+prompt(ds).split('。',1)[1].replace('观察各类的','考虑各类的')
            assert q==read(OUT/'text'/'2b'/(ds+'.json'))['prompt']
            path=TEXT/(ds+'.json')
            if not path.exists():
                r=infer(q)
                write(path,r)
                print('text',ds,r['answer'],flush=True)
            r=read(path)
            assert r['prompt']==q and r['tools']==parse(r['answer']) and r['model']==HOSTED
            h[ds]=digest(path)
        write(TEXT/'sealed.json',dict(script=digest(__file__),**h))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--limit',type=int,default=30)
    cli.add_argument('--text',action='store_true')
    args=cli.parse_args()
    run(args.limit,args.text)
