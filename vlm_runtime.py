"""Vision-model feature planning. Loopback by default, explicit OpenAI opt-in."""
import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import time
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'.runtime'/'qwen'
MODEL = 'Qwen3VL-2B-Instruct-Q4_K_M.gguf'
VISION = 'mmproj-Qwen3VL-2B-Instruct-F16.gguf'
HASHES = {MODEL:'089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae',
          VISION:'c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5'}
HOSTED = 'gpt-6.3-astra'
CODES = 'CTLPZM'

def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def request(url,token,body=None,timeout=150):
    local=url.startswith('http://127.0.0.1:')
    if not local and url!='https://api.openai.com/v1/responses':
        raise ValueError('Invalid endpoint')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({})) if local else urllib.request.build_opener()
    req=urllib.request.Request(url,data=None if body is None else json.dumps(body).encode(),
              headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    try:
        with opener.open(req,timeout=timeout) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        if e.code==503 and body is None:
            return {}
        if local:
            raise RuntimeError(f'Local inference HTTP {e.code}: {e.read(450)!r}') from None
        raise RuntimeError(f'OpenAI Responses API returned HTTP {e.code}') from None

def decide(url,key,raw,prompt,n,model):
    image='data:image/png;base64,'+base64.b64encode(raw).decode('ascii') if raw else None
    t=time.monotonic()
    if url:
        content=[{'type':'image_url','image_url':{'url':image}}] if image else []
        content.append({'type':'text','text':prompt})
        body=dict(model=model,temperature=0,seed=2026,max_tokens=48,
            messages=[{'role':'user','content':content}],
            grammar='root ::= '+('['+CODES+'] ')*n)
        reply=request(url+'/v1/chat/completions',key,body)
        choice=reply['choices'][0]
        result=choice['message']['content'].strip()
        if choice['finish_reason']=='length':
            raise RuntimeError('Truncated action plan')
    else:
        parts=[dict(type='input_image',image_url=image)] if image else []
        parts.append(dict(type='input_text',text=prompt))
        body=dict(model=model,store=False,input=[dict(role='user',content=parts)])
        reply=request('https://api.openai.com/v1/responses',key,body)
        result=''.join(v['text'] for m in reply['output'] if m['type']=='message'
                       for v in m['content'] if v['type']=='output_text').strip()
    if not re.fullmatch('['+CODES+']{'+str(n)+'}',result):
        raise ValueError('Invalid action plan. No fallback to a fixed rule: '+repr(result[:80]))
    return dict(prompt=prompt,actions=result,model=reply.get('model',model),
                seconds=round(time.monotonic()-t,3),usage=reply.get('usage',{}))

@contextlib.contextmanager
def client(backend='local',engine='cuda',visual=True):
    if backend=='openai':
        key=os.getenv('OPENAI_API_KEY')
        if not key:
            raise RuntimeError('Set OPENAI_API_KEY explicitly for the optional OpenAI run.')
        yield lambda raw,prompt,n:decide(None,key,raw,prompt,n,HOSTED)
        return
    files={}
    for f,alt in [(MODEL,'combined.gguf'),(VISION,'vision.part')]:
        if f==VISION and not visual:continue
        for path in [CACHE/f,CACHE/alt]:
            if path.exists() and digest(path)==HASHES[f]:
                files[f]=path.name
                break
        else:raise RuntimeError('Missing file or invalid model hash: '+f)
    exe=CACHE/engine/'llama-server.exe'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    key=secrets.token_hex(24)
    vision=['--mmproj',files[VISION]] if visual else ['--no-mmproj']
    args=[str(exe),'-m',files[MODEL],*vision,'-c','4096','-np','1','--host','127.0.0.1',
          '--port',str(port),'--no-webui','--api-key',key,'--alias','Qwen3-VL-2B-Instruct',
          '-ngl','auto','-t','6','--image-max-tokens','512']
    with open(CACHE/'server.log','wb') as stream:
        proc=subprocess.Popen(args,cwd=CACHE,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError('Local model exited. See .runtime/qwen/server.log')
                try:
                    if request(url+'/health',key,timeout=2).get('status')=='ok':
                        break
                except (OSError,TimeoutError):
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError('Model startup timed out')
            yield lambda raw,prompt,n:decide(url,key,raw,prompt,n,'Qwen3-VL-2B-Instruct')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
