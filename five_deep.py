"""Support-only CNN training and ImageNet ResNet18 transfer with paired initialization."""
from five_protocol import *
import copy, time
import torch
from torch import nn
from torchvision.models import resnet18
import torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('FIVE_THREADS','8')))
torch.set_num_interop_threads(1)
device='cuda' if torch.cuda.is_available() else 'cpu'
fmt=torch.channels_last
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
if device=='cuda':
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
WEIGHT=ROOT/'.runtime'/'resnet18-f37072fd.pth'
CHECK=(1,10,30,60)
def tensor(path):
    return torch.from_numpy(np.load(path)).permute(0,3,1,2)
def norm(x):
    x=x.to(device,torch.float32)/255.
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def cnn(c):
    layers=[]
    for n,m in [(3,24),(24,48),(48,96)]:
        layers.extend([nn.Conv2d(n,m,3,2,1,bias=False),nn.BatchNorm2d(m),nn.ReLU(),nn.MaxPool2d(2)])
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(96*2*2,c))
def train_acc(model,x,y):
    with torch.no_grad():
        v=model.eval()(x)
        return 100*(v.argmax(1)==y).float().mean().item(),F.cross_entropy(v,y).item()
def init_resnet():
    assert sha(WEIGHT)=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
    m=resnet18(weights=None)
    m.load_state_dict(torch.load(WEIGHT,weights_only=True,map_location='cpu'))
    m.eval()
    front=nn.Sequential(*list(m.children())[:-3]).to(device,memory_format=fmt)
    block=m.layer4.to(device,memory_format=fmt)
    return front,block
def encode(ds,front,block):
    arrays=[]
    for split in ('train','test'):
        file=WORK/(ds+'_'+split+'.npy')
        inp=tensor(file)
        a=[];v=[]
        with torch.no_grad():
            for batch in inp.split(96):
                u=front(norm(batch))
                a.append(u.cpu())
                v.append(block(u).mean((2,3)).cpu())
        arrays.append((torch.cat(a).contiguous(memory_format=fmt),torch.cat(v)))
        print(ds,split,'ResNet cache',arrays[-1][0].shape,flush=True)
    return arrays
def scratch(ds,x,y,q,seed):
    torch.manual_seed(seed)
    net=cnn(CL[ds]).to(device,memory_format=fmt)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    logs=[];pred=[]
    for epoch in range(1,61):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(x),y)
        loss.backward()
        opt.step()
        if epoch in CHECK:
            ta,tl=train_acc(net,x,y)
            logs.append((epoch,ta,tl))
            with torch.no_grad():
                pred.append(torch.cat([net(norm(b)).argmax(1).cpu() for b in q.split(128)]).numpy())
    return logs,np.array(pred)
def resnet(ds,x,y,q,fx,fq,block,seed):
    torch.manual_seed(seed)
    init=nn.Linear(512,CL[ds]).to(device)
    a=copy.deepcopy(init)
    probeopt=torch.optim.AdamW(a.parameters(),lr=.003,weight_decay=.001)
    for _ in range(15):
        probeopt.zero_grad(set_to_none=True)
        F.cross_entropy(a(fx),y).backward()
        probeopt.step()
    probe=train_acc(a,fx,y)
    with torch.no_grad(): pred=a(fq).argmax(1).cpu().numpy()
    b=copy.deepcopy(block)
    h=copy.deepcopy(init)
    model=nn.Sequential(b,nn.AdaptiveAvgPool2d(1),nn.Flatten(),h)
    model.eval() # No updates to BatchNorm statistics. Layer4 affine weights still train.
    opt=torch.optim.AdamW([dict(params=b.parameters(),lr=1e-4),dict(params=h.parameters(),lr=.003)],weight_decay=.001)
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x),y)
        loss.backward()
        opt.step()
    tuned=train_acc(model,x,y)
    drift=torch.linalg.vector_norm(next(b.parameters()).detach()-next(block.parameters()).detach()).item()
    assert drift>0 and np.isfinite(tuned[1])
    with torch.no_grad():
        fp=torch.cat([model(i.to(device)).argmax(1).cpu() for i in q.split(128)]).numpy()
    return probe,pred,tuned,fp,drift

def fit(ds,part):
    start=time.time()
    if part=='resnet':
        front,block=init_resnet()
        (x,fx),(q,fq)=encode(ds,front,block)
        fq=fq.to(device)
        del front
    else:
        x=tensor(WORK/(ds+'_train.npy'))
        q=tensor(WORK/(ds+'_test.npy'))
    for j,r in enumerate(episodes(ds)):
        dst=WORK/f"{ds}_{part}_{j}.npz"
        if dst.exists():continue
        y=torch.tensor(r['labels'],device=device)
        idx=r['local'];seed=20261700+100*(ds==B)+j
        if part=='cnn':
            logs,pc=scratch(ds,norm(x[idx]),y,q,seed)
            np.savez_compressed(dst,logs=logs,pred=pc,seed=seed)
        else:
            a,u,b,v,drift=resnet(ds,x[idx].to(device),y,q,fx[idx].to(device),fq,block,seed)
            np.savez_compressed(dst,logs=[[15,*a],[15,*b]],pred=[u,v],seed=seed,drift=drift)
        print(ds,part,j+1,round(time.time()-start,1),flush=True)
    logs=[];pred=[]
    for j,r in enumerate(episodes(ds)):
        with np.load(WORK/f"{ds}_{part}_{j}.npz") as f:
            for t,(epoch,ta,tl) in enumerate(f['logs']):
                method=DEEP[0] if part=='cnn' else DEEP[1+t]
                logs.append(dict(method=method,seed=r['seed'],shot=r['shot'],init=int(f['seed']),epoch=int(epoch),train_acc=ta,loss=tl,layer4_change=float(f['drift']) if method==DEEP[2] else 0,device=device))
            pred.append(f['pred'])
    save(OUT/(ds+'_'+part+'_training.csv'),logs)
    pred=np.array(pred,np.uint8)
    if part=='cnn':
        np.savez_compressed(bundle(ds,DEEP[0]),pred=pred[:,-1],snapshots=pred,epochs=CHECK)
    else:
        for i,m in enumerate(DEEP[1:]):np.savez_compressed(bundle(ds,m),pred=pred[:,i])

if __name__=='__main__':
    print(torch.__version__,device,torch.get_num_threads(),flush=True)
    for part in (sys.argv[1:] or ['resnet','cnn']):
        for ds in (B,P):fit(ds,part)
