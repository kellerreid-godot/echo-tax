#!/usr/bin/env python3
"""Small, offline, synthetic causal pretraining control. No model files, downloads or checkpoints."""
from collections import Counter
from pathlib import Path
import hashlib,json,math,os,random,sys,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
SEEDS=(17,41,73,109)
N=256
BATCH=64
EPOCHS=12
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,separators=(',',':'),allow_nan=False); f.write('\n')
def generate():
    rng=random.Random(250117)
    desks=list(range(N));rng.shuffle(desks)
    # The partition has its own balanced permutation of the four codes.
    hot=set(desks[:16])
    values={}
    for group in (desks[:16],desks[16:]):
        bag=list('ABCD'*(len(group)//4));rng.shuffle(bag)
        values.update(zip(group,bag))
    ticks=iter(rng.sample(range(10000),8*N))
    def row(i): return f'msg {next(ticks):04d} | {i:02x}:{values[i]}\n'.encode('ascii')
    tr=[row(i) for i in range(N) for _ in range(4)]
    te=[row(i) for i in range(N) for _ in range(4)]
    assert len(set(tr+te))==2048
    assert len({r[4:8] for r in tr+te})==2048
    assert len({len(r) for r in tr+te})==1 and all(r[-3:-2]==b':' for r in tr+te)
    lookup={r[-5:-3]:r[-2] for r in tr}
    assert len(lookup)==256 and all(lookup[r[-5:-3]]==r[-2] for r in te)
    weights=[49 if i//4 in hot else 1 for i in range(len(te))]
    arms={'volume':[r for r,w in zip(tr,weights) for _ in range(w)],'equal':tr*4}
    for name,rr in arms.items():
        assert len(rr)==4096 and set(rr)==set(tr)
        assert Counter(r[-2] for r in rr)==Counter({ord(c):1024 for c in 'ABCD'})
        assert Counter(rr)=={r:(w if name=='volume' else 4) for r,w in zip(tr,weights)}
    return arms,te,weights
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1=nn.LayerNorm(64);self.ln2=nn.LayerNorm(64)
        self.qkv=nn.Linear(64,192); self.out=nn.Linear(64,64)
        self.mlp=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.ln1(x)).reshape(b,t,3,4,16).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(z.transpose(1,2).reshape(b,t,d))
        return x+self.mlp(self.ln2(x))
class Wire(nn.Module):
    def __init__(self,t):
        super().__init__()
        self.tokens=nn.Embedding(256,64);self.position=nn.Parameter(torch.randn(1,t,64)*.02)
        self.body=nn.Sequential(Layer(),Layer(),nn.LayerNorm(64),nn.Linear(64,256))
    def forward(self,ids):
        return self.body(self.tokens(ids)+self.position[:,:ids.shape[1]])
def fingerprint(model):
    return sha(b''.join(p.detach().contiguous().numpy().tobytes() for p in model.parameters()))
def data(rr):
    return torch.tensor([list(r) for r in rr],dtype=torch.long,device='cpu')
def arm(seed,name,rr,te,weights):
    start=time.monotonic()
    torch.manual_seed(seed)
    t=len(te[0])-1
    a=data(rr)
    test=data(te)
    model=Wire(t)
    initial=fingerprint(model)
    size=sum(p.numel() for p in model.parameters())
    assert next(model.parameters()).device.type=='cpu'
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    g=torch.Generator(device='cpu').manual_seed(seed+31337)
    losses=[];order=hashlib.sha256();tick=time.monotonic()
    for epoch in range(EPOCHS):
        ids=torch.randperm(len(a),generator=g)
        order.update(ids.numpy().tobytes());total=0
        for b in ids.split(BATCH):
            batch=a[b]
            logits=model(batch[:,:-1])
            loss=F.cross_entropy(logits.reshape(-1,256),batch[:,1:].reshape(-1))
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step(); total+=float(loss.detach())
        losses.append(total/(len(a)//BATCH)/math.log(2))
    train_s=time.monotonic()-tick
    model.eval()
    with torch.no_grad():
        # Predict the code before its own position, without teacher-forcing that byte.
        before=model(test[:,:-2])[:,-1,:]
        ll=model(test[:,:-1])
        torch.testing.assert_close(ll[:,-2,:],before,rtol=.0001,atol=.0001)
        bpb=F.cross_entropy(ll.reshape(-1,256),test[:,1:].reshape(-1),reduction='none').reshape(-1,t).double()/math.log(2)
        pred=before.argmax(-1);hit=(pred==test[:,-2]).double()
        assert torch.isfinite(bpb).all()
        measures={}
        for key,w in [('equal',[1]*len(te)),('volume',weights),('loud',[float(w==49) for w in weights]),('quiet',[float(w==1) for w in weights])]:
            w=torch.tensor(w,dtype=torch.float64); w=w/w.sum()
            measures[key]={'status_accuracy':(hit@w).item(),'status_bits':(bpb[:,-2]@w).item(),'bits_per_byte':(bpb.mean(1)@w).item()}
    return dict(arm=name,seed=seed,parameters=size,init=initial,final=fingerprint(model),perm=order.hexdigest(),
        steps=EPOCHS*len(a)//BATCH,predicted_bytes=EPOCHS*len(a)*t,fit_s=train_s,elapsed_s=time.monotonic()-start,
        epoch_bits=losses,metrics=measures,predictions=pred.tolist(),row_code_bits=bpb[:,-2].tolist(),row_bpb=bpb.mean(1).tolist())
def main():
    if len(sys.argv)!=2:raise SystemExit('python pretrain.py NEW_OUTPUT_DIRECTORY')
    if not __debug__:raise SystemExit('use normal interpreter, assertions required')
    start=time.monotonic()
    root=Path(__file__).resolve().parent
    out=Path(sys.argv[1]);out.mkdir(mode=0o700,exist_ok=False)
    pins=json.loads((root/'plan-lock.json').read_text())
    for f in ('pretrain.py','DESIGN.md','verify.py'):assert sha((root/f).read_bytes())==pins[f]
    arms,te,weights=generate()
    meta=dict(plan=pins,torch=str(torch.__version__),python=sys.version.split()[0],device="cpu",threads=torch.get_num_threads(),
        train={n:sha(b''.join(r)) for n,r in arms.items()},test=sha(b''.join(te)),test_rows=[r.decode('ascii') for r in te],weights=weights,lookup=1.,prior=.25)
    save(out/'data.json',meta)
    deltas=[]
    for idx,seed in enumerate(SEEDS):
        runs={}
        for name in (('volume','equal') if idx%2==0 else ('equal','volume')):
            r=arm(seed,name,arms[name],te,weights)
            runs[name]=r;save(out/f'{seed}-{name}.json',r)
            print(seed,name,r['parameters'],r['predicted_bytes'],round(r['fit_s'],2),round(r['metrics']['equal']['status_accuracy'],4),flush=True)
        for f in ['init','perm','predicted_bytes','parameters','steps']:assert runs['equal'][f]==runs['volume'][f]
        deltas.append(runs['equal']['metrics']['equal']['status_accuracy']-runs['volume']['metrics']['equal']['status_accuracy'])
    mean=sum(deltas)/len(deltas)
    save(out/'result.json',dict(deltas=deltas,mean=mean,positive=sum(d>0 for d in deltas)>=3 and mean>.05,elapsed=time.monotonic()-start))
if __name__=='__main__':main()
