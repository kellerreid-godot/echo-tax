"""Frozen follow-up. Synthetic data and standard library; training imports pretrain.arm only at run time."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,time,json,hashlib,random,math,statistics as st
ROOT=Path(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()
def catalog():
    yield from (('replication',k,630101+k,730101+k) for k in range(32))
    yield from (('order',k,640101+k,740101+k) for k in range(8))
def corpus(world,control=False):
    r=random.Random(world);p=list(range(256));r.shuffle(p);codes={}
    for group in (p[:16],p[16:]):
        a=list('ABCD'*(len(group)//4));r.shuffle(a);codes.update(zip(group,a))
    ticks=iter(r.sample(range(10000),2048))
    rows=[('msg %04d | %02x:%s\n'%(next(ticks),j,codes[j])).encode('ascii') for _ in range(2) for j in range(256) for _ in range(4)]
    train,tests=rows[:1024],rows[1024:]
    weights=[49 if j//4 in p[:16] else 1 for j in range(1024)]
    v=[x for x,w in zip(train,weights) for _ in range(w)]
    e=train*4
    if control:
        qs=defaultdict(list)
        for x in e:qs[x[-2]].append(x)
        rr=random.Random(world+900000)
        for values in qs.values():rr.shuffle(values)
        e=[qs[x[-2]].pop() for x in v]
        assert all(a[-2]==b[-2] for a,b in zip(v,e))
    assert len({row[4:8] for row in rows})==2048
    assert Counter(e)==Counter(train*4) and Counter(v)==dict(zip(train,weights))
    assert len(v)==len(e)==4096 and set(v)==set(e) and set(e).isdisjoint(tests)
    assert Counter(x[-2] for x in e)==Counter(x[-2] for x in v)==Counter({b:1024 for b in b'ABCD'})
    assert len({x[-5:-2]:x[-2] for x in train})==256
    assert all({x[-5:-2]:x[-2] for x in train}[y[-5:-2]]==y[-2] for y in tests[:4])
    return dict(volume=v,equal=e),tests,weights
def locked():
    pin=json.loads((ROOT/'extension-lock.json').read_text())
    assert set(pin)=={'FOLLOWUP.md','followup.py','pretrain.py','plan-lock.json'}
    for f,h in pin.items():assert digest((ROOT/f).read_bytes())==h
    return pin
def summarize(records):
    summary={}
    for group,n in [('replication',32),('order',8)]:
        rr=[r for r in records if r['group']==group]
        assert len(rr)==n
        s={}
        for scope in ('equal','volume','loud','quiet'):
            def col(arm):return [100*r[arm]['metrics'][scope]['status_accuracy'] for r in rr]
            a,b=col('volume'),col('equal');ds=[j-i for i,j in zip(a,b)]
            avg=st.mean(ds);half=2.039514*st.stdev(ds)/math.sqrt(n)
            s[scope]=dict(volume=st.mean(a),equal=st.mean(b),diff=avg,median=st.median(ds),interval=[avg-half,avg+half] if n==32 else None,
                          wins=sum(x>0 for x in ds),ties=sum(x==0 for x in ds),losses=sum(x<0 for x in ds))
        s['both']=sum(r['equal']['metrics']['equal']['status_accuracy']>r['volume']['metrics']['equal']['status_accuracy'] and
                      r['equal']['metrics']['volume']['status_accuracy']<r['volume']['metrics']['volume']['status_accuracy'] for r in rr)
        if n==32:s['replicated']=s['equal']['interval'][0]>0 and s['volume']['interval'][1]<0
        summary[group]=s
    return summary
def run(out):
    if not __debug__:raise RuntimeError('assertions required')
    pin=locked()
    sys.path.insert(0,str(ROOT))
    import pretrain as pt
    assert corpus(250117)==pt.generate()
    out.mkdir(mode=0o700,exist_ok=False)
    pt.save(out/'receipt.json',dict(plan=pin,version=pt.torch.__version__,python=sys.version.split()[0],threads=pt.torch.get_num_threads()))
    logs=[]
    for group,k,world,seed in catalog():
        arms,te,w=corpus(world,group=='order')
        info=dict(group=group,index=k,world=world,seed=seed,test=digest(b''.join(te)),train={a:digest(b''.join(r)) for a,r in arms.items()})
        for arm in (('volume','equal') if k%2==0 else ('equal','volume')):
            info[arm]=pt.arm(seed,arm,arms[arm],te,w)
        for f in ('init','perm','parameters','predicted_bytes','steps'):assert info['volume'][f]==info['equal'][f]
        pt.save(out/f'{group}-{k:02}.json',info)
        logs.append(info)
        print(group,k+1,'matched pair saved',flush=True)
    pt.save(out/'summary.json',summarize(logs))
if __name__=='__main__':run(Path(sys.argv[1]))
