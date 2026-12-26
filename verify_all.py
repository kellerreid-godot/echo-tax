"""Rebuild all synthetic worlds and recompute the announced statistics, no torch.
This audits saved predictions, not their provenance. Use the training scripts for that.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json, math, random, hashlib, sys, statistics, csv, io
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import verify
if not __debug__:raise RuntimeError("Assertions required: don't use -O")
ARM=('volume','equal')
SCOPES=('equal','volume','quiet','loud')
MEASURES=('status_accuracy','status_bits','bits_per_byte')
def fp(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_bytes())
def same(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b),(set(a),set(b))
        for k in a:same(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for aa,bb in zip(a,b):same(aa,bb)
    elif type(a)==float:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9),(a,b)
    else:assert a==b,(a,b)
def reproduce(world,control):
    rng=random.Random(world)
    p=list(range(256));rng.shuffle(p)
    book={}
    for segment in (p[:16],p[16:]):
        labels=list('ABCD')*(len(segment)//4);rng.shuffle(labels)
        for desk,code in zip(segment,labels):book[desk]=code
    ids=rng.sample(range(10000),2048)
    rows=[]
    for k,i in enumerate(ids):
        d=(k//4)%256
        rows.append(f'msg {i:04d} | {d:02x}:{book[d]}\n'.encode('ascii'))
    tr,te=rows[:1024],rows[1024:]
    assert {len(x) for x in rows}=={16} and len({x[4:8] for x in rows})==2048 and not set(tr)&set(te)
    w=[49 if i//4 in p[:16] else 1 for i in range(1024)]
    assert Counter(w)=={1:960,49:64}
    traffic=[x for i,x in enumerate(tr) for _ in range(w[i])]
    if control:
        blocks={}
        for x in tr*4:blocks.setdefault(x[-2],[]).append(x)
        shuffle=random.Random(900000+world)
        for chunk in blocks.values():shuffle.shuffle(chunk)
        balanced=[blocks[r[-2]].pop() for r in traffic]
        assert all(a[-2]==b[-2] for a,b in zip(balanced,traffic))
    else:balanced=tr*4
    assert Counter(balanced)=={r:4 for r in tr}
    assert Counter(traffic)==dict(zip(tr,w))
    by_desk={x[11:13]:x[-2] for x in tr}
    assert len(by_desk)==256 and all(by_desk[x[11:13]]==x[-2] for x in te)
    assert all(Counter(x[-2] for x in rows)=={c:len(rows)//4 for c in b'ABCD'} for rows in (traffic,balanced,te))
    return dict(volume=traffic,equal=balanced),te,w
def metrics(run,gold,weights):
    keys=('predictions','row_code_bits','row_bpb')
    assert all(len(run[k])==1024 for k in keys)
    assert all(type(i) is int and 0<=i<256 for i in run['predictions'])
    assert len(run['epoch_bits'])==12
    assert all(math.isfinite(y) and y>=0 for k in ('row_bpb','row_code_bits','epoch_bits') for y in run[k])
    assert all(a<=b*15+1.e-7 for a,b in zip(run['row_code_bits'],run['row_bpb']))
    hits=[int(j==r[-2]) for j,r in zip(run['predictions'],gold)]
    columns=(hits,run['row_code_bits'],run['row_bpb'])
    result={}
    for scope,s in [('equal',[1]*1024),('volume',weights),('loud',[k>1 for k in weights]),('quiet',[k==1 for k in weights])]:
        result[scope]={k:math.fsum(v*w for v,w in zip(col,s))/sum(s) for k,col in zip(MEASURES,columns)}
    same(result,run['metrics'])
    return result
def verify_pair(rec,group,index,world,seed):
    for k,v in [('group',group),('index',index),('world',world),('seed',seed)]:assert rec[k]==v,k
    inputs,gold,weights=reproduce(world,group=='order')
    assert rec['train']=={k:fp(b''.join(v)) for k,v in inputs.items()} and rec['test']==fp(b''.join(gold))
    stats={}
    for arm in ARM:
        r=rec[arm]
        assert (r['arm'],r['seed'],r['parameters'],r['steps'],r['predicted_bytes'])==(arm,seed,101056,768,737280)
        assert all(0<r[k]<2400 for k in ('fit_s','elapsed_s')) and r['fit_s']<=r['elapsed_s']
        for k in ('init','perm','final'):assert len(bytes.fromhex(r[k]))==32
        assert r['init']!=r['final']
        stats[arm]=metrics(r,gold,weights)
    for k in ('init','perm'):assert rec['volume'][k]==rec['equal'][k]
    assert rec['volume']['final']!=rec['equal']['final']
    return stats
def aggregate(pairs):
    n=len(pairs);summary={};diffs={}
    for scope in SCOPES:
        va,eq=([100*p[arm][scope]['status_accuracy'] for p in pairs] for arm in ARM)
        delta=[x-y for x,y in zip(eq,va)]
        diffs[scope]=delta
        m=math.fsum(delta)/n
        step=2.039514*math.sqrt(math.fsum((v-m)**2 for v in delta)/((n-1)*n))
        summary[scope]={'volume':math.fsum(va)/n,'equal':math.fsum(eq)/n,'diff':m,'median':statistics.median(delta),
           'wins':sum(x>0 for x in delta),'ties':delta.count(0.),'losses':sum(x<0 for x in delta),
           'interval':[m-step,m+step] if n==32 else None}
    summary['both']=sum(x>0>y for x,y in zip(diffs['equal'],diffs['volume']))
    if n==32:summary['replicated']=bool(summary['equal']['interval'][0]>0>summary['volume']['interval'][1])
    return summary
def audit(location=ROOT):
    first=location/'run01';second=location/'run02'
    verify.check(first)
    pins=read(ROOT/'extension-lock.json')
    assert set(pins)=={'FOLLOWUP.md','followup.py','pretrain.py','plan-lock.json'}
    assert pins=={k:fp((ROOT/k).read_bytes()) for k in pins}
    receipt=read(second/'receipt.json')
    assert pins==receipt['plan'] and receipt['threads']==1
    meta=read(first/'data.json')
    assert meta['lookup']==1.0 and meta['prior']==0.25 and meta['threads']==1
    assert {x.name for x in first.glob('*.json')}=={'result.json','data.json'}|{f'{s}-{a}.json' for s in (17,41,73,109) for a in ARM}
    history=[];after={};names={'receipt.json','summary.json'};seen=set()
    for k,seed in enumerate([17,41,73,109]):
        r={a:read(first/f'{seed}-{a}.json') for a in ARM}
        r.update(group='pilot',index=k,world=250117,seed=seed,test=meta['test'],train=meta['train'])
        history.append((r,verify_pair(r,'pilot',k,250117,seed)))
    for group,count,base in [('replication',32,630101),('order',8,640101)]:
        pairs=[]
        for k in range(count):
            name=f'{group}-{k:02d}.json';names.add(name)
            record=read(second/name)
            assert record['test'] not in seen and record['test']!=meta['test']
            seen.add(record['test'])
            stats=verify_pair(record,group,k,base+k,base+k+100000)
            pairs.append(stats);history.append((record,stats))
        after[group]=aggregate(pairs)
    assert names=={x.name for x in second.glob('*.json')}
    same(after,read(second/'summary.json'))
    assert len({r['volume']['init'] for r,s in history})==44
    assert len({r['volume']['perm'] for r,s in history})==44
    return history,after
def matrix(history):
    f=io.StringIO()
    table=csv.writer(f,lineterminator='\n')
    table.writerow(['stage','pair_id','corpus','fit_seed','replay','fit_seconds','elapsed_seconds']+[s+'_'+m for s in SCOPES for m in MEASURES])
    for r,p in history:
        for a in ARM:
            table.writerow([r['group'],r['index'],r['world'],r['seed'],a,r[a]['fit_s'],r[a]['elapsed_s']]+[format(p[a][s][m],'.12f') for s in SCOPES for m in MEASURES])
    return f.getvalue().encode('ascii')
def main():
    if len(sys.argv)>2:raise SystemExit('usage: python verify_all.py [runs-parent-directory]')
    history,summary=audit(Path(sys.argv[1]) if len(sys.argv)==2 else ROOT)
    if len(sys.argv)==1 and (ROOT/'scores.csv').exists():assert (ROOT/'scores.csv').read_bytes()==matrix(history)
    print('Verified 44 pairs, 88 fits, 90,112 test predictions. Intervals in points, equal minus volume.')
    for k,g in summary.items():
        for s in SCOPES:
            r=g[s];print(k,s,'%.3f -> %.3f'%(r['volume'],r['equal']),'wins/ties/losses',r['wins'],r['ties'],r['losses'],'interval',r['interval'])
    print('Mean reversal replicated:',summary['replication']['replicated'])
if __name__=='__main__':main()
