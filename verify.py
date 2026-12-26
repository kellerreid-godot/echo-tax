"""Recheck recorded predictions, split and scores. Standard library only; no torch imports."""
import collections,hashlib,json,math,random,sys
from pathlib import Path
def load(p):return json.loads(p.read_bytes())
def fp(b):return hashlib.sha256(b).hexdigest()
def close(a,b):assert math.isclose(a,b,abs_tol=1e-8)
def check(folder):
    if not __debug__:raise ValueError('assertions required')
    meta=load(folder/'data.json');res=load(folder/'result.json');rows=meta['test_rows'];w=meta['weights']
    pins=load(Path(__file__).with_name('plan-lock.json'))
    assert set(pins)=={'DESIGN.md','verify.py','pretrain.py'} and meta['plan']==pins
    for f,v in pins.items():assert fp(Path(__file__).with_name(f).read_bytes())==v
    assert len(rows)==len(set(rows))==1024 and fp(''.join(rows).encode())==meta['test']
    rnd=random.Random(250117);desks=list(range(256));rnd.shuffle(desks);key={}
    for g in (desks[:16],desks[16:]):
        y=list('ABCD'*(len(g)//4));rnd.shuffle(y);key.update(zip(g,y))
    ids=rnd.sample(range(10000),2048)
    data=['msg %04d | %02x:%s\n'%(j,(i//4)%256,key[(i//4)%256]) for i,j in enumerate(ids)]
    assert rows==data[1024:] and not set(rows).intersection(data[:1024]) and len(set(ids))==2048
    assert w==[49 if (i//4) in desks[:16] else 1 for i in range(1024)]
    assert fp((''.join(data[:1024])*4).encode())==meta['train']['equal']
    assert fp(''.join(a*b for a,b in zip(data,w)).encode())==meta['train']['volume']
    table={line.split('| ')[1].split(':')[0]:line[-2] for line in data[:1024]}
    assert all(table[line[-5:-3]]==line[-2] for line in rows)
    outcomes=[]
    assert len(res['deltas'])==4 and meta['device']=='cpu'
    for seed in (17,41,73,109):
        rr=[load(folder/f'{seed}-{a}.json') for a in ('volume','equal')]
        for k in ['init','perm','parameters','predicted_bytes','steps']:assert rr[0][k]==rr[1][k]
        for run,arm in zip(rr,('volume','equal')):
            assert run['arm']==arm and run['seed']==seed and run['steps']==768 and run['final']!=run['init']
            assert run['predicted_bytes']==4096*12*(len(rows[0])-1)
            assert len(run['epoch_bits'])==12 and run['fit_s']>0
            assert all(len(run[k])==1024 for k in ('predictions','row_code_bits','row_bpb'))
            assert all(isinstance(p,int) and 0<=p<256 for p in run['predictions'])
            hit=[int(p==ord(r[-2])) for p,r in zip(run['predictions'],rows)]
            for group,weights in [('equal',[1]*1024),('volume',w),('loud',[i==49 for i in w]),('quiet',[i==1 for i in w])]:
                for fld,values in [('status_accuracy',hit),('status_bits',run['row_code_bits']),('bits_per_byte',run['row_bpb'])]:
                    assert all(math.isfinite(v) and v>=0 for v in values)
                    close(run['metrics'][group][fld],sum(v*b for v,b in zip(values,weights))/sum(weights))
        outcomes.append(rr[1]['metrics']['equal']['status_accuracy']-rr[0]['metrics']['equal']['status_accuracy'])
    for i,d in enumerate(outcomes):close(d,res['deltas'][i])
    mean=sum(outcomes)/4;close(mean,res['mean']);assert res['positive']==(sum(d>0 for d in outcomes)>=3 and mean>.05)
    print('Verified 4 paired seeds, 8 runs, 8,192 predictions; equal-source delta %.2f points; positive=%s'%(100*mean,res['positive']))
if __name__=='__main__':check(Path(sys.argv[1]))
