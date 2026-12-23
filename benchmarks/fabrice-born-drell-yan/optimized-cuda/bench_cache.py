from pathlib import Path
import os
import sys
import torch
from cached import FrozenProposal,dense_audit
from time import perf_counter
from statistics import median
from types import SimpleNamespace
from madnis.integrator import Integrator
from madnis.integrator.losses import variance
import json

source,batch,seed=sys.argv[1:]
batch,seed=int(batch),int(seed)
sys.argv=[sys.argv[0],source]
path=Path(os.environ['OPT'])
exec(compile(path.read_text().rsplit('bench.main()',1)[0],str(path),'exec'))
assert torch.cuda.is_available(), 'CUDA GPU required'
target=bench.BornTarget('cuda')
models={}
for name in (('nf','madnis') if seed%2 else ('madnis','nf')):
    torch.manual_seed(seed)
    if name=='nf':
        models[name]=bench.train_cnf(target,51200//batch,batch,'cuda')
    else:
        runner=Integrator(target.smooth,dims=2,loss=variance,batch_size=batch,
                           batch_size_threshold=-1,drop_zero_integrands=False,device='cuda',dtype=torch.float64)
        runner.train(51200//batch)
        models[name]=runner.flow.eval()
nf,mad=models['nf'],models['madnis']
rand=lambda *shape: torch.rand(*shape,device='cuda',dtype=torch.float64)
with torch.no_grad():
    torch.cuda.synchronize()
    start=perf_counter()
    proposal=FrozenProposal(nf)
    torch.cuda.synchronize()
    setup=perf_counter()-start
    z=rand(40960,2)
    a,la=nf.transport(z,0)
    b,lb=proposal.forward(z)
    torch.testing.assert_close(a,b,atol=2e-11,rtol=2e-11)
    torch.testing.assert_close(la,lb,atol=2e-10,rtol=2e-10)
    u=rand(40960,2)
    mask=rand(40960)<.35
    points=torch.where(mask[:,None],u,a)
    old=torch.where(mask,nf.log_prob(u,0),-la)
    new=torch.where(mask,proposal.log_prob(u),-lb)
    def weight(log_q):
        log_mix=torch.logaddexp(log_q+torch.tensor(.65,dtype=torch.float64).log().item(),torch.full_like(log_q,-1.0498221244986778))
        return target.terms(points)[1]*torch.exp(-log_mix)
    wa,wb=weight(old),weight(new)
    torch.testing.assert_close(wa,wb,atol=1e-17,rtol=2e-9)
    mx,ml=mad.sample(4096,device='cuda',dtype=torch.float64,return_log_prob=True)
    torch.testing.assert_close(ml,mad.log_prob(mx),atol=2e-8,rtol=2e-8)

def mad_forward(n):
    x,lq=mad.sample(n,device='cuda',dtype=torch.float64,return_log_prob=True)
    return x,-lq

results=dict(batch=batch,seed=seed,setup_seconds=setup,point_delta=(a-b).abs().max().item(),weight_delta=(wa-wb).abs().max().item(),audits={})
for n in (4096,8192,20480,40960):
    options=SimpleNamespace(replicas=40960//n,points=n,epsilon=.35,alpha=.05)
    methods={'original':lambda:bench.audit(target,None,lambda x:nf.log_prob(x,0),options,lambda k:nf.transport(rand(k,2),0)),
             'cached':lambda:dense_audit(target,proposal,options),
             'madnis':lambda:bench.audit(target,None,mad.log_prob,options,mad_forward)}
    for fn in methods.values():
        fn()
    records={name:[] for name in methods}
    order=list(methods)
    for repeat in range(3):
        for name in order[repeat:]+order[:repeat]:
            torch.manual_seed(seed+2)
            torch.cuda.synchronize()
            start=perf_counter()
            result=methods[name]()
            torch.cuda.synchronize()
            records[name].append(dict(seconds=perf_counter()-start,variance=result['standard_error']**2,estimate=result['estimate']))
    results['audits'][n]={name:dict(rows[0],seconds=median(row['seconds'] for row in rows)) for name,rows in records.items()}
print(json.dumps(results),flush=True)
