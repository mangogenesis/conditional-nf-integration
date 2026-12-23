import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import torch
from madnis.integrator import Integrator
from madnis.integrator.losses import variance

parser = argparse.ArgumentParser()
parser.add_argument('source')
parser.add_argument('batch', type=int)
parser.add_argument('seed', type=int)
parser.add_argument('first', choices=('nf','madnis'))
args = parser.parse_args()
sys.argv = [sys.argv[0], args.source]
path = Path(os.environ['OPT'])
exec(compile(path.read_text().rsplit('bench.main()',1)[0], str(path), 'exec'))
assert torch.cuda.is_available(), 'CUDA GPU required'
target = bench.BornTarget('cuda')
steps = 51200 // args.batch
order = [args.first, 'nf' if args.first == 'madnis' else 'madnis']

def fit(name):
    torch.manual_seed(args.seed)
    torch.cuda.synchronize()
    start = perf_counter()
    if name == 'nf':
        model = bench.train_cnf(target, steps, args.batch, 'cuda')
    else:
        calls = 0
        def integrand(x):
            nonlocal calls
            calls += len(x)
            return target.smooth(x)
        runner = Integrator(integrand, dims=2, loss=variance, batch_size=args.batch,
                            batch_size_threshold=-1, drop_zero_integrands=False,
                            device='cuda', dtype=torch.float64)
        runner.train(steps)
        assert calls == 51200, calls
        model = runner.flow.eval()
    torch.cuda.synchronize()
    return model, perf_counter()-start

def audit(name, model, size):
    def forward(n):
        if name == 'nf':
            return model.transport(torch.rand(n,2,device='cuda',dtype=torch.float64),0)
        x, log_q = model.sample(n,device='cuda',dtype=torch.float64,return_log_prob=True)
        return x, -log_q
    if name == 'nf':
        log_prob = lambda x: model.log_prob(x,0)
    else:
        log_prob = model.log_prob
        with torch.no_grad():
            x, neg_log = forward(4096)
            torch.testing.assert_close(-neg_log, log_prob(x), atol=2e-8, rtol=2e-8)
    options = SimpleNamespace(replicas=40960//size, points=size, epsilon=.35, alpha=.05)
    for warmup in (True, False):
        torch.manual_seed(args.seed+2)
        torch.cuda.synchronize()
        start = perf_counter()
        result = bench.audit(target,None,log_prob,options,forward)
        torch.cuda.synchronize()
    return dict(seconds=perf_counter()-start, variance=result['standard_error']**2,
                estimate=result['estimate'])

initial = {name: fit(name)[1] for name in order}
warmed = {name: fit(name) for name in reversed(order)}
results = dict(batch=args.batch,seed=args.seed,first=args.first,initial=initial,
               warm={name: row[1] for name,row in warmed.items()},audits={})
for size in (4096,8192,20480,40960):
    results['audits'][size] = {name: audit(name,warmed[name][0],size) for name in order}
print(json.dumps(results),flush=True)
