import importlib.util
import os
import sys
import torch
from fused_inverse import activate, FusedInverse
from nf.conditional_cubic_1d import ConditionalCubicFlow1D

source = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location('born_benchmark', source)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
mode = os.getenv('NF_MODE', 'graph')
cls = ConditionalCubicFlow1D
original_inverse = activate(cls)

if mode != 'baseline':
    def inverse(self, x, cond):
        if not x.is_cuda or x.dtype != torch.float64 or not x.numel():
            return original_inverse(self, x, cond)
        x, cond, column = self._values_and_cond(x, cond)
        if torch.cuda.is_current_stream_capturing():
            torch._assert_async(((x >= 0) & (x <= 1)).all(), 'Invalid spline input')
        elif torch.any((x < 0) | (x > 1)):
            raise ValueError('x must lie in [0, 1]')
        u, log = FusedInverse.apply(x, *self._selected(x, cond, inverse=True),
                                    self.inverse_iterations)
        return self._restore(u, column), log
    cls.inverse = inverse

if mode == 'graph':
    def train_cnf(target, steps, batch, device):
        model = bench.SharedSpline(dim=2, channels=1, bins=16, hidden=64).double().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, capturable=True)
        def step():
            x = torch.rand(batch, 2, dtype=torch.float64, device=device)
            weights = target.smooth(x)
            weights = weights / weights.mean()
            optimizer.zero_grad(set_to_none=True)
            loss = -(weights * model.log_prob(x, 0)).mean()
            loss.backward()
            optimizer.step()

        # The warm-up steps count toward the training budget.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        warmup = min(3, steps)
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        if steps > warmup:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                step()
            for _ in range(steps - warmup):
                graph.replay()
        return model.eval()
    bench.train_cnf = train_cnf

bench.main()
