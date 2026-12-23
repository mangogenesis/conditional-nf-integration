#!/usr/bin/env python3
"""Fresh CNF and MadNIS benchmark on the analytic neutral-current Born density."""
import argparse
import json
import math
from time import perf_counter

import torch

from drell_yan_analytic_density import NeutralCurrent
from gg5_fresh_model import SharedSpline


class BornTarget:
    """Uniform average in s on the chosen window, integrated over cos(theta)."""

    def __init__(self, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.lo, self.hi = 80.**2, 100.**2
        model = NeutralCurrent()
        self.pole = model.z_mass**2
        self.width = model.z_mass * model.z_width
        self.photon, couplings = model._coefficients("u")
        self.z = torch.tensor(couplings, dtype=torch.float64, device=self.device)
        self.prefactor = 2 / (384 * math.pi)
        # On z in [-1,1], a positive sum of the two angular squares
        # attains its maximum at an endpoint.
        self.photon_integral = (8 / 3) * 4 * self.photon**2 * math.log(
            self.hi / self.lo) / (384 * math.pi * (self.hi - self.lo))
        z_pair_l1 = self.z.abs().reshape(2, 2).sum(dim=1).max().item()
        # max |d|/(d^2 + width^2) = 1/(2*width).
        self.residual_bound = 4 * self.prefactor * abs(self.photon) * z_pair_l1 / self.width
        offsets = [s - self.pole for s in (self.lo, self.hi)]
        a, b = offsets
        log_ratio = math.log((b*b + self.width**2) / (a*a + self.width**2))
        z_primitive_difference = .5 * log_ratio + self.pole / self.width * (
            math.atan(b / self.width) - math.atan(a / self.width))
        average_factor = (8 / 3) / (384 * math.pi * (self.hi - self.lo))
        self.smooth_integral = self.photon_integral + average_factor * (
            self.z.square().sum().item() * z_primitive_difference)
        absolute_log_ratio = sum(math.log1p((d / self.width)**2) for d in offsets)
        self.residual_l1_bound = average_factor * abs(self.photon) * (
            self.z.abs().sum().item() * absolute_log_ratio)
        self.exact_integral = self.smooth_integral + average_factor * (
            self.photon * self.z.sum().item() * log_ratio)

    def terms(self, x):
        s = self.lo + (self.hi - self.lo) * x[:, 0]
        c = 2 * x[:, 1] - 1
        angular = torch.stack(((1+c)**2, (1-c)**2), dim=1).repeat_interleave(2, dim=1)
        d = s - self.pole
        denominator = d.square() + self.width**2
        pure = self.photon**2 / s[:, None] + s[:, None] * self.z.square() / denominator[:, None]
        # Compute interference separately to avoid cancellation in f - g.
        interference = 2 * self.photon * self.z * (d / denominator)[:, None]
        return tuple(self.prefactor * (angular * term).sum(dim=1)
                     for term in (pure, interference))

    def smooth(self, x):
        return self.terms(x)[0]


def train_cnf(target, steps, batch, device):
    model = SharedSpline(dim=2, channels=1, bins=16, hidden=64).double().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x = torch.rand(batch, 2, dtype=torch.float64, device=device)
        weights = target.smooth(x)
        weights = weights / weights.mean()
        optimizer.zero_grad()
        loss = -(weights * model.log_prob(x, 0)).mean()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
@torch.no_grad()
def audit(target, sample, log_prob, args, forward=None):
    epsilon = args.epsilon
    weights = []
    full_weights = []
    for _ in range(args.replicas):
        if forward is None: x = sample(args.points)
        else: x, ld = forward(args.points)
        uniform = torch.rand(args.points, dtype=x.dtype, device=x.device) < epsilon
        x[uniform] = torch.rand(int(uniform.sum()), 2, dtype=x.dtype, device=x.device)
        if forward is None: lq = log_prob(x)
        else:
            lq = -ld
            lq[uniform] = log_prob(x[uniform])
        log_q = torch.logaddexp(lq + math.log1p(-epsilon),
                                torch.full_like(x[:, 0], math.log(epsilon)))
        smooth, residual = target.terms(x)
        if not torch.isfinite(log_q).all() or not ((x >= 0) & (x < 1)).all():
            raise RuntimeError("Invalid point or proposal density")
        weights.append(residual * torch.exp(-log_q))
        full_weights.append((smooth + residual) * torch.exp(-log_q))
    w = torch.cat(weights)
    f = torch.cat(full_weights)
    # For two proposals, assign alpha/2 to each two-sided Hoeffding interval.
    radius = target.residual_bound / epsilon * math.sqrt(2 * math.log(4 / args.alpha) / len(w))
    estimate = target.smooth_integral + w.mean().item()
    return dict(estimate=estimate, absolute_error=abs(estimate - target.exact_integral),
                standard_error=w.std().item() / math.sqrt(len(w)),
                direct_standard_error=f.std().item() / math.sqrt(len(f)),
                certified_half_width=radius, interval=[estimate - radius, estimate + radius])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in (("steps", 100), ("batch", 512), ("replicas", 10),
                         ("points", 4096), ("seed", 9073)):
        p.add_argument("--" + key, default=default, type=int)
    p.add_argument("--epsilon", default=.35, type=float)
    p.add_argument("--alpha", default=.05, type=float)
    p.add_argument("--cnf-only", action="store_true")
    p.add_argument("--device", default=None,
                   help="torch device (default: cuda if available, else cpu)")
    args = p.parse_args()
    if min(args.steps, args.batch, args.replicas, args.points) < 2:
        p.error("each budget must be at least 2")
    if not 0 < args.epsilon < 1 or not 0 < args.alpha < 1:
        p.error("epsilon and alpha must lie in (0, 1)")
    device = torch.device(args.device) if args.device is not None else None
    if device is not None and device.type == "cuda" and not torch.cuda.is_available():
        p.error("cuda requested but torch.cuda.is_available() is False")

    torch.set_num_threads(2)
    target = BornTarget(device)
    device = target.device
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    else:
        try:
            with open("/proc/cpuinfo") as info:
                device_name = next(line.split(":", 1)[1].strip() for line
                                   in info if line.startswith("model name"))
        except (OSError, StopIteration):
            device_name = "cpu"
    results = dict(settings=vars(args), device=str(device), device_name=device_name,
                   exact_integral=target.exact_integral,
                   smooth_integral=target.smooth_integral, residual_supremum=target.residual_bound,
                   residual_l1_bound=target.residual_l1_bound, units="GeV^-2")
    torch.manual_seed(args.seed)
    start = perf_counter()
    cnf = train_cnf(target, args.steps, args.batch, device)
    torch.cuda.synchronize()
    cnf_time = perf_counter() - start
    cnf.eval()
    def forward(n):
        return cnf.transport(torch.rand(n,2,dtype=torch.float64,device=device),0)
    for name,fast in [('cnf',None),('cnf_forward',forward)]:
        for warm in (True,False):
            torch.cuda.synchronize(); torch.manual_seed(args.seed+1); start=perf_counter()
            r=audit(target,lambda n:cnf.sample(n,0),lambda x:cnf.log_prob(x,0),args,fast)
            torch.cuda.synchronize()
        results[name]=dict(r,training_seconds=cnf_time,audit_seconds=perf_counter()-start)
    for k in ('estimate','standard_error','direct_standard_error'):
        assert math.isclose(results['cnf'][k],results['cnf_forward'][k],rel_tol=1e-7),k
    if not args.cnf_only:
        from madnis.integrator import Integrator
        from madnis.integrator.losses import variance

        calls = 0

        def integrand(x):
            nonlocal calls
            calls += len(x)
            return target.smooth(x)

        torch.manual_seed(args.seed)
        start = perf_counter()
        integrator = Integrator(integrand, dims=2, loss=variance, batch_size=args.batch,
                                batch_size_threshold=-1, drop_zero_integrands=False,
                                device=device, dtype=torch.float64)
        integrator.train(args.steps)
        if calls != args.steps * args.batch:
            raise RuntimeError(f"MadNIS used {calls} training evaluations")
        torch.cuda.synchronize()
        madnis_time = perf_counter() - start
        flow = integrator.flow.eval()
        torch.manual_seed(args.seed + 2)
        audit(target, lambda n: flow.sample(n,device=device,dtype=torch.float64), flow.log_prob,args)
        torch.cuda.synchronize()
        torch.manual_seed(args.seed + 2)
        start = perf_counter()
        results["madnis"] = audit(target, lambda n: flow.sample(
            n, device=device, dtype=torch.float64), flow.log_prob, args)
        torch.cuda.synchronize()
        results["madnis"].update(training_seconds=madnis_time, audit_seconds=perf_counter()-start)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
