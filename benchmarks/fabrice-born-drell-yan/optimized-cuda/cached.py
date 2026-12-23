import math
import torch
from fused_inverse import FusedInverse

class FrozenSpline:
    def __init__(self, block, condition):
        self.block = block
        widths, heights, u, x = block._params(condition)
        ds = block._derivatives(widths, heights)
        self.u, self.x = u[0].contiguous(), x[0].contiguous()
        self.table = torch.stack((widths[0], heights[0], self.u[:-1], self.x[:-1], ds[0,:-1], ds[0,1:]))

    def __call__(self, value, inverse=False):
        knots = self.x if inverse else self.u
        index = torch.searchsorted(knots, value.contiguous(), right=True).sub_(1).clamp_(0,self.block.n_bins-1)
        params = self.table.index_select(1,index).unbind(0)
        if inverse:
            return FusedInverse.apply(value, *params, self.block.inverse_iterations)
        width,height,u,x,d0,d1 = params
        t = ((value-u)/width).clamp(0,1)
        output, slope = self.block._hermite(t,x,height,width,d0,d1)
        return output, slope.clamp_min(torch.finfo(value.dtype).tiny).log()-width.log()

class FrozenProposal:
    @torch.no_grad()
    def __init__(self, model):
        if model.training or (model.dim,model.channels)!=(2,1):
            raise ValueError('Expected a frozen two-dimensional single-channel SharedSpline')
        self.condition = model.condition(0,1)
        self.marginals = [FrozenSpline(block,self.condition) for block in model.marginals]
        self.copula0 = FrozenSpline(model.copula[0],self.condition)
        self.copula1 = model.copula[1]

    def context(self, u0):
        return torch.cat((self.condition.expand(u0.numel(),-1),u0[:,None]),dim=1)

    def forward(self,z):
        u0,l0 = self.copula0(z[:,0])
        value,ctx = z[:,1],self.context(u0)
        width,height,u,x,d0,d1 = self.copula1._selected(value,ctx,inverse=False)
        t=((value-u)/width).clamp(0,1)
        u1,l1=self.copula1._hermite(t,x,height,width,d0,d1)
        l1=l1.clamp_min(torch.finfo(z.dtype).tiny).log()-width.log()
        x0,m0=self.marginals[0](u0)
        x1,m1=self.marginals[1](u1)
        return torch.stack((x0,x1),dim=1),l0+l1+m0+m1

    def log_prob(self,x):
        u0,m0=self.marginals[0](x[:,0],inverse=True)
        u1,m1=self.marginals[1](x[:,1],inverse=True)
        _,c0=self.copula0(u0,inverse=True)
        ctx=self.context(u0)
        _,c1=FusedInverse.apply(u1,*self.copula1._selected(u1,ctx,inverse=True),self.copula1.inverse_iterations)
        return -(m0+m1+c0+c1)

@torch.no_grad()
def dense_audit(target,proposal,options):
    epsilon=options.epsilon
    weights,full_weights=[],[]
    for _ in range(options.replicas):
        n=options.points
        rand=lambda *shape: torch.rand(*shape,device='cuda',dtype=torch.float64)
        x,ld=proposal.forward(rand(n,2))
        uniform=rand(n)<epsilon
        candidates=rand(n,2)
        lp=proposal.log_prob(candidates)
        x=torch.where(uniform[:,None],candidates,x)
        lq=torch.where(uniform,lp,-ld)
        log_q=torch.logaddexp(lq+math.log1p(-epsilon),torch.full_like(lq,math.log(epsilon)))
        torch._assert_async((torch.isfinite(log_q).all() & ((x>=0)&(x<1)).all()),'Invalid audit sample')
        smooth,residual=target.terms(x)
        inverse_q=torch.exp(-log_q)
        weights.append(residual*inverse_q)
        full_weights.append((smooth+residual)*inverse_q)
    w,f= torch.cat(weights),torch.cat(full_weights)
    mean,sd,direct_sd=torch.stack((w.mean(),w.std(),f.std())).tolist()
    return dict(estimate=target.smooth_integral+mean,standard_error=sd/math.sqrt(w.numel()),direct_standard_error=direct_sd/math.sqrt(f.numel()))
