"""Shared channel-conditioned cubic marginals and fully autoregressive copula."""
import torch
from torch import nn
from nf.conditional_cubic_1d import ConditionalCubicFlow1D

CHANNELS = (1,7,9,106,112,113,114,166,168,169,172,173,631,633,635,637,638,856,857,860)

class SharedSpline(nn.Module):
    def __init__(self, dim=13, channels=20, bins=16, hidden=64):
        super().__init__()
        self.config = dict(dim=dim, channels=channels, bins=bins, hidden=hidden)
        self.dim, self.channels = dim, channels
        self.marginals = nn.ModuleList([ConditionalCubicFlow1D(channels, hidden, bins) for _ in range(dim)])
        self.copula = nn.ModuleList([ConditionalCubicFlow1D(channels+j, hidden, bins) for j in range(dim)])
        for block in list(self.marginals)+list(self.copula):
            nn.init.zeros_(block.net[-1].weight)
            nn.init.zeros_(block.net[-1].bias)

    def condition(self, k, n):
        p = next(self.parameters())
        c = torch.zeros(n, self.channels, dtype=p.dtype, device=p.device)
        c[:, k] = 1
        return c

    def encode(self, x, k):
        c = self.condition(k, len(x))
        pairs = [m.inverse(x[:,j], c) for j,m in enumerate(self.marginals)]
        u = torch.stack([p[0] for p in pairs], 1)
        # inverse returns the FORWARD log Jacobian in this repository.
        lm = -torch.stack([p[1] for p in pairs], 1).sum(1)
        return u, lm, c

    def log_prob(self, x, k, phase='joint'):
        u, lm, c = self.encode(x, k)
        if phase == 'marginal':
            return lm
        lc = sum(-b.inverse(u[:,j], torch.cat((c,u[:,:j]),1))[1] for j,b in enumerate(self.copula))
        return lm + lc

    @torch.no_grad()
    def transport(self, z, k):
        c = self.condition(k, len(z))
        us, ld = [], torch.zeros(len(z), device=z.device, dtype=z.dtype)
        for j,b in enumerate(self.copula):
            prefix = torch.stack(us,1) if us else z[:,:0]
            u, inc = b(z[:,j], torch.cat((c,prefix),1))
            us.append(u); ld += inc
        pairs = [m(us[j], c) for j,m in enumerate(self.marginals)]
        return torch.stack([p[0] for p in pairs],1), ld + sum(p[1] for p in pairs)

    @torch.no_grad()
    def sample(self, n, k):
        p = next(self.parameters())
        return self.transport(torch.rand(n,self.dim,device=p.device,dtype=p.dtype),k)[0]

class GG5Spline(SharedSpline):
    """Exact state-key and context-order compatibility with uploaded GG5 trainer.

    Its first dependence coordinate is uniform; remaining factors see ALL previous
    u coordinates followed by the one-hot channel. No clipping is performed.
    """
    def __init__(self, dim=13, channels=20, bins=32, hidden=128):
        nn.Module.__init__(self)
        self.config = dict(architecture='gg5', dim=dim, channels=channels, bins=bins, hidden=hidden)
        self.dim, self.channels = dim, channels
        self.marginals = nn.ModuleList([ConditionalCubicFlow1D(channels,hidden,bins) for _ in range(dim)])
        self.copula = nn.Module()
        self.copula.conditionals = nn.ModuleDict({str(j):ConditionalCubicFlow1D(channels+j,hidden,bins) for j in range(1,dim)})
        for block in list(self.marginals)+list(self.copula.conditionals.values()):
            nn.init.zeros_(block.net[-1].weight); nn.init.zeros_(block.net[-1].bias)

    def log_prob(self,x,k,phase='joint'):
        u,lm,c = self.encode(x,k)
        if phase=='marginal': return lm
        return lm + sum(-self.copula.conditionals[str(j)].inverse(u[:,j],torch.cat((u[:,:j],c),1))[1] for j in range(1,self.dim))

    @torch.no_grad()
    def transport(self,z,k):
        c = self.condition(k,len(z)); us=[z[:,0]]
        ld = torch.zeros(len(z),device=z.device,dtype=z.dtype)
        for j in range(1,self.dim):
            u,inc = self.copula.conditionals[str(j)](z[:,j],torch.cat((torch.stack(us,1),c),1))
            us.append(u); ld += inc
        pairs=[m(us[j],c) for j,m in enumerate(self.marginals)]
        return torch.stack([p[0] for p in pairs],1),ld+sum(p[1] for p in pairs)


def model_from_config(config):
    config=dict(config); architecture=config.pop('architecture','shared')
    if architecture not in ('shared','gg5'): raise ValueError('Unknown architecture')
    return (GG5Spline if architecture=='gg5' else SharedSpline)(**config)


def load_original_checkpoint(path,device='cpu'):
    """Load the original trainer payload strictly. Reset annealing outside loader."""
    payload=torch.load(path,map_location=device,weights_only=False)
    if tuple(payload['channels'])!=CHANNELS or payload['dimension']!=13 or payload['condition_dim']!=20:
        raise ValueError('Checkpoint channel/dimension mismatch')
    graph=payload['graph']
    if isinstance(graph,dict): graph={int(k):v for k,v in graph.items()}
    for j in range(13):
        parents=graph.get(j,[]) if isinstance(graph,dict) else graph[j]
        if list(parents)!=list(range(j)): raise ValueError('Checkpoint is not full autoregressive in the required ordering')
    state=payload['model_state']
    hidden=state['marginals.0.net.0.weight'].shape[0]
    bins=state['marginals.0.net.4.weight'].shape[0]//2
    model=GG5Spline(bins=bins,hidden=hidden).to(device).double()
    model.load_state_dict(state,strict=True)
    model.eval()
    return model,payload
