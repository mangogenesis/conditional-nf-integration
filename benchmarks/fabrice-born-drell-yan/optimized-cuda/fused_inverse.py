import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def inverse_kernel(X,W,H,U,Y,D0,D1,O,L,T,S,N:tl.constexpr,I:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    mask=i<N
    x=tl.load(X+i,mask,0.5); w=tl.load(W+i,mask,1.); h=tl.load(H+i,mask,1.)
    u=tl.load(U+i,mask,0.); y=tl.load(Y+i,mask,0.)
    d=tl.load(D0+i,mask,1.); e=tl.load(D1+i,mask,1.)
    c=w*d; b=3*h-w*(2*d+e); a=-2*h+w*(d+e)
    lo=tl.full((B,),0.,tl.float64); hi=tl.full((B,),1.,tl.float64)
    for j in range(I):
        t=(lo+hi)*0.5
        below=((a*t+b)*t+c)*t < x-y
        lo=tl.where(below,t,lo); hi=tl.where(below,hi,t)
    t=(lo+hi)*0.5
    slope=(3*a*t+2*b)*t+c
    t=tl.minimum(tl.maximum(t-(((a*t+b)*t+c)*t-(x-y))/slope,0.),1.)
    slope=(3*a*t+2*b)*t+c
    tl.store(O+i,u+w*t,mask); tl.store(L+i,libdevice.log(slope)-libdevice.log(w),mask)
    tl.store(T+i,t,mask); tl.store(S+i,slope,mask)

@triton.jit
def backward_kernel(W,H,D0,D1,T,S,GU,GL,GX,GW,GH,GU0,GY,GD,GE,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B); mask=i<N
    w=tl.load(W+i,mask,1.); h=tl.load(H+i,mask,1.)
    d=tl.load(D0+i,mask,1.); e=tl.load(D1+i,mask,1.)
    t=tl.load(T+i,mask,0.); sp=tl.load(S+i,mask,1.)
    gu=tl.load(GU+i,mask,0.); gl=-tl.load(GL+i,mask,0.)
    t2=t*t; t3=t2*t
    hb=3*t2-2*t3; hc=t3-2*t2+t; hd=t3-t2
    db=6*t-6*t2; dc=3*t2-4*t+1; dd=3*t2-2*t
    spp=h*(6-12*t)+w*(d*(6*t-4)+e*(6*t-2))
    z=-gl/sp
    gx=(gu*w+z*spp)/sp
    tl.store(GX+i,gx,mask)
    tl.store(GW+i,gu*t+gl/w+z*(d*dc+e*dd)-gx*(d*hc+e*hd),mask)
    tl.store(GH+i,z*db-gx*hb,mask); tl.store(GU0+i,gu,mask); tl.store(GY+i,-gx,mask)
    tl.store(GD+i,w*(z*dc-gx*hc),mask); tl.store(GE+i,w*(z*dd-gx*hd),mask)

class FusedInverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,h,u,y,d,e,iterations):
        x,w,h,u,y,d,e=(v.contiguous() for v in (x,w,h,u,y,d,e))
        out,log,t,s=(torch.empty_like(x) for _ in range(4)); n=x.numel()
        inverse_kernel[(triton.cdiv(n,128),)](x,w,h,u,y,d,e,out,log,t,s,n,iterations,128,enable_fp_fusion=False)
        ctx.save_for_backward(w,h,d,e,t,s)
        return out,log

    @staticmethod
    def backward(ctx,gu,gl):
        w,h,d,e,t,s=ctx.saved_tensors; n=w.numel()
        grads=tuple(torch.empty_like(w) for _ in range(7))
        backward_kernel[(triton.cdiv(n,128),)](w,h,d,e,t,s,gu.contiguous(),gl.contiguous(),*grads,n,128,enable_fp_fusion=False)
        return (*grads,None)

def activate(cls):
    old=cls.inverse
    def inverse(self,x,cond):
        if not torch.is_grad_enabled() or not x.is_cuda or x.dtype!=torch.float64 or not x.numel():
            return old(self,x,cond)
        x,cond,column=self._values_and_cond(x,cond)
        if torch.any((x<0)|(x>1)):
            raise ValueError('x must lie in [0, 1]')
        u,log=FusedInverse.apply(x,*self._selected(x,cond,inverse=True),self.inverse_iterations)
        return self._restore(u,column),log
    cls.inverse=inverse
    return old
