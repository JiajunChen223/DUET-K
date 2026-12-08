"""PSD block restrictions of exactly the same local W*W kernel.

Channel block diagonal retains spatial propagation; pixel block diagonal retains
within-pixel spectral mixing. Their intersection is the ordinary diagonal.
At fixed W each restriction preserves its diagonal/trace, including borders.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F
from ..nextgen.n09 import N09
from ..nextgen.common import fixed_cg,finite

SUFFIXES=('A0_LOCAL','A1_SPATIAL_ONLY','A2_SPECTRAL_ONLY','A3_DIAGONAL','A4_FIXED')

def valid_masks(x):
    h,w=x.shape[-2:]
    yy=torch.arange(h,device=x.device)[:,None]
    xx=torch.arange(w,device=x.device)[None,:]
    return [(((yy-(ky-1)>=0)&(yy-(ky-1)<h)) &
             ((xx-(kx-1)>=0)&(xx-(kx-1)<w))).to(x.dtype)[None,None]
            for ky in range(3) for kx in range(3)]

def apply_local(x,weight,mode,masks=None):
    if mode in ('A0_LOCAL','A4_FIXED'):
        return F.conv_transpose2d(F.conv2d(x,weight,padding=1),weight,padding=1)
    if mode=='A1_SPATIAL_ONLY':
        features,channels=weight.shape[:2]
        grouped=weight.permute(1,0,2,3).reshape(channels*features,1,3,3)
        return F.conv_transpose2d(F.conv2d(x,grouped,padding=1,groups=channels),
            grouped,padding=1,groups=channels)
    if mode not in ('A2_SPECTRAL_ONLY','A3_DIAGONAL'):
        raise ValueError('Unknown local kernel restriction')
    masks=valid_masks(x) if masks is None else masks
    result=torch.zeros_like(x)
    for index,(ky,kx) in enumerate(( (y,z) for y in range(3) for z in range(3) )):
        wk=weight[:,:,ky,kx]
        if mode=='A2_SPECTRAL_ONLY':
            z=F.conv2d(x,wk[:,:,None,None])
            value=F.conv2d(z,wk.T[:,:,None,None])
        else:
            value=x*wk.square().sum(0)[None,:,None,None]
        result=result+value*masks[index]
    return result

class N09Fine(N09):
    def __init__(self,*args,intervention,**kwargs):
        super().__init__(*args,**kwargs)
        if intervention not in SUFFIXES:raise ValueError('Unknown N09 intervention')
        self.intervention=intervention
        for p in self.landmark_net.parameters():p.requires_grad_(False)
        self.global_gain.requires_grad_(False)
        if intervention=='A4_FIXED':self.analysis_weight.requires_grad_(False)
    def reconstruct(self,ctx):
        b,c,h,w=ctx.u.shape
        weight=self.analysis_weight/self.analysis_weight.square().sum().sqrt().clamp_min(1e-6)
        local=self.local_gain.sigmoid()
        masks=valid_masks(ctx.u) if self.intervention in ('A2_SPECTRAL_ONLY','A3_DIAGONAL') else None
        def kernel(x):
            ctx.bump('conditional_kernel_calls')
            ctx.bump('fine_local_kernel_calls')
            return self.kernel_floor*x+local*apply_local(x,weight,self.intervention,masks)
        nh=c*ctx.lr.shape[-2]*ctx.lr.shape[-1]
        def join(a,m):return torch.cat((a.flatten(1),m.flatten(1)),1)
        def split(z):return z[:,:nh].reshape_as(ctx.lr),z[:,nh:].reshape_as(ctx.ms)
        def lift(z):
            a,m=split(z)
            return ctx.op.spatial_adjoint(a,ctx.hw)+ctx.op.spectral_adjoint(m)
        def measure(x):return join(ctx.op.spatial(x),ctx.op.spectral(x))
        rhs=join(ctx.lr,ctx.ms)-measure(ctx.u)
        def system(z):return measure(kernel(lift(z)))+self.ridge*z
        alpha,report=fixed_cg(system,rhs,self.cg_steps,ctx=ctx,label='dual_cg')
        image=ctx.u+kernel(lift(alpha))
        ctx.record('kernel/local_gain',local)
        ctx.record('kernel/global_gain',local.new_zeros(()))
        ctx.record('kernel/dual_elements',alpha.numel())
        if ctx.trace_policy=='diagnostic':
            with torch.no_grad():
                ctx.record('fine/normalized_analysis_weight',weight)
                ctx.record('fine/local_diagonal',apply_local(torch.ones_like(ctx.u),weight,'A3_DIAGONAL').mean(1))
                ctx.record('fine/preclip_HSI_half_mse',(ctx.op.spatial(image)-ctx.lr).square().mean()/2)
                ctx.record('fine/preclip_MSI_half_mse',(ctx.op.spectral(image)-ctx.ms).square().mean()/2)
        return ctx.finish(finite(image))

def build_core(suffix,config,op):
    model=N09Fine(op.hsi_channels,op.msi_channels,**config['model'],intervention=suffix)
    model._fine_attribution=dict(variant=suffix,anchor='N09_A0_LOCAL',global_branch_absent=True,
        input_conditioned_kernel=False,kernel_restriction=suffix,
        inactive_parameters=[n for n,p in model.named_parameters() if not p.requires_grad],
        same_W_initialization=True,same_W_diagonal_and_trace_at_fixed_weights=True,
        kernel_floor=model.kernel_floor,ridge=model.ridge,maximum_cg_steps=model.cg_steps)
    return model
