"""Shared-weight dual-range kernels and fixed-observation positive modulation."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from ..n09_clean.core import CleanN09,make_relation,trace_from_taps,tap_energy
from ..nextgen.common import fixed_cg,finite

SUFFIXES=('E0_BASE','E1_DUAL_RANGE','E2_OBS_GATE','E3_DUAL_OBS_GATE','E4_STATIC_GATE','E5_WIDE')

def grid_edges(value):
    """Fixed periodic first differences, used only to describe observations."""
    dy=value-torch.roll(value,1,-2);dx=value-torch.roll(value,1,-1)
    return (dx.square()+dy.square()+1e-12).sqrt()

def condition_features(lr,ms,op,anchor):
    """Six observation-only maps; no current CG vector or reference input."""
    hs=op.spatial_adjoint(lr-op.spatial(anchor),anchor.shape[-2:])
    spectral=op.spectral_adjoint(ms-op.spectral(anchor))
    maps=torch.cat([hs.mean(1,keepdim=True),hs.abs().mean(1,keepdim=True),
        spectral.mean(1,keepdim=True),spectral.abs().mean(1,keepdim=True),
        grid_edges(anchor.mean(1,keepdim=True)),grid_edges(ms.mean(1,keepdim=True))],1)
    # Per-observation RMS scaling is deterministic, not fitted to V or targets.
    scale=maps.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-6)
    return (maps/scale).detach()

def dilated_trace(weight,hw,dilation):
    h,w=hw;energy=tap_energy(weight)
    counts=energy.new_tensor([[max(0,h-abs(dilation*(y-1)))*max(0,w-abs(dilation*(x-1)))
        for x in range(3)] for y in range(3)])
    return (energy*counts).sum()

def analysis_energy(weight,hw,dilation):
    """For each output feature/location, sum squared analysis coefficients."""
    h,w=hw
    return F.conv2d(weight.new_ones(1,1,h,w),weight.square().sum(1,keepdim=True),
        padding=dilation,dilation=dilation)

def make_branch(weight,hw,reference_trace,dilation,gate=None):
    """A fixed-condition symmetric PSD operator with exact mean-trace budget."""
    if dilation not in (1,2):raise ValueError('Registered dilations are1/2')
    if gate is None:
        actual=dilated_trace(weight,hw,dilation)
        factor=reference_trace/actual
    else:
        if (gate.ndim!=4 or gate.shape[1]!=weight.shape[0] or tuple(gate.shape[-2:])!=tuple(hw)
            or not bool(torch.isfinite(gate).all()) or bool((gate<=0).any())):
            raise ValueError('Positive finite observation-bound analysis gate required')
        actual=(analysis_energy(weight,hw,dilation)*gate).sum((1,2,3))
        factor=(reference_trace/actual).reshape(-1,1,1,1)
    if not bool(torch.isfinite(actual).all()) or bool((actual<=1e-12).any()):
        raise ValueError('Degenerate kernel trace')
    def action(x):
        a=F.conv2d(x,weight,padding=dilation,dilation=dilation)
        if gate is not None:
            if x.shape[0]!=gate.shape[0]:raise ValueError('Gate and operator batch identity differ')
            a=a*gate
        return factor*F.conv_transpose2d(a,weight,padding=dilation,dilation=dilation)
    return action,dict(dilation=dilation,raw_trace=actual,trace_factor=factor,
        matched_trace=reference_trace)

class EnhancedN09(CleanN09):
    def __init__(self,hsi_channels,msi_channels,*,enhancement,**kwargs):
        if enhancement not in SUFFIXES:raise ValueError('Unknown N09 enhancement')
        super().__init__(hsi_channels,msi_channels,intervention='D4_JOINT',**kwargs)
        self.enhancement=enhancement
        if self.analysis_weight.shape[0] not in (24,25):raise ValueError('24 or25 analysis features required')
        # E5's first24 raw filters equal the other cells. Its trace target also
        # comes from those same24 initial filters, not the larger feature count.
        initial=self.analysis_weight[:24].detach()
        initial=initial/initial.square().sum().sqrt().clamp_min(1e-6)
        self.reference_tap_energy.copy_(tap_energy(initial))
        if enhancement in ('E2_OBS_GATE','E3_DUAL_OBS_GATE'):
            self.gate_net=nn.Sequential(nn.Conv2d(6,48,1),nn.GELU(),nn.Conv2d(48,24,1))
            nn.init.zeros_(self.gate_net[-1].weight);nn.init.zeros_(self.gate_net[-1].bias)
        elif enhancement=='E4_STATIC_GATE':
            self.static_gate_logits=nn.Parameter(torch.zeros(24))
        self._n09_enhance=dict(variant=enhancement,
            dual_range=enhancement in ('E1_DUAL_RANGE','E3_DUAL_OBS_GATE'),
            dilations=[1,2] if enhancement in ('E1_DUAL_RANGE','E3_DUAL_OBS_GATE') else [1],
            branch_weights=[.5,.5] if enhancement in ('E1_DUAL_RANGE','E3_DUAL_OBS_GATE') else [1.],
            analysis_weights_shared_across_ranges=True,
            dynamic_gate=enhancement in ('E2_OBS_GATE','E3_DUAL_OBS_GATE'),
            static_gate=enhancement=='E4_STATIC_GATE',gate_bounds=[.5,1.5],
            gate_initialization='identity1',gate_is_fixed_throughout_each_CG=True,
            condition_inputs='HS/MS anchor residual backprojection signed/absolute means and anchor/MSI edge strengths',
            condition_scaling='per-current-observation RMS with1e-6 floor; no fitted V statistics',
            trace_budget='same initial24-filter zero-padding trace on each grid; each branch matched before fixed averaging',
            initial_pairing='common raw first24 analysis filters, gain and reference tap energy; full state differs by variant',
            feature_count=int(self.analysis_weight.shape[0]),free_image_head=False,global_landmarks=False,
            native_adaptation=False,uncertainty_or_physical_confidence_claimed=False)

    def common_initialization_state(self):
        return dict(shared_analysis_first24=self.analysis_weight[:24],
            local_gain=self.local_gain,reference_tap_energy=self.reference_tap_energy)

    def observation_gate(self,lr,ms,op,anchor):
        if self.enhancement in ('E2_OBS_GATE','E3_DUAL_OBS_GATE'):
            features=condition_features(lr,ms,op,anchor)
            return 1+.5*self.gate_net(features).tanh(),features
        if self.enhancement=='E4_STATIC_GATE':
            value=(1+.5*self.static_gate_logits.tanh())[None,:,None,None]
            return value.expand(lr.shape[0],-1,*anchor.shape[-2:]),None
        return None,None

    def prepare_kernel(self,lr,ms,op,anchor):
        weight=self.normalized_weight();hw=anchor.shape[-2:]
        target=trace_from_taps(self.reference_tap_energy,hw)
        gate,conditions=self.observation_gate(lr,ms,op,anchor)
        diagnostics={}
        if self.enhancement in ('E0_BASE','E5_WIDE'):
            action,base=make_relation(weight,'D4_JOINT',self.reference_tap_energy,hw,self.hsi_channels)
            diagnostics['branch0']=base
        else:
            ds=(1,2) if self.enhancement in ('E1_DUAL_RANGE','E3_DUAL_OBS_GATE') else (1,)
            branches=[]
            for index,d in enumerate(ds):
                branch,report=make_branch(weight,hw,target,d,gate)
                branches.append(branch);diagnostics['branch'+str(index)]=report
            if len(branches)==1:action=branches[0]
            else:
                def action(x):return .5*(branches[0](x)+branches[1](x))
        gain=self.local_gain.sigmoid()
        def kernel(x):return self.kernel_floor*x+gain*action(x)
        diagnostics.update(reference_trace=target,local_gain=gain,
            full_mean_diagonal=self.kernel_floor+gain*target/(self.hsi_channels*hw[0]*hw[1]))
        return kernel,diagnostics,gate,conditions

    def reconstruct(self,ctx):
        # This function builds each gate exactly once. The closure below is
        # linear in CG vectors even though its coefficients depend on inputs.
        kernel,diagnostics,gate,conditions=self.prepare_kernel(ctx.lr,ctx.ms,ctx.op,ctx.u)
        if self.enhancement in ('E2_OBS_GATE','E3_DUAL_OBS_GATE'):ctx.bump('observation_gate_builds')
        nh=self.hsi_channels*ctx.lr.shape[-2]*ctx.lr.shape[-1]
        def join(h,m):return torch.cat((h.flatten(1),m.flatten(1)),1)
        def split(z):return z[:,:nh].reshape_as(ctx.lr),z[:,nh:].reshape_as(ctx.ms)
        def lift(z):
            h,m=split(z)
            return ctx.op.spatial_adjoint(h,ctx.hw)+ctx.op.spectral_adjoint(m)
        def measure(x):return join(ctx.op.spatial(x),ctx.op.spectral(x))
        def counted_kernel(x):ctx.bump('n09_enhance_kernel_calls');return kernel(x)
        rhs=join(ctx.lr,ctx.ms)-measure(ctx.u)
        def system(z):return measure(counted_kernel(lift(z)))+self.ridge*z
        alpha,_=fixed_cg(system,rhs,self.cg_steps,ctx=ctx,label='dual_cg')
        image=ctx.u+counted_kernel(lift(alpha))
        ctx.record('kernel',diagnostics)
        ctx.record('kernel/dual_elements',alpha.numel())
        if gate is not None:
            ctx.record('gate/minimum',gate.amin());ctx.record('gate/maximum',gate.amax())
            ctx.record('gate/mean',gate.mean());ctx.record('gate/deviation_rms',(gate-1).square().mean().sqrt())
        if ctx.trace_policy=='diagnostic':
            with torch.no_grad():
                ctx.record('preclip/HSI_half_mse',(ctx.op.spatial(image)-ctx.lr).square().mean()/2)
                ctx.record('preclip/MSI_half_mse',(ctx.op.spectral(image)-ctx.ms).square().mean()/2)
        return ctx.finish(finite(image))

def build_core(suffix,config,op):
    return EnhancedN09(op.hsi_channels,op.msi_channels,enhancement=suffix,**config['model'])
